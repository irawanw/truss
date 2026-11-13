// I13 M1b: is dense_hybrid's Q4_K / Q5_K -> Q8 decode of the two global tables right?
// src/model/dense_hybrid/globals.cu decodes the file's token_embd (Q4_K) and output (Q5_K) on the DEVICE into the
// engine's Q8Matrix storage, because blocks::Linear cannot upload those two quants. This tool takes a few rows of
// each table and compares, weight by weight,
//   (a) the device decode, read back and dequantized here (code * scale), against
//   (b) a CPU dequant of the file's own Q4_K / Q5_K blocks - the ggml reference
//       (llama-paw/ggml/src/ggml-quants.c:1529 dequantize_row_q4_K, :1731 dequantize_row_q5_K, get_scale_min_k4),
//       rewritten here in plain C++ from those 20 lines.
// (b) is the ground truth the reference engine multiplies with; (a) - (b) is what TRUSS adds on top of it. Pure
// Q8 requantization is ~0.4% of a 32-weight group's max |w|; an indexing bug in the decoder is orders above that,
// and the two are separated by the max RELATIVE error and by the count of weights off by more than 2%.
//
// No Python GGUF parsing, no whole-file read: the file goes through the engine's own parser (formats/gguf.h) and
// only the first `rows` rows of each table are touched (rows * 5120 weights, a few hundred KB).
//
// usage: tk-qk-check <model.gguf> [rows=4] [name=token_embd.weight] ...
#include "core/cuda_check.h"
#include "formats/gguf.h"
#include "model/dense_hybrid/globals.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace truss;

namespace {

const int QK_K = 256;

// ggml's get_scale_min_k4: the 6-bit sub-block scale and min packed into the block's 12 scale bytes.
void scale_min_k4(const uint8_t * sc, int j, unsigned & s, unsigned & m)
{
    if (j < 4) {
        s = sc[j] & 63;
        m = sc[j + 4] & 63;
    } else {
        s = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4);
        m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
    }
}

float h16(const uint8_t * b) { return __half2float(__ushort_as_half(*(const uint16_t *) b)); }

// One row (in weights, contiguous) of a Q4_K (144 B / 256) or Q5_K (176 B / 256) tensor -> floats.
// q4_K: qs[128] at +16, four 64-value chunks, low nibbles = values 0..31, high = 32..63, scales 2j / 2j+1.
// q5_K: scales[12] at +4, qh[32] at +16 (the 5th bit: bit 2j for the first 32 of a chunk, 2j+1 for the second),
//       qs[128] at +48.
void dequant_row(const uint8_t * b, int in, int q5, std::vector<float> & y)
{
    const int bs = q5 ? 176 : 144;
    y.resize(in);
    for (int blk = 0; blk < in / QK_K; ++blk) {
        const uint8_t * p = b + (size_t) blk * bs;
        const float d = h16(p), mn = h16(p + 2);
        const uint8_t * qs = p + (q5 ? 48 : 16);
        for (int j = 0; j < QK_K / 64; ++j) {
            unsigned s1, m1, s2, m2;
            scale_min_k4(p + 4, 2 * j, s1, m1);
            scale_min_k4(p + 4, 2 * j + 1, s2, m2);
            const float d1 = d * s1, n1 = mn * m1, d2 = d * s2, n2 = mn * m2;
            for (int l = 0; l < 32; ++l) {
                const int lo = qs[32 * j + l] & 0xF, hi = qs[32 * j + l] >> 4;
                const int h1 = q5 ? ((p[16 + l] >> (2 * j)) & 1) * 16 : 0;
                const int h2 = q5 ? ((p[16 + l] >> (2 * j + 1)) & 1) * 16 : 0;
                y[blk * QK_K + 64 * j + l] = d1 * (lo + h1) - n1;
                y[blk * QK_K + 64 * j + 32 + l] = d2 * (hi + h2) - n2;
            }
        }
    }
}

void check(const gguf::File & f, const char * name, int rows_want, cudaStream_t s)
{
    const gguf::Tensor * t = f.find(name);
    if (!t) {
        std::printf("%-18s MISSING in the file\n", name);
        return;
    }
    const int in = (int) t->shape[0];
    const int out = (int) (t->elements() / t->shape[0]);
    const int rows = std::min<long>(rows_want, out);
    const int q5 = t->type == gguf::Type::Q5_K;
    const int bs = q5 ? 176 : 144;

    // a view of the first `rows` rows: same bytes, shape [in, rows] (rows are contiguous from the tensor start)
    gguf::Tensor v = *t;
    v.shape = { in, rows };
    v.bytes = (uint64_t) in / QK_K * bs * rows;
    const size_t n = (size_t) in * rows;

    dense_hybrid::Q8Table tab = dense_hybrid::build_q8_table(&v, s);   // device; freed below
    std::vector<int8_t> q(n);
    std::vector<half> d(n / 32);
    TRUSS_CUDA(cudaMemcpy(q.data(), tab.q, n, cudaMemcpyDeviceToHost));
    TRUSS_CUDA(cudaMemcpy(d.data(), tab.d, d.size() * sizeof(half), cudaMemcpyDeviceToHost));
    tab.clear();

    double sum_abs = 0, sum_ref2 = 0, sum_eng2 = 0, dot = 0;
    double max_abs = 0, max_rel = 0, sum_scale_rel = 0;
    size_t over_2pct = 0, n_ref = 0;
    int worst_row = 0, worst_col = 0;
    float worst_ref = 0, worst_eng = 0;
    std::vector<float> ref;
    for (int r = 0; r < rows; ++r) {
        dequant_row((const uint8_t *) t->data + (size_t) r * in / QK_K * bs, in, q5, ref);
        for (int g = 0; g < in / 32; ++g) {
            const float ds = __half2float(d[(size_t) r * in / 32 + g]);
            float gmax = 0;
            for (int j = 0; j < 32; ++j) {
                const size_t i = (size_t) r * in + g * 32 + j;
                const float e = (float) q[i] * ds, w = ref[g * 32 + j];
                gmax = std::max(gmax, std::fabs(w));
                const double a = std::fabs(e - w);
                const double rel = a / std::max<double>(std::fabs(w), 1e-3);
                sum_abs += a;
                max_rel = std::max(max_rel, rel);
                if (a > max_abs) {
                    max_abs = a;
                    worst_row = r, worst_col = g * 32 + j, worst_ref = w, worst_eng = e;
                }
                if (rel > 0.02) ++over_2pct;
                ++n_ref;
                sum_ref2 += (double) w * w;
                sum_eng2 += (double) e * e;
                dot += (double) w * e;
            }
            sum_scale_rel += std::fabs(ds - gmax / 127.f) / std::max(gmax / 127.f, 1e-9f);
        }
    }
    std::printf("%-18s %s  rows %d of %d (in %d)\n", name, q5 ? "Q5_K" : "Q4_K", rows, out, in);
    std::printf("  weights %zu | mean |err| %.3e (%.4f%% of rms |w|=%.4f) | max |err| %.3e at row %d col %d "
                "(file %.5f vs decoded %.5f)\n",
                n_ref, sum_abs / n_ref, 100.0 * (sum_abs / n_ref) / std::sqrt(sum_ref2 / n_ref), max_abs, worst_row,
                worst_col, worst_ref, worst_eng);
    std::printf("  max rel err %.2f%% | weights >2%% off %zu (%.3f%%) | Q8 scale vs max|w|/127 mean rel %.2e\n",
                100.0 * max_rel, over_2pct, 100.0 * over_2pct / n_ref, sum_scale_rel / (rows * (in / 32)));
    std::printf("  cosine(file, decoded) %.8f | ||w|| %.4f vs %.4f\n", dot / std::sqrt(sum_ref2 * sum_eng2),
                std::sqrt(sum_ref2), std::sqrt(sum_eng2));
}

}  // namespace

int main(int argc, char ** argv)
{
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <model.gguf> [rows=4] [name ...]\n", argv[0]);
        return 2;
    }
    const int rows = argc > 3 && argv[2][0] >= '0' && argv[2][0] <= '9' ? std::atoi(argv[2]) : 4;
    try {
        TRUSS_CUDA(cudaSetDevice(0));
        const auto f = gguf::File::open(argv[1]);
        std::printf("# %s: device decode (globals.cu qk_to_q8_kernel) vs the ggml CPU dequant, %d rows\n", argv[1],
                    rows);
        if (argc > 3)
            for (int i = 3; i < argc; ++i) check(*f, argv[i], rows, 0);
        else
            for (const char * n : { "token_embd.weight", "output.weight" }) check(*f, n, rows, 0);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}

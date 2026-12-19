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
#include "kernels/reference/ref.cuh"
#include "kernels/trellis/dense/trellis_dense.h"
#include "model/dense_hybrid/globals.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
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
void dequant_row(const uint8_t * b, int in, int kind, std::vector<float> & y)
{
    const int bs = kind == 2 ? 210 : (kind == 1 ? 176 : 144);
    y.resize(in);
    for (int blk = 0; blk < in / QK_K; ++blk) {
        const uint8_t * p = b + (size_t) blk * bs;
        const float d = kind == 2 ? h16(p + 208) : h16(p);
        if (kind == 2) {   // ggml dequantize_row_q6_K: 16 groups of 16, q = low nibble | high 2 bits
            const uint8_t * ql = p, * qh = p + 128, * sc = p + 192;
            for (int n = 0; n < QK_K; n += 128) {
                for (int l = 0; l < 32; ++l) {
                    const int is = l / 16;
                    const int q1 = (int) ((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    const int q2 = (int) ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    const int q3 = (int) ((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    const int q4 = (int) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    y[blk * QK_K + n + l + 0] = d * (int8_t) sc[is + 0] * q1;
                    y[blk * QK_K + n + l + 32] = d * (int8_t) sc[is + 2] * q2;
                    y[blk * QK_K + n + l + 64] = d * (int8_t) sc[is + 4] * q3;
                    y[blk * QK_K + n + l + 96] = d * (int8_t) sc[is + 6] * q4;
                }
                ql += 64, qh += 32, sc += 8;
            }
            continue;
        }
        const int q5 = kind == 1;
        const float mn = h16(p + 2);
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
    const int kind = t->type == gguf::Type::Q6_K ? 2 : (t->type == gguf::Type::Q5_K ? 1 : 0);
    const int bs = kind == 2 ? 210 : (kind == 1 ? 176 : 144);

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
        dequant_row((const uint8_t *) t->data + (size_t) r * in / QK_K * bs, in, kind, ref);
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
    std::printf("%-18s %s  rows %d of %d (in %d)\n", name, kind == 2 ? "Q6_K" : (kind == 1 ? "Q5_K" : "Q4_K"), rows, out, in);
    std::printf("  weights %zu | mean |err| %.3e (%.4f%% of rms |w|=%.4f) | max |err| %.3e at row %d col %d "
                "(file %.5f vs decoded %.5f)\n",
                n_ref, sum_abs / n_ref, 100.0 * (sum_abs / n_ref) / std::sqrt(sum_ref2 / n_ref),
                std::sqrt(sum_ref2 / n_ref), max_abs, worst_row, worst_col, worst_ref, worst_eng);
    std::printf("  max rel err %.2f%% | weights >2%% off %zu (%.3f%%) | Q8 scale vs max|w|/127 mean rel %.2e\n",
                100.0 * max_rel, over_2pct, 100.0 * over_2pct / n_ref, sum_scale_rel / (rows * (in / 32)));
    std::printf("  cosine(file, decoded) %.8f | ||w|| %.4f vs %.4f\n", dot / std::sqrt(sum_ref2 * sum_eng2),
                std::sqrt(sum_ref2), std::sqrt(sum_eng2));
}

// The engine's embedding row for ONE token id. The Q4_K / Q5_K super-blocks are row-aligned (in % QK_K == 0), so a
// one-row view of the tensor is a legal sub-tensor and the table built over it holds exactly what the engine's
// q8_rows gather writes for that id. Compared against the reference engine's layer-0 input row, this separates the
// embedding from layer 0's mixer - which the per-layer curve alone cannot do.
void dump_row(const gguf::File & f, const char * name, int idx, const char * path, cudaStream_t s)
{
    const gguf::Tensor * t = f.find(name);
    if (!t) throw std::runtime_error(std::string("no tensor ") + name);
    const int in = (int) t->shape[0], out = (int) (t->elements() / t->shape[0]);
    if (idx < 0 || idx >= out) throw std::runtime_error("row index outside the tensor");
    const uint64_t row_bytes = t->bytes / out;

    gguf::Tensor v = *t;
    v.shape = { in, 1 };
    v.bytes = row_bytes;
    v.data = t->data + (uint64_t) idx * row_bytes;

    dense_hybrid::Q8Table tab = dense_hybrid::build_q8_table(&v, s);
    std::vector<int8_t> q(in);
    std::vector<half> d(in / 32);
    TRUSS_CUDA(cudaMemcpy(q.data(), tab.q, q.size(), cudaMemcpyDeviceToHost));
    TRUSS_CUDA(cudaMemcpy(d.data(), tab.d, d.size() * sizeof(half), cudaMemcpyDeviceToHost));
    tab.clear();

    std::ofstream o(path);
    if (!o) throw std::runtime_error(std::string("cannot write ") + path);
    o.precision(7);
    o << idx << " 0";   // the shape the LayerHook dump uses: "<id> <row> v..."
    double n2 = 0;
    for (int i = 0; i < in; ++i) {
        const float w = (float) q[i] * __half2float(d[i / 32]);
        n2 += (double) w * w;
        o << ' ' << w;
    }
    o << '\n';
    std::printf("%s row %d: engine norm %.5f -> %s\n", name, idx, std::sqrt(n2), path);
}

// ---- the trellis matrices: does the engine's decode of a real matrix of THIS file match the codec definition?
//
// blocks::Linear reads a trellis matrix two ways: the window GEMV (decode, <= 16 rows) transforms the activation and
// the result (gemv_window.cu: A = H128(x * suh) in, y = svh * H128(C) out), while the prompt path folds both sides
// into the weights (trellis_dense::reconstruct -> W in the ORIGINAL basis, then a plain GEMM). Here the folded
// weights are checked against the transform form, with the matrix decoded by the independent bitstream reference
// (ref::trellis_dequant, src/kernels/reference/ref_trellis.cu - the mul1 definition of
// docs/reference/kernels-reference.md:22, no Hadamard and no suh/svh in it), the Hadamards and the scale vectors
// applied here on the CPU in fp64:
//     A[i] = H128(x * suh)[i]   C[o] = sum_i W_hat[o][i] A[i]   y[o] = svh[o] * H128(C)[o]
// A rate-code (K), tile-order or codec-flavour mismatch between the 125B's trellis and this file's mul1-v1 moves
// every weight of every matrix, which is what "every position wrong by a similar amount" looks like from the outside.
void had128(std::vector<double> & v, size_t off)   // in place over v[off, off + 128)
{
    std::vector<double> o(128);
    for (int i = 0; i < 128; ++i) {
        double s = 0;
        for (int j = 0; j < 128; ++j) s += (__builtin_popcount((unsigned) (i & j)) & 1) ? -v[off + j] : v[off + j];
        o[i] = s * 0.08838834764831845;   // 1/sqrt(128)
    }
    for (int i = 0; i < 128; ++i) v[off + i] = o[i];
}

void check_mat(const gguf::File & f, const char * base, cudaStream_t s)
{
    const gguf::Tensor * wt = f.find((std::string(base) + ".m3_trellis").c_str());
    if (!wt) {
        const gguf::Tensor * t = f.find(base);
        if (t && t->trellis) wt = t;
    }
    if (!wt || !wt->trellis) {
        std::printf("%-24s no trellis group in the file\n", base);
        return;
    }
    const gguf::TrellisGroup * g = wt->trellis;
    const int in = (int) g->in, out = (int) g->out, K = g->k, rows = 128;   // one output Hadamard block
    if (in % 128 || out % 128) {
        std::printf("%-24s in %d out %d: not multiples of 128\n", base, in, out);
        return;
    }

    uint16_t * B = nullptr;
    half *suh = nullptr, *svh = nullptr;
    float * what = nullptr;
    half * worg = nullptr;
    TRUSS_CUDA(cudaMalloc(&B, wt->bytes));
    TRUSS_CUDA(cudaMemcpy(B, wt->data, wt->bytes, cudaMemcpyHostToDevice));
    TRUSS_CUDA(cudaMalloc(&suh, (size_t) in * 2));
    TRUSS_CUDA(cudaMemcpy(suh, g->suh->data, (size_t) in * 2, cudaMemcpyHostToDevice));
    TRUSS_CUDA(cudaMalloc(&svh, (size_t) out * 2));
    TRUSS_CUDA(cudaMemcpy(svh, g->svh->data, (size_t) out * 2, cudaMemcpyHostToDevice));
    TRUSS_CUDA(cudaMalloc(&what, (size_t) in * out * 4));
    ref::trellis_dequant(B, K, in, out, what, s);

    trellis_dense::Matrix M;
    M.B = B, M.suh = suh, M.svh = svh, M.k = K, M.in = in, M.out = out;
    TRUSS_CUDA(cudaMalloc(&worg, (size_t) rows * in * 2));
    trellis_dense::reconstruct(M, worg, 0, rows, s);
    TRUSS_CUDA(cudaStreamSynchronize(s));

    std::vector<float> wh((size_t) rows * in);   // W_hat[o][i], the raw codec values (out-major, so this slice is
    std::vector<half> wo((size_t) rows * in);    // contiguous) - the first 128 output rows only
    std::vector<half> sh(in), sv(out);
    TRUSS_CUDA(cudaMemcpy(wh.data(), what, wh.size() * 4, cudaMemcpyDeviceToHost));
    TRUSS_CUDA(cudaMemcpy(wo.data(), worg, wo.size() * 2, cudaMemcpyDeviceToHost));
    TRUSS_CUDA(cudaMemcpy(sh.data(), suh, (size_t) in * 2, cudaMemcpyDeviceToHost));
    TRUSS_CUDA(cudaMemcpy(sv.data(), svh, (size_t) out * 2, cudaMemcpyDeviceToHost));

    double wsum = 0, hsum = 0;   // the decoded weight statistics, so a wrong scale shows up on its own line
    for (size_t i = 0; i < wh.size(); ++i) wsum += std::fabs(wh[i]);
    for (size_t i = 0; i < wo.size(); ++i) hsum += std::fabs(__half2float(wo[i]));

    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    std::vector<double> x(in), a(in), c(rows), y_ref(rows), y_test(rows);
    for (int i = 0; i < in; ++i) x[i] = u(rng);
    for (int i = 0; i < in; ++i) a[i] = x[i] * __half2float(sh[i]);
    for (int b = 0; b < in / 128; ++b) had128(a, (size_t) b * 128);
    for (int o = 0; o < rows; ++o) {
        double acc = 0;
        const float * wr = wh.data() + (size_t) o * in;
        for (int i = 0; i < in; ++i) acc += (double) wr[i] * a[i];
        c[o] = acc;
    }
    for (int b = 0; b < rows / 128; ++b) had128(c, (size_t) b * 128);
    for (int o = 0; o < rows; ++o) {
        y_ref[o] = c[o] * __half2float(sv[o]);
        double acc = 0;
        const half * wr = wo.data() + (size_t) o * in;
        for (int i = 0; i < in; ++i) acc += (double) __half2float(wr[i]) * x[i];
        y_test[o] = acc;
    }
    double dot = 0, n1 = 0, n2 = 0, max_abs = 0, scale = 0;
    for (int o = 0; o < rows; ++o) {
        dot += y_ref[o] * y_test[o];
        n1 += y_ref[o] * y_ref[o], n2 += y_test[o] * y_test[o];
        max_abs = std::max(max_abs, std::fabs(y_ref[o] - y_test[o]));
        scale = std::max(scale, std::fabs(y_ref[o]));
    }
    std::printf("%-24s K %d  in %d  out %d  words %llu B | mean|W_hat| %.5f mean|W_orig| %.5f\n", base, K, in, out,
                (unsigned long long) wt->bytes, wsum / wh.size(), hsum / wo.size());
    std::printf("  y = W x over the first %d output rows | cosine %.8f | max |diff| %.3e (max |y| %.4f, so %.3f%%)\n",
                rows, dot / std::sqrt(n1 * n2), max_abs, scale, 100.0 * max_abs / std::max(scale, 1e-9));
    cudaFree(worg), cudaFree(what), cudaFree(svh), cudaFree(suh), cudaFree(B);
}

}  // namespace

int main(int argc, char ** argv)
{
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <model.gguf> [rows=4] [name ...]\n"
                             "       %s <model.gguf> mats [name ...]\n",
                     argv[0], argv[0]);
        return 2;
    }
    const bool mats = argc > 2 && std::string(argv[2]) == "mats";
    const bool rowmode = argc > 2 && std::string(argv[2]) == "row";
    const int rows = argc > 3 && argv[2][0] >= '0' && argv[2][0] <= '9' ? std::atoi(argv[2]) : 4;
    try {
        TRUSS_CUDA(cudaSetDevice(0));
        const auto f = gguf::File::open(argv[1]);
        if (rowmode) {
            if (argc < 6)
                throw std::runtime_error("usage: " + std::string(argv[0]) + " <model.gguf> row <tensor> <index> <out>");
            dump_row(*f, argv[3], std::atoi(argv[4]), argv[5], 0);
        } else if (mats) {
            std::printf("# %s: trellis_dense::reconstruct (both Hadamards folded in) vs the bitstream reference "
                        "ref::trellis_dequant with the activation-side and output-side transform applied on the CPU\n",
                        argv[1]);
            if (argc > 3)
                for (int i = 3; i < argc; ++i) check_mat(*f, argv[i], 0);
            else
                for (const char * n :
                     { "blk.0.ssm_out", "blk.3.attn_q", "blk.63.ffn_down" }) check_mat(*f, n, 0);
        } else {
            std::printf("# %s: device decode (globals.cu qk_to_q8_kernel) vs the ggml CPU dequant, %d rows\n", argv[1],
                        rows);
            if (argc > 3)
                for (int i = 3; i < argc; ++i) check(*f, argv[i], rows, 0);
            else
                for (const char * n : { "token_embd.weight", "output.weight" }) check(*f, n, rows, 0);
        }
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}

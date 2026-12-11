// X3.2 S4 debug: engine plain8 producer+GEMM on REAL .p8t data (blk.0.attn_qkv, blk.3.attn_q,
// blk.0.hc_attn_up) vs host int64 form from the produced codes (same form as plain8_gemm_test, but with
// file codes/scales/signs and engine-like row counts). usage: plain8_file_test <file.p8t> [rows=47]
#include "core/cuda_check.h"
#include "kernels/dense/plain8_gemm.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace truss;

namespace {

int block_of(int n)
{
    int b = 1;
    while (n % (b * 2) == 0 && b * 2 <= 4096) b *= 2;
    return b;
}

size_t pack_off(int blk, int kt, int h, int ch, int k)
{
    const int wr = (ch >> 3) & 1, i = (ch >> 1) & 3, half = ch & 1, g = ch >> 4, t = k >> 4;
    const int p = 256 * wr + 64 * i + 32 * half + 4 * g + t;
    return (((size_t) blk * kt + h) * 512 + p) * 16 + ((k >> 2) & 3) * 4 + (k & 3);
}

struct Entry {
    std::string name;
    int in, out;
    std::vector<uint8_t> packed;
    std::vector<half> srow;
};

}  // namespace

int main(int argc, char ** argv)
{
    if (argc < 2) {
        std::fprintf(stderr, "usage: plain8_file_test <file.p8t> [rows]\n");
        return 2;
    }
    const int rows_list[2] = { argc > 2 ? std::atoi(argv[2]) : 47, 2048 };
    try {
        std::ifstream in(argv[1], std::ios::binary);
        if (!in) throw std::runtime_error("cannot open file");
        char magic[4];
        in.read(magic, 4);
        uint32_t count = 0;
        in.read(reinterpret_cast<char *>(&count), 4);
        std::vector<Entry> entries;
        std::vector<std::pair<uint32_t, std::vector<uint8_t>>> sign_secs;
        for (uint32_t i = 0; i < count; ++i) {
            uint16_t nl = 0;
            in.read(reinterpret_cast<char *>(&nl), 2);
            std::string name(nl, '\0');
            in.read(name.data(), nl);
            uint32_t inn = 0, out = 0;
            uint64_t plen = 0, slen = 0;
            in.read(reinterpret_cast<char *>(&inn), 4);
            in.read(reinterpret_cast<char *>(&out), 4);
            in.read(reinterpret_cast<char *>(&plen), 8);
            in.read(reinterpret_cast<char *>(&slen), 8);
            Entry e;
            e.name = name; e.in = (int) inn; e.out = (int) out;
            e.packed.resize(plen);
            in.read(reinterpret_cast<char *>(e.packed.data()), plen);
            e.srow.resize(slen / 2);
            in.read(reinterpret_cast<char *>(e.srow.data()), slen);
            entries.push_back(std::move(e));
        }
        uint32_t ns = 0;
        in.read(reinterpret_cast<char *>(&ns), 4);
        for (uint32_t i = 0; i < ns; ++i) {
            uint32_t b = 0, len = 0;
            in.read(reinterpret_cast<char *>(&b), 4);
            in.read(reinterpret_cast<char *>(&len), 4);
            std::vector<uint8_t> by(len);
            in.read(reinterpret_cast<char *>(by.data()), len);
            sign_secs.push_back({ b, std::move(by) });
        }
        std::mt19937 rng(99);
        std::normal_distribution<float> nd(0.f, 1.f);
        int fails = 0;
        for (const char * want : { "blk.0.attn_qkv.weight", "blk.3.attn_q.weight", "blk.0.hc_attn_up.weight" }) {
            const Entry * e = nullptr;
            for (auto & x : entries)
                if (x.name == want) e = &x;
            if (!e) {
                std::printf("%s: NOT FOUND\n", want);
                ++fails;
                continue;
            }
            const int K = e->in, N = e->out, kt = K / 64, bs = block_of(K);
            // logical codes for the host reference
            std::vector<uint8_t> codes((size_t) N * K);
            for (int blk = 0; blk < N / 128; ++blk)
                for (int h = 0; h < kt; ++h)
                    for (int ch = 0; ch < 128; ++ch)
                        for (int k = 0; k < 64; ++k)
                            codes[(size_t) (blk * 128 + ch) * K + h * 64 + k] = e->packed[pack_off(blk, kt, h, ch, k)];
            const uint32_t *sgn = nullptr;
            std::vector<uint8_t> sgn_bytes;
            for (auto & s : sign_secs)
                if ((int) s.first == bs) { sgn_bytes = s.second; break; }
            for (int rows : rows_list) {
                std::vector<half> xh((size_t) rows * K);
                for (auto & v : xh) v = __float2half(0.7f * nd(rng));
                uint8_t * dw;
                half * dsr, * dxh;
                int8_t * dxq;
                float * dxamax, * dy;
                int * dxsum;
                uint32_t * dsgn;
                TRUSS_CUDA(cudaMalloc(&dw, e->packed.size()));
                TRUSS_CUDA(cudaMalloc(&dsr, (size_t) N * 2));
                TRUSS_CUDA(cudaMalloc(&dxh, xh.size() * 2));
                TRUSS_CUDA(cudaMalloc(&dxq, xh.size()));
                TRUSS_CUDA(cudaMalloc(&dxamax, (size_t) rows * 4));
                TRUSS_CUDA(cudaMalloc(&dxsum, (size_t) rows * 4));
                TRUSS_CUDA(cudaMalloc(&dy, (size_t) rows * N * 4));
                TRUSS_CUDA(cudaMalloc(&dsgn, (sgn_bytes.size() + 3) / 4 * 4));
                TRUSS_CUDA(cudaMemset(dsgn, 0, (sgn_bytes.size() + 3) / 4 * 4));
                TRUSS_CUDA(cudaMemcpy(dw, e->packed.data(), e->packed.size(), cudaMemcpyHostToDevice));
                TRUSS_CUDA(cudaMemcpy(dsr, e->srow.data(), (size_t) N * 2, cudaMemcpyHostToDevice));
                TRUSS_CUDA(cudaMemcpy(dxh, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice));
                TRUSS_CUDA(cudaMemcpy(dsgn, sgn_bytes.data(), sgn_bytes.size(), cudaMemcpyHostToDevice));
                (void) sgn;
                const dense::Plain8Matrix M{ dw, dsr, K, N };
                dense::plain8_produce(dxh, rows, K, dsgn, dxq, dxamax, dxsum, nullptr);
                dense::plain8_gemm(M, dxq, dxamax, dxsum, rows, dy, nullptr);
                TRUSS_CUDA(cudaDeviceSynchronize());
                std::vector<int8_t> xq(xh.size());
                std::vector<float> amax(rows), y((size_t) rows * N);
                std::vector<int> xsum(rows);
                TRUSS_CUDA(cudaMemcpy(xq.data(), dxq, xq.size(), cudaMemcpyDeviceToHost));
                TRUSS_CUDA(cudaMemcpy(amax.data(), dxamax, (size_t) rows * 4, cudaMemcpyDeviceToHost));
                TRUSS_CUDA(cudaMemcpy(xsum.data(), dxsum, (size_t) rows * 4, cudaMemcpyDeviceToHost));
                TRUSS_CUDA(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
                const float gfac = 1.0f / (127.0f * sqrtf((float) bs));
                int64_t exact = 0;
                const size_t tot = (size_t) rows * N;
                int shown = 0;
                for (int r = 0; r < rows; ++r) {
                    const float cx = 128.0f * (float) xsum[r];
                    const float mg = amax[r] * gfac;
                    for (int c = 0; c < N; ++c) {
                        int64_t acc = 0;
                        const uint8_t * wrow = &codes[(size_t) c * K];
                        const int8_t * xrow = &xq[(size_t) r * K];
                        for (int k = 0; k < K; ++k) acc += (int64_t) wrow[k] * (int64_t) xrow[k];
                        const float z = (float(acc) - cx) * (mg * __half2float(e->srow[c]));
                        exact += z == y[(size_t) r * N + c];
                        if (z != y[(size_t) r * N + c] && shown++ < 2)
                            std::printf("  mismatch r=%d c=%d host %.9g kern %.9g acc %lld\n", r, c, z, y[(size_t) r * N + c],
                                        (long long) acc);
                    }
                }
                std::printf("%s in %d out %d rows %d GEMM exact %lld/%zu %s\n", want, K, N, rows, (long long) exact, tot,
                            exact == (int64_t) tot ? "PASS" : "FAIL");
                fails += exact != (int64_t) tot;
                for (void * p : { (void *) dw, (void *) dsr, (void *) dxh, (void *) dxq, (void *) dxamax, (void *) dxsum,
                                 (void *) dy, (void *) dsgn })
                    cudaFree(p);
            }
        }
        std::printf("%s\n", fails ? "FAIL" : "PASS");
        return fails ? 1 : 0;
    } catch (const std::exception & ex) {
        std::fprintf(stderr, "FAIL: %s\n", ex.what());
        return 1;
    }
}

// X3.2 S4 (12-10): decode cost per shape, plain8 (rot16 producer + gemv) vs the old Q8_0 a16 gemv
// (dense::q8_gemv_a16), rows=1, best-of-N via events. Effective GB/s on weight bytes actually read.
// usage: plain8_gemv_bench [iters]
#include "core/cuda_check.h"
#include "kernels/dense/plain8_gemm.cuh"
#include "kernels/dense/q8_gemm.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace truss;

namespace {

template <class F> double bench_us(F && f, int iters)
{
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    f();
    TRUSS_CUDA(cudaDeviceSynchronize());
    TRUSS_CUDA(cudaEventRecord(a));
    for (int i = 0; i < iters; ++i) f();
    TRUSS_CUDA(cudaEventRecord(b));
    TRUSS_CUDA(cudaEventSynchronize(b));
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    return ms * 1e3 / iters;
}

struct Shape {
    int in, out;
};

int run(const Shape & s, int iters, std::mt19937 & rng, const uint32_t * dsgn)
{
    const int K = s.in, N = s.out;
    std::uniform_int_distribution<int> bd(0, 255);
    std::uniform_real_distribution<float> sd(0.001f, 0.01f), xd(-1.f, 1.f);
    std::vector<uint8_t> packed((size_t) (N / 128) * (K / 64) * 8192);
    for (auto & v : packed) v = (uint8_t) bd(rng);
    std::vector<half> srow(N);
    for (auto & v : srow) v = __float2half(sd(rng));
    std::vector<half> x(K);
    for (auto & v : x) v = __float2half(xd(rng));
    std::vector<int8_t> qq((size_t) N * K);
    for (auto & v : qq) v = (int8_t) bd(rng);
    std::vector<half> dd((size_t) N * K / 32);
    for (auto & v : dd) v = __float2half(sd(rng));
    uint8_t * dw;
    half * dsr, * dx, * dxr;
    int8_t * dqq;
    half * ddd;
    float * dy;
    TRUSS_CUDA(cudaMalloc(&dw, packed.size()));
    TRUSS_CUDA(cudaMalloc(&dsr, (size_t) N * 2));
    TRUSS_CUDA(cudaMalloc(&dx, (size_t) K * 2));
    TRUSS_CUDA(cudaMalloc(&dxr, (size_t) K * 2));
    TRUSS_CUDA(cudaMalloc(&dqq, qq.size()));
    TRUSS_CUDA(cudaMalloc(&ddd, dd.size() * 2));
    TRUSS_CUDA(cudaMalloc(&dy, (size_t) N * 4));
    TRUSS_CUDA(cudaMemcpy(dw, packed.data(), packed.size(), cudaMemcpyHostToDevice));
    TRUSS_CUDA(cudaMemcpy(dsr, srow.data(), (size_t) N * 2, cudaMemcpyHostToDevice));
    TRUSS_CUDA(cudaMemcpy(dx, x.data(), (size_t) K * 2, cudaMemcpyHostToDevice));
    TRUSS_CUDA(cudaMemcpy(dqq, qq.data(), qq.size(), cudaMemcpyHostToDevice));
    TRUSS_CUDA(cudaMemcpy(ddd, dd.data(), dd.size() * 2, cudaMemcpyHostToDevice));
    const dense::Plain8Matrix M{ dw, dsr, K, N };
    const dense::Q8Matrix Q{ dqq, ddd, K, N };
    const double us_p8 = bench_us([&] { dense::plain8_rot16(dx, 1, K, dsgn, dxr, nullptr); }, iters);
    const double us_gv = bench_us([&] { dense::plain8_gemv(M, dxr, 1, dy, nullptr); }, iters);
    const double us_q8 = bench_us([&] { dense::q8_gemv_a16(Q, dx, 1, dy, nullptr); }, iters);
    TRUSS_CUDA(cudaDeviceSynchronize());
    const double p8_bytes = (double) K * N + 2.0 * N + 2.0 * K;
    const double q8_bytes = (double) K * N * 1.0625 + 2.0 * K;
    std::printf("in %-5d out %-5d plain8 rot16 %7.2f + gemv %7.2f = %7.2f us (%.0f GB/s) | q8_gemv_a16 %7.2f us (%.0f GB/s) | ratio %.2f\n",
                K, N, us_p8, us_gv, us_p8 + us_gv, p8_bytes / (us_p8 + us_gv) / 1e3, us_q8, q8_bytes / us_q8 / 1e3,
                (us_p8 + us_gv) / us_q8);
    for (void * p : { (void *) dw, (void *) dsr, (void *) dx, (void *) dxr, (void *) dqq, (void *) ddd, (void *) dy })
        cudaFree(p);
    return 0;
}

}  // namespace

int main(int argc, char ** argv)
{
    const int iters = argc > 1 ? std::atoi(argv[1]) : 300;
    try {
        std::mt19937 rng(7);
        // sign bits for the largest block (4096); smaller blocks use the prefix
        std::vector<uint32_t> signs(4096 / 32);
        for (auto & s : signs) s = (uint32_t) rng();
        uint32_t * dsgn;
        TRUSS_CUDA(cudaMalloc(&dsgn, signs.size() * 4));
        TRUSS_CUDA(cudaMemcpy(dsgn, signs.data(), signs.size() * 4, cudaMemcpyHostToDevice));
        for (const Shape & s : { Shape{ 2048, 8192 }, Shape{ 2048, 4096 }, Shape{ 4096, 2048 }, Shape{ 256, 8192 },
                                 Shape{ 512, 2048 }, Shape{ 2048, 2048 }, Shape{ 2048, 128 } })
            run(s, iters, rng, dsgn);
        cudaFree(dsgn);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}

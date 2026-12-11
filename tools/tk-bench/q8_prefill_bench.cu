// X3.2 AR11/E4.1 (12-10): prefill dense GEMM microbench on the qwen4exp trunk shapes at rows=1024 (arg).
// (a) dense::q8_gemm_a16          dequant + cuBLAS fp16 (today's engine prefill path)
// (b) dense::q8_quantize_act(half) + dense::q8_gemm   Q8_1 int8 tensor cores (the AR10b route)
// Correctness on the first 128 rows vs ref::linear (LLAMA numerics for q8, FP32 for a16), as in q8_gemm_test.
// Shapes read from data/pack/paw-base.gguf (qwen4exp): in = ne[0], out = ne[1] of each weight.
// usage: q8_prefill_bench [rows=1024] [reps=20]
#include "core/cuda_check.h"
#include "kernels/dense/q8_gemm.cuh"
#include "kernels/reference/ref.cuh"

#include <cmath>
#include <cstdio>
#include <functional>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace truss;

namespace {

struct Shape { int in, out; const char * name; };

double rel_of(const float * da, const float * db, size_t n)
{
    std::vector<float> a(n), b(n);
    TRUSS_CUDA(cudaMemcpy(a.data(), da, n * 4, cudaMemcpyDeviceToHost));
    TRUSS_CUDA(cudaMemcpy(b.data(), db, n * 4, cudaMemcpyDeviceToHost));
    double num = 0, den = 0;
    bool fin = true;
    for (size_t i = 0; i < n; ++i) {
        fin &= std::isfinite(a[i]);
        num += (a[i] - (double) b[i]) * (a[i] - (double) b[i]);
        den += (double) b[i] * b[i];
    }
    return fin ? std::sqrt(num / den) : INFINITY;
}

float time_ms(int reps, const std::function<void()> & fn)
{
    for (int i = 0; i < 3; ++i) fn();
    TRUSS_CUDA(cudaDeviceSynchronize());
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int i = 0; i < reps; ++i) fn();
    cudaEventRecord(e1);
    TRUSS_CUDA(cudaEventSynchronize(e1));
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return ms / reps;
}

int run(const Shape & sh, int rows, int reps, std::mt19937 & rng, cublasHandle_t cublas)
{
    const int nb = sh.in / 32 * sh.out;
    std::vector<uint8_t> blocks((size_t) nb * 34);
    std::uniform_int_distribution<int> qd(-127, 127);
    std::uniform_real_distribution<float> sd(0.002f, 0.02f);
    for (int i = 0; i < nb; ++i) {
        const half d = __float2half(sd(rng));
        std::memcpy(&blocks[(size_t) i * 34], &d, 2);
        for (int j = 0; j < 32; ++j) blocks[(size_t) i * 34 + 2 + j] = (uint8_t) (int8_t) qd(rng);
    }
    std::vector<float> x((size_t) rows * sh.in);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto & v : x) v = __half2float(__float2half(nd(rng)));   // fp16-exact inputs
    std::vector<half> xh(x.size());
    for (size_t i = 0; i < x.size(); ++i) xh[i] = __float2half(x[i]);

    void * d_blocks;
    int8_t * wq, * xq;
    half * wd, * xd;
    float * d_x, * y, * yr;
    half * d_xh, * w16;
    TRUSS_CUDA(cudaMalloc(&d_blocks, blocks.size()));
    TRUSS_CUDA(cudaMalloc(&wq, (size_t) sh.in * sh.out));
    TRUSS_CUDA(cudaMalloc(&wd, (size_t) nb * 2));
    TRUSS_CUDA(cudaMalloc(&xq, (size_t) rows * sh.in));
    TRUSS_CUDA(cudaMalloc(&xd, (size_t) rows * sh.in / 32 * 2));
    TRUSS_CUDA(cudaMalloc(&d_x, x.size() * 4));
    TRUSS_CUDA(cudaMalloc(&d_xh, x.size() * 2));
    TRUSS_CUDA(cudaMalloc(&w16, (size_t) sh.in * sh.out * 2));
    TRUSS_CUDA(cudaMalloc(&y, (size_t) rows * sh.out * 4));
    TRUSS_CUDA(cudaMalloc(&yr, (size_t) rows * sh.out * 4));
    TRUSS_CUDA(cudaMemcpy(d_xh, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice));
    TRUSS_CUDA(cudaMemcpy(d_blocks, blocks.data(), blocks.size(), cudaMemcpyHostToDevice));
    TRUSS_CUDA(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice));

    dense::q8_repack(d_blocks, sh.in, sh.out, wq, wd, nullptr);
    const dense::Q8Matrix W{ wq, wd, sh.in, sh.out };

    // correctness on the first 128 rows
    const int cr = std::min(rows, 128);
    DTensor T;
    T.data = d_blocks;
    T.type = gguf::Type::Q8_0;
    T.ne = { sh.in, sh.out, 1, 1 };
    dense::q8_quantize_act(d_xh, cr, sh.in, xq, xd, nullptr);
    dense::q8_gemm(W, xq, xd, cr, y, nullptr);
    ref::linear(T, d_x, yr, cr, nullptr, ref::Numerics::LLAMA);
    TRUSS_CUDA(cudaDeviceSynchronize());
    const double rel_q8 = rel_of(y, yr, (size_t) cr * sh.out);
    dense::q8_gemm_a16(W, d_xh, cr, y, w16, cublas, nullptr);
    ref::linear(T, d_x, yr, cr, nullptr, ref::Numerics::FP32);
    TRUSS_CUDA(cudaDeviceSynchronize());
    const double rel_a16 = rel_of(y, yr, (size_t) cr * sh.out);
    const bool ok = rel_q8 <= 1e-5 && rel_a16 <= 3e-4;

    const double ops = 2.0 * rows * sh.in * sh.out;
    const float ms_a16 = time_ms(reps, [&] { dense::q8_gemm_a16(W, d_xh, rows, y, w16, cublas, nullptr); });
    const float ms_q8 = time_ms(reps, [&] {
        dense::q8_quantize_act(d_xh, rows, sh.in, xq, xd, nullptr);
        dense::q8_gemm(W, xq, xd, rows, y, nullptr);
    });
    const float ms_quant = time_ms(reps, [&] { dense::q8_quantize_act(d_xh, rows, sh.in, xq, xd, nullptr); });

    std::printf("%-14s in %5d x out %5d rows %d | a16 %.3f ms %5.1f TFLOPS | q8+quant %.3f ms %5.1f TOPS "
                "(quant %.3f) | b/a %.2fx | rel q8 %.1e a16 %.1e %s\n",
                sh.name, sh.in, sh.out, rows, ms_a16, ops / ms_a16 / 1e9, ms_q8, ops / ms_q8 / 1e9, ms_quant,
                ms_a16 / ms_q8, rel_q8, rel_a16, ok ? "PASS" : "FAIL");
    for (void * p : { d_blocks, (void *) wq, (void *) wd, (void *) xq, (void *) xd, (void *) d_x, (void *) d_xh,
                      (void *) w16, (void *) y, (void *) yr })
        cudaFree(p);
    return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char ** argv)
{
    const int rows = argc > 1 ? std::atoi(argv[1]) : 1024;
    const int reps = argc > 2 ? std::atoi(argv[2]) : 20;
    // qwen4exp trunk shapes from paw-base.gguf (in x out); dsa_q is the same shape as gdn_qkv, dsa_k/v as shexp_gu.
    const Shape shapes[] = { { 2048, 8192, "gdn_qkv" }, { 2048, 12288, "gdn_qkv+z" }, { 2048, 4096, "gdn_gate" },
                             { 4096, 2048, "gdn_out" }, { 8192, 256, "hc_down" },     { 256, 8192, "hc_up" },
                             { 2048, 512, "shexp_gu" }, { 512, 2048, "shexp_down" } };
    try {
        std::mt19937 rng(99);
        cublasHandle_t cublas;
        if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cublasCreate");
        int fails = 0;
        for (const auto & s : shapes) fails += run(s, rows, reps, rng, cublas);
        cublasDestroy(cublas);
        std::printf("%s\n", fails ? "FAIL" : "PASS");
        return fails ? 1 : 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}

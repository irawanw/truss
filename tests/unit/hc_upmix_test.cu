// X3.2 TRUSS_HC_UPMIX: hc::up_mix against the unfused prefill path (dequant_kernel + cuBLAS fp16 GEMM with fp32
// accumulate -> gate, then hc::collapse), on the qwen4exp hc shape (hc 4, d 2048, rank 256) and prompt row counts.
//   exact arm: weights, scales and activations chosen so every product and every partial sum is exact in fp32
//              (scales powers of two, activations multiples of 1/64): the gate is the same whatever the k order,
//              so mixed / mixed16 must match BIT FOR BIT (checks the q8 -> fp16 conversion, the tile mapping and the
//              collapse order);
//   real arm:  random weights / scales as hc_fuse_test, random activations; only the GEMM's k order differs:
//              report max |diff| / max |ref| of mixed, must be < 1e-5.
// usage: hc_upmix_test
#include "core/cuda_check.h"
#include "kernels/dense/q8_gemm.cuh"
#include "kernels/hc/hc_prefill.cuh"

#include <cublas_v2.h>

#include <cmath>
#include <cstdlib>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace truss;

namespace {

constexpr int HC = 4, D = 2048, RANK = 256;

template <class V> V * put(const std::vector<V> & h)
{
    V * p;
    TRUSS_CUDA(cudaMalloc(&p, h.size() * sizeof(V)));
    TRUSS_CUDA(cudaMemcpy(p, h.data(), h.size() * sizeof(V), cudaMemcpyHostToDevice));
    return p;
}

template <class V> std::vector<V> get(const V * p, size_t n)
{
    std::vector<V> h(n);
    TRUSS_CUDA(cudaMemcpy(h.data(), p, n * sizeof(V), cudaMemcpyDeviceToHost));
    return h;
}

bool run(int T, bool exact, std::mt19937 & g, cublasHandle_t blas)
{
    const int out = HC * D;
    std::vector<int8_t> q((size_t) out * RANK);
    std::vector<half> sd((size_t) out * RANK / 32);
    std::vector<half> lo((size_t) T * RANK);
    std::vector<float> res((size_t) T * HC * D), rstd((size_t) T * HC), gamma((size_t) HC * D);
    std::uniform_int_distribution<int> qi(exact ? -15 : -127, exact ? 15 : 127), li(-64, 64), pw(-9, -6);
    std::uniform_real_distribution<float> u(-1.f, 1.f), su(0.002f, 0.02f), pos(0.5f, 2.f);
    for (auto & v : q) v = (int8_t) qi(g);
    for (auto & v : sd) v = __float2half(exact ? std::ldexp(1.f, pw(g)) : su(g));
    for (auto & v : lo) v = __float2half(exact ? li(g) / 64.f : u(g) * 0.5f);
    for (auto & v : res) v = u(g) * 3.f;
    for (auto & v : rstd) v = pos(g);
    for (auto & v : gamma) v = pos(g);
    int8_t * dq = put(q);
    half * dd = put(sd), * dlo = put(lo), * w16;
    float * dres = put(res), * drstd = put(rstd), * dgam = put(gamma), * gate, * m_ref, * m_fus;
    half * m16_ref, * m16_fus;
    TRUSS_CUDA(cudaMalloc(&w16, (size_t) out * RANK * 2));
    TRUSS_CUDA(cudaMalloc(&gate, (size_t) T * out * 4));
    TRUSS_CUDA(cudaMalloc(&m_ref, (size_t) T * D * 4));
    TRUSS_CUDA(cudaMalloc(&m_fus, (size_t) T * D * 4));
    TRUSS_CUDA(cudaMalloc(&m16_ref, (size_t) T * D * 2));
    TRUSS_CUDA(cudaMalloc(&m16_fus, (size_t) T * D * 2));
    const dense::Q8Matrix W{ dq, dd, RANK, out };
    dense::q8_gemm_a16(W, dlo, T, gate, w16, blas, 0);
    hc::collapse(dres, drstd, dgam, gate, T, HC, D, m_ref, m16_ref, 0);
    hc::up_mix(dq, dd, RANK, out, dlo, T, dres, drstd, dgam, HC, D, m_fus, m16_fus, 0);
    TRUSS_CUDA(cudaDeviceSynchronize());
    const auto a = get(m_ref, (size_t) T * D), b = get(m_fus, (size_t) T * D);
    const auto a16 = get(m16_ref, (size_t) T * D), b16 = get(m16_fus, (size_t) T * D);
    size_t nd = 0, nd16 = 0;
    double md = 0, mr = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        nd += std::memcmp(&a[i], &b[i], 4) != 0;
        nd16 += std::memcmp(&a16[i], &b16[i], 2) != 0;
        md = std::max(md, (double) std::fabs(a[i] - b[i]));
        mr = std::max(mr, (double) std::fabs(a[i]));
    }
    const bool ok = exact ? nd == 0 && nd16 == 0 : md / mr < 1e-5;
    std::printf("%s T %5d: mixed differ %zu / %zu, mixed16 differ %zu, max|diff| %.3g, max|ref| %.3g, rel %.3g  %s\n",
                exact ? "exact" : "real ", T, nd, a.size(), nd16, md, mr, md / mr, ok ? "OK" : "FAIL");
    for (void * p : { (void *) dq, (void *) dd, (void *) dlo, (void *) w16, (void *) dres, (void *) drstd,
                      (void *) dgam, (void *) gate, (void *) m_ref, (void *) m_fus, (void *) m16_ref, (void *) m16_fus })
        cudaFree(p);
    return ok;
}

}  // namespace

int main()
{
    std::mt19937 g(1210);
    cublasHandle_t blas;
    if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS) return 2;
    bool ok = true;
    for (int T : { 9, 64, 65, 1000, 1024, 2048 }) ok &= run(T, true, g, blas);
    for (int T : { 9, 65, 1013, 1024, 2048 }) ok &= run(T, false, g, blas);
    if (std::getenv("HC_UPMIX_TIME")) {   // timing: T 1024, unfused (dequant + GEMM + collapse) vs fused
        const int T = 1024, out = HC * D;
        int8_t * q; half * sd, * lo, * w16, * m16; float * res, * rstd, * gam, * gate, * m;
        TRUSS_CUDA(cudaMalloc(&q, (size_t) out * RANK)); TRUSS_CUDA(cudaMalloc(&sd, (size_t) out * RANK / 16));
        TRUSS_CUDA(cudaMalloc(&lo, (size_t) T * RANK * 2)); TRUSS_CUDA(cudaMalloc(&w16, (size_t) out * RANK * 2));
        TRUSS_CUDA(cudaMalloc(&m16, (size_t) T * D * 2)); TRUSS_CUDA(cudaMalloc(&res, (size_t) T * out * 4));
        TRUSS_CUDA(cudaMalloc(&rstd, (size_t) T * HC * 4)); TRUSS_CUDA(cudaMalloc(&gam, (size_t) out * 4));
        TRUSS_CUDA(cudaMalloc(&gate, (size_t) T * out * 4)); TRUSS_CUDA(cudaMalloc(&m, (size_t) T * D * 4));
        TRUSS_CUDA(cudaMemset(q, 1, (size_t) out * RANK)); TRUSS_CUDA(cudaMemset(sd, 0, (size_t) out * RANK / 16));
        TRUSS_CUDA(cudaMemset(lo, 0, (size_t) T * RANK * 2));
        const dense::Q8Matrix W{ q, sd, RANK, out };
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0), cudaEventCreate(&e1);
        for (int arm = 0; arm < 2; ++arm) {
            float best = 1e9;
            for (int rep = 0; rep < 30; ++rep) {
                cudaEventRecord(e0);
                if (arm == 0) dense::q8_gemm_a16(W, lo, T, gate, w16, blas, 0), hc::collapse(res, rstd, gam, gate, T, HC, D, m, m16, 0);
                else hc::up_mix(q, sd, RANK, out, lo, T, res, rstd, gam, HC, D, m, m16, 0);
                cudaEventRecord(e1);
                cudaEventSynchronize(e1);
                float ms;
                cudaEventElapsedTime(&ms, e0, e1);
                best = std::min(best, ms);
            }
            std::printf("T 1024 %s: %.1f us (%.1f TFLOPS on the GEMM part)\n", arm ? "fused  " : "unfused", best * 1e3,
                        2.0 * T * RANK * out / (best * 1e-3) / 1e12);
        }
    }
    std::printf("%s\n", ok ? "ALL OK" : "FAILED");
    return ok ? 0 : 1;
}

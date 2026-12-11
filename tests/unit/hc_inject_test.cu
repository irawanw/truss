// X3.2 E5c (TRUSS_HC_INJECT): hc::combine_norm_inject + inject_reduce against combine_norm (res/xn16/rstd must be
// BIT-IDENTICAL) and the inject projection against a host fp64 reference on the same xn16 with dequant_kernel's
// fp16 rounding of the Q8_0 weights (RMS rel reported; summation order differs from cuBLAS by design).
// Timing (HC_INJECT_TIME=1): T=1024, combine_norm + q8_gemm_a16(inject) vs the fused pair.
// usage: hc_inject_test
#include "core/cuda_check.h"
#include "kernels/dense/q8_gemm.cuh"
#include "kernels/hc/hc_prefill.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace truss;

namespace {

constexpr int HC = 4, D = 2048, IND = HC * D;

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

bool run(int T, std::mt19937 & g)
{
    std::uniform_real_distribution<float> u(-1.f, 1.f), su(0.002f, 0.02f), pos(0.5f, 2.f);
    std::uniform_int_distribution<int> qi(-127, 127);
    std::vector<float> res0((size_t) T * HC * D), out((size_t) T * D), gamma((size_t) HC * D), cinj((size_t) T * HC);
    for (auto & v : res0) v = u(g) * 3.f;
    for (auto & v : out) v = u(g);
    for (auto & v : gamma) v = pos(g);
    for (auto & v : cinj) v = u(g) * 2.f;
    std::vector<int8_t> wq((size_t) HC * IND);
    std::vector<half> wd((size_t) HC * IND / 32);
    for (auto & v : wq) v = (int8_t) qi(g);
    for (auto & v : wd) v = __float2half(su(g));

    float * dres_a = put(res0), * dres_b = put(res0);
    const float * dout = put(out), * dgam = put(gamma), * dcinj = put(cinj);
    const int8_t * dwq = put(wq);
    const half * dwd = put(wd);
    half * xn_a, * xn_b;
    float * rs_a, * rs_b, * inj_b, * parts;
    TRUSS_CUDA(cudaMalloc(&xn_a, (size_t) T * IND * 2));
    TRUSS_CUDA(cudaMalloc(&xn_b, (size_t) T * IND * 2));
    TRUSS_CUDA(cudaMalloc(&rs_a, (size_t) T * HC * 4));
    TRUSS_CUDA(cudaMalloc(&rs_b, (size_t) T * HC * 4));
    TRUSS_CUDA(cudaMalloc(&inj_b, (size_t) T * HC * 4));
    TRUSS_CUDA(cudaMalloc(&parts, (size_t) T * HC * HC * 4));

    const float eps = 1e-6f;
    hc::combine_norm(dres_a, dout, dcinj, dgam, T, HC, D, eps, xn_a, rs_a, nullptr);
    hc::combine_norm_inject(dres_b, dout, dcinj, dgam, T, HC, D, eps, xn_b, rs_b, dwq, dwd, parts, nullptr);
    hc::inject_reduce(parts, inj_b, T, HC, nullptr);
    TRUSS_CUDA(cudaDeviceSynchronize());

    auto ra = get(dres_a, res0.size()), rb = get(dres_b, res0.size());
    auto xa = get(xn_a, (size_t) T * IND), xb = get(xn_b, (size_t) T * IND);
    auto sa = get(rs_a, (size_t) T * HC), sb = get(rs_b, (size_t) T * HC);
    auto inj = get(inj_b, (size_t) T * HC);
    long dres = 0, dxn = 0, drs = 0;
    for (size_t i = 0; i < ra.size(); ++i) dres += std::memcmp(&ra[i], &rb[i], 4) != 0;
    for (size_t i = 0; i < xa.size(); ++i) dres += 0, dxn += std::memcmp(&xa[i], &xb[i], 2) != 0;
    for (size_t i = 0; i < sa.size(); ++i) drs += std::memcmp(&sa[i], &sb[i], 4) != 0;

    // host fp64 reference inject on the fused xn16, weights with one fp16 rounding (dequant_kernel)
    double num = 0, den = 0;
    for (int t = 0; t < T; ++t)
        for (int co = 0; co < HC; ++co) {
            double s = 0;
            for (int i = 0; i < IND; ++i) {
                const float w = __half2float(__float2half((float) wq[(size_t) co * IND + i] *
                                                          __half2float(wd[(size_t) co * IND / 32 + i / 32])));
                s += (double) __half2float(xb[(size_t) t * IND + i]) * (double) w;
            }
            const double d = (double) inj[(size_t) t * HC + co] - s;
            num += d * d;
            den += s * s;
        }
    const double rel = std::sqrt(num / den);
    const bool ok = dres == 0 && dxn == 0 && drs == 0 && rel <= 1e-5;
    std::printf("T %5d: res differ %ld, xn16 differ %ld, rstd differ %ld, inject RMS rel %.2e %s\n", T, dres, dxn,
                drs, rel, ok ? "OK" : "FAIL");
    for (void * p : { (void *) dres_a, (void *) dres_b, (void *) dout, (void *) dgam, (void *) dcinj,
                      (void *) dwq, (void *) dwd, (void *) xn_a, (void *) xn_b, (void *) rs_a, (void *) rs_b,
                      (void *) inj_b, (void *) parts })
        cudaFree(p);
    return ok;
}

}  // namespace

int main()
{
    try {
        std::mt19937 g(7);
        bool ok = true;
        for (int T : { 1, 9, 1024 }) ok &= run(T, g);
        if (std::getenv("HC_INJECT_TIME")) {   // T=1024: unfused (combine_norm + inject a16 GEMM) vs fused pair
            const int T = 1024;
            std::uniform_real_distribution<float> u(-1.f, 1.f), su(0.002f, 0.02f), pos(0.5f, 2.f);
            std::uniform_int_distribution<int> qi(-127, 127);
            std::vector<float> res0((size_t) T * HC * D), rr(res0), out((size_t) T * D), gamma((size_t) HC * D),
                cinj((size_t) T * HC);
            for (auto & v : res0) v = u(g) * 3.f;
            for (auto & v : out) v = u(g);
            for (auto & v : gamma) v = pos(g);
            for (auto & v : cinj) v = u(g) * 2.f;
            std::vector<int8_t> wq((size_t) HC * IND);
            std::vector<half> wd((size_t) HC * IND / 32);
            for (auto & v : wq) v = (int8_t) qi(g);
            for (auto & v : wd) v = __float2half(su(g));
            // repacked Q8Matrix for the a16 reference GEMM
            std::vector<uint8_t> blocks((size_t) HC * IND / 32 * 34);
            for (int i = 0; i < HC * IND / 32; ++i) {
                std::memcpy(&blocks[(size_t) i * 34], &wd[i], 2);
                for (int j = 0; j < 32; ++j) blocks[(size_t) i * 34 + 2 + j] = (uint8_t) wq[(size_t) i * 32 + j];
            }
            float * dres = put(res0);
            const float * dout = put(out), * dgam = put(gamma), * dcinj = put(cinj);
            const int8_t * dwq = put(wq);
            const half * dwd = put(wd);
            void * dblocks = put(blocks);
            int8_t * rwq;
            half * rwd, * xn16, * w16;
            float * rstd, * inj, * parts;
            TRUSS_CUDA(cudaMalloc(&rwq, (size_t) HC * IND));
            TRUSS_CUDA(cudaMalloc(&rwd, (size_t) HC * IND / 32 * 2));
            TRUSS_CUDA(cudaMalloc(&xn16, (size_t) T * IND * 2));
            TRUSS_CUDA(cudaMalloc(&w16, (size_t) HC * IND * 2));
            TRUSS_CUDA(cudaMalloc(&rstd, (size_t) T * HC * 4));
            TRUSS_CUDA(cudaMalloc(&inj, (size_t) T * HC * 4));
            TRUSS_CUDA(cudaMalloc(&parts, (size_t) T * HC * HC * 4));
            dense::q8_repack(dblocks, IND, HC, rwq, rwd, nullptr);
            const dense::Q8Matrix W{ rwq, rwd, IND, HC };
            cublasHandle_t blas;
            if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS) return 2;
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0); cudaEventCreate(&e1);
            for (int arm = 0; arm < 2; ++arm) {
                float best = 1e9f;
                for (int rep = 0; rep < 30; ++rep) {
                    TRUSS_CUDA(cudaMemcpy(dres, rr.data(), rr.size() * 4, cudaMemcpyHostToDevice));
                    cudaDeviceSynchronize();
                    cudaEventRecord(e0);
                    if (arm == 0) {
                        hc::combine_norm(dres, dout, dcinj, dgam, T, HC, D, 1e-6f, xn16, rstd, nullptr);
                        dense::q8_gemm_a16(W, xn16, T, inj, w16, blas, nullptr);
                    } else {
                        hc::combine_norm_inject(dres, dout, dcinj, dgam, T, HC, D, 1e-6f, xn16, rstd, dwq, dwd,
                                                parts, nullptr);
                        hc::inject_reduce(parts, inj, T, HC, nullptr);
                    }
                    cudaEventRecord(e1);
                    cudaEventSynchronize(e1);
                    float ms;
                    cudaEventElapsedTime(&ms, e0, e1);
                    best = std::min(best, ms);
                }
                std::printf("T 1024 %s: %.1f us\n", arm ? "fused  " : "unfused", best * 1e3);
            }
        }
        std::printf("%s\n", ok ? "ALL OK" : "FAILED");
        return ok ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}

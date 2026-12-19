// X3.2 P-C measurement: hc::combine_norm (current: block per (token,stream), scalar strided, res read twice)
// vs a TensorFold hc_wbn_rows-style prototype (flashnext_hc_rows.cuh: one block per token, 320 threads,
// 8 values/thread/stream register-resident, float4 loads, TF subwarp-sum order) adapted to TRUSS contracts
// (fp32 res state, fp16 xn16 out, our rsqrtf RMS). Prototype lives here only; timing = best of reps, GPU 2.
// usage: tk-bench-hc-wbn [T ...]   (default 2048 4096)
#include "core/cuda_check.h"
#include "kernels/hc/hc_prefill.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace truss;

namespace {

constexpr int HC = 4, D = 2560;
constexpr float kEps = 1e-6f;

__device__ __forceinline__ float sigmoidf_(float v) { return 1.f / (1.f + __expf(-v)); }

// TF hcr_subwarp_sum order (flashnext_hc_rows.cuh:31): xor 2, xor 1 on each of the 8 lanes' values, then
// gather lanes 4w and pairwise-add. Sums this lane's 8 squares + the 3 neighbour lanes' (32 consecutive cols).
__device__ __forceinline__ float subwarp_sum(const float (&q)[8])
{
    float b[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float a = q[j] + __shfl_xor_sync(0xffffffffu, q[j], 2);
        b[j] = a + __shfl_xor_sync(0xffffffffu, a, 1);
    }
    const float c0 = b[0] + b[4], c1 = b[1] + b[5], c2 = b[2] + b[6], c3 = b[3] + b[7];
    return (c0 + c2) + (c1 + c3);
}

// One block per token, 320 threads (D/8), streams in registers. res fp32 in/out, xn16 fp16 out, rstd fp32.
__global__ void __launch_bounds__(320) wbn_proto_kernel(float * __restrict__ res, const float * __restrict__ out,
                                                        const float * __restrict__ inject,
                                                        const float * __restrict__ gamma, float eps, half * xn16,
                                                        float * rstd)
{
    __shared__ float pss[10][4];
    const int r = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5, d0 = 8 * t;
    float ov[8];
    {
        const float4 a = *(const float4 *) (out + (size_t) r * D + d0);
        const float4 b = *(const float4 *) (out + (size_t) r * D + d0 + 4);
        ov[0] = a.x; ov[1] = a.y; ov[2] = a.z; ov[3] = a.w; ov[4] = b.x; ov[5] = b.y; ov[6] = b.z; ov[7] = b.w;
    }
    float hv[4][8];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        float * xr = res + ((size_t) r * 4 + s) * D + d0;
        const float sig = sigmoidf_(inject[(size_t) r * 4 + s] / 4.f);
        const float coef = 2.f * sig;
        const float4 a = *(const float4 *) xr;
        const float4 b = *(const float4 *) (xr + 4);
        hv[s][0] = a.x + ov[0] * coef; hv[s][1] = a.y + ov[1] * coef;
        hv[s][2] = a.z + ov[2] * coef; hv[s][3] = a.w + ov[3] * coef;
        hv[s][4] = b.x + ov[4] * coef; hv[s][5] = b.y + ov[5] * coef;
        hv[s][6] = b.z + ov[6] * coef; hv[s][7] = b.w + ov[7] * coef;
        *(float4 *) xr = make_float4(hv[s][0], hv[s][1], hv[s][2], hv[s][3]);
        *(float4 *) (xr + 4) = make_float4(hv[s][4], hv[s][5], hv[s][6], hv[s][7]);
        float q[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) q[j] = hv[s][j] * hv[s][j];
        const float sub = subwarp_sum(q);
        float total = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) total += __shfl_sync(0xffffffffu, sub, 4 * w);
        if (lane == 0) pss[warp][s] = total;
    }
    __syncthreads();
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        float all = 0.f;
#pragma unroll
        for (int c = 0; c < 10; ++c) all += pss[c][s];
        const float inv = rsqrtf(all / (float) D + eps);
        if (t == 0) rstd[(size_t) r * 4 + s] = inv;
        const float * g = gamma + (size_t) s * D + d0;
        const float4 g0 = *(const float4 *) g, g1 = *(const float4 *) (g + 4);
        const float sc[8] = { g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w };
        half2 h01 = __floats2half2_rn(hv[s][0] * inv * sc[0], hv[s][1] * inv * sc[1]);
        half2 h23 = __floats2half2_rn(hv[s][2] * inv * sc[2], hv[s][3] * inv * sc[3]);
        half2 h45 = __floats2half2_rn(hv[s][4] * inv * sc[4], hv[s][5] * inv * sc[5]);
        half2 h67 = __floats2half2_rn(hv[s][6] * inv * sc[6], hv[s][7] * inv * sc[7]);
        half * o8 = xn16 + ((size_t) r * 4 + s) * D + d0;
        half2 * op = (half2 *) o8;
        op[0] = h01; op[1] = h23; op[2] = h45; op[3] = h67;
    }
}

template <class F> float bench_us(int reps, F && call)
{
    cudaEvent_t e0, e1;
    TRUSS_CUDA(cudaEventCreate(&e0));
    TRUSS_CUDA(cudaEventCreate(&e1));
    for (int w = 0; w < 10; ++w) call();
    TRUSS_CUDA(cudaDeviceSynchronize());
    float best = 1e30f;
    for (int rep = 0; rep < reps; ++rep) {
        TRUSS_CUDA(cudaEventRecord(e0));
        call();
        TRUSS_CUDA(cudaEventRecord(e1));
        TRUSS_CUDA(cudaEventSynchronize(e1));
        float ms;
        TRUSS_CUDA(cudaEventElapsedTime(&ms, e0, e1));
        best = ms < best ? ms : best;
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return best * 1e3f;
}

float * upload(const std::vector<float> & v)
{
    float * d;
    TRUSS_CUDA(cudaMalloc(&d, v.size() * 4));
    TRUSS_CUDA(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    return d;
}

}  // namespace

int main(int argc, char ** argv)
{
    std::vector<int> Ts;
    for (int i = 1; i < argc; ++i) Ts.push_back(std::atoi(argv[i]));
    if (Ts.empty()) Ts = { 2048, 4096 };
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 0.3f);
    for (int T : Ts) {
        std::vector<float> res0((size_t) T * HC * D), out((size_t) T * D), gam((size_t) HC * D), inj((size_t) T * HC);
        for (auto & v : res0) v = nd(rng);
        for (auto & v : out) v = nd(rng);
        for (auto & v : inj) v = nd(rng);
        for (auto & v : gam) v = 1.f + 0.1f * nd(rng);
        float * dres = upload(res0), * dout = upload(out), * dgam = upload(gam), * dinj = upload(inj);
        half * dxn;
        float * drstd, * dres_ref, * drstd_ref;
        half * dxn_ref;
        TRUSS_CUDA(cudaMalloc(&dxn, res0.size() * 2));
        TRUSS_CUDA(cudaMalloc(&dxn_ref, res0.size() * 2));
        TRUSS_CUDA(cudaMalloc(&drstd, (size_t) T * HC * 4));
        TRUSS_CUDA(cudaMalloc(&drstd_ref, (size_t) T * HC * 4));
        TRUSS_CUDA(cudaMalloc(&dres_ref, res0.size() * 4));
        // correctness vs hc::combine_norm on copies
        TRUSS_CUDA(cudaMemcpy(dres_ref, dres, res0.size() * 4, cudaMemcpyDeviceToDevice));
        hc::combine_norm(dres_ref, dout, dinj, dgam, T, HC, D, kEps, dxn_ref, drstd_ref, nullptr);
        wbn_proto_kernel<<<T, 320>>>(dres, dout, dinj, dgam, kEps, dxn, drstd);
        TRUSS_CUDA(cudaDeviceSynchronize());
        std::vector<float> a(res0.size()), b(res0.size()), ra((size_t) T * HC), rb((size_t) T * HC);
        std::vector<half> xa(res0.size()), xb(res0.size());
        TRUSS_CUDA(cudaMemcpy(a.data(), dres, a.size() * 4, cudaMemcpyDeviceToHost));
        TRUSS_CUDA(cudaMemcpy(b.data(), dres_ref, b.size() * 4, cudaMemcpyDeviceToHost));
        TRUSS_CUDA(cudaMemcpy(xa.data(), dxn, xa.size() * 2, cudaMemcpyDeviceToHost));
        TRUSS_CUDA(cudaMemcpy(xb.data(), dxn_ref, xb.size() * 2, cudaMemcpyDeviceToHost));
        TRUSS_CUDA(cudaMemcpy(ra.data(), drstd, ra.size() * 4, cudaMemcpyDeviceToHost));
        TRUSS_CUDA(cudaMemcpy(rb.data(), drstd_ref, rb.size() * 4, cudaMemcpyDeviceToHost));
        double dres_max = 0, dxn_max = 0, drstd_rel = 0;
        int64_t xn_diff = 0, res_diff = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            dres_max = std::max(dres_max, (double) std::fabs(a[i] - b[i]));
            res_diff += a[i] != b[i];
            const float fa = __half2float(xa[i]), fb = __half2float(xb[i]);
            dxn_max = std::max(dxn_max, (double) std::fabs(fa - fb));
            xn_diff += xa[i] != xb[i];
        }
        for (size_t i = 0; i < ra.size(); ++i)
            drstd_rel = std::max(drstd_rel, (double) std::fabs(ra[i] - rb[i]) / std::max(1e-30f, rb[i]));
        const float mb = (float) ((size_t) T * HC * D * 4 * 2 + (size_t) T * D * 4 + (size_t) T * HC * D * 2 +
                                  (size_t) HC * D * 4) / 1e6f;   // proto traffic class: res r+w, out, xn16, gamma
        const float us_old = bench_us(30, [&] { hc::combine_norm(dres_ref, dout, dinj, dgam, T, HC, D, kEps, dxn_ref, drstd_ref, nullptr); });
        const float us_new = bench_us(30, [&] { wbn_proto_kernel<<<T, 320>>>(dres, dout, dinj, dgam, kEps, dxn, drstd); });
        const float us_norm = bench_us(30, [&] { hc::norm(dres, dgam, T, HC, D, kEps, dxn, drstd, nullptr); });
        std::printf("T=%d  combine_norm %.2f us (%.0f GB/s@%.0fMB class) | wbn_proto %.2f us (%.0f GB/s) | ratio %.2fx | hc::norm %.2f us\n",
                    T, us_old, mb / us_old * 1e3f, mb, us_new, mb / us_new * 1e3f, us_old / us_new, us_norm);
        std::printf("   proto vs combine_norm: res max|d|=%.3g (%lld differ), xn16 max|d|=%.3g (%lld differ), rstd max rel=%.3g\n",
                    dres_max, (long long) res_diff, dxn_max, (long long) xn_diff, drstd_rel);
        cudaFree(dres); cudaFree(dres_ref); cudaFree(dout); cudaFree(dgam); cudaFree(dinj);
        cudaFree(dxn); cudaFree(dxn_ref); cudaFree(drstd); cudaFree(drstd_ref);
    }
    return 0;
}

// X3.2 S2 (12-10): TensorFold GDN front + gated output norm, ported line by line from
// zig/kernels/cuda/flashnext_gdn_opt_front.cuh (Apache-2.0):
//   fn_gdn_front_q4_bf16v = gdn_front_warp_balanced<16,32,true> (ibid :100-197, entry :208-216)
//   fn_gdn_norm_q4_bf16 (:287-339)
// Launch shapes per zig/src/families/flashnext/cuda_batch_gdn_block.zig:77 (front grid
// (cdiv(n,32), 2*NK+NV) x 128) and :124 (norm grid (cdiv(n,16), NV) x 128).
// Adaptations (each forced by our data/layouts; warp structure, loop order and reduction order unchanged):
//  - fp32 streams instead of bf16: TRUSS qkv/conv_state/conv_w/q/k/v are fp32 (TF packs bf16 P/cs/cw and bf16 v).
//    TF's bf() bf16-roundings of silu outputs (q/k pre-norm, v on store) are dropped; no intermediate rounding.
//  - separate qkv/z/alpha/beta_raw buffers instead of TF's single packed P [rows][PW] (our lin_multi outputs).
//  - q written WITHOUT TF's extra 1/sqrt(DK) factor: our delta_rule_gb applies 1/sqrt(S) at the readout
//    (AR19 adaptation, gdn_prefill.cuh), so it consumes prepare-convention (unscaled) q.
//  - l2 epsilon is our parameter instead of TF's hard-coded 1e-6f.
//  - gates: our ssm_a tensor already holds -A (negative), i.e. TF's expf(a_log) with the sign folded in, so
//    gb.g = expf(a * softplus(alpha + dt_bias)) replaces TF's expf(-expf(a_log) * softplus(...)).
//  - plant_fault test hooks dropped. Conv-state shifting stays our state_kernel (TF: shiftWindow after the block).
//  - norm: single fp16 rounding on store (our output_norm convention) instead of TF's bf16 roundings between
//    ops; TF's xs per-head partial-sum side output dropped (our out projection is a GEMM, no consumer).
#include "gdn_prepare.cuh"

#include "core/cuda_check.h"

#include <stdexcept>

namespace truss::gdn {
namespace {

constexpr int TF_NK = 16, TF_NV = 32, TF_DK = 128, TF_C = 2 * 16 * 128 + 32 * 128;   // conv channels 8192
constexpr int FRONT_WARP_ROWS = 8, FRONT_CTA_ROWS = 4 * FRONT_WARP_ROWS;            // 32 rows per CTA

__device__ __forceinline__ float tf_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float tf_softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }
__device__ __forceinline__ float tf_warp_sum(float v)
{
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// gdn_front_warp_balanced<16, 32, true> (flashnext_gdn_opt_front.cuh:100-197), fp32 adaptation.
__global__ void __launch_bounds__(128) gdn_front_tf_kernel(const float * __restrict__ qkv,
                                                           const float * __restrict__ cs,
                                                           const float * __restrict__ cw,
                                                           const float * __restrict__ a,
                                                           const float * __restrict__ dt_bias,
                                                           const float * __restrict__ alpha,
                                                           const float * __restrict__ beta_raw,
                                                           float * __restrict__ qn, float * __restrict__ kn,
                                                           float * __restrict__ v, float * __restrict__ gb,
                                                           int rows, float eps)
{
    constexpr int C = TF_C;
    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int r0 = (int) blockIdx.x * FRONT_CTA_ROWS + warp * FRONT_WARP_ROWS;
    const int n_r = min(FRONT_WARP_ROWS, rows - r0);
    if (n_r <= 0) return;

    const int u = (int) blockIdx.y;   // 0..NK-1: Q, NK..2*NK-1: K, 2*NK..2*NK+NV-1: V
    const int ch0 = u * TF_DK + lane * 4;

    float w[4][4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float4 wu = __ldg(reinterpret_cast<const float4 *>(cw + (ch0 + e) * 4));
        w[e][0] = wu.x; w[e][1] = wu.y; w[e][2] = wu.z; w[e][3] = wu.w;
    }

    auto load4 = [&](int at, float (&dst)[4]) {
        const float * ptr = (at < 3) ? (cs + at * C + ch0) : (qkv + (size_t) (at - 3) * C + ch0);
        const float4 v4 = __ldg(reinterpret_cast<const float4 *>(ptr));
        dst[0] = v4.x; dst[1] = v4.y; dst[2] = v4.z; dst[3] = v4.w;
    };

    float x0[4], x1[4], x2[4], x3[4];
    load4(r0 + 0, x0);
    load4(r0 + 1, x1);
    load4(r0 + 2, x2);

    if (u < 2 * TF_NK) {
        const bool is_k = (u >= TF_NK);
        const int hk = is_k ? (u - TF_NK) : u;
        float * base_dst = is_k ? kn : qn;
        for (int dr = 0; dr < n_r; ++dr) {
            const int r = r0 + dr;
            {
                const float4 v4 = __ldg(reinterpret_cast<const float4 *>(qkv + (size_t) r * C + ch0));
                x3[0] = v4.x; x3[1] = v4.y; x3[2] = v4.z; x3[3] = v4.w;
            }
            float y[4];
            float ss = 0.0f;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                float acc = 0.0f;
                acc = acc + w[e][0] * x0[e];
                acc = acc + w[e][1] * x1[e];
                acc = acc + w[e][2] * x2[e];
                acc = acc + w[e][3] * x3[e];
                y[e] = acc / (1.0f + expf(-acc));
                ss = ss + y[e] * y[e];
                x0[e] = x1[e]; x1[e] = x2[e]; x2[e] = x3[e];
            }
            ss = tf_warp_sum(ss);
            const float inv = 1.0f / sqrtf(ss + eps);
            *reinterpret_cast<float4 *>(base_dst + ((size_t) r * TF_NK + hk) * TF_DK + lane * 4) =
                make_float4(y[0] * inv, y[1] * inv, y[2] * inv, y[3] * inv);
        }
    } else {
        const int hv = u - 2 * TF_NK;
        for (int dr = 0; dr < n_r; ++dr) {
            const int r = r0 + dr;
            {
                const float4 v4 = __ldg(reinterpret_cast<const float4 *>(qkv + (size_t) r * C + ch0));
                x3[0] = v4.x; x3[1] = v4.y; x3[2] = v4.z; x3[3] = v4.w;
            }
            float y[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                float acc = 0.0f;
                acc = acc + w[e][0] * x0[e];
                acc = acc + w[e][1] * x1[e];
                acc = acc + w[e][2] * x2[e];
                acc = acc + w[e][3] * x3[e];
                y[e] = acc / (1.0f + expf(-acc));
                x0[e] = x1[e]; x1[e] = x2[e]; x2[e] = x3[e];
            }
            *reinterpret_cast<float4 *>(v + ((size_t) r * TF_NV + hv) * TF_DK + lane * 4) =
                make_float4(y[0], y[1], y[2], y[3]);
        }
        if (lane < n_r) {
            const int r = r0 + lane;
            const float b = __ldg(beta_raw + (size_t) r * TF_NV + hv);
            const float a_ = __ldg(alpha + (size_t) r * TF_NV + hv);
            const float g_val = expf(__ldg(a + hv) * tf_softplus(a_ + __ldg(dt_bias + hv)));
            const float b_val = tf_sigmoid(b);
            *reinterpret_cast<float2 *>(gb + ((size_t) r * TF_NV + hv) * 2) = make_float2(g_val, b_val);
        }
    }
}

// fn_gdn_norm_q4_bf16 (flashnext_gdn_opt_front.cuh:287-339), fp32 adaptation (xs side output dropped).
__global__ void __launch_bounds__(128) gdn_norm_tf_kernel(const float * __restrict__ core,
                                                          const float * __restrict__ z,
                                                          const float * __restrict__ gamma, float eps,
                                                          half * __restrict__ out, int rows)
{
    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int r0 = ((int) blockIdx.x * 4 + warp) * 4;
    const int hv = (int) blockIdx.y;
    if (r0 >= rows) return;

    float wv[4];
    {
        const float4 w4 = __ldg(reinterpret_cast<const float4 *>(gamma + lane * 4));
        wv[0] = w4.x; wv[1] = w4.y; wv[2] = w4.z; wv[3] = w4.w;
    }

    const int n_r = min(4, rows - r0);
    for (int dr = 0; dr < n_r; ++dr) {
        const int r = r0 + dr;
        const size_t head_off = ((size_t) r * TF_NV + hv) * TF_DK;
        const float4 y4 = __ldg(reinterpret_cast<const float4 *>(core + head_off + lane * 4));
        const float4 z4 = __ldg(reinterpret_cast<const float4 *>(z + head_off + lane * 4));
        const float yv[4] = { y4.x, y4.y, y4.z, y4.w };
        const float zv[4] = { z4.x, z4.y, z4.z, z4.w };
        float ss = 0.0f;
        ss = ss + yv[0] * yv[0];
        ss = ss + yv[1] * yv[1];
        ss = ss + yv[2] * yv[2];
        ss = ss + yv[3] * yv[3];
        ss = tf_warp_sum(ss);
        const float rinv = 1.0f / sqrtf(ss / (float) TF_DK + eps);
        float ov[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) ov[i] = yv[i] * rinv * wv[i] * tf_sigmoid(zv[i]);
        // S2b C3: TF fn_gdn_norm_q4_bf16 single st.global.cs.v2 store (flashnext_gdn_opt_front.cuh:323-325),
        // fp16-packed adaptation (same __floats2half2_rn values, one 8 B streaming store per thread).
        const half2 p01 = __floats2half2_rn(ov[0], ov[1]), p23 = __floats2half2_rn(ov[2], ov[3]);
        const uint2 packed = make_uint2(*reinterpret_cast<const uint32_t *>(&p01),
                                        *reinterpret_cast<const uint32_t *>(&p23));
        asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" ::"l"(reinterpret_cast<uint2 *>(out + head_off + lane * 4)),
                     "r"(packed.x), "r"(packed.y));
    }
}

void check_dims(const Dims & d, const char * fn)
{
    if (d.Hk != TF_NK || d.Hv != TF_NV || d.S != TF_DK || d.K != 4)
        throw std::runtime_error(std::string("gdn::") + fn + ": only (16,32,128,k4) ported");
}

}  // namespace

void front_tf(const Dims & d, const float * qkv, const float * conv_state, const float * conv_w, const float * alpha,
              const float * beta_raw, const float * dt_bias, const float * a, int T, float eps, float * q, float * k,
              float * v, float * gb, cudaStream_t stream)
{
    check_dims(d, "front_tf");
    dim3 grid((T + FRONT_CTA_ROWS - 1) / FRONT_CTA_ROWS, 2 * TF_NK + TF_NV);
    gdn_front_tf_kernel<<<grid, 128, 0, stream>>>(qkv, conv_state, conv_w, a, dt_bias, alpha, beta_raw, q, k, v, gb,
                                                  T, eps);
    TRUSS_CUDA(cudaGetLastError());
}

void output_norm_tf(const Dims & d, const float * core, const float * z, const float * gamma, int T, float eps,
                    half * out16, cudaStream_t stream)
{
    check_dims(d, "output_norm_tf");
    dim3 grid((T + 15) / 16, TF_NV);
    gdn_norm_tf_kernel<<<grid, 128, 0, stream>>>(core, z, gamma, eps, out16, T);
    TRUSS_CUDA(cudaGetLastError());
}

}  // namespace truss::gdn

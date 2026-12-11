// X3.2 S3 (12-10): TensorFold warp-per-row softmax top-k routing, ported from
// zig/kernels/cuda/route_rows.cu tf_route_topk_warp (:291-340) and tf_exp/order_key
// (common/glue_math.cuh:15-36, route_rows.cu:26-31), Apache-2.0. Launcher grid (cdiv(rows,4) x 128)
// per zig/src/cuda/route_rows.zig:170.
// Adaptations (our route contract):
//  - weights stored fp32 without TF's rbf() bf16 rounding (our moe kernels consume fp32 softmax weights).
//  - TF's optional shared-expert slot (SLOTS=TOPK+1) dropped: our shared expert routes separately.
//  - selection is on the logits' order keys (TF) rather than on probabilities (ffn::route); the pick
//    exp-sum normalization is algebraically the renormalized-softmax weight ffn::route computes.
#include "ffn_ops.cuh"

#include "core/cuda_check.h"

#include <stdexcept>

namespace truss::ffn {
namespace {

// e^x within one ulp (TensorFold glue_math.cuh tf_exp, verbatim).
__device__ __forceinline__ float tf_exp(float x)
{
    if (x != x) return x;
    if (x > 104.0f) return __int_as_float(0x7f800000);
    if (x < -104.0f) return 0.0f;
    const float j = __fsub_rn(__fmaf_rn(x, 0x1.715476p+0f, 0x1.8p+23f), 0x1.8p+23f);
    float f = __fmaf_rn(j, -0x1.62e4p-1f, x);
    f = __fmaf_rn(j, -0x1.7f7d1cp-20f, f);
    float p = 0x1.a01a02p-13f;   // 1/7! .. 1/3!, each the nearest float
    p = __fmaf_rn(p, f, 0x1.6c16c2p-10f);
    p = __fmaf_rn(p, f, 0x1.111112p-7f);
    p = __fmaf_rn(p, f, 0x1.555556p-5f);
    p = __fmaf_rn(p, f, 0x1.555556p-3f);
    p = __fmaf_rn(p, f, 0.5f);
    p = __fmaf_rn(p, f, 1.0f);
    p = __fmaf_rn(p, f, 1.0f);
    const int i = static_cast<int> (j);
    const float a = __int_as_float(i > 0 ? 0x7f000000 : 0x02000000);
    const float b = __int_as_float(i > 0 ? i << 23 : (i + 250) << 23);
    return __fmul_rn(__fmul_rn(p, a), b);
}

// An order-preserving key of a non-NaN float; -0 and +0 one key (route_rows.cu:26-31, verbatim).
__device__ __forceinline__ unsigned order_key(float v)
{
    const unsigned u = __float_as_uint(__fadd_rn(v, 0.0f));
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// tf_route_topk_warp (route_rows.cu:291-340), shared slot and rbf() dropped (see header).
__global__ void __launch_bounds__(128) route_topk_tf_kernel(const float * __restrict__ L, int NE, int TOPK,
                                                            int * __restrict__ PICK, float * __restrict__ WTS, int M)
{
    constexpr int NT = 128, WV = 16;
    const int r = blockIdx.x * (NT / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= M) return;   // (warp-uniform)
    const float * row = L + (size_t) r * NE;
    unsigned kv[WV];   // 0: no expert or taken (below every float's key)
#pragma unroll
    for (int j = 0; j < WV; ++j) {
        const int i = lane + 32 * j;
        kv[j] = i < NE ? order_key(row[i]) : 0u;
    }
    float top = 0.0f, mv = 0.0f;
    int pick = 0;
    for (int k = 0; k < TOPK; ++k) {
        unsigned bk = 0u;
        int bj = 0;
#pragma unroll
        for (int j = 0; j < WV; ++j)   // ascending ids: the first of equal keys stays
            if (kv[j] > bk) {
                bk = kv[j];
                bj = j;
            }
        const int bi = bk != 0u ? lane + 32 * bj : 0x7fffffff;
        const unsigned most = __reduce_max_sync(0xffffffffu, bk);
        const int wi = (int) __reduce_min_sync(0xffffffffu, bk == most ? (unsigned) bi : 0xffffffffu);
        const float bv = __uint_as_float((most & 0x80000000u) ? (most & 0x7fffffffu) : ~most);   // the key's float
        if (k == 0) top = bv;
#pragma unroll
        for (int j = 0; j < WV; ++j)
            if (lane + 32 * j == wi) kv[j] = 0u;
        if (lane == k) {
            mv = bv;
            pick = wi;
        }
    }
    const float mine = tf_exp(__fsub_rn(mv, top));
    float total = 0.0f;
    for (int k = 0; k < TOPK; ++k) total = __fadd_rn(total, __shfl_sync(0xffffffffu, mine, k));
    if (lane < TOPK) {
        PICK[(size_t) r * TOPK + lane] = pick;
        WTS[(size_t) r * TOPK + lane] = __fdiv_rn(mine, total);
    }
}

}  // namespace

void route_tf(const float * logits, int T, int E, int k, int * ids, float * wts, cudaStream_t stream)
{
    if (E < 1 || E > 512 || k < 1 || k > 32 || k > E) throw std::invalid_argument("ffn::route_tf: unsupported E / k");
    route_topk_tf_kernel<<<(T + 3) / 4, 128, 0, stream>>>(logits, E, k, ids, wts, T);
    TRUSS_CUDA(cudaGetLastError());
}

}  // namespace truss::ffn

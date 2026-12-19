// Grouped-query attention with a sliding window or a full causal view, head dim 128 (Muse Glimmer 1.5: H 32, HKV 2).
//
//   prepare    q [T][H][D], k / v [T][HKV][D] fp32 projections -> scaleless per-head RMSNorm of q and k -> NEOX rope
//              when rope_base > 0 (angles in fp64), none when 0 -> q16 [T][H][D]; k, v written to cache rows pos % cap
//   attention  out16 [T][H][D] = sigmoid(gate) * softmax(q_scale / sqrt(D) * q k^T) v over the cells
//              (pos - window, pos] (window 0: [0, pos]); query head h reads KV head h / (H / HKV)
//
// The cache is a ring of `cap` rows. Every position fits (pos0 + T <= cap), or, for a windowed layer only, the ring
// wraps and cap >= window + T - 1 (no row a query still needs is overwritten by its own chunk); checked on every call. The scores
// and the value sums run on the tensor cores (fp16 operands, fp32 sums) with an online softmax; a row's bits do not
// depend on T up to 16 rows (a verify window equals single-token decoding); kernels/attn/gqa.cu is
// the D = 64 kernel without a window.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>

namespace truss::attn {

struct GatedGqaShape {
    int H, HKV, D;       // D must be 128, H / HKV must divide 128
    float eps, q_scale;  // the RMSNorm epsilon; the factor on q on top of 1 / sqrt(D)
    float rope_base;     // 0: no rope
    int window;          // cells a query sees, itself included; 0: all
    bool block = false;  // the chunk's rows also see the rows after them (a block drafter): the view ends at pos0 + T - 1
};

void gated_gqa_prepare(const GatedGqaShape & s, const float * q, const float * k, const float * v, int pos0, int T,
                       int cap, half * q16, half * k_cache, half * v_cache, cudaStream_t stream);

size_t gated_gqa_workspace_bytes(const GatedGqaShape & s, int max_T, int n_ctx);   // the splits' partials
// gate [T][H][D] fp32 logits (nullptr: no gate)
void gated_gqa_attention(const GatedGqaShape & s, const half * q16, const float * gate, const half * k_cache,
                         const half * v_cache, int pos0, int T, int cap, half * out16, void * ws, size_t ws_bytes,
                         cudaStream_t stream);

}  // namespace truss::attn

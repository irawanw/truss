// The DFlash2 drafter's small kernels: per-head q/k RMSNorm + NEOX rope and the channelwise conv pair. Its block
// attention is attn::gated_gqa_attention (kernels/attn/gated_gqa.cuh, GatedGqaShape::block).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace truss::dflash2 {

// q [T][H*D], k/v [T][HKV*D] (fp32 projections) -> q16 [T][H*D], k16/v16 [T][HKV*D] and/or the K/V cache rows
// (pos0 + t) % cap. q may be null (the encoder only needs K/V); k16/v16 may be null when the cache is written.
void qkv_prepare(const float * q, const float * k, const float * v, const float * q_norm, const float * k_norm,
                 half * q16, half * k16, half * v16, half * k_cache, half * v_cache, int cap, int T, int H,
                 int HKV, int D, int rope_dims, float base, int pos0, float eps, cudaStream_t s);

// out[t][c] = sum_k (dyn[t][side*K*G + k*G + c/group] + base[c][k][side]) * x[t-k][c], zero padding before row 0.
void conv_apply_h(const half * x, const float * dyn, const float * base, int side, int T, int D, int K, int G,
                  half * out, cudaStream_t s);
void conv_apply_f(const float * x, const float * dyn, const float * base, int side, int T, int D, int K, int G,
                  float * out, cudaStream_t s);

void add_inplace(float * x, const float * y, size_t n, cudaStream_t s);

}  // namespace truss::dflash2

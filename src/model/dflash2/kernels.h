// The DFlash2 drafter's small kernels: per-head q/k RMSNorm + NEOX rope, the channelwise conv pair, and a CAUSAL
// block attention over the injected prompt K/V ring (a wrapping ring of `ring` positions per layer, indexed by
// position % ring) plus the 8-row noise block. docs/reference/model-dflash2.md.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace truss::dflash2 {

// q [T][H*D], k/v [T][HKV*D] (fp32 projections) -> q16 [T][H*D], k16/v16 [T][HKV*D] and/or the K/V ring rows at
// (cache_pos + t) % ring. q may be null (the encoder only needs K/V); k16/v16 may be null when the ring is written.
void qkv_prepare(const float * q, const float * k, const float * v, const float * q_norm, const float * k_norm,
                 half * q16, half * k16, half * v16, half * k_cache, half * v_cache, int cache_pos, int ring, int T,
                 int H, int HKV, int D, int rope_dims, float base, int pos0, float eps, cudaStream_t s);

// out[t][c] = sum_k (dyn[t][side*K*G + k*G + c/group] + base[c + D*k + D*K*side]) * x[t-k][c], zero padding before
// row 0. base is the conv base kernel in its file order [side][tap][channel].
void conv_apply_h(const half * x, const float * dyn, const float * base, int side, int T, int D, int K, int G,
                  half * out, cudaStream_t s);
void conv_apply_f(const float * x, const float * dyn, const float * base, int side, int T, int D, int K, int G,
                  float * out, cudaStream_t s);

// Causal: q [nb][H*D] half at positions np..np+nb-1 attends the ring (np committed positions, wrapping over `ring`
// slots, sliding window) and the block rows j <= its own row. k/v block [nb][HKV*D] half; out [nb][H*D] fp32.
void attention_block(const half * q, const half * k_cache, const half * v_cache, int np, int ring, const half * k_blk,
                     const half * v_blk, int nb, int H, int HKV, int D, int window, float * out, cudaStream_t s);

void add_inplace(float * x, const float * y, size_t n, cudaStream_t s);
void cast_h(const float * x, half * y, size_t n, cudaStream_t s);

}  // namespace truss::dflash2
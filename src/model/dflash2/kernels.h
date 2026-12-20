// The DFlash2 drafter's small kernels: per-head q/k RMSNorm + NEOX rope, the channelwise conv pair, and a CAUSAL
// block attention over the injected prompt K/V ring (a wrapping ring of `ring` positions per layer, indexed by
// position % ring) plus the 8-row noise block. docs/reference/model-dflash2.md.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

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

// the split-K attention's chunking: at least this many ring keys per chunk, at most this many chunks per (row, head)
constexpr int kDfAttnChunk = 32;
constexpr int kDfAttnSplits = 64;

// Causal: q [nb][H*D] half at positions np..np+nb-1 attends the ring (np committed positions, wrapping over `ring`
// slots, sliding window) and the block rows j <= its own row. k/v block [nb][HKV*D] half; out [nb][H*D] fp32; part
// is the split-K partial workspace [nb*H][kDfAttnSplits][D+2] fp32, allocated by the caller (see Drafter).
void attention_block(const half * q, const half * k_cache, const half * v_cache, int np, int ring, const half * k_blk,
                     const half * v_blk, int nb, int H, int HKV, int D, int window, float * out, float * part,
                     cudaStream_t s);

// The noise block's attention for any H / HKV (head dim 128): row t of T sees the cells (pos0 + t - window, pos0 + T)
// (window 0: [0, pos0 + T)), the whole block included; cell p is cache row p % ring. The cells are cut at multiples of
// 128, one CTA per (KV head, row, piece) with a warp per query head; merge() joins the pieces' online softmaxes.
// Port of TensorFold's nc_df2_attend / nc_df2_attend_merge (Apache-2.0, THIRD_PARTY_NOTICES.md), fp16 for bf16.
size_t wide_block_attention_bytes(int H, int T, int ring);
void wide_block_attention(const half * q16, const half * k_cache, const half * v_cache, int pos0, int T, int H, int HKV,
                          int window, int ring, half * out16, void * ws, cudaStream_t s);

// the encoder's input: out[t][tap * d + c] = half(taps[tap][r0 + t][c]); taps has a fixed stride of tap_rows rows
void gather_taps(const float * taps, half * out, int r0, int T, int nt, int d, int tap_rows, cudaStream_t s);

void add_inplace(float * x, const float * y, size_t n, cudaStream_t s);
void cast_h(const float * x, half * y, size_t n, cudaStream_t s);

// The draft selector, on the device (docs/reference/model-dflash2.md): per row the top-`topk` logits with ties to the
// smaller index, the draft-vocab -> token-id map, the predecessor/successor lattice scores over the Q8_0 codebooks,
// and the min-p chain that walks the lattice into draft tokens.
void topk16_big(const float * x, int len, int rows, float * vals, uint32_t * idx, cudaStream_t s);
void map_ids(uint32_t * idx, const uint32_t * ids, int n, cudaStream_t s);
void dflash_lattice(const uint32_t * cand, const float * unary, const float * gate, int gs, const uint8_t * next,
                    const uint8_t * prev, uint32_t anchor, int n, int rank, float * score, cudaStream_t s);
void dflash_chain(const uint32_t * idx, const float * score, int want, int32_t * tok, int * made, float min_p,
                  cudaStream_t s);
// The best-first token tree over the lattice (the tree verify's draft side): tok[0] = anchor, then up to `budget`
// nodes parent-before-child (par[i] the parent's row, -1 at the root; dep[i] the depth, 0 at the root); a node below
// min_prob's cumulative log-prob ends the tree (at least one draft). `made` receives the node count (the anchor
// counts); tok/par/dep need budget + 1 entries, budget <= B - 1. inv_temp scales the score row's softmax (1: greedy).
void dflash_tree(const uint32_t * idx, const float * score, uint32_t anchor, int B, int budget, int32_t * tok, int * par,
                 int * dep, int * made, float inv_temp, float min_prob, cudaStream_t s);

}  // namespace truss::dflash2

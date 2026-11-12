// DSA mixer inputs for prefill (the math of qwen4exp::reference::dsa before the selection; the projections are
// dense GEMMs run by the caller):
//   rope_table     cos/sin per (position, rotary pair) for the chunk, from fp64 angles: at 256K positions an fp32
//                  angle is off by ~0.02 rad
//   prepare_qkv    q | gate split, per-head RMSNorm and rope of q and k, fp16 q, fp32 gate, K/V cache rows
//   prepare_index  indexer queries normed and roped; raw indexer keys mean-pooled per complete block, normed, roped
//                  at the block start into the block cache (a block may span chunks: decode adds one cell at a time)
// Rope is NEOX on the first ROPE_DIMS dims: pair (p, p + ROPE_DIMS / 2), angle pos * base^(-2p / ROPE_DIMS).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "kernels/dsa/dsa_prefill.cuh"   // KvCache

namespace truss::dsa {

// Multimodal (mrope) positions, dormant for text: pos3 [3][stride] are absolute per-row positions (row0 = this
// chunk's first row in that array); sec [ROPE_DIMS / 2] device maps rotary pair p to its axis (all 0 = text).
// pos3 == nullptr: 1-D, position = pos0 + t + delta. sec == nullptr: text-only, 1-D without a table.
// pos_arr (I5, Options::xslot_mixer): 1-D per-row positions, device [T] - a cross-slot pass, where row t sits at its
// own slot's position. Set on that path only; delta is added, pos3 and sec are unused.
struct RopePos {
    const int * pos3 = nullptr;
    const int * sec = nullptr;
    int stride = 0, row0 = 0, delta = 0;
    const int * pos_arr = nullptr;   // I5, last so the aggregate inits above keep their meaning
};

// cs [T][ROPE_DIMS / 2] for positions pos0 .. pos0 + T - 1
template <class Shape> void rope_table(int pos0, int T, float base, float2 * cs, const RopePos & rp,
                                       cudaStream_t stream);

// qfull [T][H][2 D] (per head q | gate), k, v [T][HKV][D] raw -> q16 [T][H][D], gate [T][H][D],
// k_cache / v_cache [n_ctx][HKV][D] rows pos0 .. pos0 + T - 1. q_norm, k_norm [D].
template <class Shape>
void prepare_qkv(const float * qfull, const float * k, const float * v, const float * q_norm, const float * k_norm,
                 const float2 * cs, int pos0, int T, float eps, half * q16, float * gate, half * k_cache,
                 half * v_cache, cudaStream_t stream);
// the same into either cache format (int8: each 64-value group quantized with its own fp16 scale)
template <class Shape>
void prepare_qkv(const float * qfull, const float * k, const float * v, const float * q_norm, const float * k_norm,
                 const float2 * cs, int pos0, int T, float eps, half * q16, float * gate, const KvCache & kv,
                 cudaStream_t stream);

// idx_q [T][IH][ID], idx_k [T][ID] raw -> idx_q16 [T][IH][ID]; every block that completes in the chunk is mean-pooled,
// normed and roped at its start into idx_k_cache [n_ctx / RATIO][ID]. partial [RATIO - 1][ID] fp32 carries the raw
// keys of the block still open at the end of the previous chunk (row i = cell RATIO b + i) and is updated.
template <class Shape>
void prepare_index(const float * idx_q, const float * idx_k, const float * q_norm, const float * k_norm,
                   const float2 * cs, float rope_base, int pos0, int T, float eps, float * partial, half * idx_q16,
                   half * idx_k_cache, const RopePos & rp, cudaStream_t stream);

// partial <- the raw keys of the block open after cells pos0 .. pos0 + T - 1 that lie in that range (idx_k raw
// [T][ID]); rows of cells before pos0 keep what partial held. prepare_index does this at the end of a chunk; a
// rolled-back verify window redoes it for its accepted rows over the restored snapshot (Forward::accept).
template <class Shape> void carry_partial(const float * idx_k, int pos0, int T, float * partial, cudaStream_t stream);

// ---- I5 (Options::xslot + xslot_mixer): the same three prepares with ONE launch each for a cross-slot chunk.
// Row t is one step of sequence slot slot_arr[t] at position pos_arr[t] (both device [T]); its K/V cache, indexer
// block cache and open block are the per-slot tables, indexed by the same slot. cs [T][ROPE_DIMS/2] is already
// per-row, so the rope table needs only the positions.
template <class Shape>
void prepare_qkv_rows(const float * qfull, const float * k, const float * v, const float * q_norm,
                      const float * k_norm, const float2 * cs, const int * pos_arr, const KvCache * kv_by_row, int T,
                      float eps, half * q16, float * gate, cudaStream_t stream);
// the block that completes on a row goes to that row's slot's block cache at its own block id; the row's raw key
// lands in that slot's open block. A row that completes no block and opens none writes nothing.
template <class Shape>
void prepare_index_rows(const float * idx_q, const float * idx_k, const float * q_norm, const float * k_norm,
                        const float2 * cs, float rope_base, const int * pos_arr, const int * slot_arr,
                        float * const * partial_by_slot, half * const * idxk_by_slot, int T, float eps,
                        half * idx_q16, cudaStream_t stream);

}  // namespace truss::dsa

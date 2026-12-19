// DSA (qwen4exp QSA) prefill: block-sparse attention for a prompt chunk, one sequence.
//
// Keys live in blocks of RATIO cells. The indexer scores every complete block a query sees,
//   score(t, b) = sum_h relu(idx_q[t][h] . idx_k[b]),
// and the query attends to the TOP_BLOCKS best blocks (ties: the later block) plus its tail, the cells after its
// last complete block: the rule of ref::qsa_select (TRACKER #47). A query that sees <= TOP_BLOCKS blocks attends to
// all of them, i.e. plain causal attention.
//
// Two ops, so the selection can be reused and tested on its own:
//   select     indexer scores on tensor cores (fp16 inputs, fp32 accumulation) into a workspace, then a per-query
//              radix select; out: the chosen block ids, ascending
//   attention  per (query, KV head) the gathered cells through an online softmax on tensor cores: fp16 q/k/v/P,
//              fp32 scores, softmax state and P.V accumulation (llama-paw accumulates P.V in fp16, TRACKER #48);
//              the output gate is fused: out = attn * sigmoid(gate), fp16 for the out projection
// Caches are fp16, indexed by absolute position (block b = cells RATIO b .. RATIO b + RATIO - 1). The chunk's
// queries are positions pos0 .. pos0 + T - 1; the caches must already hold every cell and complete block up to
// pos0 + T - 1.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace truss::dsa {

// A layer's K/V cache [n_ctx][HKV][D]: fp16 (k16, v16), or int8 codes (kq, vq) with an fp16 scale per 64 values
// (ks, vs [n_ctx][HKV][D / 64]; value = code * scale, scale = max |x| / 127 of the group): Strata's int8 KV format,
// 1,056 B per cell per layer instead of 2,048 (TRACKER #87). int8 when kq is set.
// X3.2 S7 (TRUSS_TF_KV8): TensorFold Row8 kv8 (flashnext_attn_kv8.cuh): per position, HKV heads of D int8 codes
// then the fp16 scales (absmax / 127 per 32 values, fp16-rounded): one row of HKV * D + HKV * (D / 32) * 2 bytes
// (544 B at HKV = 2, D = 256, vs 2,048 B fp16). k8 / v8 point at [n_ctx] such rows; kv8 when k8 is set.
constexpr int KV8_GROUP = 32;
struct KvCache {
    half * k16 = nullptr, * v16 = nullptr;
    int8_t * kq = nullptr, * vq = nullptr;
    half * ks = nullptr, * vs = nullptr;
    uint8_t * k8 = nullptr, * v8 = nullptr;   // Row8 rows (S7)
    __host__ __device__ bool int8() const { return kq != nullptr; }
    __host__ __device__ bool kv8() const { return k8 != nullptr; }
    static constexpr int kv8_row_bytes(int hkv, int d) { return hkv * d + hkv * (d / KV8_GROUP) * 2; }
};
constexpr int KV_GROUP = 64;

struct FlashNext {                    // Qwen3.8 Flash-Next DSA layers
    static constexpr int H = 24, HKV = 2, D = 256;                   // attention heads, head dim
    static constexpr int IH = 4, ID = 128;                           // indexer heads, head dim
    static constexpr int RATIO = 4, TOP_BLOCKS = 2048 / RATIO;       // idx_top_k = 2048 cells
    static constexpr int ROPE_DIMS = 64;                             // NEOX rope on the first 64 dims of each head
};

struct PawDense {                     // dense_hybrid's attention layers (docs/reference/model-dense-hybrid.md):
                                      // the same kernels with every causal cell selected, so no indexer tensors
    static constexpr int H = 24, HKV = 4, D = 256;                   // attention heads, head dim
    static constexpr int IH = 1, ID = 64;                            // unused: the indexer kernels never run here
    static constexpr int RATIO = 16, TOP_BLOCKS = 512;               // a slot's context <= RATIO * TOP_BLOCKS + RATIO - 1
    static constexpr int ROPE_DIMS = 64;                             // NEOX rope on the first 64 dims of each head
};

struct Q4Lite {                       // Qwen4-35B-A3B DSA layers (num_attention_heads 16, 8 DSA layers of 40)
    static constexpr int H = 16, HKV = 2, D = 256;
    static constexpr int IH = 4, ID = 128;
    static constexpr int RATIO = 4, TOP_BLOCKS = 2048 / RATIO;
    static constexpr int ROPE_DIMS = 64;                             // partial_rotary_factor 0.25 x 256
};

// workspace for select() at context length n_ctx (queries are processed in groups that fit it)
template <class Shape> size_t select_workspace_bytes(int max_queries, int n_ctx);

// idx_q [T][IH][ID] (normed, roped), idx_k [n_blocks][ID] (pooled, normed, roped at the block start) ->
// blocks [T][TOP_BLOCKS] (the first n_blocks[t] entries used, ascending), n_blocks [T].
// Up to SELECT_FEW_ROWS queries take a 1024-thread form (decode); rowwise forces the prefill form (tests compare them).
constexpr int SELECT_FEW_ROWS = 8;
template <class Shape>
void select(const half * idx_q, const half * idx_k, int pos0, int T, int * blocks, int * n_blocks, void * ws,
            size_t ws_bytes, cudaStream_t stream, bool rowwise = false);

// I5 (Options::xslot + TRUSS_XSLOT_MIXER): a cross-slot decode chunk - row t selects from slot slot_h[t]'s block
// cache (idxk_h[slot_h[t]], a HOST array of device pointers) at its own position pos[t] (device) / pos_h[t] (host).
// A row of <= TOP_BLOCKS blocks keeps every block, so it needs no scores and all such rows finish in one launch;
// longer rows fall back to the one-row select above, each against its own slot's cache.
template <class Shape>
void select_rows(const half * idx_q, const half * const * idxk_h, const int * slot_h, const int * pos,
                 const int * pos_h, int T, int * blocks, int * n_blocks, void * ws, size_t ws_bytes,
                 cudaStream_t stream);

// Chunks of up to SPLIT_ROWS queries split each query's cells over up to 32 CTAs (flash-decoding) and need a
// workspace of attention_workspace_bytes(T) (0 for longer chunks). Split and unsplit results differ by fp32
// reassociation only.
constexpr int SPLIT_ROWS = 32;
template <class Shape> size_t attention_workspace_bytes(int max_queries);

// q [T][H][D] (normed, roped), gate [T][H][D] fp32, k, v [n_ctx][HKV][D] -> out [T][H * D] fp16 = softmax(q k / sqrt(D))
// v over the selected cells, times sigmoid(gate). q head h reads KV head h / (H / HKV).
template <class Shape>
void attention(const half * q, const float * gate, const half * k, const half * v, const int * blocks,
               const int * n_blocks, int pos0, int T, half * out, void * ws, size_t ws_bytes, cudaStream_t stream);
// the same over either cache format (int8: the gather dequantizes into the fp16 tile; the math after it is unchanged)
// X3.2 S4d: prod_* (all-or-none): at T==1 the split combine also emits the out-proj plain8 producer codes
// into prod_xq/prod_amax/prod_xsum (isign = that projection's signs); nullptr keeps the plain combine.
template <class Shape>
void attention(const half * q, const float * gate, const KvCache & kv, const int * blocks, const int * n_blocks,
               int pos0, int T, half * out, void * ws, size_t ws_bytes, cudaStream_t stream,
               const uint32_t * prod_isign = nullptr, int8_t * prod_xq = nullptr, float * prod_amax = nullptr,
               int * prod_xsum = nullptr);

// X3.2 graph decode (12-10): a T = 1 step is captured once and replayed for positions up to a ceiling. With a ceiling
// set (> pos0), select sizes its score grid / row stride and Dsa its workspace for the ceiling (every count is derived
// from pos0 inside the kernels: identical values), and attention cuts its splits for the ceiling's cells (the split
// boundaries move below 2,051 cells: fp32 reassociation only; at and above, the same splits). 0 = off (default path).
void set_decode_ceiling(int pos_max);
int decode_ceiling();
// the kernels of the T = 1 decode path that take pos0 by value: { function, pos0's argument index, argument count }
struct PosKernel { void * func; int arg, nargs; };
template <class Shape> void prepare_pos_kernels(PosKernel * out, int & n);   // rope_table, qkv, index, partial
template <class Shape> void select_pos_kernels(PosKernel * out, int & n);    // score (FEW), select multi/few/full
template <class Shape> void attention_pos_kernels(PosKernel * out, int & n); // split attention

// I5 (Options::xslot + TRUSS_XSLOT_MIXER): T cross-slot decode rows in one launch each - row t reads its own slot's
// cache (kvs, device [T] of KvCache, in row order) at its own position (pos, device [T]; pos_h its host mirror, used
// to size the split grid). T <= SPLIT_ROWS, ws as in attention(). Each row keeps the merge order a one-row call
// would give it, so the result is bit-identical to running the rows alone.
template <class Shape>
void attention_rows(const half * q, const float * gate, const KvCache * kvs, const int * pos, const int * pos_h,
                    const int * blocks, const int * n_blocks, int T, half * out, void * ws, size_t ws_bytes,
                    cudaStream_t stream);

}  // namespace truss::dsa

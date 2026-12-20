// Attention whose query heads all read one key / value head, with an optional learned selection of the rows to read.
//   index_scores  s[t][n] = scale * sum_h relu(q[t][h] . key[n]) w[t][h] for rows n <= pos0 + t, -inf after them
//                 (the top-k selection over s is ds41::select_topk: ascending row ids, -1 padded)
//   attention     softmax(q[t][h] . k[n] / sqrt(D)) v[n] over every row n <= pos0 + t, or over the rows idx[t]
// No positions: the caches are plain row stores. HEADS x D = 16 x 256, indexer IH x ID = 4 x 128.
// Port of tqLLM's dsa_mqa_16x256 (one CTA serves all query heads from one key tile; split over keys for few rows) and
// dsa_indexer_scores_128x4 (Apache-2.0, THIRD_PARTY_NOTICES.md), on fp16 caches.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>

namespace truss::attn {

struct SharedKv {
    static constexpr int HEADS = 16, D = 256, IH = 4, ID = 128;
    static constexpr int EXACT_ROWS = 32;   // up to here a row's bits do not depend on T (one fixed key split)
};

// q [T][IH][ID], w [T][IH], keys [>= pos0 + T][ID] -> s [T][pos0 + T]
void index_scores(const float * q, const float * w, const half * keys, int pos0, int T, float * s, cudaStream_t stream);

size_t shared_kv_workspace_bytes(int max_rows);
// q [T][HEADS][D], k / v [>= pos0 + T][D], idx [T][top_k] (nullptr: every visible row) -> out16 [T][HEADS][D]
void shared_kv_attention(const float * q, const half * k, const half * v, const int * idx, int top_k, int pos0, int T,
                         half * out16, void * ws, cudaStream_t stream);

}  // namespace truss::attn

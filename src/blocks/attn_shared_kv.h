// Indexed shared-KV attention mixer: 16 query heads over one key / value head without positions (kernels/attn/shared_kv).
// Past top_k rows of context, each query row reads only the top_k rows its indexer scores highest:
//   index key  = LayerNorm(K x), stored next to the K/V cache from the first row on
//   query      = Q LayerNorm(x), head weights = W x
// Per slot the three caches are sub-ranges of one n_ctx array; rows past the committed position are simply rewritten, so
// a verify window needs no undo.
#pragma once
#include "blocks/linear.h"
#include "engine/block.h"
#include "kernels/attn/shared_kv.cuh"

#include <vector>

namespace truss::blocks {

struct SharedKvWeights {
    T q = nullptr, k = nullptr, v = nullptr, out = nullptr;
    T idx_q = nullptr, idx_k = nullptr, idx_w = nullptr;   // the indexer, fp32
    T idx_q_norm = nullptr, idx_q_bias = nullptr, idx_k_norm = nullptr, idx_k_bias = nullptr;
};

class AttnSharedKv : public engine::Stateful {
public:
    AttnSharedKv(Linear & lin, const SharedKvWeights & w, int d_model, int top_k, float index_eps)
        : lin_(lin), w_(w), d_(d_model), top_k_(top_k), eps_(index_eps)
    {
    }
    static void add_tensors(Linear & lin, const SharedKvWeights & w)
    {
        for (T t : { w.q, w.k, w.v, w.out, w.idx_q, w.idx_k, w.idx_w, w.idx_q_norm, w.idx_q_bias, w.idx_k_norm, w.idx_k_bias })
            lin.add(t);
    }
    static size_t scratch_per_row(int d)
    {
        using S = attn::SharedKv;
        return (size_t) S::HEADS * S::D * 6 + (size_t) S::D * 8 + (size_t) (S::IH * S::ID + S::IH + S::ID + d) * 4;
    }
    static size_t scratch_fixed(int max_T, int n_ctx, int top_k);
    // in, in16 [T][d]: the same normed rows in fp32 and fp16
    void forward(engine::Gpu & g, int slot, const float * in, const half * in16, int pos0, int T, float * out);

    // the cache rows only (K, V, index key): what later rows need of these, without their own output
    void store(engine::Gpu & g, int slot, const float * in, const half * in16, int pos0, int T);

    void alloc_slots(engine::Stage & st, int n_slots, int seq_ctx, int spec_rows) override;
    void positional(std::vector<Positional> & out) const override;

private:
    void keep(engine::Gpu & g, int slot, const float * in, float * k, float * v, int pos0, int T);   // projected K, V -> caches
    struct Slot { half * k = nullptr, * v = nullptr, * idx = nullptr; };   // [seq_ctx][D], [D], [ID]
    Linear & lin_;
    const SharedKvWeights w_;
    const int d_, top_k_;
    const float eps_;
    int n_ctx_ = 0;
    std::vector<Slot> sl_;
};

}  // namespace truss::blocks

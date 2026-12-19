// Gated grouped-query attention mixer (Muse Glimmer): q / k / v / gate projections of one input, kernels/attn/gated_gqa
// (scaleless q / k norm, optional rope, sliding window or full causal view, sigmoid output gate), out projection.
//
// Per slot: a full layer's K / V cache is a sub-range of one n_ctx array (positional: a rewind copies nothing). A
// windowed layer keeps a ring of window + the largest chunk, rounded up: a verify window's rows never overwrite a cell
// the accepted position still sees, but a rewind further back would read overwritten cells, so the ring is
// checkpointed like a recurrent state.
#pragma once
#include "blocks/linear.h"
#include "engine/block.h"
#include "kernels/attn/gated_gqa.cuh"

#include <vector>

namespace truss::blocks {

struct GatedGqaWeights {
    T q = nullptr, k = nullptr, v = nullptr, gate = nullptr, out = nullptr;
};

class AttnGatedGqa : public engine::Stateful {
public:
    AttnGatedGqa(Linear & lin, const GatedGqaWeights & w, const attn::GatedGqaShape & s, int d_model)
        : lin_(lin), w_(w), s_(s), d_(d_model)
    {
    }
    static void add_tensors(Linear & lin, const GatedGqaWeights & w)
    {
        for (T t : { w.q, w.k, w.v, w.gate, w.out }) lin.add(t);
    }
    static size_t scratch_per_row(const attn::GatedGqaShape & s, int d)
    {
        return (size_t) s.H * s.D * (4 + 4 + 2 + 2) + (size_t) s.HKV * s.D * 8 + (size_t) (d + d / 16) * 2;
    }
    static size_t scratch_fixed(const attn::GatedGqaShape & s, int T, int n_ctx)
    {
        return attn::gated_gqa_workspace_bytes(s, T, n_ctx);
    }
    void forward(engine::Gpu & g, int slot, const half * in16, int pos0, int T, float * out);   // in16 normed

    void alloc_slots(engine::Stage & st, int n_slots, int seq_ctx, int spec_rows) override;
    void ck_buffers(int slot, std::vector<std::pair<float *, size_t>> & out) override;
    void positional(std::vector<Positional> & out) const override;

private:
    struct Slot {
        half * k = nullptr, * v = nullptr;   // [cap_][HKV][D]
    };
    Linear & lin_;
    const GatedGqaWeights w_;
    const attn::GatedGqaShape s_;
    const int d_;
    int n_ctx_ = 0, seq_ctx_ = 0, cap_ = 0;
    bool ring_ = false;
    std::vector<Slot> sl_;
};

}  // namespace truss::blocks

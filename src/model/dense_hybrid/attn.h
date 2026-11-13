// Dense causal attention mixer for this family (docs/reference/model-dense-hybrid.md): q / k / v projections, the
// DSA kernels' per-head RMSNorm + partial NEOX rope + K/V cache write, plain causal attention over every cell with
// the output gate fused, out projection. blocks::Dsa needs the indexer tensors this family does not have, so the
// block lives here and reuses its kernels (the block list of a query is its whole causal prefix).
//
// Per slot: the K / V cache is a sub-range of one n_ctx array (positions past the committed one are rewritten before
// any query reads them, so a verify window needs no undo and a checkpoint copies nothing).
#pragma once
#include "blocks/linear.h"
#include "blocks/weights.h"
#include "engine/block.h"
#include "kernels/dsa/dsa_prefill.cuh"
#include "model/dense_hybrid/weights.h"

#include <vector>

namespace truss::dense_hybrid {

struct AttnDims {
    int d_model;
    float rope_base, eps;
};

template <class Shape> class AttnDense : public engine::Stateful {
public:
    AttnDense(blocks::Linear & lin, const AttnWeights & w, const AttnDims & d) : lin_(lin), w_(w), d_(d) {}
    static void add_tensors(blocks::Linear & lin, const AttnWeights & w);
    static size_t scratch_per_row();
    static size_t scratch_fixed(int T);
    // in16 [T][d] (normed) at positions pos0 .. -> out [T][d]
    // rows (Options::xslot): a cross-slot pass, row t one step of slot rows->slot_h[t] at rows->pos_h[t], run per row.
    // The batched form (TRUSS_XSLOT_MIXER) is not implemented here and says so.
    void forward(engine::Gpu & g, int slot, const half * in16, int pos0, int T, float * out,
                 const engine::RowMap * rows = nullptr);

    void alloc_slots(engine::Stage & st, int n_slots, int seq_ctx, int spec_rows) override;
    void positional(std::vector<Positional> & out) const override;

private:
    struct Slot {
        dsa::KvCache kv;   // fp16 caches
    };
    blocks::Linear & lin_;
    const AttnWeights w_;
    const AttnDims d_;
    int n_ctx_ = 0;
    std::vector<Slot> s_;
};

using AttnPaw = AttnDense<dsa::PawDense>;

}  // namespace truss::dense_hybrid

// DFlash2's 5-layer block-diffusion drafter as an engine::Drafter on the target's last stage. It shares the target's
// token embedding and lm head, injects K/V from 5 target hidden taps through its encoder, then runs the 8-row noise
// block CAUSALLY over a wrapping ring of `sliding_window` positions per layer and walks the selector lattice on the
// device. docs/reference/model-dflash2.md.
#pragma once
#include "blocks/ffn_dense.h"
#include "blocks/linear.h"
#include "blocks/norm.h"
#include "engine/model.h"
#include "model/dflash2/config.h"
#include "model/dflash2/weights.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace truss::dflash2 {

// what the drafter needs from the target family (the qwen4exp StageModel implements it)
class Target {
public:
    virtual ~Target() = default;
    virtual void embed_ids(engine::Stage &, const int32_t * ids, int T, float * out) = 0;   // [T][d_model] raw rows
    virtual void head_raw(engine::Stage &, const half * rows16, int n, float * logits) = 0;   // [n][head_rows]
    virtual int head_rows() const = 0;   // the logit columns head_raw produces (draft-vocab subset or full vocab)
};

class Drafter : public engine::Drafter, public engine::Stateful {
public:
    // taps: the target's device tap buffer [n_tap][tap_rows][d_model] (fixed tap_rows stride); vocab: the draft
    // vocabulary's token ids (empty: the head runs the full vocab and the selector reads token ids directly).
    Drafter(engine::Stage & st, Target & target, const Config & c, const Weights & w, const float * taps, int tap_rows,
            float min_p, const std::vector<int32_t> * vocab);
    ~Drafter() override;

    static void add_tensors(engine::Stage & st, const Weights & w);
    static size_t scratch_bytes(int T);

    // engine::Drafter
    void on_commit(engine::Stage & st, const engine::Chunk & c) override;
    void on_accept(engine::Stage & st, int slot, int n, const engine::Window & w) override;
    using Base = engine::Drafter;   // the empty hooks below are this interface's defaults
    void flush(engine::Stage &, int) override {}
    void park(engine::Stage &, int) override {}
    void unpark(engine::Stage &, int) override {}
    int draft(engine::Stage & st, int slot, int32_t next, int pos, int n, int32_t * out, const Sampling & s,
              int rope_delta = 0) override;
    // the tree verify's draft side: the best-first token tree over the lattice (tok[0] = the anchor, then up to
    // n nodes parent-before-child with par[] / dep[]); returns the node count (the anchor counts, 0: no tree)
    int draft_tree(engine::Stage & st, int slot, int32_t next, int pos, int n, int32_t * tok, int32_t * par, int32_t * dep,
                   const Sampling & s, int rope_delta = 0) override;
    engine::Stateful * state() override { return this; }

    // engine::Stateful
    void alloc_slots(engine::Stage & st, int n_slots, int seq_ctx, int spec_rows) override;
    void reset(engine::Stage &, int slot) override;
    void ck_buffers(int slot, std::vector<std::pair<float *, size_t>> & out) override;
    void ck_save(int slot, std::vector<int32_t> & host) override;
    void ck_load(int slot, const std::vector<int32_t> & host, size_t & at) override;

private:
    struct Slot {
        int len = 0;   // committed positions in the drafter's K/V ring
    };
    half * k_cache(int slot, int l) const;
    half * v_cache(int slot, int l) const;
    void encode(engine::Stage & st, int slot, int pos0, int T);
    void run_block(engine::Stage & st, int slot, int pos, const int32_t * ids, int B);
    // the block forward + the device selector up to the lattice: top-16 per row, the draft-vocab map, the scores
    void run_lattice(engine::Stage & st, int slot, int32_t next, int pos, int B);

    engine::Stage & st_;
    Target & target_;
    const Config & c_;
    const Weights & w_;
    const float * taps_;   // the target's tap buffer (not owned)
    int tap_rows_;
    const std::vector<int32_t> * vocab_;   // the draft vocabulary (null/empty: full vocab)
    float min_p_;
    int head_rows_ = 0;   // target_.head_rows(), read in alloc_slots
    std::vector<std::unique_ptr<blocks::RmsNorm>> attn_norm_, ffn_norm_;
    std::unique_ptr<blocks::RmsNorm> out_norm_, enc_norm_;
    std::vector<std::unique_ptr<blocks::DenseFfn>> dense_;

    std::vector<Slot> s_;
    int n_slots_ = 0;
    int ring_ = 0;   // = c_.sliding_window: the K/V ring's slots per layer
    half * kv_ = nullptr;   // [2][n_layer][n_slots][ring][kv_dim]: K then V

    // encoder tiles
    half * enc_in_ = nullptr;    // [tile][n_tap * d]
    float * enc_out_ = nullptr;  // [tile][d]
    half * enc_norm16_ = nullptr;  // [tile][d]
    float * k_tmp_ = nullptr, * v_tmp_ = nullptr;   // [tile][kv_dim]

    // decoder block
    int32_t * ids_d_ = nullptr;
    float * x_ = nullptr;         // [B][d]
    half * n16_ = nullptr, * n2_ = nullptr;   // [B][d]
    float * dyn_ = nullptr;       // [B][conv_dim]
    float * q_ = nullptr, * k_ = nullptr, * v_ = nullptr;   // [B][q_dim] / [B][kv_dim]
    half * q16_ = nullptr, * kb_ = nullptr, * vb_ = nullptr, * attn16_ = nullptr;
    float * attn_ = nullptr;      // [B][q_dim]
    float * attn_part_ = nullptr;   // split-K attention partials [B][n_head][kDfAttnSplits][head_dim+2]
    float * proj_ = nullptr, * conv_out_ = nullptr;   // [B][d]
    float * logits_ = nullptr;    // [B][head_rows]
    half * normed16_ = nullptr;   // [B][d]
    float * gate_ = nullptr;      // [B][rank]
    int32_t * ids_h_ = nullptr;

    // the device selector: the Q8_0 codebooks uploaded once (rows by token id), the draft-vocab map, and the lattice
    // scratch. The logits/gate stay on the device; only the draft tokens and their count cross back.
    uint8_t * sel_prev_dev_ = nullptr, * sel_next_dev_ = nullptr;
    uint32_t * vocab_dev_ = nullptr;
    uint32_t * cand_ = nullptr;      // [B][top_k] candidate token ids
    float * vals_ = nullptr;         // [B][top_k] their logits
    float * score_ = nullptr;        // [B][16][16] lattice scores
    int32_t * out_dev_ = nullptr;    // [B] draft tokens
    int32_t * made_dev_ = nullptr;   // [1] the count written
    // the tree verify's draft side: the best-first tree over the lattice (parent-before-child)
    int32_t * tree_tok_dev_ = nullptr;   // [B] the tree's tokens (tok[0] = the anchor)
    int32_t * tree_par_dev_ = nullptr;   // [B] each node's parent row (-1 at the root)
    int32_t * tree_dep_dev_ = nullptr;   // [B] each node's depth (0 at the root)
    int32_t * tree_made_dev_ = nullptr;  // [1] the node count written (the anchor counts)
};

}  // namespace truss::dflash2
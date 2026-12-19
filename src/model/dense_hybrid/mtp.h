// The MTP head of Qwen3.5/3.8 as an engine::Drafter on the last dense_hybrid stage (docs/reference/model-dense-hybrid.md).
//
// The block is one full-attention layer + dense MLP. Its input at position p is the join of the NEXT token's embedding
// (the token committed at p) and the target's hidden state at p-1; it predicts p+1. Drafts chain: the block's own
// output hidden replaces the target hidden for the next row, so one draft() runs n single-row passes over its KV cache.
// Position-indexed cache: the rows of a tentative draft window are rewritten by the next commit, so no rollback.
#pragma once
#include "blocks/ffn_dense.h"
#include "blocks/norm.h"
#include "engine/model.h"
#include "model/dense_hybrid/attn.h"
#include "model/dense_hybrid/weights.h"

#include <memory>
#include <vector>

namespace truss::dense_hybrid {

class StageModel;

class MtpDrafter : public engine::Drafter, public engine::Stateful {
public:
    MtpDrafter(engine::Stage & st, StageModel & sm, const MtpWeights & m, const Config & c, blocks::T tgt_final_norm);
    ~MtpDrafter() override;

    // Drafter
    void on_commit(engine::Stage & st, const engine::Chunk & c) override;
    void on_accept(engine::Stage & st, int slot, int n, const engine::Window & w) override;
    int draft(engine::Stage & st, int slot, int32_t next, int pos, int n, int32_t * out, const Sampling & s,
              int rope_delta = 0) override;
    engine::Stateful * state() override { return this; }

    // Stateful: the per-slot pending hidden row and commit position; the KV cache is position-indexed (no undo)
    void alloc_slots(engine::Stage & st, int n_slots, int seq_ctx, int spec_rows) override;
    void reset(engine::Stage & st, int slot) override;
    void ck_save(int slot, std::vector<int32_t> & host) override;
    void ck_load(int slot, const std::vector<int32_t> & host, size_t & at) override;
    void positional(std::vector<Positional> & out) const override { attn_->positional(out); }

private:
    static constexpr int kRows = 128;   // rows per internal pass (a prompt commit is chunked)
    struct Slot {
        int len = 0;                 // last committed position + 1
        bool has_pending = false;    // `pending` holds the target hidden at len-1
        float * pending = nullptr;   // [d]
    };
    // `ids`/`h` are device arrays [T]; h may be null (zeros). Writes logits_ when asked, the block's last output
    // hidden row to `last` when not null.
    void rows(engine::Stage & st, int slot, const int * ids, const float * h, int pos0, int T, bool logits,
              float * last);
    void commit_rows(engine::Stage & st, int slot, const int32_t * tokens, const float * hrows, int pos0, int T);

    StageModel & sm_;
    const MtpWeights & m_;
    const Config & c_;
    std::unique_ptr<AttnPaw> attn_;
    std::unique_ptr<blocks::RmsNorm> pre_emb_, pre_hid_, input_, post_, final_;
    std::unique_ptr<blocks::RmsNorm> tgt_final_;   // the target's output norm: h fed to the MTP is its output
    std::unique_ptr<blocks::DenseFfn> mlp_;
    std::vector<Slot> s_;
    // device temporaries (dmalloc: outside the stage scratch, like the DFlash2 drafter's)
    int * ids_d_ = nullptr;
    float * hraw_ = nullptr;      // [kRows][d] target residual rows of a commit (before the target's output norm)
    float * hbuf_ = nullptr;      // [kRows][d] the output-normed rows the block is fed
    float * e_ = nullptr;         // [kRows][d] token embedding
    float * x_ = nullptr;         // [kRows][d] block hidden
    half * e16_ = nullptr, * h16_ = nullptr, * cat16_ = nullptr, * n16_ = nullptr;
    float * a_ = nullptr, * f_ = nullptr;   // attention / FFN outputs [kRows][d]
    float * logits_ = nullptr;    // [n_vocab]
    float * chain_ = nullptr;     // [2][d] draft chaining: previous / next block hidden
    int * arg_d_ = nullptr;
    int32_t * arg_h_ = nullptr;
};

}  // namespace truss::dense_hybrid

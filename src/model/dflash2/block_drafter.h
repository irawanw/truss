// DFlash2's block drafter for checkpoints whose noise block attends in both directions (dflash.attention.causal = false):
// Qwen3.8-27B and Muse Glimmer. The target hands it the tapped residuals (capture); the block is 8 or 16 rows, and each
// draft carries a confidence. The causal 8-row sibling is drafter.h. docs/reference/model-dflash2-block.md.
#pragma once
#include "kernels/attn/gated_gqa.cuh"
#include "blocks/ffn_dense.h"
#include "blocks/linear.h"
#include "blocks/norm.h"
#include "engine/model.h"
#include "model/dflash2/config.h"
#include "model/dflash2/drafter.h"
#include "model/dflash2/target.h"
#include "model/dflash2/weights.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace truss::dflash2 {

struct Cand { float v; int id; };   // a candidate token and its logit

class BlockDrafter : public engine::Drafter, public engine::Stateful {
public:
    BlockDrafter(engine::Stage & st, Target & target, const Config & c, const Weights & w);
    ~BlockDrafter() override;

    static void add_tensors(engine::Stage & st, const Weights & w) { dflash2::Drafter::add_tensors(st, w); }
    static size_t scratch_bytes(int T);

    // StageModel calls this after the residual of layer `l` is final; the tap is the input to layer l+1.
    void capture(engine::Stage & st, int l, const float * res, int T);
    bool is_tap_after(int l) const;

    // engine::Drafter
    void on_commit(engine::Stage & st, const engine::Chunk & c) override;
    void on_accept(engine::Stage & st, int slot, int n, const engine::Window & w) override;
    const float * draft_confidence(int * n) const override { *n = (int) conf_.size(); return conf_.data(); }
    int draft(engine::Stage & st, int slot, int32_t next, int pos, int n, int32_t * out, const Sampling & s,
              int rope_delta = 0) override;
    engine::Stateful * state() override { return this; }

    // engine::Stateful
    void alloc_slots(engine::Stage & st, int n_slots, int seq_ctx, int spec_rows) override;
    void reset(engine::Stage &, int slot) override;
    void ck_buffers(int slot, std::vector<std::pair<float *, size_t>> & out) override;
    void ck_save(int slot, std::vector<int32_t> & host) override;
    void ck_load(int slot, const std::vector<int32_t> & host, size_t & at) override;

private:
    struct Slot {
        int len = 0;   // committed positions in the drafter's K/V cache
    };
    half * k_cache(int slot, int l) const;
    half * v_cache(int slot, int l) const;
    void encode(engine::Stage & st, int slot, int pos0, int T, int tap_row0 = 0);
    void run_block(engine::Stage & st, int slot, int pos, const int32_t * ids, int B);
    int selector(int B, int anchor, int32_t * out, int n, float min_p);

    engine::Stage & st_;
    Target & target_;
    const Config & c_;
    const Weights & w_;
    std::vector<std::unique_ptr<blocks::RmsNorm>> attn_norm_, ffn_norm_;
    std::unique_ptr<blocks::RmsNorm> out_norm_, enc_norm_;
    std::vector<std::unique_ptr<blocks::DenseFfn>> dense_;

    std::vector<Slot> s_;
    int n_slots_ = 0;
    std::vector<int> cap_;        // [layer] K/V rows of a slot: a ring of window + block, or the context + block
    std::vector<size_t> kv_at_;   // [layer] first row of the layer's caches; the last entry: rows of one slot
    int tap_rows_ = 0;       // rows of the largest pass (prompt chunk or verify window)
    half * kv_ = nullptr;   // [2][n_slots][kv_at_.back()][kv_dim]: K then V
    float * taps_ = nullptr;   // [n_tap][tap_rows][d_model], the current pass only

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
    half * q16_ = nullptr, * attn16_ = nullptr;   // [B][q_dim]
    std::vector<attn::GatedGqaShape> att_;   // [layer] every row sees the window before it and the whole block
    bool wide_att_ = false;       // H / HKV does not divide 128 (Nano: 3): wide_block_attention instead
    char * att_ws_ = nullptr;
    size_t att_ws_bytes_ = 0;
    float * proj_ = nullptr, * conv_out_ = nullptr;   // [B][d]
    float * logits_ = nullptr;    // [B][n_vocab]
    half * normed16_ = nullptr;   // [B][d]
    float * gate_ = nullptr;      // [B][rank]
    Cand * top_ = nullptr, * top_h_ = nullptr;   // [B][n_chunks][top_k]: each vocabulary chunk's best logits
    int n_chunks_ = 0;
    float * gate_h_ = nullptr;
    int32_t * ids_h_ = nullptr;
    std::vector<uint8_t> prev_rows_, next_rows_;   // the selector tables, as stored
    float min_p_ = 0.f;
    std::vector<float> conf_;   // the last block: each draft's probability among its position's top-K candidates
};

}  // namespace truss::dflash2

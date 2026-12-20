// NemoChonk's MTP draft block as an engine::Drafter on the last stage (docs/reference/model-nemochonk.md "Drafter").
//
//   x = proj [RMSNorm_e(embed(token p + 1)) | RMSNorm_h(h_p)],  h_p = the trunk's normed output at position p
//   x += attention(RMSNorm(x));  x += MoE(routing rows: RMSNorm of x before the attention, shared expert: RMSNorm(x))
//   h' = RMSNorm_out(x);  logits = the trunk's head(h');  the next draft takes h' for h
//
// One block without positions: the attention caches are all that later rows need, and they depend on the block's input
// only. So a committed row stores its K / V / index key (no attention, no experts), and just the drafts run the block.
// Cache row p belongs to the token at p + 1; a draft's rows are overwritten by the next commit, so nothing is undone.
// Chain and cache rule as in Basalt's mistral5 session_mtp.cpp and exllamav3's nemochonk_mtp.py.
#pragma once
#include "engine/model.h"
#include "model/nemochonk/model.h"

#include <memory>
#include <vector>

namespace truss::nemochonk {

class MtpDrafter : public engine::Drafter, public engine::Stateful {
public:
    MtpDrafter(engine::Stage & st, const Family & fam, const blocks::LatentMoeDims & moe);
    ~MtpDrafter() override;
    static void add_tensors(blocks::Linear & lin, const MtpWeights & m);
    static size_t scratch_bytes(const Config & c, const blocks::LatentMoeDims & moe, int n_ctx);
    void bind_experts(engine::Stage & st);

    void on_commit(engine::Stage & st, const engine::Chunk & c) override;
    void on_accept(engine::Stage & st, int slot, int n, const engine::Window & w) override;
    int draft(engine::Stage & st, int slot, int32_t next, int pos, int n, int32_t * out, const Sampling & s,
              int rope_delta = 0) override;
    engine::Stateful * state() override { return this; }

    void alloc_slots(engine::Stage & st, int n_slots, int seq_ctx, int spec_rows) override;
    void reset(engine::Stage & st, int slot) override;
    void ck_buffers(int slot, std::vector<std::pair<float *, size_t>> & out) override;
    void ck_save(int slot, std::vector<int32_t> & host) override { host.push_back(s_[slot].ready); }
    void ck_load(int slot, const std::vector<int32_t> & host, size_t & at) override { s_[slot].ready = host[at++] != 0; }
    void positional(std::vector<Positional> & out) const override { attn_->positional(out); }

private:
    static constexpr int ROWS = 256;   // rows of one commit piece
    struct Slot {
        float * h = nullptr;   // [d] the trunk's normed output at the last committed position
        bool ready = false;
    };
    // the block's input: x [T][d] from the tokens ids and the hidden rows h [T][d]
    void input(engine::Stage & st, const int * ids, const float * h, int T, float * x);
    void commit(engine::Stage & st, int slot, const int32_t * tokens, const float * res, int pos0, int T);
    void step(engine::Stage & st, int slot, const int * id, int row);   // one draft: chain_ -> chain_, logits_

    const Config & c_;
    const Weights & w_;
    const MtpWeights & m_;
    const blocks::LatentMoeDims moe_dims_;
    const float min_p_;
    std::unique_ptr<blocks::AttnSharedKv> attn_;
    std::unique_ptr<blocks::LatentMoe> moe_;
    std::vector<Slot> s_;
    float * chain_ = nullptr, * logits_ = nullptr, * prob_ = nullptr;   // [d], [n_vocab], [MAX_ROWS]
    int * ids_ = nullptr;                                               // [MAX_ROWS + 1]: the chain's tokens
    int32_t * ids_host_ = nullptr;                                      // pinned, as ids_
    float * prob_host_ = nullptr;                                       // pinned, as prob_
};

}  // namespace truss::nemochonk

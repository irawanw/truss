// Muse Glimmer 1.5 (text): embed -> embed norm -> 52 x { res += post(attn(norm(res))); res += post(ffn(norm(res))) } ->
// norm -> Q8 head -> scaled tanh softcap. Three sliding-window layers with rope, then one full layer without positions.
// Drafter: the DFlash2 assistant (model/dflash2), which reads the plain embedding rows and the plain head logits (no
// embedding norm, no logit scale, no softcap).
#pragma once
#include "blocks/attn_gated_gqa.h"
#include "blocks/ffn_dense.h"
#include "blocks/norm.h"
#include "engine/model.h"
#include "model/dflash2/block_drafter.h"
#include "model/muse_glimmer/config.h"
#include "model/muse_glimmer/weights.h"

#include <memory>
#include <vector>

namespace truss::muse_glimmer {

class Family : public engine::Family {
public:
    Family(const gguf::File & f, const engine::DrafterFiles & d);
    std::unique_ptr<engine::StageModel> stage(int lb, int le, int n_ctx) const override;
    int n_layer() const override { return c_.n_layer; }
    int n_vocab() const override { return c_.n_vocab; }
    int res_width() const override { return c_.d_model; }
    const Config & config() const { return c_; }
    const Weights & weights() const { return w_; }
    int max_spec_rows() const override { return 16; }   // the drafter's block; every decode kernel takes 16 rows
    bool has_drafter() const override { return drafter_ != nullptr; }
    // ms, 4.0 bpw on a 3090 at 275 W: the kernels read the weights once per pass and pay for each 8 rows
    float round_cost(int rows) const override { return 33.75f + 0.66f * rows + (rows > 8 ? 8.9f : 0.f); }
    const dflash2::DrafterPack * drafter_pack() const { return drafter_.get(); }   // null without a drafter

private:
    Config c_;
    Weights w_;
    std::unique_ptr<dflash2::DrafterPack> drafter_;
};

class StageModel : public engine::StageModel, public dflash2::Target {
public:
    StageModel(const Family & fam, int lb, int le, int n_ctx)
        : c_(fam.config()), w_(fam.weights()), pack_(fam.drafter_pack()), lb_(lb), le_(le), n_ctx_(n_ctx)
    {
    }
    void add_tensors(engine::Stage & st) override;
    const gguf::Tensor * host_rows() const override { return lb_ == 0 ? w_.token_embd : nullptr; }
    std::vector<const gguf::Tensor *> no_w16() const override { return { w_.token_embd, w_.output }; }
    size_t scratch_bytes(int T, bool decode) const override;
    void build(engine::Stage & st) override;
    void embed(engine::Stage & st, const engine::Chunk & c, float * res) override;
    void layers(engine::Stage & st, const engine::Chunk & c, float * res, const engine::LayerHook & hook) override;
    void head(engine::Stage & st, const float * rows, int n, float * logits, bool draft) override;
    std::vector<engine::Stateful *> states() override;
    engine::Drafter * drafter() override { return dflash_.get(); }
    // dflash2::Target
    void embed_ids(engine::Stage & st, const int32_t * ids, int T, float * out) override;
    void head_raw(engine::Stage & st, const half * rows16, int n, float * logits) override;

private:
    struct Block {
        blocks::RmsNorm attn_norm, attn_post, ffn_norm, ffn_post;
        blocks::AttnGatedGqa attn;
        blocks::DenseFfn ffn;
    };
    attn::GatedGqaShape shape(bool local) const;
    const Config & c_;
    const Weights & w_;
    const dflash2::DrafterPack * const pack_;
    const int lb_, le_, n_ctx_;
    std::vector<std::unique_ptr<Block>> blocks_;   // [l - lb]
    std::unique_ptr<blocks::RmsNorm> embd_norm_, final_norm_;
    std::unique_ptr<dflash2::BlockDrafter> dflash_;     // null without a drafter
    half * head_w16_ = nullptr;                    // the head's dequantized tile (prompt path)
};

}  // namespace truss::muse_glimmer

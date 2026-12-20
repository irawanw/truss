// NemoChonk Nano as an engine family: 40 blocks on a residual of three parallel streams (kernels/wide).
//
// Per block: the mixer (gated delta product, or indexed shared-KV attention) reads the streams through its own factors
// and norm, and its output is written back to every stream; then the FFN the same way. Of 40 blocks 4 have a dense FFN,
// 28 a latent MoE, 8 none. A MoE block's routing rows read the streams as they were before its mixer.
// Embedding rows start all three streams; the head reads them through one more set of factors.
#pragma once
#include "model/dflash2/block_drafter.h"
#include "blocks/attn_shared_kv.h"
#include "blocks/ffn_relu2.h"
#include "blocks/gdp.h"
#include "blocks/moe_latent.h"
#include "engine/model.h"
#include "kernels/moe/moe_weights.cuh"
#include "kernels/wide/wide_residual.cuh"
#include "model/nemochonk/config.h"
#include "model/nemochonk/weights.h"

#include <memory>
#include <vector>

namespace truss::nemochonk {

using MoeShape = moe::Latent768;

class Family : public engine::Family {
public:
    Family(const gguf::File & f, const engine::DrafterFiles & d);
    std::unique_ptr<engine::StageModel> stage(int lb, int le, int n_ctx) const override;
    int n_layer() const override { return c_.n_layer; }
    int n_vocab() const override { return c_.n_vocab; }
    int n_expert() const override { return c_.n_expert; }
    int res_width() const override { return wide::STREAMS * c_.d_model; }
    bool has_drafter() const override { return mtp_ || dflash2_; }
    bool mtp() const { return mtp_; }
    const dflash2::DrafterPack * dflash2_pack() const { return dflash2_.get(); }   // null without one
    float draft_min_p() const { return min_p_; }
    const Config & config() const { return c_; }
    const Weights & weights() const { return w_; }

private:
    Config c_;
    Weights w_;
    const bool mtp_;      // the pack's own draft block runs (asked for by naming the pack as the drafter file)
    std::unique_ptr<dflash2::DrafterPack> dflash2_;   // any other drafter file
    const float min_p_;
};

class MtpDrafter;

class StageModel : public engine::StageModel, public dflash2::Target {
public:
    StageModel(const Family & fam, int lb, int le, int n_ctx);
    ~StageModel() override;
    void add_tensors(engine::Stage & st) override;
    const gguf::Tensor * host_rows() const override { return lb_ == 0 || mtp_ ? w_.token_embd : nullptr; }
    std::vector<const gguf::Tensor *> no_w16() const override { return { w_.token_embd }; }
    std::vector<runtime::MoeLayer> moe_layers() const override;
    runtime::MoeKernels moe_kernels() const override { return runtime::MoeKernels::of<MoeShape>(); }
    size_t scratch_bytes(int T, bool decode) const override;
    void build(engine::Stage & st) override;
    void bind_experts(engine::Stage & st) override;
    void embed(engine::Stage & st, const engine::Chunk & c, float * res) override;
    void layers(engine::Stage & st, const engine::Chunk & c, float * res, const engine::LayerHook & hook) override;
    void head(engine::Stage & st, const float * rows, int n, float * logits, bool draft) override;
    engine::Drafter * drafter() override;
    // dflash2::Target
    void embed_ids(engine::Stage & st, const int32_t * ids, int T, float * out) override;
    void head_raw(engine::Stage & st, const half * rows16, int n, float * logits) override;
    std::vector<engine::Stateful *> states() override;

private:
    struct Block {   // exactly one mixer, at most one FFN
        std::unique_ptr<blocks::Gdp> gdp;
        std::unique_ptr<blocks::AttnSharedKv> attn;
        std::unique_ptr<blocks::Relu2Ffn> dense;
        std::unique_ptr<blocks::LatentMoe> moe;
    };
    gdp::Dims gdp_dims() const { return { c_.gdp_heads, c_.gdp_steps, c_.gdp_conv }; }
    blocks::LatentMoeDims moe_dims() const;
    const Family & fam_;
    const Config & c_;
    const Weights & w_;
    const int lb_, le_, n_ctx_;
    const bool mtp_;              // this stage holds the draft block
    std::vector<Block> blocks_;   // [l - lb]
    std::unique_ptr<MtpDrafter> drafter_;
    const dflash2::DrafterPack * const pack_;
    std::unique_ptr<dflash2::BlockDrafter> dflash2_;
};

}  // namespace truss::nemochonk

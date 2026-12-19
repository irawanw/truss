// dense_hybrid as an engine family: the composition of its blocks (docs/reference/model-dense-hybrid.md).
//
// Per layer: res += mixer(op_norm(res)) with mixer = Gdn or AttnDense, then res += ffn(post_attention_norm(res)) with
// a dense SwiGLU FFN. Embedding rows in, final norm + untied output head out. Dense matrices are trellis-coded
// (blocks::Linear's window GEMV), the norms and the SSM's small tensors fp32, and the two global tables - the
// embedding and the head - are decoded to the engine's Q8 storage at load (globals.cuh).
#pragma once
#include "blocks/ffn_dense.h"
#include "blocks/gdn.h"
#include "blocks/norm.h"
#include "engine/model.h"
#include "model/dense_hybrid/attn.h"
#include "model/dense_hybrid/config.h"
#include "model/dense_hybrid/globals.cuh"
#include "model/dense_hybrid/mtp.h"
#include "model/dense_hybrid/weights.h"
#include "model/dflash2/config.h"
#include "model/dflash2/block_drafter.h"
#include "model/dflash2/weights.h"

#include <memory>
#include <vector>

namespace truss::dense_hybrid {

class Family : public engine::Family {
public:
    Family(const gguf::File & f, const engine::DrafterFiles & d);
    int n_layer() const override { return c_.n_layer; }
    int n_vocab() const override { return c_.n_vocab; }
    int res_width() const override { return c_.d_model; }
    bool has_drafter() const override { return drafter_ != nullptr || mw_ != nullptr; }
    std::unique_ptr<engine::StageModel> stage(int lb, int le, int n_ctx) const override;
    const Config & config() const { return c_; }
    const Weights & weights() const { return w_; }
    const dflash2::DrafterPack * drafter_pack() const { return drafter_.get(); }   // null without a drafter
    const MtpWeights * mtp_weights() const { return mw_.get(); }

private:
    Config c_;
    Weights w_;
    std::unique_ptr<dflash2::DrafterPack> drafter_;   // the DFlash2 drafter's own GGUF, when one is loaded
    std::unique_ptr<gguf::File> mtp_file_;
    std::unique_ptr<MtpWeights> mw_;   // the MTP head's own GGUF (mtp.* tensors), when that is the drafter
};

class StageModel : public engine::StageModel, public dflash2::Target {
public:
    StageModel(const Family & fam, int lb, int le, int n_ctx);
    ~StageModel() override;
    void add_tensors(engine::Stage & st) override;
    size_t scratch_bytes(int T, bool decode) const override;
    void build(engine::Stage & st) override;
    void embed(engine::Stage & st, const engine::Chunk & c, float * res) override;
    void layers(engine::Stage & st, const engine::Chunk & c, float * res, const engine::LayerHook & hook) override;
    void head(engine::Stage & st, const float * rows, int n, float * logits, bool draft) override;
    engine::Drafter * drafter() override { return dflash_ ? static_cast<engine::Drafter *>(dflash_.get()) : mtp_.get(); }
    std::vector<engine::Stateful *> states() override;

    // dflash2::Target: the drafter shares this family's embedding table and lm head
    void embed_ids(engine::Stage & st, const int32_t * ids, int T, float * out) override;
    void head_raw(engine::Stage & st, const half * rows16, int n, float * logits) override;

private:
    const Config & c_;
    const Weights & w_;
    const int lb_, le_, n_ctx_;
    const dflash2::DrafterPack * pack_ = nullptr;   // the DFlash2 drafter, when one is loaded
    const MtpWeights * mw_ = nullptr;        // the MTP head's, when that is the drafter
    std::vector<std::unique_ptr<blocks::RmsNorm>> op_norm_, post_norm_;   // [l - lb]
    std::vector<std::unique_ptr<blocks::Gdn>> gdn_;                       // [l - lb] (null on attention layers)
    std::vector<std::unique_ptr<AttnPaw>> attn_;                          // [l - lb] (null on GDN layers)
    std::vector<std::unique_ptr<blocks::DenseFfn>> dense_;                // [l - lb]
    std::unique_ptr<blocks::RmsNorm> final_norm_;
    Q8Table embd_, out_;             // the embedding and the head, decoded to Q8 at build (globals.cuh)
    half * head_w16_ = nullptr;      // the head's prompt-path dequantized tile (blocks::Head's own w16 is Linear's)
    engine::Family::StageHook stage_hook_;   // empty unless a bench asked for the mixer intermediates
    std::unique_ptr<dflash2::BlockDrafter> dflash_;   // null unless the family loaded a DFlash2 drafter
    std::unique_ptr<MtpDrafter> mtp_;            // the MTP head, when that is the drafter
};

}  // namespace truss::dense_hybrid

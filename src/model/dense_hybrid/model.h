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
#include "model/dense_hybrid/weights.h"

#include <memory>
#include <vector>

namespace truss::dense_hybrid {

class Family : public engine::Family {
public:
    Family(const gguf::File & f, const engine::DrafterFiles & d);
    int n_layer() const override { return c_.n_layer; }
    int n_vocab() const override { return c_.n_vocab; }
    int res_width() const override { return c_.d_model; }
    std::unique_ptr<engine::StageModel> stage(int lb, int le, int n_ctx) const override;
    const Config & config() const { return c_; }
    const Weights & weights() const { return w_; }

private:
    Config c_;
    Weights w_;
};

class StageModel : public engine::StageModel {
public:
    // output rows per tile of the head's prompt path (its dequantized fp16 tile, plus the n x tile fp32 part in the
    // scratch: sized in scratch_bytes, so a constant, not something build() works out)
    static constexpr int kHeadTile = 4096;
    StageModel(const Family & fam, int lb, int le, int n_ctx);
    ~StageModel() override;
    void add_tensors(engine::Stage & st) override;
    size_t scratch_bytes(int T, bool decode) const override;
    void build(engine::Stage & st) override;
    void embed(engine::Stage & st, const engine::Chunk & c, float * res) override;
    void layers(engine::Stage & st, const engine::Chunk & c, float * res, const engine::LayerHook & hook) override;
    void head(engine::Stage & st, const float * rows, int n, float * logits, bool draft) override;
    std::vector<engine::Stateful *> states() override;

private:
    const Config & c_;
    const Weights & w_;
    const int lb_, le_, n_ctx_;
    std::vector<std::unique_ptr<blocks::RmsNorm>> op_norm_, post_norm_;   // [l - lb]
    std::vector<std::unique_ptr<blocks::Gdn>> gdn_;                       // [l - lb] (null on attention layers)
    std::vector<std::unique_ptr<AttnPaw>> attn_;                          // [l - lb] (null on GDN layers)
    std::vector<std::unique_ptr<blocks::DenseFfn>> dense_;                // [l - lb]
    std::unique_ptr<blocks::RmsNorm> final_norm_;
    Q8Table embd_, out_;             // the embedding and the head, decoded to Q8 at build (globals.cuh)
    half * head_w16_ = nullptr;      // the head's prompt-path dequantized tile (blocks::Head's own w16 is Linear's)
    engine::Family::StageHook stage_hook_;   // empty unless a bench asked for the mixer intermediates
};

}  // namespace truss::dense_hybrid

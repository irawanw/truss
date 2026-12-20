#include "model/nemochonk/model.h"

#include "engine/stage.h"
#include "kernels/dense/q8_gemm.cuh"
#include "model/nemochonk/mtp.h"

#include <algorithm>
#include <filesystem>

namespace truss::nemochonk {

using engine::require;

Family::Family(const gguf::File & f, const engine::DrafterFiles & d)
    : c_(Config::from_gguf(f)), w_(bind(f, c_)),
      mtp_(!d.path.empty() && std::filesystem::equivalent(d.path, f.shard_paths().at(0))), min_p_(d.min_p)
{
    using S = attn::SharedKv;
    require(!mtp_ || c_.n_mtp == 1, "nemochonk: this file holds no draft block");
    if (!d.path.empty() && !mtp_) dflash2_ = dflash2::open_pack(gguf::File::open(d.path), c_.n_vocab, c_.d_model, c_.n_layer);
    require(d.vocab.empty(), "nemochonk: no draft vocabulary");
    require(c_.streams == wide::STREAMS, "nemochonk: the residual must have 3 streams");
    require(c_.gdp_key == gdp::DK && c_.gdp_value == gdp::DV, "nemochonk: gated delta product heads must be 128 x 64");
    require(c_.n_head == S::HEADS && c_.n_head_kv == 1 && c_.head_dim == S::D && c_.index_heads == S::IH &&
                c_.index_dim == S::ID, "nemochonk: attention shape differs from attn::SharedKv");
    require(c_.latent == MoeShape::D_MODEL && c_.d_ff_exp == MoeShape::D_FF && c_.n_expert_used == MoeShape::TOPK &&
                c_.relu_clamp == MoeShape::RELU_CLAMP, "nemochonk: routed-expert shape differs from moe::Latent768");
}

std::unique_ptr<engine::StageModel> Family::stage(int lb, int le, int n_ctx) const
{
    return std::make_unique<StageModel>(*this, lb, le, n_ctx);
}

StageModel::StageModel(const Family & fam, int lb, int le, int n_ctx)
    : fam_(fam), c_(fam.config()), w_(fam.weights()), lb_(lb), le_(le), n_ctx_(n_ctx),
      mtp_(fam.mtp() && le == c_.n_layer), pack_(fam.dflash2_pack())
{
}

StageModel::~StageModel() = default;

engine::Drafter * StageModel::drafter()
{
    if (dflash2_) return dflash2_.get();
    return drafter_.get();
}

void StageModel::embed_ids(engine::Stage & st, const int32_t * ids, int T, float * out)
{
    dense::q8_rows(st.lin().q8(w_.token_embd), ids, T, out, st.gpu().s);
}

void StageModel::head_raw(engine::Stage & st, const half * rows16, int n, float * logits)
{
    st.lin().lin(w_.output, rows16, n, logits);
}

blocks::LatentMoeDims StageModel::moe_dims() const
{
    return { c_.d_model, c_.latent, c_.n_expert, c_.n_expert_used, c_.d_ff_exp, c_.route_scale, c_.relu_clamp, c_.rms_eps };
}

void StageModel::add_tensors(engine::Stage & st)
{
    blocks::Linear & lin = st.lin();
    if (lb_ == 0 || mtp_) lin.add(w_.token_embd);
    if (mtp_) MtpDrafter::add_tensors(lin, w_.mtp);
    if (pack_) dflash2::BlockDrafter::add_tensors(st, pack_->weights);
    if (le_ == c_.n_layer) lin.add(w_.output), lin.add(w_.final_norm), lin.add(w_.final_res);
    for (int l = lb_; l < le_; ++l) {
        const Layer & L = w_.layers[l];
        for (blocks::T t : { L.attn_norm, L.attn_res, L.ffn_norm, L.ffn_res, L.moe_norm, L.moe_res }) lin.add(t);
        if (c_.blocks[l].mixer == Mixer::Gdp) blocks::Gdp::add_tensors(lin, L.gdp);
        else blocks::AttnSharedKv::add_tensors(lin, L.attn);
        if (c_.blocks[l].ffn == Ffn::Dense) blocks::Relu2Ffn::add_tensors(lin, L.dense);
        if (c_.blocks[l].ffn == Ffn::Moe) blocks::LatentMoe::add_tensors(lin, L.moe);
    }
}

std::vector<runtime::MoeLayer> StageModel::moe_layers() const
{
    std::vector<runtime::MoeLayer> out;
    for (int l = lb_; l < le_; ++l)
        if (c_.blocks[l].ffn == Ffn::Moe) {
            const blocks::LatentMoeWeights & m = w_.layers[l].moe;
            out.push_back({ { &m.exp_up, nullptr, &m.exp_down }, l, true, false, true });
        }
    if (mtp_) {   // the draft block's experts: the last store layer
        const blocks::LatentMoeWeights & m = w_.mtp.block.moe;
        out.push_back({ { &m.exp_up, nullptr, &m.exp_down }, c_.n_layer, false, false, false });
    }
    return out;
}

size_t StageModel::scratch_bytes(int T, bool) const
{
    const size_t d = c_.d_model;
    const size_t rows = d * (4 + 4 + 2 + 4 + 2);   // a sub-block's output, the mixer's and the router's input rows
    const size_t mixer = std::max(blocks::Gdp::scratch_per_row(gdp_dims()), blocks::AttnSharedKv::scratch_per_row(c_.d_model));
    const size_t ffn = std::max(blocks::Relu2Ffn::scratch_per_row(c_.d_ff), moe_dims().scratch_per_row());
    const size_t trunk = (size_t) T * (rows + std::max(mixer, ffn)) +
                         blocks::AttnSharedKv::scratch_fixed(T, n_ctx_, c_.index_top_k) + (32ull << 20);
    if (pack_) return trunk + dflash2::BlockDrafter::scratch_bytes(T);
    return mtp_ ? std::max(trunk, MtpDrafter::scratch_bytes(c_, moe_dims(), n_ctx_)) : trunk;
}

void StageModel::build(engine::Stage & st)
{
    blocks::Linear & lin = st.lin();
    blocks_.resize(le_ - lb_);
    for (int l = lb_; l < le_; ++l) {
        const Layer & L = w_.layers[l];
        Block & b = blocks_[l - lb_];
        if (c_.blocks[l].mixer == Mixer::Gdp)
            b.gdp = std::make_unique<blocks::Gdp>(lin, L.gdp, gdp_dims(), c_.d_model, c_.rms_eps);
        else b.attn = std::make_unique<blocks::AttnSharedKv>(lin, L.attn, c_.d_model, c_.index_top_k, c_.index_eps);
        if (c_.blocks[l].ffn == Ffn::Dense) b.dense = std::make_unique<blocks::Relu2Ffn>(lin, L.dense, c_.d_ff, c_.relu_clamp);
    }
    if (mtp_) drafter_ = std::make_unique<MtpDrafter>(st, fam_, moe_dims());
    if (pack_) {
        require(lb_ == 0 && le_ == c_.n_layer, "nemochonk: the DFlash2 drafter needs every tapped layer on one stage");
        lin.set_a16_rows(dense::GEMV_ROWS_A16);   // its block is 16 rows
        dflash2_ = std::make_unique<dflash2::BlockDrafter>(st, *this, pack_->config, pack_->weights);
    }
}

void StageModel::bind_experts(engine::Stage & st)
{
    int sl = 0;
    for (int l = lb_; l < le_; ++l)
        if (c_.blocks[l].ffn == Ffn::Moe)
            blocks_[l - lb_].moe = std::make_unique<blocks::LatentMoe>(st.lin(), *st.moe(), sl++, w_.layers[l].moe, moe_dims());
    if (drafter_) drafter_->bind_experts(st);
}

void StageModel::embed(engine::Stage & st, const engine::Chunk & c, float * res)
{
    engine::Gpu & g = st.gpu();
    require(!c.x.img, "nemochonk: image input is not implemented");
    Scratch & sc = *g.sc;
    const size_t m = sc.mark();
    int * ids = sc.alloc<int>(c.T);
    float * rows = sc.alloc((size_t) c.T * c_.d_model);
    TRUSS_CUDA(cudaMemcpyAsync(ids, c.tokens, (size_t) c.T * 4, cudaMemcpyHostToDevice, g.s));
    dense::q8_rows(st.lin().q8(w_.token_embd), ids, c.T, rows, g.s);
    wide::init(rows, c.T, c_.d_model, res, g.s);
    sc.release(m);
}

void StageModel::layers(engine::Stage & st, const engine::Chunk & c, float * res, const engine::LayerHook & hook)
{
    require(!c.row_slot, "nemochonk: cross-slot passes (TRUSS_XSLOT) are not implemented");
    engine::Gpu & g = st.gpu();
    blocks::Linear & lin = st.lin();
    Scratch & sc = *g.sc;
    const int T = c.T, d = c_.d_model;
    const size_t n = (size_t) T * d;
    float * u = sc.alloc(n), * x = sc.alloc(n), * r = sc.alloc(n);
    half * x16 = sc.alloc<half>(n), * r16 = sc.alloc<half>(n);
    wide::Write pend;   // a sub-block's output waits for the read that follows it
    for (int l = lb_; l < le_; ++l) {
        const Layer & L = w_.layers[l];
        Block & b = blocks_[l - lb_];
        const wide::Read route = b.moe ? wide::Read{ lin.f32(L.moe_res), lin.f32(L.moe_norm), r, r16 } : wide::Read{};
        st.prof().record(l, 0, g.s);
        wide::step(res, T, d, pend, { lin.f32(L.attn_res), lin.f32(L.attn_norm), x, x16 }, route, c_.rms_eps, g.s);
        st.prof().record(l, 1, g.s);
        if (dflash2_ && l > lb_) dflash2_->capture(st, l - 1, x, T);   // a tap is the next layer's normed input
        if (b.gdp) b.gdp->forward(g, c.slot, x, x16, T, u, c.tentative);
        else b.attn->forward(g, c.slot, x, x16, c.pos0, T, u);
        pend = { u, lin.f32(L.attn_res) };
        st.prof().record(l, 2, g.s);
        if (b.dense || b.moe) {
            wide::step(res, T, d, pend, { lin.f32(L.ffn_res), lin.f32(L.ffn_norm), nullptr, x16 }, {}, c_.rms_eps, g.s);
            if (b.dense) b.dense->forward(g, x16, T, u);
            else b.moe->forward(g, r, r16, x16, T, u, c.stream, st.moe_ws(), st.moe_rows());
            pend = { u, lin.f32(L.ffn_res) };
        }
        if (hook || l + 1 == le_) wide::step(res, T, d, pend, {}, {}, c_.rms_eps, g.s), pend = {};
        if (dflash2_ && dflash2_->is_tap_after(l) && l + 1 == le_) {   // the last layer's: the normed output
            wide::step(res, T, d, {}, { lin.f32(w_.final_res), lin.f32(w_.final_norm), x, nullptr }, {}, c_.rms_eps, g.s);
            dflash2_->capture(st, l, x, T);
        }
        st.prof().record(l, 6, g.s);
        if (hook) {
            g.sync();
            hook(l, res, T);
        }
    }
}

void StageModel::head(engine::Stage & st, const float * rows, int n, float * logits, bool draft)
{
    require(!draft, "nemochonk: no draft vocabulary");
    engine::Gpu & g = st.gpu();
    blocks::Linear & lin = st.lin();
    Scratch & sc = *g.sc;
    const size_t m = sc.mark();
    half * x16 = sc.alloc<half>((size_t) n * c_.d_model);
    wide::step(const_cast<float *>(rows), n, c_.d_model, {}, { lin.f32(w_.final_res), lin.f32(w_.final_norm), nullptr, x16 }, {},
               c_.rms_eps, g.s);   // no write: the rows stay as they are
    lin.lin(w_.output, x16, n, logits);
    sc.release(m);
}

std::vector<engine::Stateful *> StageModel::states()
{
    std::vector<engine::Stateful *> out;
    for (Block & b : blocks_) out.push_back(b.gdp ? static_cast<engine::Stateful *>(b.gdp.get()) : b.attn.get());
    return out;
}

}  // namespace truss::nemochonk

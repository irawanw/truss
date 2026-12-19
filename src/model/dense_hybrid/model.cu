#include "model/dense_hybrid/model.h"

#include "blocks/q8_head.h"
#include "engine/stage.h"
#include "kernels/dense/q8_gemm.cuh"
#include "kernels/ffn/ffn_ops.cuh"

#include <algorithm>

namespace truss::dense_hybrid {

using engine::require;

Family::Family(const gguf::File & f, const engine::DrafterFiles & d) : c_(Config::from_gguf(f)), w_(bind(f, c_))
{
    if (!d.path.empty()) {
        require(d.vocab.empty(), "dense_hybrid: a drafter uses the target's full vocabulary");
        auto file = gguf::File::open(d.path);
        if (file->find("mtp.fc.weight")) {   // the MTP head's own file (the X3.1 target dropped mtp.*)
            mtp_file_ = std::move(file);
            mw_ = std::make_unique<MtpWeights>(bind_mtp(*mtp_file_, c_));
        } else {
            drafter_ = dflash2::open_pack(std::move(file), c_.n_vocab, c_.d_model, c_.n_layer);
        }
    }
    require(c_.n_head == dsa::PawDense::H && c_.n_head_kv == dsa::PawDense::HKV && c_.head_dim == dsa::PawDense::D &&
                c_.rope_dims == dsa::PawDense::ROPE_DIMS,
            "dense_hybrid: the attention shape is H=" + std::to_string(c_.n_head) +
                " HKV=" + std::to_string(c_.n_head_kv) + " D=" + std::to_string(c_.head_dim) +
                " rope_dims=" + std::to_string(c_.rope_dims) +
                "; this build instantiates the kernels for dsa::PawDense (H=" + std::to_string(dsa::PawDense::H) +
                " HKV=" + std::to_string(dsa::PawDense::HKV) + " D=" + std::to_string(dsa::PawDense::D) +
                " rope_dims=" + std::to_string(dsa::PawDense::ROPE_DIMS) +
                ") - add a shape and its kernel instantiations (docs/reference/model-dense-hybrid.md)");
}

std::unique_ptr<engine::StageModel> Family::stage(int lb, int le, int n_ctx) const
{
    return std::make_unique<StageModel>(*this, lb, le, n_ctx);
}

StageModel::StageModel(const Family & fam, int lb, int le, int n_ctx)
    : c_(fam.config()), w_(fam.weights()), lb_(lb), le_(le), n_ctx_(n_ctx), pack_(fam.drafter_pack()),
      mw_(fam.mtp_weights()), stage_hook_(fam.stage_hook())
{
}

StageModel::~StageModel()
{
    embd_.clear();
    out_.clear();
}

void StageModel::add_tensors(engine::Stage & st)
{
    blocks::Linear & lin = st.lin();
    // the embedding and the head are not Linear tensors (globals.cuh): they are decoded to Q8 in build()
    if (le_ == c_.n_layer) lin.add(w_.final_norm);
    for (int l = lb_; l < le_; ++l) {
        const Layer & L = w_.layers[l];
        lin.add(L.op_norm), lin.add(L.post_norm);
        if (c_.is_attn(l)) AttnPaw::add_tensors(lin, L.attn);
        else blocks::Gdn::add_tensors(lin, L.gdn);
        blocks::DenseFfn::add_tensors(lin, L.dense);
    }
    if (pack_ && le_ == c_.n_layer) dflash2::BlockDrafter::add_tensors(st, pack_->weights);
    if (mw_ && le_ == c_.n_layer) {
        const MtpWeights & m = *mw_;
        lin.add(m.fc), lin.add(m.pre_emb_norm), lin.add(m.pre_hid_norm), lin.add(m.input_norm);
        lin.add(m.post_norm), lin.add(m.final_norm);
        AttnPaw::add_tensors(lin, m.attn);
        blocks::DenseFfn::add_tensors(lin, m.mlp);
    }
}

size_t StageModel::scratch_bytes(int T, bool) const
{
    const size_t d = c_.d_model;
    const size_t base = d * (4 + 4 + 4 + 2) + 4;   // two op / ffn outputs, normed rows fp32 + fp16
    const size_t per_row = base + std::max({ c_.gdn_dims().scratch_per_row(), AttnPaw::scratch_per_row(),
                                             blocks::DenseFfn::scratch_per_row(c_.d_model, c_.d_ff) });
    const size_t head_part = le_ == c_.n_layer ? (size_t) T * blocks::Q8_HEAD_TILE * 4 : 0;   // the head's prompt tile
    const size_t drafter = pack_ ? dflash2::BlockDrafter::scratch_bytes(T) : 0;
    return (size_t) T * per_row + AttnPaw::scratch_fixed(T) + head_part + drafter + (32ull << 20);   // + slack
}

void StageModel::build(engine::Stage & st)
{
    blocks::Linear & lin = st.lin();
    const blocks::GdnDims gd = c_.gdn_dims();
    const AttnDims ad{ c_.d_model, c_.rope_base, c_.rms_eps };
    for (int l = lb_; l < le_; ++l) {
        const Layer & L = w_.layers[l];
        op_norm_.push_back(std::make_unique<blocks::RmsNorm>(lin, L.op_norm, c_.d_model, c_.rms_eps));
        post_norm_.push_back(std::make_unique<blocks::RmsNorm>(lin, L.post_norm, c_.d_model, c_.rms_eps));
        gdn_.push_back(c_.is_attn(l) ? nullptr : std::make_unique<blocks::Gdn>(lin, L.gdn, gd));
        if (gdn_.back() && stage_hook_) {   // a bench is comparing this mixer against another engine's
            const int l0 = l;
            gdn_.back()->set_stage_sink([h = stage_hook_, l0](int st, const void * p, int T, int w, bool f16) {
                h(l0, st, p, T, w, f16);
            });
        }
        attn_.push_back(c_.is_attn(l) ? std::make_unique<AttnPaw>(lin, L.attn, ad) : nullptr);
        dense_.push_back(std::make_unique<blocks::DenseFfn>(lin, L.dense, c_.d_model, c_.d_ff));
    }
    if (lb_ == 0) embd_ = build_q8_table(w_.token_embd, st.gpu().s);
    if (le_ == c_.n_layer) {
        final_norm_ = std::make_unique<blocks::RmsNorm>(lin, w_.final_norm, c_.d_model, c_.rms_eps);
        out_ = build_q8_table(w_.output, st.gpu().s);
        // the head's prompt path dequantizes a tile of the output matrix to fp16 and calls cuBLAS (blocks::Head does
        // the same with Linear's scratch, which is sized for the widest layer matrix, not for a 248320-row head)
        head_w16_ = st.gpu().alloc<half>((size_t) std::min(out_.out, blocks::Q8_HEAD_TILE) * out_.in);
    }
    if (pack_) {
        require(lb_ == 0 && le_ == c_.n_layer,
                "dense_hybrid: a DFlash2 drafter needs the target's 5 tapped layers on one stage (no layer split)");
        dflash_ = std::make_unique<dflash2::BlockDrafter>(st, *this, pack_->config, pack_->weights);
    }
    if (mw_) {
        require(lb_ == 0 && le_ == c_.n_layer,
                "dense_hybrid: the MTP head needs the target's embedding and head on one stage (no layer split)");
        mtp_ = std::make_unique<MtpDrafter>(st, *this, *mw_, c_, w_.final_norm);
    }
}

void StageModel::embed(engine::Stage & st, const engine::Chunk & c, float * res)
{
    engine::Gpu & g = st.gpu();
    require(embd_.q != nullptr, "dense_hybrid: this stage has no token embedding (a split stage reads it in the first)");
    int * ids = g.sc->alloc<int>(c.T);
    TRUSS_CUDA(cudaMemcpyAsync(ids, c.tokens, (size_t) c.T * 4, cudaMemcpyHostToDevice, g.s));
    const dense::Q8Matrix emb{ embd_.q, embd_.d, embd_.in, embd_.out };
    dense::q8_rows(emb, ids, c.T, res, g.s);
}

void StageModel::layers(engine::Stage & st, const engine::Chunk & c, float * res, const engine::LayerHook & hook)
{
    engine::Gpu & g = st.gpu();
    Scratch & sc = *g.sc;
    const int T = c.T, d = c_.d_model;
    // the same shape as lfm2moe's loop: the residual add fused into the next norm (norm::add_rms), outputs
    // alternating between two buffers so a pending one survives the next layer's scratch
    float * outs[2] = { sc.alloc((size_t) T * d), sc.alloc((size_t) T * d) };
    const size_t base = sc.mark();
    const float * pend = nullptr;
    const engine::RowMap rmap{ c.row_slot, c.row_pos, c.row_slot_h, c.row_pos_h, T, st.opts().xslot_mixer };
    const engine::RowMap * rows = c.row_slot ? &rmap : nullptr;
    for (int l = lb_; l < le_; ++l) {
        sc.release(base);
        const int i = l - lb_;
        float * x = sc.alloc((size_t) T * d), * out = outs[i & 1];
        half * x16 = sc.alloc<half>((size_t) T * d);
        st.prof().record(l, 0, g.s);
        op_norm_[i]->forward_add(g, res, pend, T, nullptr, x16);
        st.prof().record(l, 1, g.s);
        if (attn_[i]) attn_[i]->forward(g, c.slot, x16, c.pos0, T, out, rows);
        else gdn_[i]->forward(g, c.slot, x16, T, out, c.tentative, rows);
        st.prof().record(l, 2, g.s);
        post_norm_[i]->forward_add(g, res, out, T, x, x16);
        dense_[i]->forward(g, x16, T, out);
        pend = out;
        const bool tap = dflash_ && dflash_->is_tap_after(l);
        if (hook || tap || l + 1 == le_) ffn::add(res, out, T * d, g.s), pend = nullptr;
        st.prof().record(l, 6, g.s);
        if (tap) dflash_->capture(st, l, res, T);
        if (hook) {
            g.sync();
            hook(l, res, T);
        }
    }
}

void StageModel::head(engine::Stage & st, const float * rows, int n, float * logits, bool draft)
{
    engine::Gpu & g = st.gpu();
    Scratch & sc = *g.sc;
    require(!draft, "dense_hybrid: no draft vocabulary (no drafter for this family yet)");
    require(out_.q != nullptr, "dense_hybrid: this stage has no output head (it is not the last stage)");
    const size_t m = sc.mark();
    half * x16 = sc.alloc<half>((size_t) n * c_.d_model);
    final_norm_->forward(g, rows, n, nullptr, x16);
    const dense::Q8Matrix O{ out_.q, out_.d, out_.in, out_.out };
    blocks::q8_head(g, O, x16, n, dense::GEMV_ROWS, logits, head_w16_);
    sc.release(m);
}

void StageModel::embed_ids(engine::Stage & st, const int32_t * ids, int T, float * out)
{
    engine::Gpu & g = st.gpu();
    require(embd_.q != nullptr, "dense_hybrid: the drafter's stage has no token embedding");
    const dense::Q8Matrix emb{ embd_.q, embd_.d, embd_.in, embd_.out };
    dense::q8_rows(emb, ids, T, out, g.s);
}

void StageModel::head_raw(engine::Stage & st, const half * rows16, int n, float * logits)
{
    require(out_.q != nullptr, "dense_hybrid: the drafter's stage has no output head");
    const dense::Q8Matrix O{ out_.q, out_.d, out_.in, out_.out };
    dense::q8_gemv_a16(O, rows16, n, logits, st.gpu().s);
}

std::vector<engine::Stateful *> StageModel::states()
{
    std::vector<engine::Stateful *> out;
    for (size_t i = 0; i < gdn_.size(); ++i) {
        if (gdn_[i]) out.push_back(gdn_[i].get());
        if (attn_[i]) out.push_back(attn_[i].get());
    }
    if (dflash_) out.push_back(dflash_.get());
    if (mtp_) out.push_back(mtp_.get());
    return out;
}

}  // namespace truss::dense_hybrid

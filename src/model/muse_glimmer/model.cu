#include "model/muse_glimmer/model.h"

#include "blocks/q8_head.h"
#include "engine/stage.h"
#include "kernels/dense/q8_gemm.cuh"
#include "kernels/ffn/ffn_ops.cuh"
#include "kernels/head/softcap.cuh"

#include <algorithm>

namespace truss::muse_glimmer {

using engine::require;

Family::Family(const gguf::File & f, const engine::DrafterFiles & d) : c_(Config::from_gguf(f)), w_(bind(f, c_))
{
    if (d.path.empty()) return;
    require(d.vocab.empty(), "muse_glimmer: the drafter uses the target's full vocabulary");
    drafter_ = dflash2::open_pack(gguf::File::open(d.path), c_.n_vocab, c_.d_model, c_.n_layer);
}

std::unique_ptr<engine::StageModel> Family::stage(int lb, int le, int n_ctx) const
{
    return std::make_unique<StageModel>(*this, lb, le, n_ctx);
}

attn::GatedGqaShape StageModel::shape(bool local) const
{
    return { c_.n_head, c_.n_head_kv, c_.head_dim, c_.rms_eps, c_.qk_scale, local ? c_.rope_base : 0.f,
             local ? c_.window : 0 };
}

void StageModel::add_tensors(engine::Stage & st)
{
    blocks::Linear & lin = st.lin();
    if (lb_ == 0) lin.add(w_.token_embd), lin.add(w_.embd_norm);
    if (le_ == c_.n_layer) lin.add(w_.final_norm), lin.add(w_.output);
    for (int l = lb_; l < le_; ++l) {
        const Layer & L = w_.layers[l];
        for (blocks::T t : { L.attn_norm, L.attn_post, L.ffn_norm, L.ffn_post }) lin.add(t);
        blocks::AttnGatedGqa::add_tensors(lin, L.attn);
        blocks::DenseFfn::add_tensors(lin, L.ffn);
    }
    if (pack_) dflash2::BlockDrafter::add_tensors(st, pack_->weights);
}

size_t StageModel::scratch_bytes(int T, bool) const
{
    const size_t d = c_.d_model;
    const attn::GatedGqaShape full = shape(false);
    const size_t per_row = d * (4 + 4 + 2) + 4 + std::max(blocks::AttnGatedGqa::scratch_per_row(full, c_.d_model),
                                                          blocks::DenseFfn::scratch_per_row(c_.d_model, c_.d_ff));
    const size_t head = le_ == c_.n_layer ? (size_t) T * (blocks::Q8_HEAD_TILE * 4 + d * 2) : 0;
    return (size_t) T * per_row + blocks::AttnGatedGqa::scratch_fixed(full, T, n_ctx_) + head +
           (pack_ ? dflash2::BlockDrafter::scratch_bytes(T) : 0) + (32ull << 20);
}

void StageModel::build(engine::Stage & st)
{
    blocks::Linear & lin = st.lin();
    // int8 prompt GEMMs, +25% prefill for +0.003 KL (4.0 bpw 0.0105 -> 0.0134, 3.5 0.0208 -> 0.0237)
    lin.set_int8_prefill(st.opts().int8_prefill ? 256 : 0);
    const int d = c_.d_model;
    const auto norm = [&](blocks::T w, float eps) { return blocks::RmsNorm(lin, w, d, eps); };
    for (int l = lb_; l < le_; ++l) {
        const Layer & L = w_.layers[l];
        lin.set_int8_wide(L.ffn.down);
        blocks_.emplace_back(new Block{ norm(L.attn_norm, c_.rms_eps), norm(L.attn_post, c_.post_eps),
                                        norm(L.ffn_norm, c_.rms_eps), norm(L.ffn_post, c_.post_eps),
                                        blocks::AttnGatedGqa(lin, L.attn, shape(c_.local[l]), d),
                                        blocks::DenseFfn(lin, L.ffn, d, c_.d_ff) });
    }
    if (lb_ == 0) embd_norm_ = std::make_unique<blocks::RmsNorm>(lin, w_.embd_norm, d, c_.rms_eps);
    if (le_ == c_.n_layer) {
        final_norm_ = std::make_unique<blocks::RmsNorm>(lin, w_.final_norm, d, c_.rms_eps);
        head_w16_ = st.gpu().alloc<half>((size_t) blocks::Q8_HEAD_TILE * d);
    }
    if (pack_) {
        require(lb_ == 0 && le_ == c_.n_layer, "muse_glimmer: the drafter needs every tapped layer on one stage");
        lin.set_a16_rows(dense::GEMV_ROWS_A16);   // the drafter's block is 16 rows; its matrices are the stage's only Q8 ones
        dflash_ = std::make_unique<dflash2::BlockDrafter>(st, *this, pack_->config, pack_->weights);
    }
}

void StageModel::embed(engine::Stage & st, const engine::Chunk & c, float * res)
{
    engine::Gpu & g = st.gpu();
    require(!c.x.img, "muse_glimmer: image input is not implemented");
    Scratch & sc = *g.sc;
    const size_t m = sc.mark();
    int * ids = sc.alloc<int>(c.T);
    float * raw = sc.alloc((size_t) c.T * c_.d_model);
    TRUSS_CUDA(cudaMemcpyAsync(ids, c.tokens, (size_t) c.T * 4, cudaMemcpyHostToDevice, g.s));
    dense::q8_rows(st.lin().q8(w_.token_embd), ids, c.T, raw, g.s);
    embd_norm_->forward(g, raw, c.T, res, nullptr);
    sc.release(m);
}

void StageModel::layers(engine::Stage & st, const engine::Chunk & c, float * res, const engine::LayerHook & hook)
{
    require(!c.row_slot, "muse_glimmer: cross-slot passes (TRUSS_XSLOT) are not implemented");
    engine::Gpu & g = st.gpu();
    Scratch & sc = *g.sc;
    const int T = c.T, d = c_.d_model;
    float * out = sc.alloc((size_t) T * d), * add = sc.alloc((size_t) T * d);   // a mixer's output, then post-normed
    half * x16 = sc.alloc<half>((size_t) T * d);
    const float * pend = nullptr;   // the residual add waits for the next norm, which fuses it
    for (int l = lb_; l < le_; ++l) {
        Block & b = *blocks_[l - lb_];
        st.prof().record(l, 0, g.s);
        b.attn_norm.forward_add(g, res, pend, T, nullptr, x16);
        st.prof().record(l, 1, g.s);
        b.attn.forward(g, c.slot, x16, c.pos0, T, out);
        st.prof().record(l, 2, g.s);
        b.attn_post.forward(g, out, T, add, nullptr);
        b.ffn_norm.forward_add(g, res, add, T, nullptr, x16);
        b.ffn.forward(g, x16, T, out);
        b.ffn_post.forward(g, out, T, add, nullptr);
        pend = add;
        const bool tap = dflash_ && dflash_->is_tap_after(l);
        if (hook || tap || l + 1 == le_) ffn::add(res, add, T * d, g.s), pend = nullptr;
        if (tap) dflash_->capture(st, l, res, T);
        st.prof().record(l, 6, g.s);
        if (hook) {
            g.sync();
            hook(l, res, T);
        }
    }
}

void StageModel::head(engine::Stage & st, const float * rows, int n, float * logits, bool draft)
{
    require(!draft, "muse_glimmer: no draft vocabulary (no drafter for this family yet)");
    engine::Gpu & g = st.gpu();
    Scratch & sc = *g.sc;
    const size_t m = sc.mark();
    half * x16 = sc.alloc<half>((size_t) n * c_.d_model);
    final_norm_->forward(g, rows, n, nullptr, x16);
    const dense::Q8Matrix & O = st.lin().q8(w_.output);
    blocks::q8_head(g, O, x16, n, dense::mma_on() ? dense::GEMV_ROWS_A16 : dense::GEMV_ROWS, logits, head_w16_);
    head::softcap(logits, (size_t) n * O.out, c_.logit_scale, c_.logit_cap, g.s);
    sc.release(m);
}

void StageModel::embed_ids(engine::Stage & st, const int32_t * ids, int T, float * out)
{
    dense::q8_rows(st.lin().q8(w_.token_embd), ids, T, out, st.gpu().s);
}

void StageModel::head_raw(engine::Stage & st, const half * rows16, int n, float * logits)
{
    const dense::Q8Matrix & O = st.lin().q8(w_.output);
    const int step = dense::mma_on() ? dense::GEMV_ROWS_A16 : dense::GEMV_ROWS;
    for (int r = 0; r < n; r += step)
        dense::q8_gemv_a16(O, rows16 + (size_t) r * O.in, std::min(step, n - r), logits + (size_t) r * O.out,
                           st.gpu().s);
}

std::vector<engine::Stateful *> StageModel::states()
{
    std::vector<engine::Stateful *> out;
    for (auto & b : blocks_) out.push_back(&b->attn);
    if (dflash_) out.push_back(dflash_.get());
    return out;
}

}  // namespace truss::muse_glimmer

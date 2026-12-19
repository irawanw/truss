#include "model/qwen4exp/model.h"

#include "engine/stage.h"
#include "kernels/ffn/ffn_ops.cuh"
#include "model/qwen4exp/mtp.h"

#include <algorithm>

namespace truss::qwen4exp {

using engine::require;

template <class S> FamilyT<S>::FamilyT(const gguf::File & f, const engine::DrafterFiles & d)
    : f_(f), c_(Config::from_gguf(f)), w_(bind(f, c_)), d_(d)
{
    using MoeShape = typename S::MoeShape;   // shape checks below
    using DsaShape = typename S::DsaShape;
    require(c_.d_model == MoeShape::D_MODEL && c_.d_ff_exp == MoeShape::D_FF && c_.n_expert_used == MoeShape::TOPK,
            "routed-expert shape differs from moe::FlashNext");
    require(c_.n_head == DsaShape::H && c_.n_head_kv == DsaShape::HKV && c_.head_dim == DsaShape::D &&
                c_.idx_heads == DsaShape::IH && c_.idx_head_dim == DsaShape::ID && c_.rope_dims == DsaShape::ROPE_DIMS &&
                c_.idx_top_k == DsaShape::TOP_BLOCKS * DsaShape::RATIO,
            "DSA shape differs from dsa::FlashNext");
    for (int l = 0; l < c_.n_layer; ++l)
        require(c_.mixer[l] != Mixer::DSA || c_.compress_ratio[l] == DsaShape::RATIO, "DSA ratio differs");
    if (!d_.path.empty()) {
        mtp_file_ = gguf::File::open(d_.path);
        if (mtp_file_->find("fc.weight")) {   // the DFlash2 block drafter: the MTP head's file has no bare fc
            dc_ = std::make_unique<dflash2::Config>(dflash2::Config::from_gguf(*mtp_file_));
            dw_ = std::make_unique<dflash2::Weights>(dflash2::bind(*mtp_file_, *dc_));
            require(dc_->n_vocab == c_.n_vocab,
                    "qwen4exp: the drafter's vocabulary (" + std::to_string(dc_->n_vocab) + ") is not the target's (" +
                        std::to_string(c_.n_vocab) + ")");
            for (int l : dc_->target_layers)
                require(l >= 0 && l + 1 < c_.n_layer,
                        "qwen4exp: drafter target layer " + std::to_string(l) + " has no next layer inside the target's " +
                            std::to_string(c_.n_layer));
        } else {
            mtp_ = std::make_unique<Mtp>(bind_mtp(*mtp_file_, c_));
        }
    }
}

template <class S> FamilyT<S>::~FamilyT() = default;

template <class S> std::unique_ptr<engine::StageModel> FamilyT<S>::stage(int lb, int le, int n_ctx) const
{
    return std::make_unique<StageModelT<S>>(*this, lb, le, n_ctx);
}

template <class S> StageModelT<S>::StageModelT(const FamilyT<S> & fam, int lb, int le, int n_ctx)
    : fam_(fam), c_(fam.config()), w_(fam.weights()), mtp_(le == fam.config().n_layer ? fam.mtp() : nullptr),
      dc_(fam.drafter_config()), dw_(fam.drafter_weights()), lb_(lb), le_(le), n_ctx_(n_ctx)
{
    if (dw_) {   // the tap of target layer t is the block input of layer t+1 (docs/reference/model-dflash2.md)
        tap_slot_.assign(c_.n_layer, -1);
        for (size_t i = 0; i < dc_->target_layers.size(); ++i) tap_slot_[dc_->target_layers[i] + 1] = (int) i;
    }
}

template <class S> StageModelT<S>::~StageModelT()
{
    if (rope_sec_) cudaFree(rope_sec_);
    if (rope_cs1_) cudaFree(rope_cs1_);
    if (pos3_dev_) cudaFree(pos3_dev_);
    if (tap_dev_) cudaFree(tap_dev_);
}

template <class S> void StageModelT<S>::add_tensors(engine::Stage & st)
{
    using DsaShape = typename S::DsaShape;
    blocks::Linear & lin = st.lin();
    auto add_hc = [&](const HyperConnection & h) { lin.add(h.norm), lin.add(h.down), lin.add(h.up), lin.add(h.inject); };
    // a split stage: its own layers; the token embedding where it is read (the first stage, the MTP block), the head
    // on the last stage
    if (lb_ == 0 || mtp_) lin.add(w_.token_embd);
    if (le_ == c_.n_layer) lin.add(w_.output), add_hc(w_.hc_head);
    std::vector<const Layer *> layers;
    for (int l = lb_; l < le_; ++l) layers.push_back(&w_.layers[l]);
    if (mtp_) {
        layers.push_back(&mtp_->layer);
        lin.add(mtp_->eh_proj), lin.add(mtp_->enorm), lin.add(mtp_->hnorm);
        if (mtp_->hc_head.norm) add_hc(mtp_->hc_head);   // the draft's own post-layer mixer, when the head carries one
    }
    for (const Layer * L : layers) {
        add_hc(L->hc_attn), add_hc(L->hc_ffn);
        blocks::Gdn::add_tensors(lin, L->gdn);
        blocks::Dsa<DsaShape>::add_tensors(lin, L->dsa);
        blocks::Ple::add_tensors(lin, L->ple);
        blocks::Moe::add_tensors(lin, L->moe);
    }
    if (dw_ && le_ == c_.n_layer) dflash2::Drafter::add_tensors(st, *dw_);   // the drafter's own tensors, last stage
}

// The token embedding is read one row per token: in pinned host memory, gathered over PCIe (2.5 KB per token),
// leaving its 0.68 GB of VRAM to the expert cache (TRACKER #60). Tied to the output: stays on the device.
template <class S> const gguf::Tensor * StageModelT<S>::host_rows() const
{
    return w_.token_embd != w_.output && (lb_ == 0 || mtp_) ? w_.token_embd : nullptr;
}

template <class S> std::vector<runtime::MoeLayer> StageModelT<S>::moe_layers() const
{
    std::vector<runtime::MoeLayer> out;
    for (int l = lb_; l < le_; ++l) {
        const Moe & m = w_.layers[l].moe;
        out.push_back({ { &m.gate, &m.up, &m.down }, l, true, l + 1 < le_, true });
    }
    if (mtp_) {
        const Moe & m = mtp_->layer.moe;
        out.push_back({ { &m.gate, &m.up, &m.down }, c_.n_layer, false, false, false });
    }
    return out;
}

// peak per-layer temporaries: the layer's own buffers plus the largest of hc mix / PLE / GDN / DSA / FFN (with the
// MTP block, its join and the layer's own peak are live together: added)
template <class S> size_t StageModelT<S>::scratch_bytes(int T, bool) const
{
    using DsaShape = typename S::DsaShape;
    const size_t hcd = c_.hc_dim(), dm = c_.d_model;
    const size_t base = dm * 4 + 4 + dm * (4 + 4 + 2) + c_.hc * 4;   // embedding + ids, then the layer's own
    const size_t mix = hcd * (2 + 4) + c_.hc * 4 + c_.hc_rank * (4 + 2);
    const size_t ple = blocks::Ple::scratch_per_row(c_.ple_dims());
    const blocks::GdnDims gd{ c_.d_model, c_.ssm_groups, c_.ssm_v_heads, c_.ssm_state, c_.ssm_conv, c_.rms_eps };
    const size_t gdn = gd.scratch_per_row();
    const size_t dsa = blocks::Dsa<DsaShape>::scratch_per_row();
    const size_t ffn = blocks::MoeDims{ c_.d_model, c_.n_expert, c_.n_expert_used, c_.d_ff_shexp }.scratch_per_row();
    const size_t mtp = hcd * 2 + c_.hc * 4 + (size_t) c_.hc * 2 * dm * (2 + 1) + (size_t) c_.hc * 2 * dm / 16;
    const size_t q8_act = 2 * (hcd + hcd / 16);   // Q8_1: a shared quantized input + one per-call input
    const size_t per_token = base + q8_act + std::max({ mix, ple, gdn, dsa, ffn }) + (fam_.has_mtp() ? mtp : 0);
    const size_t fixed = blocks::Dsa<DsaShape>::scratch_fixed(T, n_ctx_) + (64ull << 20);   // + alignment slack
    const size_t dflash = dw_ ? dflash2::Drafter::scratch_bytes(T) : 0;   // the drafter's encoder tiles + block
    return (size_t) T * per_token + fixed + dflash;
}

template <class S> void StageModelT<S>::build(engine::Stage & st)
{
    using DsaShape = typename S::DsaShape;
    blocks::Linear & lin = st.lin();
    engine::Gpu & g = st.gpu();
    hc_ = std::make_unique<blocks::Hc>(g, lin, blocks::HcDims{ c_.hc, c_.hc_rank, c_.d_model, c_.rms_eps });
    bool any_ple = false;
    for (int l = lb_; l < le_; ++l) any_ple |= c_.is_ple(l);
    if (any_ple) {
        ple_table_ = std::make_unique<blocks::PleTable>(c_.ple_dims(), w_.ple_table, w_.ple_scale,
                                                        st.opts().direct_tables ? &fam_.file() : nullptr, st.max_rows());
    }
    const blocks::GdnDims gd{ c_.d_model, c_.ssm_groups, c_.ssm_v_heads, c_.ssm_state, c_.ssm_conv, c_.rms_eps };
    // mrope pair -> axis, exactly HF's apply_interleaved_mrope over dimension_sections (all 0 if the pack has none)
    int sec[DsaShape::ROPE_DIMS / 2] = {};
    if (c_.rope_sections.size() >= 3)
        for (int dim = 1; dim < 3; ++dim)
            for (int k = dim; k < (int) c_.rope_sections[dim] * 3 && k < (int) (sizeof(sec) / sizeof(int)); k += 3)
                sec[k] = dim;
    TRUSS_CUDA(cudaMalloc(&rope_sec_, sizeof(sec)));
    TRUSS_CUDA(cudaMemcpy(rope_sec_, sec, sizeof(sec), cudaMemcpyHostToDevice));
    TRUSS_CUDA(cudaMalloc(&rope_cs1_, sizeof(float2) * (DsaShape::ROPE_DIMS / 2)));   // X3.2 S11: build-time, never in capture
    const blocks::DsaDims dd{ c_.d_model, c_.rope_base, c_.rms_eps, rope_sec_ };
    for (int l = lb_; l < le_; ++l) {
        const Layer & L = w_.layers[l];
        gdn_.push_back(L.mixer == Mixer::GDN ? std::make_unique<blocks::Gdn>(lin, L.gdn, gd) : nullptr);
        dsa_.push_back(L.mixer == Mixer::DSA ? std::make_unique<blocks::Dsa<DsaShape>>(lin, L.dsa, dd, st.opts().kv_int8,
                                                                                         st.opts().tf_kv8)
                                             : nullptr);
        ple_.push_back(c_.is_ple(l) ? std::make_unique<blocks::Ple>(lin, L.ple, *ple_table_) : nullptr);
    }
    if (le_ == c_.n_layer) head_ = std::make_unique<blocks::Head>(g, lin, w_.output);
    if (mtp_) drafter_ = std::make_unique<MtpDrafterT<S>>(st, *this, fam_);
    if (dw_)   // the tapped block inputs live until the drafter reads them: a device buffer, not scratch
        TRUSS_CUDA(cudaMalloc(&tap_dev_, sizeof(float) * dc_->target_layers.size() * st.max_rows() * c_.d_model));
    if (dw_) {
        require(lb_ == 0 && le_ == c_.n_layer,
                "qwen4exp: a DFlash2 drafter needs the target's tapped layers on one stage (no layer split)");
        if (!fam_.drafter_files().vocab.empty()) {
            head_->set_draft_vocab(fam_.drafter_files().vocab);   // gather the subset's output rows once
            dflash_draft_vocab_ = true;
        }
        dflash_ = std::make_unique<dflash2::Drafter>(st, *this, *dc_, *dw_, tap_dev_, st.max_rows(),
                                                     fam_.drafter_files().min_p, &fam_.drafter_files().vocab);
    }
}

template <class S> void StageModelT<S>::bind_experts(engine::Stage & st)
{
    const blocks::MoeDims md{ c_.d_model, c_.n_expert, c_.n_expert_used, c_.d_ff_shexp };
    for (int l = lb_; l < le_; ++l)
        moe_.push_back(std::make_unique<blocks::Moe>(st.lin(), *st.moe(), l - lb_, l, w_.layers[l].moe, md,
                                                     l + 1 < le_ ? &w_.layers[l + 1].moe : nullptr,
                                                     &blocks::route_softmax, true, &st.prof()));
    if (drafter_) drafter_->bind_experts(st);
}

template <class S> void StageModelT<S>::embed(engine::Stage & st, const engine::Chunk & c, float * res)
{
    engine::Gpu & g = st.gpu();
    int * ids = g.sc->alloc<int>(c.T);
    float * emb = g.sc->alloc((size_t) c.T * c_.d_model);
    TRUSS_CUDA(cudaMemcpyAsync(ids, c.tokens, (size_t) c.T * 4, cudaMemcpyHostToDevice, g.s));
    dense::q8_rows(st.lin().q8(w_.token_embd), ids, c.T, emb, g.s);
    if (c.x.img_n > 0) {   // HF: inputs_embeds[mask] = image_embeds (before the hyper-connection expand)
        if (c.x.img_cols != c_.d_model || c.x.img_row0 < 0 || c.x.img_row0 + c.x.img_n > c.T)
            throw std::invalid_argument("qwen4exp: image rows outside the chunk / wrong width");
        TRUSS_CUDA(cudaMemcpy2DAsync(emb + (size_t) c.x.img_row0 * c_.d_model, sizeof(float) * c_.d_model, c.x.img,
                                     sizeof(float) * c.x.img_cols, sizeof(float) * c.x.img_cols, c.x.img_n,
                                     cudaMemcpyHostToDevice, g.s));
    }
    hc_->expand(emb, c.T, res);
}

template <class S> void StageModelT<S>::layers(engine::Stage & st, const engine::Chunk & c, float * res, const engine::LayerHook & hook)
{
    engine::Gpu & g = st.gpu();
    Scratch & sc = *g.sc;
    const int T = c.T;
    if (ple_table_ && !c.row_slot) ple_table_->set_next(c.next, c.next_T);   // the lookahead is keyed on one slot
    // pos3 arrives as the host [3][stride] table of the whole prompt: DSA reads it in kernels, so stage this chunk's
    // rows [row0, row0 + T) as a device [3][T] block and hand the kernels a row0 = 0 view of it
    const int * pos3 = c.x.pos3;
    int p3_stride = c.x.pos3_stride, p3_row0 = c.x.pos3_row0;
    if (pos3) {
        if (!pos3_dev_) TRUSS_CUDA(cudaMalloc(&pos3_dev_, sizeof(int) * 3 * st.max_rows()));
        for (int a = 0; a < 3; ++a)
            TRUSS_CUDA(cudaMemcpyAsync(pos3_dev_ + (size_t) a * T, pos3 + (size_t) a * p3_stride + p3_row0,
                                       sizeof(int) * T, cudaMemcpyHostToDevice, g.s));
        pos3 = pos3_dev_, p3_stride = T, p3_row0 = 0;
    }
    const size_t base = sc.mark();
    // I3 (Options::xslot): a cross-slot chunk - row t belongs to slot c.row_slot_h[t] at position c.row_pos_h[t].
    // The RowMap is what the three stateful blocks below read; every other block here (embed, the HC mixes, the MoE,
    // the head) is row-independent and needs nothing. I5: batched (Options::xslot_mixer) asks them for one launch per
    // kernel with the per-row state indexed on the device; TRUSS_XSLOT_MIXER=0 keeps the I3 per-row path for the A/B.
    const engine::RowMap rmap{ c.row_slot, c.row_pos, c.row_slot_h, c.row_pos_h, T, st.opts().xslot_mixer };
    const engine::RowMap * rows = c.row_slot ? &rmap : nullptr;
    if (rows) engine::require(!pos3, "qwen4exp: a cross-slot pass has no 3-D positions");
    // a layer's closing combine is folded into the next layer's first norm: out and inject sit at the same scratch
    // offsets every layer and are read by that first kernel before anything rewrites them
    bool pend_combine = false;
    // X3.2 S11 (TRUSS_TF_ROPE_ONCE=1): at T==1 the rope table is built once per u token here and shared
    // by every DSA layer (same pos0/base/sec/pos3 for all -- built from the model-wide values in build()).
    static const bool rope_once = [] { const char * e = std::getenv("TRUSS_TF_ROPE_ONCE"); return e && std::atoi(e); }();
    bool rope1_done = false;
    for (int l = lb_; l < le_; ++l) {
        sc.release(base);
        const Layer & L = w_.layers[l];
        const int i = l - lb_;
        float * mixed = sc.alloc((size_t) T * c_.d_model), * out = sc.alloc((size_t) T * c_.d_model);
        float * inject = sc.alloc((size_t) T * c_.hc);
        half * mixed16 = sc.alloc<half>((size_t) T * c_.d_model);
        st.prof().record(l, 0, g.s);
        if (ple_[i]) ple_[i]->forward(g, c.slot, c.tokens, T, c.pos0, res, c.tentative, rows);
        // X3.2 S4d: at T==1 with TRUSS_TF_DEC_PROD_FUSE=1, the attn_hc collapse also emits the block's
        // in-proj producer codes (consumer = the plain8 in-proj lin_multi of the gdn/dsa block below).
        static const bool dec_prod_fuse = [] { const char * e = std::getenv("TRUSS_TF_DEC_PROD_FUSE"); return e && std::atoi(e); }();
        const uint32_t * prod_isign = nullptr;
        if (dec_prod_fuse && T == 1) {
            const auto ct = gdn_[i] ? L.gdn.qkv : L.dsa.q;
            if (ct && st.lin().has_plain8(ct) && st.lin().plain8_mat(ct).in == c_.d_model)
                prod_isign = st.lin().plain8_signs(ct);
        }
        hc_->mix(L.hc_attn, res, T, mixed, mixed16, inject, pend_combine ? out : nullptr,
                 pend_combine ? inject : nullptr, prod_isign);
        pend_combine = false;
        st.prof().record(l, 1, g.s);
        if (tap_dev_) {   // the block input of a tapped layer, before the layer's second mix rewrites `mixed`
            const int slot = tap_slot_[l];
            if (slot >= 0)   // the buffer's stride is max_rows, not this chunk's T (a T stride made the slots overlap)
                TRUSS_CUDA(cudaMemcpyAsync(tap_dev_ + (size_t) slot * st.max_rows() * c_.d_model, mixed,
                                           sizeof(float) * (size_t) T * c_.d_model, cudaMemcpyDeviceToDevice, g.s));
        }
        if (gdn_[i]) gdn_[i]->forward(g, c.slot, mixed16, T, out, c.tentative, rows);
        else {
            const float2 * cs_pre = nullptr;   // X3.2 S11
            if (rope_once && T == 1 && !rows && rope_cs1_) {
                if (!rope1_done) {
                    dsa::RopePos rp1{ pos3, rope_sec_, p3_stride, p3_row0, c.x.rope_delta };
                    dsa::rope_table<DsaShape>(c.pos0, 1, c_.rope_base, rope_cs1_, rp1, g.s);
                    rope1_done = true;
                }
                cs_pre = rope_cs1_;
            }
            dsa_[i]->forward(g, c.slot, mixed16, c.pos0, T, out, c.tentative,
                             dsa::RopePos{ pos3, nullptr, p3_stride, p3_row0, c.x.rope_delta }, rows, cs_pre);
        }
        st.prof().record(l, 2, g.s);
        hc_->mix(L.hc_ffn, res, T, mixed, mixed16, inject, out, inject);   // combine #1 fused into the norm (L3)
        moe_[i]->forward(g, mixed, mixed16, T, out, c.stream, st.moe_ws(), st.moe_rows());
        st.prof().record(l, 6, g.s);
        if (!hook && l + 1 < le_ && !c_.is_ple(l + 1)) pend_combine = true;
        else hc_->combine(res, out, inject, T);
        if (hook) {
            g.sync();
            hook(l, res, T);
        }
    }
}

// logits [n][vocab] of residual rows [n][hc][d]: the head hc mix, then the output projection
template <class S> void StageModelT<S>::head(engine::Stage & st, const float * rows, int n, float * logits, bool draft)
{
    head(st, rows, n, logits, draft, nullptr);
}

template <class S> void StageModelT<S>::head(engine::Stage & st, const float * rows, int n, float * logits, bool draft,
                                             const HyperConnection * hc)
{
    Scratch & sc = *st.gpu().sc;
    const size_t m = sc.mark();
    float * mixed = sc.alloc((size_t) n * c_.d_model);
    half * mixed16 = sc.alloc<half>((size_t) n * c_.d_model);
    hc_->mix(hc ? *hc : w_.hc_head, rows, n, mixed, mixed16, nullptr);
    head_->logits(mixed16, n, logits, draft);
    sc.release(m);
}

// dflash2::Target: the drafter's block input is the raw embedding row (no hyper-connection expand — the checkpoint
// trained on gathered rows), and its head is the output projection on the already-normed block rows.
template <class S> void StageModelT<S>::embed_ids(engine::Stage & st, const int32_t * ids, int T, float * out)
{
    dense::q8_rows(st.lin().q8(w_.token_embd), ids, T, out, st.gpu().s);
}

template <class S> void StageModelT<S>::head_raw(engine::Stage & st, const half * rows16, int n, float * logits)
{
    head_->logits(rows16, n, logits, dflash_draft_vocab_);
}

template <class S> int StageModelT<S>::head_rows() const
{
    return dflash_draft_vocab_ ? head_->draft_rows() : c_.n_vocab;
}

template <class S> engine::Drafter * StageModelT<S>::drafter()
{
    if (drafter_) return drafter_.get();   // the MTP head
    return dflash_ ? static_cast<engine::Drafter *>(dflash_.get()) : nullptr;   // the DFlash2 block drafter
}

// X3.2 graph decode: the DSA kernels that take pos0, re-captured per 1,024 positions and at the select form's
// switches (scores from block 513, the multi-CTA select past 8 x TOP_BLOCKS blocks); while capturing, the DSA
// launchers size grids / workspace / splits for the epoch's last position, and PLE records only its stage copy
template <class S> engine::StageModel::GraphInfo StageModelT<S>::graph_info() const
{
    using D = DsaShape;
    GraphInfo gi;
    dsa::PosKernel pk[16];
    int n = 0;
    dsa::prepare_pos_kernels<D>(pk, n);
    dsa::select_pos_kernels<D>(pk, n);
    dsa::attention_pos_kernels<D>(pk, n);
    for (int i = 0; i < n; ++i) gi.pos_funcs.push_back({ pk[i].func, pk[i].arg, pk[i].nargs });
    constexpr int SPAN = 1024, SCORE_FROM = (D::TOP_BLOCKS + 1) * D::RATIO - 1, MULTI_FROM = (8 * D::TOP_BLOCKS + 1) * D::RATIO - 1;
    gi.epoch = [](int pos) { return (int64_t) (pos / SPAN) * 4 + (pos >= SCORE_FROM ? 1 : 0) + (pos >= MULTI_FROM ? 2 : 0); };
    blocks::PleTable * pt = ple_table_.get();
    const int n_ctx = n_ctx_;
    gi.capture = [pt, n_ctx](int pos, bool on) {
        dsa::set_decode_ceiling(on ? std::min(n_ctx - 1, (pos / SPAN + 1) * SPAN - 1) : 0);
        if (pt) pt->set_graph_capture(on);
    };
    if (pt) gi.before = [pt](int slot, int32_t tok) { pt->graph_prepare(slot, tok); };
    return gi;
}

template <class S> std::vector<engine::Stateful *> StageModelT<S>::states()
{
    std::vector<engine::Stateful *> out;
    for (size_t i = 0; i < gdn_.size(); ++i) {
        if (gdn_[i]) out.push_back(gdn_[i].get());
        if (dsa_[i]) out.push_back(dsa_[i].get());
        if (ple_[i]) out.push_back(ple_[i].get());
    }
    if (ple_table_) out.push_back(ple_table_.get());
    return out;
}

// Explicit instantiations of the family for the two served shapes. A third shape is one more pair in
// shapes.h plus its two lines here.
template class FamilyT<FlashNextShapes>;
template class StageModelT<FlashNextShapes>;
template class FamilyT<Q4LiteShapes>;
template class StageModelT<Q4LiteShapes>;

}  // namespace truss::qwen4exp

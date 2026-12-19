// The MTP head as an engine::Drafter (see mtp.h). One dense_hybrid stage hosts it: the layer's weights are uploaded
// into the stage's blocks::Linear, the token embedding and the head are the target's (StageModel's embed_ids/head_raw).
#include "model/dense_hybrid/mtp.h"

#include "engine/stage.h"
#include "engine/util.h"
#include "kernels/ffn/ffn_ops.cuh"
#include "kernels/sampling/argmax.cuh"
#include "model/dense_hybrid/model.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace truss::dense_hybrid {

using engine::require;

MtpDrafter::MtpDrafter(engine::Stage & st, StageModel & sm, const MtpWeights & m, const Config & c,
                       blocks::T tgt_final_norm)
    : sm_(sm), m_(m), c_(c)
{
    blocks::Linear & lin = st.lin();
    const AttnDims ad{ c.d_model, c.rope_base, c.rms_eps };
    attn_ = std::make_unique<AttnPaw>(lin, m.attn, ad);
    pre_emb_ = std::make_unique<blocks::RmsNorm>(lin, m.pre_emb_norm, c.d_model, c.rms_eps);
    pre_hid_ = std::make_unique<blocks::RmsNorm>(lin, m.pre_hid_norm, c.d_model, c.rms_eps);
    input_ = std::make_unique<blocks::RmsNorm>(lin, m.input_norm, c.d_model, c.rms_eps);
    post_ = std::make_unique<blocks::RmsNorm>(lin, m.post_norm, c.d_model, c.rms_eps);
    final_ = std::make_unique<blocks::RmsNorm>(lin, m.final_norm, c.d_model, c.rms_eps);
    mlp_ = std::make_unique<blocks::DenseFfn>(lin, m.mlp, c.d_model, c.d_ff);
    tgt_final_ = std::make_unique<blocks::RmsNorm>(lin, tgt_final_norm, c.d_model, c.rms_eps);
    const size_t d = c.d_model, R = kRows;
    ids_d_ = engine::dmalloc<int>(R, false);
    hraw_ = engine::dmalloc<float>(R * d, false);
    hbuf_ = engine::dmalloc<float>(R * d, false);
    e_ = engine::dmalloc<float>(R * d, false);
    x_ = engine::dmalloc<float>(R * d, false);
    e16_ = engine::dmalloc<half>(R * d, false);
    h16_ = engine::dmalloc<half>(R * d, false);
    cat16_ = engine::dmalloc<half>(R * 2 * d, false);
    n16_ = engine::dmalloc<half>(R * d, false);
    a_ = engine::dmalloc<float>(R * d, false);
    f_ = engine::dmalloc<float>(R * d, false);
    logits_ = engine::dmalloc<float>(c.n_vocab, false);
    chain_ = engine::dmalloc<float>(2 * d, false);
    arg_d_ = engine::dmalloc<int>(1, false);
    TRUSS_CUDA(cudaMallocHost(&arg_h_, sizeof(int32_t)));
}

MtpDrafter::~MtpDrafter()
{
    for (void * p : { (void *) ids_d_, (void *) hraw_, (void *) hbuf_, (void *) e_, (void *) x_, (void *) e16_, (void *) h16_,
                      (void *) cat16_, (void *) n16_, (void *) a_, (void *) f_, (void *) logits_, (void *) chain_,
                      (void *) arg_d_ }) {
        if (p) cudaFree(p);
    }
    for (Slot & s : s_)
        if (s.pending) cudaFree(s.pending);
    if (arg_h_) cudaFreeHost(arg_h_);
}

void MtpDrafter::alloc_slots(engine::Stage & st, int n_slots, int seq_ctx, int spec_rows)
{
    attn_->alloc_slots(st, n_slots, seq_ctx, spec_rows);
    s_.assign(n_slots, Slot{});
    for (Slot & s : s_) s.pending = engine::dmalloc<float>(c_.d_model, true);
}

void MtpDrafter::reset(engine::Stage & st, int slot)
{
    Slot & s = s_[slot];
    s.len = 0, s.has_pending = false;
    TRUSS_CUDA(cudaMemsetAsync(s.pending, 0, sizeof(float) * c_.d_model, st.gpu().s));
}

// One pass of the block over T rows: embed(ids), join with h, fc, attention layer, MLP, and (optionally) the head on
// the last row. `last`: the block's output hidden of row T-1.
void MtpDrafter::rows(engine::Stage & st, int slot, const int * ids, const float * h, int pos0, int T, bool logits,
                      float * last)
{
    engine::Gpu & g = st.gpu();
    const int d = c_.d_model;
    const size_t row = (size_t) d * sizeof(float);
    sm_.embed_ids(st, ids, T, e_);
    pre_emb_->forward(g, e_, T, nullptr, e16_);
    if (h) pre_hid_->forward(g, h, T, nullptr, h16_);
    else TRUSS_CUDA(cudaMemsetAsync(h16_, 0, (size_t) T * d * sizeof(half), g.s));
    TRUSS_CUDA(cudaMemcpy2DAsync(cat16_, 2 * d * sizeof(half), e16_, d * sizeof(half), d * sizeof(half), T,
                                 cudaMemcpyDeviceToDevice, g.s));
    TRUSS_CUDA(cudaMemcpy2DAsync(cat16_ + d, 2 * d * sizeof(half), h16_, d * sizeof(half), d * sizeof(half), T,
                                 cudaMemcpyDeviceToDevice, g.s));
    st.lin().lin(m_.fc, cat16_, T, x_);
    input_->forward(g, x_, T, nullptr, n16_);
    attn_->forward(g, slot, n16_, pos0, T, a_, nullptr);
    ffn::add(x_, a_, T * d, g.s);
    post_->forward(g, x_, T, nullptr, n16_);
    mlp_->forward(g, n16_, T, f_);
    ffn::add(x_, f_, T * d, g.s);
    if (last) TRUSS_CUDA(cudaMemcpyAsync(last, x_ + (size_t) (T - 1) * d, row, cudaMemcpyDeviceToDevice, g.s));
    if (logits) {
        final_->forward(g, x_, T, nullptr, n16_);
        sm_.head_raw(st, n16_, T, logits_);
    }
}

// Commit rows at pos0 .. pos0 + T - 1 from the target's hidden rows `res` (the stage's residual, one row per position;
// row 0 of a sequence has no previous hidden and is skipped). Fills the block's KV cache at those positions.
void MtpDrafter::commit_rows(engine::Stage & st, int slot, const int32_t * tokens, const float * res, int pos0, int T)
{
    engine::Gpu & g = st.gpu();
    Slot & s = s_[slot];
    const int d = c_.d_model;
    const size_t row = (size_t) d * sizeof(float);
    int last_n = 0;
    for (int i = (pos0 == 0 ? 1 : 0); i < T;) {   // position 0: no previous hidden
        const int n = std::min(kRows, T - i);
        TRUSS_CUDA(cudaMemcpyAsync(ids_d_, tokens + i, sizeof(int32_t) * n, cudaMemcpyHostToDevice, g.s));
        if (i == 0) {   // the first row's h is the pending (already output-normed) row; the rest are raw residuals
            if (n > 1)
                TRUSS_CUDA(cudaMemcpy2DAsync(hraw_ + d, row, res, row, row, n - 1, cudaMemcpyDeviceToDevice, g.s));
            if (n > 1) tgt_final_->forward(g, hraw_ + d, n - 1, hbuf_ + d, nullptr);
            if (s.has_pending) TRUSS_CUDA(cudaMemcpyAsync(hbuf_, s.pending, row, cudaMemcpyDeviceToDevice, g.s));
            else TRUSS_CUDA(cudaMemsetAsync(hbuf_, 0, row, g.s));
        } else {
            TRUSS_CUDA(cudaMemcpy2DAsync(hraw_, row, res + (size_t) (i - 1) * d, row, row, n, cudaMemcpyDeviceToDevice,
                                         g.s));
            tgt_final_->forward(g, hraw_, n, hbuf_, nullptr);
        }
        rows(st, slot, ids_d_, hbuf_, pos0 + i, n, false, nullptr);
        last_n = n;
        i += n;
    }
    if (last_n == 0) {   // a one-row sequence at position 0: only the pending state is updated
        tgt_final_->forward(g, res, 1, hbuf_, nullptr);
        last_n = 1;
    }
    s.len = pos0 + T, s.has_pending = true;
    tgt_final_->forward(g, res + (size_t) (T - 1) * d, 1, hraw_, nullptr);   // the hidden AT the last position
    TRUSS_CUDA(cudaMemcpyAsync(s.pending, hraw_, row, cudaMemcpyDeviceToDevice, g.s));
}

void MtpDrafter::on_commit(engine::Stage & st, const engine::Chunk & c)
{
    commit_rows(st, c.slot, c.tokens, st.res(), c.pos0, c.T);
}

void MtpDrafter::on_accept(engine::Stage & st, int slot, int n, const engine::Window & w)
{
    require(n >= 0 && n <= w.T, "MTP accept of " + std::to_string(n) + " rows of a " + std::to_string(w.T) + "-row window");
    if (n == 0) return;   // a full rollback: nothing commits
    commit_rows(st, slot, w.tokens, st.res() + (size_t) w.row0 * c_.d_model, w.pos0, n);
}

int MtpDrafter::draft(engine::Stage & st, int slot, int32_t next, int pos, int n, int32_t * out, const Sampling & s,
                      int rope_delta)
{
    (void) s;
    if (n <= 0) return 0;
    if (n > 8) n = 8;   // the verify window carries 1 + n rows
    engine::Gpu & g = st.gpu();
    const int d = c_.d_model;
    float * hprev = chain_, * hnext = chain_ + d;
    if (s_[slot].has_pending)
        TRUSS_CUDA(cudaMemcpyAsync(hprev, s_[slot].pending, sizeof(float) * d, cudaMemcpyDeviceToDevice, g.s));
    else TRUSS_CUDA(cudaMemsetAsync(hprev, 0, sizeof(float) * d, g.s));
    int32_t cur = next;
    for (int i = 0; i < n; ++i) {
        TRUSS_CUDA(cudaMemcpyAsync(ids_d_, &cur, sizeof(int32_t), cudaMemcpyHostToDevice, g.s));
        rows(st, slot, ids_d_, hprev, pos + i + rope_delta, 1, true, hnext);
        sampling::argmax(logits_, c_.n_vocab, arg_d_, g.s);
        TRUSS_CUDA(cudaMemcpyAsync(arg_h_, arg_d_, sizeof(int32_t), cudaMemcpyDeviceToHost, g.s));
        TRUSS_CUDA(cudaStreamSynchronize(g.s));
        cur = arg_h_[0];
        out[i] = cur;
        std::swap(hprev, hnext);
    }
    return n;
}

void MtpDrafter::ck_save(int slot, std::vector<int32_t> & host)
{
    const Slot & s = s_[slot];
    host.push_back(s.len);
    host.push_back(s.has_pending ? 1 : 0);
    const size_t at = host.size();
    host.resize(at + c_.d_model);
    TRUSS_CUDA(cudaMemcpy(host.data() + at, s.pending, sizeof(float) * c_.d_model, cudaMemcpyDeviceToHost));
}

void MtpDrafter::ck_load(int slot, const std::vector<int32_t> & host, size_t & at)
{
    Slot & s = s_[slot];
    if (at + 2 + (size_t) c_.d_model > host.size()) return;
    s.len = host[at++];
    s.has_pending = host[at++] != 0;
    TRUSS_CUDA(cudaMemcpy(s.pending, host.data() + at, sizeof(float) * c_.d_model, cudaMemcpyHostToDevice));
    at += c_.d_model;
}

}  // namespace truss::dense_hybrid

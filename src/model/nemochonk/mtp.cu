#include "model/nemochonk/mtp.h"

#include "engine/stage.h"
#include "kernels/dense/q8_gemm.cuh"
#include "kernels/ffn/ffn_ops.cuh"
#include "kernels/mtp/mtp_ops.cuh"
#include "kernels/norm/rms_norm.cuh"
#include "kernels/sampling/argmax.cuh"
#include "kernels/sampling/spec.cuh"

#include <algorithm>

namespace truss::nemochonk {

using engine::require;

MtpDrafter::MtpDrafter(engine::Stage & st, const Family & fam, const blocks::LatentMoeDims & moe)
    : c_(fam.config()), w_(fam.weights()), m_(w_.mtp), moe_dims_(moe), min_p_(fam.draft_min_p())
{
    engine::Gpu & g = st.gpu();
    attn_ = std::make_unique<blocks::AttnSharedKv>(st.lin(), m_.block.attn, c_.d_model, c_.index_top_k, c_.index_eps);
    chain_ = g.alloc<float>(c_.d_model);
    logits_ = g.alloc<float>(c_.n_vocab);
    prob_ = g.alloc<float>(moe::MAX_ROWS);
    ids_ = g.alloc<int>(moe::MAX_ROWS + 1);
    TRUSS_CUDA(cudaMallocHost(&ids_host_, sizeof(int32_t) * (moe::MAX_ROWS + 1)));
    TRUSS_CUDA(cudaMallocHost(&prob_host_, sizeof(float) * moe::MAX_ROWS));
}

MtpDrafter::~MtpDrafter()
{
    if (ids_host_) cudaFreeHost(ids_host_);
    if (prob_host_) cudaFreeHost(prob_host_);
}

void MtpDrafter::add_tensors(blocks::Linear & lin, const MtpWeights & m)
{
    for (blocks::T t : { m.proj, m.norm_e, m.norm_h, m.norm_out, m.block.attn_norm, m.block.ffn_norm, m.block.moe_norm })
        lin.add(t);
    blocks::AttnSharedKv::add_tensors(lin, m.block.attn);
    blocks::LatentMoe::add_tensors(lin, m.block.moe);
}

size_t MtpDrafter::scratch_bytes(const Config & c, const blocks::LatentMoeDims & moe, int n_ctx)
{
    const size_t d = c.d_model, join = d * (4 + 4 + 2 + 4 + 4 + 4 + 2) + 4;   // hidden, x; input(): e, h, pair; a normed row
    const size_t commit = join + blocks::AttnSharedKv::scratch_per_row(c.d_model);
    const size_t draft = join + d * 8 + std::max(blocks::AttnSharedKv::scratch_per_row(c.d_model), moe.scratch_per_row());
    return std::max(ROWS * commit, draft + blocks::AttnSharedKv::scratch_fixed(1, n_ctx, c.index_top_k)) + (16ull << 20);
}

void MtpDrafter::bind_experts(engine::Stage & st)
{
    moe_ = std::make_unique<blocks::LatentMoe>(st.lin(), *st.moe(), st.moe()->n_store() - 1, m_.block.moe, moe_dims_);
}

void MtpDrafter::alloc_slots(engine::Stage & st, int n_slots, int seq_ctx, int spec_rows)
{
    attn_->alloc_slots(st, n_slots, seq_ctx, spec_rows);
    s_.resize(n_slots);
    for (Slot & s : s_) s.h = st.gpu().alloc<float>(c_.d_model);
}

void MtpDrafter::reset(engine::Stage &, int slot) { s_[slot].ready = false; }

void MtpDrafter::ck_buffers(int slot, std::vector<std::pair<float *, size_t>> & out)
{
    out.push_back({ s_[slot].h, (size_t) c_.d_model });
}

void MtpDrafter::input(engine::Stage & st, const int * ids, const float * h, int T, float * x)
{
    engine::Gpu & g = st.gpu();
    blocks::Linear & lin = st.lin();
    const size_t m = g.sc->mark(), n = (size_t) T * c_.d_model;
    float * e = g.sc->alloc(n);
    half * h16 = g.sc->alloc<half>(n), * pair = g.sc->alloc<half>(2 * n);
    dense::q8_rows(lin.q8(w_.token_embd), ids, T, e, g.s);
    norm::rms(h, lin.f32(m_.norm_h), T, c_.d_model, c_.rms_eps, nullptr, h16, g.s);
    mtp::join(e, lin.f32(m_.norm_e), h16, T, 1, c_.d_model, c_.rms_eps, pair, g.s);
    lin.lin(m_.proj, pair, T, x);
    g.sc->release(m);
}

// Trunk rows pos0 .. pos0 + T - 1 were committed (res: their streams): the cache rows of those tokens. Row pos0 pairs
// with the hidden row kept from the commit before; the sequence's first token has none.
void MtpDrafter::commit(engine::Stage & st, int slot, const int32_t * tokens, const float * res, int pos0, int T)
{
    engine::Gpu & g = st.gpu();
    blocks::Linear & lin = st.lin();
    Slot & s = s_[slot];
    const size_t d = c_.d_model, m = g.sc->mark();
    const wide::Read final{ lin.f32(w_.final_res), lin.f32(w_.final_norm), nullptr, nullptr };
    for (int t = 0; t < T; t += ROWS) {
        const int n = std::min(ROWS, T - t), skip = s.ready ? 0 : 1, k = n - skip;
        float * h = g.sc->alloc((size_t) (n + 1) * d);   // h[0] the row before, h[1 + i] row t + i
        wide::Read rd = final;
        rd.y32 = h + d;
        wide::step(const_cast<float *>(res) + (size_t) t * wide::STREAMS * d, n, c_.d_model, {}, rd, {}, c_.rms_eps, g.s);
        if (s.ready) g.copy(h, s.h, d);
        g.copy(s.h, h + (size_t) n * d, d);
        s.ready = true;
        if (k > 0) {
            int * ids = g.sc->alloc<int>(k);
            float * x = g.sc->alloc((size_t) k * d), * a = g.sc->alloc((size_t) k * d);
            half * a16 = g.sc->alloc<half>((size_t) k * d);
            TRUSS_CUDA(cudaMemcpyAsync(ids, tokens + t + skip, sizeof(int32_t) * k, cudaMemcpyHostToDevice, g.s));
            input(st, ids, h + (size_t) skip * d, k, x);
            norm::rms(x, lin.f32(m_.block.attn_norm), k, c_.d_model, c_.rms_eps, a, a16, g.s);
            attn_->store(g, slot, a, a16, pos0 + t + skip - 1, k);
        }
        g.sc->release(m);
    }
}

void MtpDrafter::on_commit(engine::Stage & st, const engine::Chunk & c)
{
    st.gpu().sc->reset();   // the chunk's temporaries are dead; its residual is not in the scratch
    commit(st, c.slot, c.tokens, st.res(), c.pos0, c.T);
}

void MtpDrafter::on_accept(engine::Stage & st, int slot, int n, const engine::Window & w)
{
    if (!n) return;
    st.gpu().sc->reset();
    commit(st, slot, w.tokens, st.res() + (size_t) w.row0 * wide::STREAMS * c_.d_model, w.pos0, n);
}

void MtpDrafter::step(engine::Stage & st, int slot, const int * id, int row)
{
    engine::Gpu & g = st.gpu();
    blocks::Linear & lin = st.lin();
    const Layer & L = m_.block;
    const int d = c_.d_model;
    const float eps = c_.rms_eps;
    const size_t m = g.sc->mark();
    float * x = g.sc->alloc(d), * n32 = g.sc->alloc(d), * u = g.sc->alloc(d), * r = g.sc->alloc(d);
    half * n16 = g.sc->alloc<half>(d), * r16 = g.sc->alloc<half>(d);
    input(st, id, chain_, 1, x);
    norm::rms(x, lin.f32(L.moe_norm), 1, d, eps, r, r16, g.s);
    norm::rms(x, lin.f32(L.attn_norm), 1, d, eps, n32, n16, g.s);
    attn_->forward(g, slot, n32, n16, row, 1, u);
    norm::add_rms(x, u, lin.f32(L.ffn_norm), 1, d, eps, nullptr, n16, g.s);
    moe_->forward(g, r, r16, n16, 1, u, false, st.moe_ws(), st.moe_rows());
    norm::add_rms(x, u, lin.f32(m_.norm_out), 1, d, eps, chain_, n16, g.s);
    lin.lin(w_.output, n16, 1, logits_);
    g.sc->release(m);
}

int MtpDrafter::draft(engine::Stage & st, int slot, int32_t next, int pos, int n, int32_t * out, const Sampling & s, int)
{
    require(s_[slot].ready, "draft() needs a committed position");
    require(n >= 1 && n <= moe::MAX_ROWS, "draft count");
    engine::Gpu & g = st.gpu();
    const auto * sp = static_cast<const sampling::SampleParams *>(s.params);
    st.kv_reserve(pos + n, false);
    st.use_small();
    st.moe()->begin_ring();
    g.sc->reset();
    g.copy(chain_, s_[slot].h, c_.d_model);
    ids_host_[0] = next;
    TRUSS_CUDA(cudaMemcpyAsync(ids_, ids_host_, sizeof(int32_t), cudaMemcpyHostToDevice, g.s));
    int made = 0;
    for (; made < n; ++made) {
        step(st, slot, ids_ + made, pos - 1 + made);
        sampling::argmax_prob(logits_, c_.n_vocab, nullptr, ids_ + made + 1, prob_ + made, g.s);
        if (sp)   // the guess becomes a sample of q; the stop below still reads the argmax's probability
            sampling::draft_sample(logits_, c_.n_vocab, nullptr, c_.n_vocab, *sp, s.counter + made,
                                   s.q + (size_t) made * c_.n_vocab, ids_ + made + 1, g.s);
        if (min_p_ > 0.f) {   // an unsure guess ends the chain and does not enter the window
            TRUSS_CUDA(cudaMemcpyAsync(prob_host_ + made, prob_ + made, sizeof(float), cudaMemcpyDeviceToHost, g.s));
            g.sync();
            if (prob_host_[made] < min_p_) break;
        }
    }
    if (made) TRUSS_CUDA(cudaMemcpyAsync(ids_host_, ids_ + 1, sizeof(int32_t) * made, cudaMemcpyDeviceToHost, g.s));
    g.sync();
    std::copy(ids_host_, ids_host_ + made, out);
    return made;
}

}  // namespace truss::nemochonk

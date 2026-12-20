#include "blocks/attn_shared_kv.h"

#include "engine/stage.h"
#include "kernels/ds41/attn_ops.cuh"
#include "kernels/ds41/indexer.cuh"
#include "kernels/norm/rms_norm.cuh"

#include <algorithm>

namespace truss::blocks {

using S = attn::SharedKv;

namespace {

constexpr size_t SCORE_FLOATS = 16u << 20;   // index scores of one piece of rows (at least one row's)

int piece_rows(int n, int T)   // rows scored at once when n rows are visible
{
    return std::min<int>(T, std::max<size_t>(1, SCORE_FLOATS / n));
}

}  // namespace

size_t AttnSharedKv::scratch_fixed(int max_T, int n_ctx, int top_k)
{
    const size_t scores = std::min((size_t) max_T * n_ctx, std::max<size_t>(SCORE_FLOATS, n_ctx));
    return attn::shared_kv_workspace_bytes(max_T) + scores * 4 + (size_t) max_T * top_k * 4;
}

void AttnSharedKv::alloc_slots(engine::Stage & st, int n_slots, int seq_ctx, int)
{
    engine::Gpu & g = st.gpu();
    n_ctx_ = st.n_ctx();
    half * k = g.alloc<half>((size_t) n_ctx_ * S::D), * v = g.alloc<half>((size_t) n_ctx_ * S::D);
    half * idx = g.alloc<half>((size_t) n_ctx_ * S::ID);
    for (int i = 0; i < n_slots; ++i) {
        const size_t at = (size_t) i * seq_ctx;
        sl_.push_back({ k + at * S::D, v + at * S::D, idx + at * S::ID });
    }
}

void AttnSharedKv::keep(engine::Gpu & g, int slot, const float * in, float * k, float * v, int pos0, int T)
{
    const Slot & L = sl_[slot];
    Scratch & sc = *g.sc;
    const size_t m = sc.mark(), n = T;
    float * ik = sc.alloc(n * S::ID);
    lin_.lin32(w_.idx_k, in, T, ik);
    norm::layer(ik, lin_.f32(w_.idx_k_norm), lin_.f32(w_.idx_k_bias), T, S::ID, eps_, ik, g.s);
    ds41::to_half(k, n * S::D, L.k + (size_t) pos0 * S::D, g.s);
    ds41::to_half(v, n * S::D, L.v + (size_t) pos0 * S::D, g.s);
    ds41::to_half(ik, n * S::ID, L.idx + (size_t) pos0 * S::ID, g.s);
    sc.release(m);
}

void AttnSharedKv::store(engine::Gpu & g, int slot, const float * in, const half * in16, int pos0, int T)
{
    Scratch & sc = *g.sc;
    const size_t m = sc.mark(), n = T;
    float * k = sc.alloc(n * S::D), * v = sc.alloc(n * S::D);
    lin_.lin_multi({ { w_.k, k }, { w_.v, v } }, lin_.quant_for({ w_.k, w_.v }, in16, T, d_), T);
    keep(g, slot, in, k, v, pos0, T);
    sc.release(m);
}

void AttnSharedKv::forward(engine::Gpu & g, int slot, const float * in, const half * in16, int pos0, int T, float * out)
{
    const Slot & L = sl_[slot];
    Scratch & sc = *g.sc;
    const size_t m = sc.mark(), n = T;
    float * q = sc.alloc(n * S::HEADS * S::D), * k = sc.alloc(n * S::D), * v = sc.alloc(n * S::D);
    half * o16 = sc.alloc<half>(n * S::HEADS * S::D);
    lin_.lin_multi({ { w_.q, q }, { w_.k, k }, { w_.v, v } }, lin_.quant_for({ w_.q, w_.k, w_.v }, in16, T, d_), T);
    keep(g, slot, in, k, v, pos0, T);
    void * ws = sc.alloc<unsigned char>(attn::shared_kv_workspace_bytes(T));
    int * idx = nullptr;
    if (pos0 + T > top_k_) {
        idx = sc.alloc<int>(n * top_k_);
        float * iq = sc.alloc(n * S::IH * S::ID), * iw = sc.alloc(n * S::IH), * x = sc.alloc(n * d_);
        norm::layer(in, lin_.f32(w_.idx_q_norm), lin_.f32(w_.idx_q_bias), T, d_, eps_, x, g.s);
        lin_.lin32(w_.idx_q, x, T, iq);
        lin_.lin32(w_.idx_w, in, T, iw);
        const int step = piece_rows(pos0 + T, T);
        float * scores = sc.alloc((size_t) step * (pos0 + T));
        for (int t = 0; t < T; t += step) {
            const int rows = std::min(step, T - t);
            attn::index_scores(iq + (size_t) t * S::IH * S::ID, iw + (size_t) t * S::IH, L.idx, pos0 + t, rows, scores, g.s);
            ds41::select_topk(scores, rows, pos0 + t + rows, top_k_, idx + (size_t) t * top_k_, g.s);
        }
    }
    attn::shared_kv_attention(q, L.k, L.v, idx, top_k_, pos0, T, o16, ws, g.s);
    lin_.lin(w_.out, o16, T, out);
    sc.release(m);
}

void AttnSharedKv::positional(std::vector<Positional> & out) const
{
    const auto add = [&](half * p, int dim) { out.push_back({ p, (size_t) n_ctx_ * dim * sizeof(half), dim * sizeof(half) }); };
    add(sl_[0].k, S::D), add(sl_[0].v, S::D), add(sl_[0].idx, S::ID);
}

}  // namespace truss::blocks

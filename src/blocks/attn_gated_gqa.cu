#include "blocks/attn_gated_gqa.h"

#include "engine/stage.h"

namespace truss::blocks {

void AttnGatedGqa::alloc_slots(engine::Stage & st, int n_slots, int seq_ctx, int spec_rows)
{
    n_ctx_ = st.n_ctx(), seq_ctx_ = seq_ctx;
    const int ring = (s_.window + std::max(st.max_rows(), spec_rows) + 63) / 64 * 64;
    ring_ = s_.window && ring < seq_ctx;
    cap_ = ring_ ? ring : seq_ctx;
    const size_t row = (size_t) s_.HKV * s_.D, n = (ring_ ? (size_t) n_slots * cap_ : (size_t) n_ctx_) * row;
    half * k = st.gpu().alloc<half>(n), * v = st.gpu().alloc<half>(n);
    sl_.resize(n_slots);
    for (int i = 0; i < n_slots; ++i) sl_[i] = { k + (size_t) i * cap_ * row, v + (size_t) i * cap_ * row };
}

void AttnGatedGqa::forward(engine::Gpu & g, int slot, const half * in16, int pos0, int T, float * out)
{
    const Slot & L = sl_[slot];
    Scratch & sc = *g.sc;
    const size_t m = sc.mark(), qd = (size_t) T * s_.H * s_.D, kd = (size_t) T * s_.HKV * s_.D;
    float * q = sc.alloc(qd), * gate = sc.alloc(qd), * k = sc.alloc(kd), * v = sc.alloc(kd);
    half * q16 = sc.alloc<half>(qd), * att16 = sc.alloc<half>(qd);
    lin_.lin_multi({ { w_.q, q }, { w_.gate, gate }, { w_.k, k }, { w_.v, v } }, 
                   lin_.quant_for({ w_.q, w_.gate, w_.k, w_.v }, in16, T, d_), T);
    attn::gated_gqa_prepare(s_, q, k, v, pos0, T, cap_, q16, L.k, L.v, g.s);
    const size_t ws_bytes = attn::gated_gqa_workspace_bytes(s_, T, seq_ctx_);
    void * ws = sc.alloc<unsigned char>(ws_bytes);
    attn::gated_gqa_attention(s_, q16, gate, L.k, L.v, pos0, T, cap_, att16, ws, ws_bytes, g.s);
    lin_.lin(w_.out, att16, T, out);
    sc.release(m);
}

void AttnGatedGqa::ck_buffers(int slot, std::vector<std::pair<float *, size_t>> & out)
{
    if (!ring_) return;
    const size_t n = (size_t) cap_ * s_.HKV * s_.D / 2;   // fp16 pairs as floats: the checkpoint only copies bytes
    out.push_back({ reinterpret_cast<float *>(sl_[slot].k), n });
    out.push_back({ reinterpret_cast<float *>(sl_[slot].v), n });
}

void AttnGatedGqa::positional(std::vector<Positional> & out) const
{
    if (ring_) return;
    const size_t row = (size_t) s_.HKV * s_.D * sizeof(half);
    out.push_back({ sl_[0].k, (size_t) n_ctx_ * row, row });
    out.push_back({ sl_[0].v, (size_t) n_ctx_ * row, row });
}

}  // namespace truss::blocks

#include "blocks/gdp.h"

#include "engine/stage.h"

namespace truss::blocks {

void Gdp::alloc_slots(engine::Stage & st, int n_slots, int, int spec_rows)
{
    engine::Gpu & g = st.gpu();
    const size_t W = spec_rows;
    sl_.resize(n_slots);
    for (Slot & s : sl_) {
        s.state_buf[0] = g.alloc<float>(s_.state_floats());
        s.conv = g.alloc<float>(s_.conv_floats());
        if (!W) continue;
        s.state_buf[1] = g.alloc<float>(s_.state_floats());
        s.conv_snap = g.alloc<float>(s_.conv_floats());
        s.raw = { g.alloc<float>(W * s_.q_dim()), g.alloc<float>(W * s_.k_dim()), g.alloc<float>(W * s_.v_dim()),
                  g.alloc<float>(W * s_.ab_dim()) };
    }
}

void Gdp::copy_rows(engine::Gpu & g, const Rows & to, const Rows & from, int T) const
{
    g.copy(to.q, from.q, (size_t) T * s_.q_dim()), g.copy(to.k, from.k, (size_t) T * s_.k_dim());
    g.copy(to.v, from.v, (size_t) T * s_.v_dim()), g.copy(to.ab, from.ab, (size_t) T * s_.ab_dim());
}

void Gdp::run(engine::Gpu & g, Slot & L, const Rows & x, const float * gate, float * state_out, half * out16, int T)
{
    gdp::conv_silu(s_, x.q, x.k, x.v, lin_.f32(w_.conv), L.conv, T, g.s);
    gdp::recurrence(s_, x.q, x.k, x.v, x.ab, gate, lin_.f32(w_.a), lin_.f32(w_.dt_bias), lin_.f32(w_.norm), eps_,
                    L.state(), state_out, out16, T, g.s);
}

void Gdp::forward(engine::Gpu & g, int slot, const float * in, const half * in16, int T, float * out, bool tentative)
{
    Slot & L = sl_[slot];
    Scratch & sc = *g.sc;
    const size_t m = sc.mark(), n = T;
    const Rows x{ sc.alloc(n * s_.q_dim()), sc.alloc(n * s_.k_dim()), sc.alloc(n * s_.v_dim()), sc.alloc(n * s_.ab_dim()) };
    float * gate = sc.alloc(n * s_.out_dim());
    half * o16 = sc.alloc<half>(n * s_.out_dim());
    lin_.lin_multi({ { w_.q, x.q }, { w_.k, x.k }, { w_.v, x.v }, { w_.gate, gate } },
                   lin_.quant_for({ w_.q, w_.k, w_.v, w_.gate }, in16, T, d_), T);
    lin_.lin32(w_.ab, in, T, x.ab);
    if (tentative) g.copy(L.conv_snap, L.conv, s_.conv_floats()), copy_rows(g, L.raw, x, T);
    run(g, L, x, gate, tentative ? L.state_buf[1 - L.cur] : L.state(), o16, T);
    lin_.lin(w_.out, o16, T, out);
    sc.release(m);
}

void Gdp::reset(engine::Stage & st, int slot)
{
    const Slot & L = sl_[slot];
    engine::Gpu & g = st.gpu();
    TRUSS_CUDA(cudaMemsetAsync(L.state(), 0, sizeof(float) * s_.state_floats(), g.s));
    TRUSS_CUDA(cudaMemsetAsync(L.conv, 0, sizeof(float) * s_.conv_floats(), g.s));
}

void Gdp::accept(engine::Stage & st, int slot, int n, const engine::Window & w)
{
    Slot & L = sl_[slot];
    if (n == w.T) {
        L.cur ^= 1;
        return;
    }
    engine::Gpu & g = st.gpu();
    g.copy(L.conv, L.conv_snap, s_.conv_floats());
    if (n > 0) run(g, L, L.raw, nullptr, L.state(), nullptr, n);
}

void Gdp::ck_buffers(int slot, std::vector<std::pair<float *, size_t>> & out)
{
    out.push_back({ sl_[slot].state(), s_.state_floats() });
    out.push_back({ sl_[slot].conv, s_.conv_floats() });
}

}  // namespace truss::blocks

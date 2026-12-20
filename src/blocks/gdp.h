// Gated delta product mixer: q / k / v / gate projections and the fp32 decay / beta logits of one input, causal conv,
// the recurrence of kernels/gdp with its gated per-head norm, out projection.
//
// Per slot, as in blocks/gdn.h: the recurrent state (two buffers when verify windows run: a window writes the other one,
// so accepting all of it is a flip) and the conv rows. A window also keeps the conv rows from before it and its raw
// projection rows, so accept(n < T) replays the n accepted rows.
#pragma once
#include "blocks/linear.h"
#include "engine/block.h"
#include "kernels/gdp/gdp.cuh"

#include <vector>

namespace truss::blocks {

struct GdpWeights {
    T q = nullptr, k = nullptr, v = nullptr, gate = nullptr, out = nullptr;
    T conv = nullptr, ab = nullptr, a = nullptr, dt_bias = nullptr, norm = nullptr;   // fp32
};

class Gdp : public engine::Stateful {
public:
    Gdp(Linear & lin, const GdpWeights & w, const gdp::Dims & s, int d_model, float eps)
        : lin_(lin), w_(w), s_(s), d_(d_model), eps_(eps)
    {
    }
    static void add_tensors(Linear & lin, const GdpWeights & w)
    {
        for (T t : { w.q, w.k, w.v, w.gate, w.out, w.conv, w.ab, w.a, w.dt_bias, w.norm }) lin.add(t);
    }
    static size_t scratch_per_row(const gdp::Dims & s)
    {
        return (size_t) (s.channels() + s.ab_dim() + s.out_dim()) * 4 + (size_t) s.out_dim() * 2;
    }
    // in, in16 [T][d]: the same normed rows in fp32 and fp16
    void forward(engine::Gpu & g, int slot, const float * in, const half * in16, int T, float * out, bool tentative);

    void alloc_slots(engine::Stage & st, int n_slots, int seq_ctx, int spec_rows) override;
    void reset(engine::Stage & st, int slot) override;
    void accept(engine::Stage & st, int slot, int n, const engine::Window & w) override;
    void ck_buffers(int slot, std::vector<std::pair<float *, size_t>> & out) override;

private:
    struct Rows { float * q, * k, * v, * ab; };   // one chunk's projections
    struct Slot {
        float * state_buf[2] = {};
        int cur = 0;
        float * conv = nullptr, * conv_snap = nullptr;
        Rows raw{};
        float * state() const { return state_buf[cur]; }
    };
    void copy_rows(engine::Gpu & g, const Rows & to, const Rows & from, int T) const;
    void run(engine::Gpu & g, Slot & L, const Rows & x, const float * gate, float * state_out, half * out16, int T);
    Linear & lin_;
    const GdpWeights w_;
    const gdp::Dims s_;
    const int d_;
    const float eps_;
    std::vector<Slot> sl_;
};

}  // namespace truss::blocks

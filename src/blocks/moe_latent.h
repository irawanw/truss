// MoE FFN whose routed experts work in a narrow latent space:
//   out = up(RMSNorm(scale * sum_e w_e expert_e(down r))) + shared(x)
// r is the routing row (the router and the latent projection read it), x the FFN row (only the shared expert reads it):
// a family may take them from different points of the residual. Router: sigmoid + selection bias, top-k renormalized.
#pragma once
#include "blocks/ffn_relu2.h"
#include "blocks/linear.h"
#include "formats/trellis_table.h"
#include "runtime/moe_exec.h"

namespace truss::blocks {

struct LatentMoeWeights {
    T router = nullptr, bias = nullptr, norm = nullptr;   // fp32: [d -> n_expert], [n_expert], [latent]
    T down = nullptr, up = nullptr;                       // d -> latent, latent -> d
    formats::ExpertTable exp_up, exp_down;                // latent -> d_ff -> latent
    Relu2FfnWeights shared;
};

struct LatentMoeDims {
    int d_model, latent, n_expert, topk, d_ff;
    float route_scale, clamp, eps;
    size_t scratch_per_row() const
    {
        return (size_t) n_expert * 4 + topk * 8 + (size_t) latent * 10 + (size_t) d_model * 4 +
               Relu2Ffn::scratch_per_row(d_ff);
    }
};

class LatentMoe {
public:
    // sl: its store layer in the stage's MoeExec
    LatentMoe(Linear & lin, runtime::MoeExec & exec, int sl, const LatentMoeWeights & w, const LatentMoeDims & d)
        : lin_(lin), exec_(exec), sl_(sl), w_(w), d_(d), shared_(lin, w.shared, d.d_ff, d.clamp)
    {
    }
    static void add_tensors(Linear & lin, const LatentMoeWeights & w)
    {
        for (T t : { w.router, w.bias, w.norm, w.down, w.up }) lin.add(t);
        Relu2Ffn::add_tensors(lin, w.shared);
    }
    // route, route16: the routing rows in fp32 and fp16; in16: the FFN rows
    void forward(engine::Gpu & g, const float * route, const half * route16, const half * in16, int T, float * out,
                 bool stream, void * moe_ws, int moe_rows);

private:
    Linear & lin_;
    runtime::MoeExec & exec_;
    const int sl_;
    const LatentMoeWeights & w_;
    const LatentMoeDims d_;
    const Relu2Ffn shared_;
};

}  // namespace truss::blocks

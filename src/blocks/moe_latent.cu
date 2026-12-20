#include "blocks/moe_latent.h"

#include "blocks/moe.h"
#include "kernels/norm/rms_norm.cuh"

namespace truss::blocks {

void LatentMoe::forward(engine::Gpu & g, const float * route, const half * route16, const half * in16, int T, float * out,
                        bool stream, void * moe_ws, int moe_rows)
{
    Scratch & sc = *g.sc;
    const size_t m = sc.mark(), n = T;
    float * logits = sc.alloc(n * d_.n_expert), * wts = sc.alloc(n * d_.topk);
    int * ids = sc.alloc<int>(n * d_.topk);
    float * z = sc.alloc(n * d_.latent), * routed = sc.alloc(n * d_.latent), * y = sc.alloc(n * d_.d_model);
    half * r16 = sc.alloc<half>(n * d_.latent);
    lin_.lin32(w_.router, route, T, logits);
    lin_.lin(w_.down, route16, T, z);
    runtime::MoeExec::Call c{ sl_, z, T, logits, nullptr, lin_.f32(w_.bias), nullptr, ids, wts, routed, stream, moe_ws,
                              moe_rows, &route_sigmoid_bias, false, false, [&] { shared_.forward(g, in16, T, y); } };
    exec_.run(c);
    // the norm of scale * routed is the norm of routed with eps / scale^2
    norm::rms(routed, lin_.f32(w_.norm), T, d_.latent, d_.eps / (d_.route_scale * d_.route_scale), nullptr, r16, g.s);
    lin_.lin(w_.up, r16, T, out);
    ffn::add(out, y, T * d_.d_model, g.s);
    sc.release(m);
}

}  // namespace truss::blocks

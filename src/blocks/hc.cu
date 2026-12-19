#include "blocks/hc.h"

#include "kernels/hc/hc_prefill.cuh"

#include <cstdlib>
#include <vector>

namespace truss::blocks {

namespace {
// Phase 1's two hyper-connection fusions, each off until its gate: TRUSS_HC_SILU folds the down projection's silu
// into the gemv that produces its input, TRUSS_HC_COLLAPSE folds the stream collapse into the up projection's launch.
bool hc_silu()
{
    static const bool v = [] { const char * e = std::getenv("TRUSS_HC_SILU"); return e && std::atoi(e); }();
    return v;
}
bool hc_collapse()
{
    static const bool v = [] { const char * e = std::getenv("TRUSS_HC_COLLAPSE"); return e && std::atoi(e); }();
    return v;
}
bool hc_upmix()   // X3.2: prefill up projection + collapse in one kernel (hc::up_mix)
{
    static const bool v = [] { const char * e = std::getenv("TRUSS_HC_UPMIX"); return e && std::atoi(e); }();
    return v;
}
bool hc_upmix_p8()   // X3.2 S4b.2: TF plain8 hc_up + collapse fused port (TRUSS_TF_HCUPMIX=1)
{
    static const bool v = [] { const char * e = std::getenv("TRUSS_TF_HCUPMIX"); return e && std::atoi(e); }();
    return v;
}
bool prod_fuse()   // X3.2 S4c: producer fused into the preceding op at decode rows (TRUSS_TF_PROD_FUSE=1)
{
    static const bool v = [] { const char * e = std::getenv("TRUSS_TF_PROD_FUSE"); return e && std::atoi(e); }();
    return v;
}
bool dec_prod_fuse()   // X3.2 S4d: rot producers fused into collapse / attn combine (TRUSS_TF_DEC_PROD_FUSE=1)
{
    static const bool v = [] { const char * e = std::getenv("TRUSS_TF_DEC_PROD_FUSE"); return e && std::atoi(e); }();
    return v;
}
bool hc_inject()   // X3.2 E5c: inject projection fused into combine_norm (prefill FP16 path, hc == 4)
{
    static const bool v = [] { const char * e = std::getenv("TRUSS_HC_INJECT"); return e && std::atoi(e); }();
    return v;
}
}  // namespace

void Hc::mix(const HcWeights & h, const float * res, int T, float * mixed, half * mixed16, float * inject,
             const float * cout, const float * cinj, const uint32_t * prod_isign)
{
    Scratch & sc = *g_.sc;
    const size_t m = sc.mark();
    // both fusions live in the fp16-activation gemv at decode rows
    const bool gemv_ok = lin_.act() == Activations::FP16 && T <= dense::GEMV_ROWS && dense::mma_on();
    const bool silu_epi = gemv_ok && hc_silu();
    // the head's connection has its up matrix in the q8 table but not as an uploaded fp16 tensor: shapes from there
    // X3.2 E4c: a plain8 up matrix has no q8_ entry; the plain8 GEMM + collapse() below handles it instead.
    const bool up_plain8 = lin_.has_plain8(h.up);
    const dense::Q8Matrix & wup = up_plain8 ? dense::Q8Matrix{ nullptr, nullptr, d_.hc_rank, d_.hc_dim() }
                                            : lin_.q8(h.up);
    const bool collapse_epi = !up_plain8 && gemv_ok && hc_collapse() &&
                              dense::up_collapse_ok(wup.in, wup.out, d_.hc, d_.d_model);
    float * rstd = sc.alloc((size_t) T * d_.hc);
    float * lo = silu_epi ? nullptr : sc.alloc((size_t) T * d_.hc_rank);   // the epilogue makes it dead
    half * lo16 = sc.alloc<half>((size_t) T * d_.hc_rank);
    const bool upmix = !up_plain8 && !collapse_epi && lin_.act() == Activations::FP16 && T > dense::GEMV_ROWS &&
                       hc_upmix() && hc::up_mix_ok(wup.in, wup.out, d_.hc, d_.d_model);
    // X3.2 S4b.2: plain8 up + collapse fused (TF hc_up_mix port; hc_up shape 256x8192, d_model 2048, hc 4)
    const bool upmix_p8 = up_plain8 && hc_upmix_p8() && lin_.act() == Activations::FP16 && T > dense::GEMV_ROWS &&
                          d_.hc == 4 && d_.d_model == 2048 && wup.in == d_.hc_rank && wup.out == d_.hc_dim();
    float * gate = collapse_epi || upmix || upmix_p8 ? nullptr : sc.alloc((size_t) T * d_.hc_dim());
    bool inject_done = false;   // X3.2 E5c: inject already written by the fused combine_norm_inject
    Linear::Act xa;
    if (lin_.act() == Activations::Q8_1) {
        xa.q = sc.alloc<int8_t>((size_t) T * d_.hc_dim());
        xa.d = sc.alloc<half>((size_t) T * d_.hc_dim() / 32);
        if (cout) hc::combine_norm_q8(const_cast<float *>(res), cout, cinj, lin_.f32(h.norm), T, d_.hc, d_.d_model, d_.eps,
                                      rstd, xa.q, xa.d, g_.s);
        else hc::norm_q8(res, lin_.f32(h.norm), T, d_.hc, d_.d_model, d_.eps, rstd, xa.q, xa.d, g_.s);
    } else {
        half * xn16 = sc.alloc<half>((size_t) T * d_.hc_dim());
        // X3.2 E5c: fused inject (prefill only; decode keeps the gemv path, silu_epi/collapse_epi are decode-only)
        const dense::Q8Matrix * winj = nullptr;
        bool fused_inj = false;
        if (hc_inject() && !silu_epi && T > dense::GEMV_ROWS && cout && h.inject && d_.hc == 4) {
            const dense::Q8Matrix & w = lin_.q8(h.inject);
            if (w.in == d_.hc_dim() && w.out == d_.hc) {
                winj = &w;
                fused_inj = true;
            }
        }
        if (fused_inj) {
            float * parts = sc.alloc((size_t) T * d_.hc * d_.hc);
            hc::combine_norm_inject(const_cast<float *>(res), cout, cinj, lin_.f32(h.norm), T, d_.hc, d_.d_model,
                                    d_.eps, xn16, rstd, winj->q, winj->d, parts, g_.s);
            hc::inject_reduce(parts, inject, T, d_.hc, g_.s);
        } else if (cout) hc::combine_norm(const_cast<float *>(res), cout, cinj, lin_.f32(h.norm), T, d_.hc, d_.d_model,
                                          d_.eps, xn16, rstd, g_.s);
        else hc::norm(res, lin_.f32(h.norm), T, d_.hc, d_.d_model, d_.eps, xn16, rstd, g_.s);
        xa = lin_.quant(xn16, T, d_.hc_dim());
        // fused_inj must skip the inject GEMM below; carry it through the silu branch scope
        if (fused_inj) inject_done = true;
    }
    const float inv_hc = 1.f / d_.hc;
    // X3.2 S4c: at T==1 with a plain8 up, silu also emits the up producer's codes (TF readout carries
    // up_rot256_warp0 the same way); the up GEMV below consumes them directly. Prefill unchanged.
    int8_t * xq_up = nullptr;
    float * xamax_up = nullptr;
    int * xsum_up = nullptr;
    if (silu_epi) {   // the down projection writes silu(lo) as fp16 itself; inject shares the launch
        std::vector<Linear::Proj> ps = { { h.down, nullptr } };
        if (h.inject) ps.push_back({ h.inject, inject });
        lin_.lin_multi_silu(ps, lo16, inv_hc, xa, T);
    } else {
        if (inject_done) lin_.lin(h.down, xa, T, lo);
        else if (h.inject) lin_.lin_multi({ { h.down, lo }, { h.inject, inject } }, xa, T);   // inject reads the same xa
        else lin_.lin(h.down, xa, T, lo);
        if (up_plain8 && prod_fuse() && T == 1) {
            xq_up = sc.alloc<int8_t>((size_t) d_.hc_rank);
            xamax_up = sc.alloc<float>(1);
            xsum_up = sc.alloc<int>(1);
            dense::plain8_silu_produce(lo, inv_hc, 1, lin_.plain8_signs(h.up), lo16, xq_up, xamax_up, xsum_up, g_.s);
        } else
            hc::silu(lo, T * d_.hc_rank, inv_hc, lo16, g_.s);
    }
    // X3.2 S4d: collapse + following in-proj producer in one kernel (attn_hc readout at T==1 only;
    // the S10c trace feeder for the in-proj rot producer is collapse_kernel, 40/token).
    auto collapse_prod = [&](const float * r, const float * rstd_, const float * gate_, int T_, float * mx,
                             half * mx16, const uint32_t * pisign, const HcWeights & hh) {
        if (pisign && dec_prod_fuse() && T_ == 1 && d_.hc == 4 && d_.d_model == 2048) {
            int8_t * xq;
            float * xamax;
            int * xsum;
            lin_.p8_prod_arm(pisign, d_.d_model, xq, xamax, xsum);
            dense::plain8_collapse_produce(r, rstd_, lin_.f32(hh.norm), gate_, d_.hc, d_.d_model, mx, mx16, pisign,
                                           xq, xamax, xsum, g_.s);
        } else
            hc::collapse(r, rstd_, lin_.f32(hh.norm), gate_, T_, d_.hc, d_.d_model, mx, mx16, g_.s);
    };
    if (collapse_epi)   // gate stays in the CTA that computed it; mixed and mixed16 come out of the gemv
        dense::q8_gemv_a16_up_collapse(wup, lo16, T, res, rstd, lin_.f32(h.norm), mixed, mixed16, d_.hc, d_.d_model, g_.s);
    else if (upmix)   // gate stays in registers; mixed / mixed16 as collapse() writes them
        hc::up_mix(wup.q, wup.d, wup.in, wup.out, lo16, T, res, rstd, lin_.f32(h.norm), d_.hc, d_.d_model, mixed,
                   mixed16, g_.s);
    else if (upmix_p8) {   // X3.2 S4b.2: producer on lo16, fused plain8 hc_up GEMM + collapse (no gate round-trip)
        const dense::Plain8Matrix & wup8 = lin_.plain8_mat(h.up);
        int8_t * xq = sc.alloc<int8_t>((size_t) T * wup8.in);
        float * xamax = sc.alloc<float>(T);
        int * xsum = sc.alloc<int>(T);
        dense::plain8_produce(lo16, T, wup8.in, lin_.plain8_signs(h.up), xq, xamax, xsum, g_.s);
        dense::plain8_hc_up_mix(wup8, xq, xamax, xsum, T, res, rstd, lin_.f32(h.norm), mixed, mixed16, g_.s);
    } else if (xq_up) {   // X3.2 S4c: silu already produced the up codes; u1 GEMV + collapse as before
        dense::plain8_gemv_u1(lin_.plain8_mat(h.up), xq_up, xamax_up, xsum_up, gate, g_.s);
        collapse_prod(res, rstd, gate, T, mixed, mixed16, prod_isign, h);
    } else {
        lin_.lin(h.up, lo16, T, gate);
        collapse_prod(res, rstd, gate, T, mixed, mixed16, prod_isign, h);
    }
    sc.release(m);
}

void Hc::combine(float * res, const float * out, const float * inject, int T)
{
    hc::combine(res, out, inject, T, d_.hc, d_.d_model, g_.s);
}

void Hc::expand(const float * emb, int T, float * res) { hc::expand(emb, T, d_.hc, d_.d_model, res, g_.s); }

}  // namespace truss::blocks

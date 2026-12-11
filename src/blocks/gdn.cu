#include "blocks/gdn.h"

#include "engine/stage.h"

#include <cstdlib>
#include "kernels/gdn/gdn_prefill.cuh"
#include "kernels/gdn/gdn_prepare.cuh"

namespace truss::blocks {

void Gdn::add_tensors(Linear & lin, const GdnWeights & w)
{
    for (T t : { w.qkv, w.gate, w.conv1d, w.dt_bias, w.a, w.beta, w.alpha, w.norm, w.out }) lin.add(t);
}

void Gdn::alloc_slots(engine::Stage & st, int n_slots, int, int spec_rows)
{
    engine::Gpu & g = st.gpu();
    const size_t W = spec_rows;
    s_.resize(n_slots);
    for (Slot & s : s_) {
        s.state_buf[0] = g.alloc<float>(d_.state_floats());
        if (W) s.state_buf[1] = g.alloc<float>(d_.state_floats());
        s.conv = g.alloc<float>(d_.conv_floats());
        if (W) {
            s.conv_snap = g.alloc<float>(d_.conv_floats());
            s.raw_qkv = g.alloc<float>(W * d_.conv_dim());
            s.raw_alpha = g.alloc<float>(W * d_.v_heads);
            s.raw_beta = g.alloc<float>(W * d_.v_heads);
        }
    }
}

void Gdn::forward(engine::Gpu & g, int slot, const half * in16, int T, float * out, bool tentative)
{
    Slot & L = s_[slot];
    Scratch & sc = *g.sc;
    const size_t m = sc.mark();
    const gdn::Dims dm{ d_.groups, d_.v_heads, d_.state, d_.conv };
    const int kd = d_.key_dim(), vd = d_.value_dim(), Hv = d_.v_heads;
    float * qkv = sc.alloc((size_t) T * d_.conv_dim()), * z = sc.alloc((size_t) T * vd);
    float * alpha = sc.alloc((size_t) T * Hv), * beta_raw = sc.alloc((size_t) T * Hv);
    float * q = sc.alloc((size_t) T * kd), * k = sc.alloc((size_t) T * kd), * v = sc.alloc((size_t) T * vd);
    float * gt = sc.alloc((size_t) T * Hv), * beta = sc.alloc((size_t) T * Hv);
    float * core = sc.alloc((size_t) T * vd);
    half * o16 = sc.alloc<half>((size_t) T * vd);
    const Linear::Act ia = lin_.quant(in16, T, d_.d_model);
    lin_.lin_multi({ { w_.qkv, qkv }, { w_.gate, z }, { w_.alpha, alpha }, { w_.beta, beta_raw } }, ia, T);
    if (tentative) {   // accept() may redo the accepted rows from these
        g.copy(L.conv_snap, L.conv, d_.conv_floats());
        g.copy(L.raw_qkv, qkv, (size_t) T * d_.conv_dim());
        g.copy(L.raw_alpha, alpha, (size_t) T * Hv);
        g.copy(L.raw_beta, beta_raw, (size_t) T * Hv);
    }
    // X3.2 port P-A: TensorFold TPR chain (TRUSS_GDN_TPR=1, prefill rows only; decode/graph keeps delta_rule)
    static const bool gdn_tpr = [] { const char * e = std::getenv("TRUSS_GDN_TPR"); return e && std::atoi(e); }();
    // X3.2 S2 (PLAYBOOK 11.3): TensorFold front+norm port (TRUSS_TF_GDN_FRONT=1) feeding the TPR chain its gb
    // pairs directly; only the (16,32) geometry, prefill non-tentative (same gate as TPR). Default path unchanged.
    static const bool tf_front = [] { const char * e = std::getenv("TRUSS_TF_GDN_FRONT"); return e && std::atoi(e); }();
    const bool use_tf = tf_front && gdn_tpr && T > 1 && d_.state == 128 && d_.groups == 16 && Hv == 32 && !tentative;
    // X3.2 S4c: at T==1 with a plain8 out, the decode norm also emits the out producer's codes (TF launches
    // its rot_4096_32 standalone after fn_gdn_norm; fused here). Prefill (use_tf) unchanged.
    static const bool prod_fuse = [] { const char * e = std::getenv("TRUSS_TF_PROD_FUSE"); return e && std::atoi(e); }();
    static const bool rows8 = [] { const char * e = std::getenv("TRUSS_TF_GDN_ROWS8"); return e && std::atoi(e); }();   // X3.2 S12
    bool fuse_ssm = false;
    if (use_tf) {
        float * gb = sc.alloc((size_t) T * Hv * 2);
        gdn::front_tf(dm, qkv, L.conv, lin_.f32(w_.conv1d), alpha, beta_raw, lin_.f32(w_.dt_bias), lin_.f32(w_.a), T,
                      d_.eps, q, k, v, gb, g.s);
        gdn::conv_shift(dm, qkv, L.conv, T, g.s);
        gdn::delta_rule_gb(q, k, v, gb, L.state(), L.state(), core, T, d_.groups, Hv, g.s);
        gdn::output_norm_tf(dm, core, z, lin_.f32(w_.norm), T, d_.eps, o16, g.s);
    } else {
        gdn::prepare(dm, qkv, lin_.f32(w_.conv1d), L.conv, alpha, beta_raw, lin_.f32(w_.dt_bias), lin_.f32(w_.a), T,
                     d_.eps, q, k, v, gt, beta, g.s);
        if (gdn_tpr && T > 1 && d_.state == 128 && d_.groups == 16 && (Hv == 32 || Hv == 48) && !tentative) {
            float * gb = sc.alloc((size_t) T * Hv * 2);
            gdn::make_gb(gt, beta, gb, T * Hv, g.s);
            gdn::delta_rule_gb(q, k, v, gb, L.state(), L.state(), core, T, d_.groups, Hv, g.s);
        } else if (rows8 && T == 1 && !tentative && d_.state == 128 && d_.groups == 16 && Hv == 32)
            gdn::delta_rule_rows8(q, k, v, gt, beta, L.state(), L.state(), core, d_.groups, Hv, g.s);
        else
            gdn::delta_rule(q, k, v, gt, beta, L.state(), tentative ? L.state_buf[1 - L.cur] : L.state(), core, T,
                            d_.groups, Hv, g.s);
        fuse_ssm = prod_fuse && T == 1 && !tentative && vd == 4096 && lin_.has_plain8(w_.out);
        if (fuse_ssm) {
            int8_t * xq = sc.alloc<int8_t>((size_t) vd);
            float * xamax = sc.alloc<float>(1);
            int * xsum = sc.alloc<int>(1);
            dense::plain8_norm_produce(core, z, lin_.f32(w_.norm), d_.eps, 1, lin_.plain8_signs(w_.out), o16, xq, xamax,
                                       xsum, g.s);
            lin_.lin_p8_preprod(w_.out, xq, xamax, xsum, out);
        } else
            gdn::output_norm(dm, core, z, lin_.f32(w_.norm), T, d_.eps, o16, g.s);
    }
    if (!fuse_ssm) lin_.lin(w_.out, o16, T, out);
    sc.release(m);
}

void Gdn::reset(engine::Stage & st, int slot)
{
    Slot & L = s_[slot];
    engine::Gpu & g = st.gpu();
    TRUSS_CUDA(cudaMemsetAsync(L.state(), 0, sizeof(float) * d_.state_floats(), g.s));
    TRUSS_CUDA(cudaMemsetAsync(L.conv, 0, sizeof(float) * d_.conv_floats(), g.s));
}

void Gdn::accept(engine::Stage & st, int slot, int n, const engine::Window & w)
{
    Slot & L = s_[slot];
    if (n == w.T) {   // the window's final state is the other buffer
        L.cur ^= 1;
        return;
    }
    engine::Gpu & g = st.gpu();
    g.copy(L.conv, L.conv_snap, d_.conv_floats());   // conv rows from before the window, then the accepted rows again
    if (n == 0) return;   // 0 rows would launch the prepare and the delta rule on an empty grid
    Scratch & sc = *g.sc;
    const size_t m = sc.mark();
    const gdn::Dims dm{ d_.groups, d_.v_heads, d_.state, d_.conv };
    const int kd = d_.key_dim(), vd = d_.value_dim(), Hv = d_.v_heads;
    float * q = sc.alloc((size_t) n * kd), * k = sc.alloc((size_t) n * kd), * v = sc.alloc((size_t) n * vd);
    float * gt = sc.alloc((size_t) n * Hv), * beta = sc.alloc((size_t) n * Hv), * core = sc.alloc((size_t) n * vd);
    gdn::prepare(dm, L.raw_qkv, lin_.f32(w_.conv1d), L.conv, L.raw_alpha, L.raw_beta, lin_.f32(w_.dt_bias),
                 lin_.f32(w_.a), n, d_.eps, q, k, v, gt, beta, g.s);
    gdn::delta_rule(q, k, v, gt, beta, L.state(), L.state(), core, n, d_.groups, Hv, g.s);
    sc.release(m);
}

void Gdn::ck_buffers(int slot, std::vector<std::pair<float *, size_t>> & out)
{
    out.push_back({ s_[slot].state(), d_.state_floats() });
    out.push_back({ s_[slot].conv, d_.conv_floats() });
}

}  // namespace truss::blocks

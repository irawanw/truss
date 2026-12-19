#include "blocks/attn_dsa.h"

#include "engine/stage.h"
#include "kernels/dsa/dsa_prepare.cuh"

#include <algorithm>

namespace truss::blocks {

template <class S> void Dsa<S>::add_tensors(Linear & lin, const DsaWeights & w)
{
    for (T t : { w.q, w.k, w.v, w.out, w.q_norm, w.k_norm, w.idx_q, w.idx_k, w.idx_q_norm, w.idx_k_norm }) lin.add(t);
}

template <class S> size_t Dsa<S>::scratch_per_row()
{
    const size_t qd = (size_t) S::H * S::D;
    return qd * (8 + 2 + 4 + 2) + (size_t) S::HKV * S::D * 8 + (size_t) S::IH * S::ID * 6 + S::ID * 4 +
           S::ROPE_DIMS * 4 + S::TOP_BLOCKS * 4 + 4;
}

template <class S> size_t Dsa<S>::scratch_fixed(int T, int n_ctx)
{
    return dsa::select_workspace_bytes<S>(T, n_ctx) + dsa::attention_workspace_bytes<S>(T);
}

template <class S> void Dsa<S>::alloc_slots(engine::Stage & st, int n_slots, int seq_ctx, int spec_rows)
{
    engine::Gpu & g = st.gpu();
    n_ctx_ = st.n_ctx();
    const size_t kvn = (size_t) n_ctx_ * S::HKV * S::D, rowkv = (size_t) S::HKV * S::D;
    Slot s0;
    const size_t row8_bytes = (size_t) dsa::KvCache::kv8_row_bytes(S::HKV, S::D);
    if (kv8_) {   // X3.2 S7: TensorFold Row8 rows: 544 B per cell per layer instead of 2,048 (HKV = 2, D = 256)
        s0.kv.k8 = g.alloc<uint8_t>((size_t) n_ctx_ * row8_bytes), s0.kv.v8 = g.alloc<uint8_t>((size_t) n_ctx_ * row8_bytes);
    } else if (int8_) {   // Strata's int8 KV: 1,056 B per cell per layer instead of 2,048 (TRACKER #87)
        s0.kv.kq = g.alloc<int8_t>(kvn), s0.kv.vq = g.alloc<int8_t>(kvn);
        s0.kv.ks = g.alloc<half>(kvn / dsa::KV_GROUP), s0.kv.vs = g.alloc<half>(kvn / dsa::KV_GROUP);
    } else {
        s0.kv.k16 = g.alloc<half>(kvn), s0.kv.v16 = g.alloc<half>(kvn);
    }
    s0.idx_k = g.alloc<half>((size_t) (n_ctx_ / S::RATIO) * S::ID);
    s_.assign(n_slots, s0);
    for (int k = 0; k < n_slots; ++k) {   // slot k: positions k * seq_ctx .. of the shared arrays
        Slot & s = s_[k];
        const size_t off = (size_t) k * seq_ctx;
        if (s.kv.kq) s.kv.kq += off * rowkv, s.kv.vq += off * rowkv, s.kv.ks += off * rowkv / dsa::KV_GROUP,
                     s.kv.vs += off * rowkv / dsa::KV_GROUP;
        if (s.kv.k8) s.kv.k8 += off * row8_bytes, s.kv.v8 += off * row8_bytes;
        if (s.kv.k16) s.kv.k16 += off * rowkv, s.kv.v16 += off * rowkv;
        s.idx_k += off / S::RATIO * S::ID;
        s.idx_partial = g.alloc<float>(partial_floats());
        if (spec_rows) s.partial_snap = g.alloc<float>(partial_floats()), s.raw_ik = g.alloc<float>((size_t) spec_rows * S::ID);
    }
}

template <class S>
void Dsa<S>::forward(engine::Gpu & g, int slot, const half * in16, int pos0, int T, float * out, bool tentative,
                     const dsa::RopePos & rp_in, const engine::RowMap * rows, const float2 * cs_pre)
{
    dsa::RopePos rp = rp_in;
    rp.sec = d_.rope_sec;
    Slot & L = s_[slot];
    Scratch & sc = *g.sc;
    const size_t m = sc.mark();
    constexpr int H = S::H, D = S::D, Hkv = S::HKV, IH = S::IH, ID = S::ID;
    float * qfull = sc.alloc((size_t) T * H * 2 * D);
    float * k = sc.alloc((size_t) T * Hkv * D), * v = sc.alloc((size_t) T * Hkv * D);
    float * iq = sc.alloc((size_t) T * IH * ID), * ik = sc.alloc((size_t) T * ID);
    float2 * cs = cs_pre ? const_cast<float2 *>(cs_pre) : sc.alloc<float2>((size_t) T * S::ROPE_DIMS / 2);   // X3.2 S11
    half * q16 = sc.alloc<half>((size_t) T * H * D), * iq16 = sc.alloc<half>((size_t) T * IH * ID);
    float * gate = sc.alloc((size_t) T * H * D);
    int * blocks = sc.alloc<int>((size_t) T * S::TOP_BLOCKS), * n_blocks = sc.alloc<int>(T);
    half * att16 = sc.alloc<half>((size_t) T * H * D);
    const Linear::Act ia = lin_.quant(in16, T, d_.d_model);
    lin_.lin_multi({ { w_.q, qfull }, { w_.k, k }, { w_.v, v }, { w_.idx_q, iq }, { w_.idx_k, ik } }, ia, T);
    engine::require(!rows || !rp.pos3, "Dsa: a cross-slot pass is text-only");
    engine::require(!rows || !tentative || !rows->batched,
                    "Dsa: a tentative cross-slot pass needs the per-row path (TRUSS_XSLOT_MIXER=0)");
    if (tentative) {
        if (rows) {   // I8: snapshot each involved slot and keep its group's raw keys (groups are contiguous rows)
            for (int t0 = 0; t0 < T; ) {
                int t1 = t0 + 1;
                while (t1 < T && rows->slot_h[t1] == rows->slot_h[t0]) ++t1;
                Slot & R = s_[rows->slot_h[t0]];
                g.copy(R.partial_snap, R.idx_partial, partial_floats());
                g.copy(R.raw_ik, ik + (size_t) t0 * ID, (size_t) (t1 - t0) * ID);
                t0 = t1;
            }
        } else {
            g.copy(L.partial_snap, L.idx_partial, partial_floats());
            g.copy(L.raw_ik, ik, (size_t) T * ID);
        }
    }
    if (rows && rows->batched) {   // I5: one launch per kernel for the chunk, each row on ITS OWN slot's caches
        engine::require(rows->T == T, "Dsa: RowMap T does not match the chunk");
        std::vector<dsa::KvCache> kvv;
        std::vector<half *> ikh;
        std::vector<float *> pth;
        for (const Slot & R : s_) kvv.push_back(R.kv), ikh.push_back(R.idx_k), pth.push_back(R.idx_partial);
        kv_tab_.ensure(g, kvv), idxk_ptrs_.ensure(g, ikh), part_ptrs_.ensure(g, pth);
        idxk_h_ = ikh;   // host mirror: a row over TOP_BLOCKS blocks is selected one at a time, against its own cache
        dsa::RopePos rr = rp;
        rr.pos_arr = rows->pos, rr.delta = 0;   // 1-D, row t at its own position (the require above rules out mrope)
        dsa::rope_table<S>(0, T, d_.rope_base, cs, rr, g.s);
        dsa::prepare_qkv_rows<S>(qfull, k, v, lin_.f32(w_.q_norm), lin_.f32(w_.k_norm), cs, rows->pos, kv_tab_.dev(), T,
                                 d_.eps, q16, gate, g.s);
        dsa::prepare_index_rows<S>(iq, ik, lin_.f32(w_.idx_q_norm), lin_.f32(w_.idx_k_norm), cs, d_.rope_base,
                                   rows->pos, rows->slot, part_ptrs_.dev(), idxk_ptrs_.dev(), T, d_.eps, iq16, g.s);
        int pmax = 0;
        for (int t = 0; t < T; ++t) pmax = std::max(pmax, rows->pos_h[t]);
        const size_t ws_bytes = dsa::select_workspace_bytes<S>(T, pmax + 1);
        void * ws = sc.alloc<unsigned char>(ws_bytes);
        const size_t aws_bytes = dsa::attention_workspace_bytes<S>(T);
        void * aws = aws_bytes ? sc.alloc<unsigned char>(aws_bytes) : nullptr;
        dsa::select_rows<S>(iq16, idxk_h_.data(), rows->slot_h, rows->pos, rows->pos_h, T, blocks, n_blocks, ws,
                            ws_bytes, g.s);
        dsa::attention_rows<S>(q16, gate, kv_tab_.dev(), rows->pos, rows->pos_h, blocks, n_blocks, T, att16, aws,
                               aws_bytes, g.s);
        lin_.lin(w_.out, att16, T, out);
        sc.release(m);
        return;
    }
    if (rows) {
        // I3 cross-slot pass: rows->T rows, row t = one step of slot rows->slot_h[t] at position rows->pos_h[t].
        // Everything above (the quant and the five projections) ran once for the whole chunk; every kernel below
        // touches a per-slot array, so it runs per row against that row's slot and position.
        engine::require(rows->T == T, "Dsa: RowMap T does not match the chunk");
        int pmax = 0;
        for (int t = 0; t < T; ++t) pmax = std::max(pmax, rows->pos_h[t]);
        const size_t ws_bytes = dsa::select_workspace_bytes<S>(T, pmax + 1);
        void * ws = sc.alloc<unsigned char>(ws_bytes);
        const size_t aws_bytes = dsa::attention_workspace_bytes<S>(T);
        void * aws = aws_bytes ? sc.alloc<unsigned char>(aws_bytes) : nullptr;
        for (int t = 0; t < T; ++t) {
            Slot & R = s_[rows->slot_h[t]];
            const int p = rows->pos_h[t];
            float2 * cs_t = cs + (size_t) t * S::ROPE_DIMS / 2;
            dsa::rope_table<S>(p, 1, d_.rope_base, cs_t, rp, g.s);
            dsa::prepare_qkv<S>(qfull + (size_t) t * H * 2 * D, k + (size_t) t * Hkv * D, v + (size_t) t * Hkv * D,
                                lin_.f32(w_.q_norm), lin_.f32(w_.k_norm), cs_t, p, 1, d_.eps, q16 + (size_t) t * H * D,
                                gate + (size_t) t * H * D, R.kv, g.s);
            dsa::prepare_index<S>(iq + (size_t) t * IH * ID, ik + (size_t) t * ID, lin_.f32(w_.idx_q_norm),
                                  lin_.f32(w_.idx_k_norm), cs_t, d_.rope_base, p, 1, d_.eps, R.idx_partial,
                                  iq16 + (size_t) t * IH * ID, R.idx_k, rp, g.s);
            dsa::select<S>(iq16 + (size_t) t * IH * ID, R.idx_k, p, 1, blocks + (size_t) t * S::TOP_BLOCKS, n_blocks + t,
                           ws, ws_bytes, g.s);
            dsa::attention<S>(q16 + (size_t) t * H * D, gate + (size_t) t * H * D, R.kv,
                              blocks + (size_t) t * S::TOP_BLOCKS, n_blocks + t, p, 1, att16 + (size_t) t * H * D, aws,
                              aws_bytes, g.s);
        }
        lin_.lin(w_.out, att16, T, out);
        sc.release(m);
        return;
    }
    if (!cs_pre) dsa::rope_table<S>(pos0, T, d_.rope_base, cs, rp, g.s);   // X3.2 S11: shared table already built
    dsa::prepare_qkv<S>(qfull, k, v, lin_.f32(w_.q_norm), lin_.f32(w_.k_norm), cs, pos0, T, d_.eps, q16, gate, L.kv, g.s);
    dsa::prepare_index<S>(iq, ik, lin_.f32(w_.idx_q_norm), lin_.f32(w_.idx_k_norm), cs, d_.rope_base, pos0, T, d_.eps,
                          L.idx_partial, iq16, L.idx_k, rp, g.s);
    const int ceil_pos = T == 1 ? dsa::decode_ceiling() : 0;   // graph decode: the workspace of the ceiling (X3.2)
    const size_t ws_bytes = dsa::select_workspace_bytes<S>(T, (ceil_pos > pos0 ? ceil_pos : pos0) + T);
    void * ws = sc.alloc<unsigned char>(ws_bytes);
    dsa::select<S>(iq16, L.idx_k, pos0, T, blocks, n_blocks, ws, ws_bytes, g.s);
    const size_t aws_bytes = dsa::attention_workspace_bytes<S>(T);
    void * aws = aws_bytes ? sc.alloc<unsigned char>(aws_bytes) : nullptr;
    // X3.2 S4d: at T==1 with TRUSS_TF_DEC_PROD_FUSE=1 and a plain8 out-proj, the combine epilogue also
    // emits the out-proj producer codes; lin() below then skips its own producer launch.
    static const bool dec_prod_fuse = [] { const char * e = std::getenv("TRUSS_TF_DEC_PROD_FUSE"); return e && std::atoi(e); }();
    const uint32_t * pisign = nullptr;
    int8_t * pxq = nullptr;
    float * pamax = nullptr;
    int * pxsum = nullptr;
    if (dec_prod_fuse && T == 1 && lin_.has_plain8(w_.out) && H * D == 4096) {
        pisign = lin_.plain8_signs(w_.out);
        lin_.p8_prod_arm(pisign, H * D, pxq, pamax, pxsum);
    }
    dsa::attention<S>(q16, gate, L.kv, blocks, n_blocks, pos0, T, att16, aws, aws_bytes, g.s, pisign, pxq, pamax, pxsum);
    lin_.lin(w_.out, att16, T, out);
    sc.release(m);
}

// the indexer's open block: the snapshot plus the accepted rows' raw keys (K/V rows need nothing: rewritten later)
template <class S> void Dsa<S>::accept(engine::Stage & st, int slot, int n, const engine::Window & w)
{
    if (n == w.T) return;
    Slot & L = s_[slot];
    st.gpu().copy(L.idx_partial, L.partial_snap, partial_floats());
    if (n > 0) dsa::carry_partial<S>(L.raw_ik, w.pos0, n, L.idx_partial, st.gpu().s);
}

template <class S> void Dsa<S>::ck_buffers(int slot, std::vector<std::pair<float *, size_t>> & out)
{
    out.push_back({ s_[slot].idx_partial, partial_floats() });
}

template <class S> void Dsa<S>::positional(std::vector<Positional> & out) const
{
    const Slot & s = s_[0];
    const size_t row = s.kv.kv8() ? (size_t) dsa::KvCache::kv8_row_bytes(S::HKV, S::D)
                                  : (size_t) S::HKV * S::D * (s.kv.int8() ? 1 : 2);
    for (void * p : { s.kv.kv8() ? (void *) s.kv.k8 : s.kv.int8() ? (void *) s.kv.kq : (void *) s.kv.k16,
                      s.kv.kv8() ? (void *) s.kv.v8 : s.kv.int8() ? (void *) s.kv.vq : (void *) s.kv.v16 })
        out.push_back({ p, (size_t) n_ctx_ * row, row });
}

template class Dsa<dsa::FlashNext>;
template class Dsa<dsa::Q4Lite>;

}  // namespace truss::blocks

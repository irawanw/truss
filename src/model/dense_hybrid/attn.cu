#include "model/dense_hybrid/attn.h"

#include "engine/stage.h"
#include "kernels/dsa/dsa_prepare.cuh"

#include <algorithm>

namespace truss::dense_hybrid {

namespace {

// every block a query sees, ascending: blocks[t] = 0 .. (pos + 1) / R - 1, so dsa::attention reads R * n_blocks + the
// tail = pos + 1 cells - plain causal attention.
__global__ void causal_blocks_kernel(int * blocks, int * n_blocks, int pos0, int R, int stride)
{
    const int t = blockIdx.x;
    const int n = (pos0 + t + 1) / R;
    if (threadIdx.x == 0) n_blocks[t] = n;
    int * b = blocks + (size_t) t * stride;
    for (int i = threadIdx.x; i < n; i += blockDim.x) b[i] = i;
}

void launch_causal_blocks(int * blocks, int * n_blocks, int pos0, int T, int R, int stride, cudaStream_t s)
{
    causal_blocks_kernel<<<T, 256, 0, s>>>(blocks, n_blocks, pos0, R, stride);
}

}  // namespace

template <class S> void AttnDense<S>::add_tensors(blocks::Linear & lin, const AttnWeights & w)
{
    for (blocks::T t : { w.q, w.k, w.v, w.out, w.q_norm, w.k_norm }) lin.add(t);
}

template <class S> size_t AttnDense<S>::scratch_per_row()
{
    const size_t qd = (size_t) S::H * S::D, kd = (size_t) S::HKV * S::D;
    return qd * (4 + 4 + 2 + 2) +   // qfull, gate fp32; q16, att16 fp16
           kd * 8 +                 // k, v fp32
           (size_t) S::ROPE_DIMS * 4 + S::TOP_BLOCKS * 4 + 4;   // rope table, block list, n_blocks
}

template <class S> size_t AttnDense<S>::scratch_fixed(int T) { return dsa::attention_workspace_bytes<S>(T); }

template <class S> void AttnDense<S>::alloc_slots(engine::Stage & st, int n_slots, int seq_ctx, int)
{
    engine::Gpu & g = st.gpu();
    n_ctx_ = st.n_ctx();
    engine::require(seq_ctx <= S::RATIO * S::TOP_BLOCKS + S::RATIO - 1,
                    "dense_hybrid: a slot holds " + std::to_string(seq_ctx) + " positions, the compiled block list "
                    "covers " + std::to_string(S::RATIO * S::TOP_BLOCKS + S::RATIO - 1) +
                    " (raise dsa::PawDense::TOP_BLOCKS and rebuild)");
    const size_t kvn = (size_t) n_ctx_ * S::HKV * S::D, row = (size_t) S::HKV * S::D;
    Slot s0;
    s0.kv.k16 = g.alloc<half>(kvn), s0.kv.v16 = g.alloc<half>(kvn);
    s_.assign(n_slots, s0);
    for (int k = 0; k < n_slots; ++k) {   // slot k: positions k * seq_ctx .. of the shared arrays
        s_[k].kv.k16 += (size_t) k * seq_ctx * row;
        s_[k].kv.v16 += (size_t) k * seq_ctx * row;
    }
}

template <class S> void AttnDense<S>::positional(std::vector<Positional> & out) const
{
    const Slot & s = s_[0];
    const size_t row = (size_t) S::HKV * S::D * 2;
    out.push_back({ s.kv.k16, (size_t) n_ctx_ * row, row });
    out.push_back({ s.kv.v16, (size_t) n_ctx_ * row, row });
}

template <class S>
void AttnDense<S>::forward(engine::Gpu & g, int slot, const half * in16, int pos0, int T, float * out,
                           const engine::RowMap * rows)
{
    engine::require(!rows || !rows->batched,
                    "dense_hybrid: the batched cross-slot mixer (TRUSS_XSLOT_MIXER) is not implemented; run with "
                    "TRUSS_XSLOT_MIXER=0");
    Slot & L = s_[slot];
    Scratch & sc = *g.sc;
    const size_t m = sc.mark();
    constexpr int H = S::H, D = S::D, HKV = S::HKV, R = S::RATIO, TB = S::TOP_BLOCKS;

    float * qfull = sc.alloc((size_t) T * H * 2 * D);
    float * k = sc.alloc((size_t) T * HKV * D), * v = sc.alloc((size_t) T * HKV * D);
    float2 * cs = sc.alloc<float2>((size_t) T * S::ROPE_DIMS / 2);
    half * q16 = sc.alloc<half>((size_t) T * H * D);
    float * gate = sc.alloc((size_t) T * H * D);
    int * blocks = sc.alloc<int>((size_t) T * TB), * n_blocks = sc.alloc<int>(T);
    half * att16 = sc.alloc<half>((size_t) T * H * D);

    const blocks::Linear::Act ia = lin_.quant(in16, T, d_.d_model);
    lin_.lin_multi({ { w_.q, qfull }, { w_.k, k }, { w_.v, v } }, ia, T);

    const size_t aws_bytes = dsa::attention_workspace_bytes<S>(T);
    void * aws = aws_bytes ? sc.alloc<unsigned char>(aws_bytes) : nullptr;
    const dsa::RopePos text;   // 1-D positions, no mrope axes (docs: sections are validated, not applied)

    if (rows) {   // I3 cross-slot pass: one step per row, each against its own slot's cache
        engine::require(rows->T == T, "dense_hybrid: RowMap T does not match the chunk");
        for (int t = 0; t < T; ++t) {
            Slot & Rw = s_[rows->slot_h[t]];
            const int p = rows->pos_h[t];
            float2 * cs_t = cs + (size_t) t * S::ROPE_DIMS / 2;
            dsa::rope_table<S>(p, 1, d_.rope_base, cs_t, text, g.s);
            dsa::prepare_qkv<S>(qfull + (size_t) t * H * 2 * D, k + (size_t) t * HKV * D, v + (size_t) t * HKV * D,
                                lin_.f32(w_.q_norm), lin_.f32(w_.k_norm), cs_t, p, 1, d_.eps,
                                q16 + (size_t) t * H * D, gate + (size_t) t * H * D, Rw.kv, g.s);
            launch_causal_blocks(blocks + (size_t) t * TB, n_blocks + t, p, 1, R, TB, g.s);
            dsa::attention<S>(q16 + (size_t) t * H * D, gate + (size_t) t * H * D, Rw.kv, blocks + (size_t) t * TB,
                              n_blocks + t, p, 1, att16 + (size_t) t * H * D, aws, aws_bytes, g.s);
        }
    } else {
        dsa::rope_table<S>(pos0, T, d_.rope_base, cs, text, g.s);
        dsa::prepare_qkv<S>(qfull, k, v, lin_.f32(w_.q_norm), lin_.f32(w_.k_norm), cs, pos0, T, d_.eps, q16, gate, L.kv,
                            g.s);
        launch_causal_blocks(blocks, n_blocks, pos0, T, R, TB, g.s);
        dsa::attention<S>(q16, gate, L.kv, blocks, n_blocks, pos0, T, att16, aws, aws_bytes, g.s);
    }
    lin_.lin(w_.out, att16, T, out);
    sc.release(m);
}

template class AttnDense<dsa::PawDense>;

}  // namespace truss::dense_hybrid

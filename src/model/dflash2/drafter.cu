#include "model/dflash2/drafter.h"

#include "kernels/attn/gated_gqa.cuh"

#include "engine/stage.h"
#include "engine/util.h"
#include "kernels/dense/q8_gemm.cuh"
#include "model/dflash2/kernels.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace truss::dflash2 {
namespace {

constexpr int kTile = 256;   // encoder rows per pass

// out[t][tap*d + c] = half(taps[tap][r0 + t][c])
__global__ void gather_taps_kernel(const float * __restrict__ taps, half * __restrict__ out, int r0, int T, int nt,
                                   int d, int tap_rows)
{
    const int tap = blockIdx.y, row = blockIdx.x, c = threadIdx.x;
    const float * src = taps + ((size_t) tap * tap_rows + r0 + row) * d;
    half * dst = out + ((size_t) row * nt + tap) * d;
    for (int i = c; i < d; i += blockDim.x) dst[i] = __float2half_rn(src[i]);
}

// The k best (value, then lowest index) of every TOPK_CHUNK consecutive logits of a row, best first; -1 pads. The host
// merges a row's chunks: exact, and B x chunks x k pairs cross PCIe instead of B x n_vocab floats.
constexpr int TOPK_PER = 16, TOPK_CHUNK = 256 * TOPK_PER;
__device__ __forceinline__ bool ahead(float av, int ai, float bv, int bi) { return av > bv || (av == bv && ai < bi); }
__global__ void __launch_bounds__(256) topk_kernel(const float * __restrict__ x, int V, int k, Cand * __restrict__ out)
{
    const int chunk = blockIdx.x, row = blockIdx.y, tid = threadIdx.x, first = chunk * TOPK_CHUNK + tid;
    __shared__ Cand best[8];
    float v[TOPK_PER];
#pragma unroll
    for (int i = 0; i < TOPK_PER; ++i) {
        const int c = first + i * 256;
        v[i] = c < V ? x[(size_t) row * V + c] : -INFINITY;
    }
    for (int n = 0; n < k; ++n) {
        Cand b{ -INFINITY, INT_MAX };
#pragma unroll
        for (int i = 0; i < TOPK_PER; ++i)
            if (v[i] > b.v) b = { v[i], first + i * 256 };   // ascending index: a tie keeps the lower one
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const Cand c{ __shfl_xor_sync(0xffffffffu, b.v, o), __shfl_xor_sync(0xffffffffu, b.id, o) };
            if (ahead(c.v, c.id, b.v, b.id)) b = c;
        }
        if ((tid & 31) == 0) best[tid / 32] = b;
        __syncthreads();
        b = best[0];
#pragma unroll
        for (int i = 1; i < 8; ++i)
            if (ahead(best[i].v, best[i].id, b.v, b.id)) b = best[i];
        __syncthreads();
        if (tid == 0) out[((size_t) row * gridDim.x + chunk) * k + n] = { b.v, b.id == INT_MAX ? -1 : b.id };
#pragma unroll
        for (int i = 0; i < TOPK_PER; ++i)
            if (first + i * 256 == b.id) v[i] = -INFINITY;
    }
}

}  // namespace

// One Q4_K row of a [256, n_vocab] table (one 256-weight superblock), the reference's ggml_get_rows on the host.
static void q4k_row(const uint8_t * b, float * out)
{
    const float d = [&] {
        uint16_t u;
        std::memcpy(&u, b, 2);
        __half h;
        std::memcpy(&h, &u, 2);
        return __half2float(h);
    }();
    uint16_t mu;
    std::memcpy(&mu, b + 2, 2);
    __half mh;
    std::memcpy(&mh, &mu, 2);
    const float mn = __half2float(mh);
    for (int v = 0; v < 256; ++v) {
        const int chunk = v / 64, hi = (v % 64) / 32, l = v % 32;
        float s, m;
        const unsigned ds = [&] {
            const uint8_t * sc = b + 4;
            const int j = 2 * chunk + hi;
            return j < 4 ? (unsigned) (sc[j] & 63)
                         : (unsigned) ((sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4));
        }();
        const unsigned ms = [&] {
            const uint8_t * sc = b + 4;
            const int j = 2 * chunk + hi;
            return j < 4 ? (unsigned) (sc[j + 4] & 63)
                         : (unsigned) ((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4));
        }();
        s = (float) ds, m = (float) ms;
        const int code = (b[16 + 32 * chunk + l] >> (4 * hi)) & 0xF;
        out[v] = d * s * (float) code - mn * m;
    }
}

// Row `id` of a [R, n_vocab] selector table on the host: Q4_K (R = 256) or Q8_0.
static void table_row(const gguf::Tensor & t, const std::vector<uint8_t> & rows, int id, int R, float * out)
{
    const uint8_t * b = rows.data() + (size_t) id * (t.bytes / t.shape[1]);
    if (t.type == gguf::Type::Q4_K) return q4k_row(b, out);
    for (int i = 0; i < R; i += 32, b += 34) {
        __half h;
        std::memcpy(&h, b, 2);
        const float d = __half2float(h);
        for (int j = 0; j < 32; ++j) out[i + j] = d * (float) (int8_t) b[2 + j];
    }
}

Drafter::Drafter(engine::Stage & st, Target & target, const Config & c, const Weights & w)
    : st_(st), target_(target), c_(c), w_(w)
{
}

Drafter::~Drafter()
{
    if (kv_) cudaFree(kv_);
    if (taps_) cudaFree(taps_);
    cudaFree(enc_in_), cudaFree(enc_out_), cudaFree(enc_norm16_), cudaFree(k_tmp_), cudaFree(v_tmp_);
    cudaFree(ids_d_), cudaFree(x_), cudaFree(n16_), cudaFree(n2_), cudaFree(dyn_);
    cudaFree(q_), cudaFree(k_), cudaFree(v_), cudaFree(q16_), cudaFree(att_ws_), cudaFree(attn16_);
    cudaFree(proj_), cudaFree(conv_out_), cudaFree(logits_), cudaFree(normed16_), cudaFree(gate_);
    cudaFree(top_), cudaFreeHost(top_h_), cudaFreeHost(gate_h_), cudaFreeHost(ids_h_);
}

void Drafter::add_tensors(engine::Stage & st, const Weights & w)
{
    blocks::Linear & lin = st.lin();
    lin.add(w.fc), lin.add(w.enc_norm), lin.add(w.out_norm), lin.add(w.selector_hidden);
    for (const Layer & L : w.layers) {
        lin.add(L.attn_norm), lin.add(L.q_norm), lin.add(L.k_norm), lin.add(L.ffn_norm);
        lin.add(L.attn_conv_base), lin.add(L.ffn_conv_base);
        lin.add(L.wq), lin.add(L.wk), lin.add(L.wv), lin.add(L.wo);
        lin.add(L.gate), lin.add(L.up), lin.add(L.down);
        lin.add(L.attn_conv_proj), lin.add(L.ffn_conv_proj);
    }
}

size_t Drafter::scratch_bytes(int T) { return (size_t) T * 28800 + (4ull << 20); }

void Drafter::alloc_slots(engine::Stage & st, int n_slots, int seq_ctx, int spec_rows)
{
    n_slots_ = n_slots;
    // a block writes its own K/V past the context before it attends; with a window the cache is a ring of both
    const int ring = (c_.sliding_window + c_.block_size + 63) / 64 * 64;
    cap_ = c_.sliding_window && ring < seq_ctx ? ring : seq_ctx + c_.block_size;
    att_ = { c_.n_head, c_.n_head_kv, c_.head_dim, c_.rms_eps, 1.f, 0.f, c_.sliding_window, true };
    tap_rows_ = std::max(st.max_rows(), spec_rows);
    for (const gguf::Tensor * t : { w_.selector_prev, w_.selector_next })
        if (t->type != gguf::Type::Q8_0 && (t->type != gguf::Type::Q4_K || c_.selector_rank != 256))
            throw std::runtime_error("dflash2: a selector table is neither Q8_0 nor rank-256 Q4_K");
    // the walk reads a row per candidate: from RAM, never from file pages that may still be on the disk
    const auto load = [](const gguf::Tensor * t, std::vector<uint8_t> & v) {
        const uint8_t * p = (const uint8_t *) t->data;
        v.assign(p, p + t->bytes);
    };
    load(w_.selector_prev, prev_rows_), load(w_.selector_next, next_rows_);
    const size_t kv_n = (size_t) 2 * c_.n_layer * n_slots * cap_ * c_.kv_dim();
    kv_ = engine::dmalloc<half>(kv_n, false);
    const int nt = (int) c_.target_layers.size();
    taps_ = engine::dmalloc<float>((size_t) nt * tap_rows_ * c_.d_model, false);
    const int B = c_.block_size;
    enc_in_ = engine::dmalloc<half>((size_t) kTile * nt * c_.d_model, false);
    enc_out_ = engine::dmalloc<float>((size_t) kTile * c_.d_model, false);
    enc_norm16_ = engine::dmalloc<half>((size_t) kTile * c_.d_model, false);
    k_tmp_ = engine::dmalloc<float>((size_t) c_.n_layer * kTile * c_.kv_dim(), false);
    v_tmp_ = engine::dmalloc<float>((size_t) c_.n_layer * kTile * c_.kv_dim(), false);
    ids_d_ = engine::dmalloc<int32_t>(B, false);
    x_ = engine::dmalloc<float>((size_t) B * c_.d_model, false);
    n16_ = engine::dmalloc<half>((size_t) B * c_.d_model, false);
    n2_ = engine::dmalloc<half>((size_t) B * c_.d_model, false);
    dyn_ = engine::dmalloc<float>((size_t) B * c_.conv_dim(), false);
    q_ = engine::dmalloc<float>((size_t) B * c_.q_dim(), false);
    k_ = engine::dmalloc<float>((size_t) B * c_.kv_dim(), false);
    v_ = engine::dmalloc<float>((size_t) B * c_.kv_dim(), false);
    q16_ = engine::dmalloc<half>((size_t) B * c_.q_dim(), false);
    att_ws_bytes_ = attn::gated_gqa_workspace_bytes(att_, B, cap_);
    att_ws_ = engine::dmalloc<char>(att_ws_bytes_, false);
    attn16_ = engine::dmalloc<half>((size_t) B * c_.q_dim(), false);
    proj_ = engine::dmalloc<float>((size_t) B * c_.d_model, false);
    conv_out_ = engine::dmalloc<float>((size_t) B * c_.d_model, false);
    logits_ = engine::dmalloc<float>((size_t) B * c_.n_vocab, false);
    normed16_ = engine::dmalloc<half>((size_t) B * c_.d_model, false);
    gate_ = engine::dmalloc<float>((size_t) B * c_.selector_rank, false);
    n_chunks_ = (c_.n_vocab + TOPK_CHUNK - 1) / TOPK_CHUNK;
    top_ = engine::dmalloc<Cand>((size_t) B * n_chunks_ * c_.selector_top_k, false);
    TRUSS_CUDA(cudaMallocHost(&top_h_, (size_t) B * n_chunks_ * c_.selector_top_k * sizeof(Cand)));
    TRUSS_CUDA(cudaMallocHost(&gate_h_, (size_t) B * c_.selector_rank * sizeof(float)));
    TRUSS_CUDA(cudaMallocHost(&ids_h_, (size_t) B * sizeof(int32_t)));
    s_.assign(n_slots, Slot{});
    blocks::Linear & lin = st.lin();
    for (int l = 0; l < c_.n_layer; ++l) {
        const Layer & L = w_.layers[l];
        attn_norm_.push_back(std::make_unique<blocks::RmsNorm>(lin, L.attn_norm, c_.d_model, c_.rms_eps));
        ffn_norm_.push_back(std::make_unique<blocks::RmsNorm>(lin, L.ffn_norm, c_.d_model, c_.rms_eps));
        dense_.push_back(std::make_unique<blocks::DenseFfn>(lin, blocks::DenseFfnWeights{ L.gate, L.up, L.down },
                                                           c_.d_model, c_.d_ff));
    }
    out_norm_ = std::make_unique<blocks::RmsNorm>(lin, w_.out_norm, c_.d_model, c_.rms_eps);
    enc_norm_ = std::make_unique<blocks::RmsNorm>(lin, w_.enc_norm, c_.d_model, c_.rms_eps);
}

half * Drafter::k_cache(int slot, int l) const
{
    const size_t stride = (size_t) cap_ * c_.kv_dim();
    return kv_ + (((size_t) l * n_slots_ + slot) * stride);
}

half * Drafter::v_cache(int slot, int l) const
{
    const size_t stride = (size_t) cap_ * c_.kv_dim();
    return kv_ + ((size_t) c_.n_layer * n_slots_ + (size_t) l * n_slots_ + slot) * stride;
}

void Drafter::reset(engine::Stage &, int slot)
{
    if (slot >= 0 && slot < (int) s_.size()) s_[slot].len = 0;
}

bool Drafter::is_tap_after(int l) const
{
    for (int t : c_.target_layers)
        if (t == l + 1) return true;
    return false;
}

void Drafter::capture(engine::Stage & st, int l, const float * res, int T)
{
    int k = 0;
    for (size_t i = 0; i < c_.target_layers.size(); ++i)
        if (c_.target_layers[i] == l + 1) k = (int) i;
    if (!is_tap_after(l)) return;
    if (T > tap_rows_) throw std::runtime_error("dflash2: tap rows over the largest pass");
    TRUSS_CUDA(cudaMemcpyAsync(taps_ + (size_t) k * tap_rows_ * c_.d_model, res,
                               (size_t) T * c_.d_model * sizeof(float), cudaMemcpyDeviceToDevice, st.gpu().s));
}

void Drafter::encode(engine::Stage & st, int slot, int pos0, int T, int tap_row0)
{
    blocks::Linear & lin = st.lin();
    Scratch & sc = *st.gpu().sc;
    const size_t mark = sc.mark();
    const int nt = (int) c_.target_layers.size(), d = c_.d_model, kv = c_.kv_dim();
    for (int r0 = 0; r0 < T; r0 += kTile) {
        const int cnt = std::min(kTile, T - r0);
        gather_taps_kernel<<<dim3(cnt, nt), 256, 0, st.gpu().s>>>(taps_, enc_in_, tap_row0 + r0, cnt, nt, d, tap_rows_);
        lin.lin(w_.fc, enc_in_, cnt, enc_out_);
        enc_norm_->forward(st.gpu(), enc_out_, cnt, nullptr, enc_norm16_);
        const auto k_of = [&](int l) { return k_tmp_ + (size_t) l * kTile * kv; };
        const auto v_of = [&](int l) { return v_tmp_ + (size_t) l * kTile * kv; };
        const blocks::Linear::Act a = lin.quant(enc_norm16_, cnt, d);
        for (int l = 0; l < c_.n_layer; l += dense::MULTI_MAX / 2) {   // every layer's K and V read the same rows
            std::vector<blocks::Linear::Proj> ps;
            for (int i = l; i < std::min(c_.n_layer, l + dense::MULTI_MAX / 2); ++i)
                ps.push_back({ w_.layers[i].wk, k_of(i) }), ps.push_back({ w_.layers[i].wv, v_of(i) });
            lin.lin_multi(ps, a, cnt);
        }
        for (int l = 0; l < c_.n_layer; ++l) {
            const Layer & L = w_.layers[l];
            qkv_prepare(nullptr, k_of(l), v_of(l), nullptr, lin.f32(L.k_norm), nullptr, nullptr, nullptr, k_cache(slot, l),
                        v_cache(slot, l), cap_, cnt, c_.n_head, c_.n_head_kv, c_.head_dim, c_.rope_dims,
                        c_.rope_base, pos0 + r0, c_.rms_eps, st.gpu().s);
        }
    }
    s_[slot].len = pos0 + T;
    sc.release(mark);
}

void Drafter::on_commit(engine::Stage & st, const engine::Chunk & c)
{
    encode(st, c.slot, c.pos0, c.T, 0);
}

void Drafter::on_accept(engine::Stage & st, int slot, int n, const engine::Window & w)
{
    encode(st, slot, w.pos0, n, w.row0);
}

void Drafter::run_block(engine::Stage & st, int slot, int pos, const int32_t * ids, int B)
{
    blocks::Linear & lin = st.lin();
    engine::Gpu & g = st.gpu();
    Scratch & sc = *g.sc;
    const size_t mark = sc.mark();
    const int d = c_.d_model;
    TRUSS_CUDA(cudaMemcpyAsync(ids_d_, ids, (size_t) B * 4, cudaMemcpyHostToDevice, g.s));
    target_.embed_ids(st, ids_d_, B, x_);
    for (int l = 0; l < c_.n_layer; ++l) {
        const Layer & L = w_.layers[l];
        attn_norm_[l]->forward(g, x_, B, nullptr, n16_);
        lin.lin(L.attn_conv_proj, n16_, B, dyn_);
        conv_apply_h(n16_, dyn_, lin.f32(L.attn_conv_base), 0, B, d, c_.conv_kernel, c_.groups(), n2_, g.s);
        lin.lin_multi({ { L.wq, q_ }, { L.wk, k_ }, { L.wv, v_ } }, lin.quant_for({ L.wq, L.wk, L.wv }, n2_, B, d), B);
        // the block's own K/V go to the cache rows the next commit overwrites, so one attention reads one array
        half * const kc = k_cache(slot, l), * const vc = v_cache(slot, l);
        qkv_prepare(q_, k_, v_, lin.f32(L.q_norm), lin.f32(L.k_norm), q16_, nullptr, nullptr, kc, vc, cap_, B,
                    c_.n_head, c_.n_head_kv, c_.head_dim, c_.rope_dims, c_.rope_base, pos, c_.rms_eps, g.s);
        attn::gated_gqa_attention(att_, q16_, nullptr, kc, vc, pos, B, cap_, attn16_, att_ws_, att_ws_bytes_, g.s);
        lin.lin(L.wo, attn16_, B, proj_);
        conv_apply_f(proj_, dyn_, lin.f32(L.attn_conv_base), 1, B, d, c_.conv_kernel, c_.groups(), conv_out_, g.s);
        add_inplace(x_, conv_out_, (size_t) B * d, g.s);
        ffn_norm_[l]->forward(g, x_, B, nullptr, n16_);
        lin.lin(L.ffn_conv_proj, n16_, B, dyn_);
        conv_apply_h(n16_, dyn_, lin.f32(L.ffn_conv_base), 0, B, d, c_.conv_kernel, c_.groups(), n2_, g.s);
        dense_[l]->forward(g, n2_, B, proj_);
        conv_apply_f(proj_, dyn_, lin.f32(L.ffn_conv_base), 1, B, d, c_.conv_kernel, c_.groups(), conv_out_, g.s);
        add_inplace(x_, conv_out_, (size_t) B * d, g.s);
    }
    out_norm_->forward(g, x_, B, nullptr, normed16_);
    target_.head_raw(st, normed16_ + d, B - 1, logits_ + c_.n_vocab);   // row 0 is the anchor: no draft
    lin.lin(w_.selector_hidden, normed16_, B, gate_);
    sc.release(mark);
}

int Drafter::selector(int B, int anchor, int32_t * out, int n, float min_p)
{
    const int K = c_.selector_top_k, R = c_.selector_rank;
    std::vector<int> cand(K), prev_cand(K);
    std::vector<float> unary(K), prev(R), succ(R), score(K);
    int prev_choice = 0, made = 0;
    conf_.clear();
    for (int i = 1; i < B && made < n; ++i) {
        Cand * const top = top_h_ + (size_t) i * n_chunks_ * K, * const end = top + (size_t) n_chunks_ * K;
        std::partial_sort(top, top + K, end, [](const Cand & a, const Cand & b) {
            if ((a.id < 0) != (b.id < 0)) return b.id < 0;   // the pads of a short chunk last
            return a.v != b.v ? a.v > b.v : a.id < b.id;
        });
        for (int k = 0; k < K; ++k) cand[k] = top[k].id, unary[k] = top[k].v;
        const int pred_id = i == 1 ? anchor : prev_cand[prev_choice];
        table_row(*w_.selector_prev, prev_rows_, pred_id, R, prev.data());
        for (int r = 0; r < R; ++r) prev[r] *= gate_h_[(size_t) i * R + r];
        float best = -INFINITY;
        int best_k = 0;
        for (int k = 0; k < K; ++k) {
            table_row(*w_.selector_next, next_rows_, cand[k], R, succ.data());
            float dot = 0.f;
            for (int r = 0; r < R; ++r) dot += succ[r] * prev[r];
            score[k] = dot + unary[k];
            if (score[k] > best) best = score[k], best_k = k;
        }
        float sum = 0.f;
        for (int k = 0; k < K; ++k) sum += std::exp(score[k] - best);
        if (1.f / sum < min_p) break;
        conf_.push_back(1.f / sum);
        out[made++] = cand[best_k];
        prev_cand = cand;
        prev_choice = best_k;
    }
    return made;
}

int Drafter::draft(engine::Stage & st, int slot, int32_t next, int pos, int n, int32_t * out, const Sampling & s,
                   int)
{
    (void) s;
    if (n > c_.block_size - 1) n = c_.block_size - 1;
    if (n <= 0) return 0;
    const int B = c_.block_size;
    ids_h_[0] = next;
    for (int i = 1; i < B; ++i) ids_h_[i] = c_.mask_id;
    run_block(st, slot, pos, ids_h_, B);
    const size_t per = (size_t) n_chunks_ * c_.selector_top_k;
    topk_kernel<<<dim3(n_chunks_, B - 1), 256, 0, st.gpu().s>>>(logits_ + c_.n_vocab, c_.n_vocab, c_.selector_top_k, top_ + per);
    TRUSS_CUDA(cudaGetLastError());
    TRUSS_CUDA(cudaMemcpyAsync(top_h_ + per, top_ + per, (size_t) (B - 1) * per * sizeof(Cand),
                               cudaMemcpyDeviceToHost, st.gpu().s));
    TRUSS_CUDA(cudaMemcpyAsync(gate_h_, gate_, (size_t) B * c_.selector_rank * sizeof(float), cudaMemcpyDeviceToHost,
                               st.gpu().s));
    TRUSS_CUDA(cudaStreamSynchronize(st.gpu().s));
    return selector(B, next, out, n, min_p_);
}

void Drafter::ck_buffers(int slot, std::vector<std::pair<float *, size_t>> & out)
{
    for (int l = 0; l < c_.n_layer; ++l) {
        const size_t n = (size_t) cap_ * c_.kv_dim();   // half elements; the checkpoint counts floats
        out.push_back({ (float *) k_cache(slot, l), n / 2 });
        out.push_back({ (float *) v_cache(slot, l), n / 2 });
    }
}

void Drafter::ck_save(int slot, std::vector<int32_t> & host) { host.push_back(s_[slot].len); }

void Drafter::ck_load(int slot, const std::vector<int32_t> & host, size_t & at)
{
    if (at < host.size()) s_[slot].len = host[at++];
}

}  // namespace truss::dflash2

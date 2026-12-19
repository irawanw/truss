#include "model/dflash2/drafter.h"

#include "engine/stage.h"
#include "engine/util.h"
#include "kernels/dense/q8_gemm.cuh"
#include "model/dflash2/kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace truss::dflash2 {
namespace {

constexpr int kTile = 256;   // encoder rows per pass

// out[t][tap*d + c] = half(taps[tap][r0 + t][c])
__global__ void gather_taps_kernel(const float * __restrict__ taps, half * __restrict__ out, int r0, int T, int nt,
                                   int d, int seq_ctx)
{
    const int tap = blockIdx.y, row = blockIdx.x, c = threadIdx.x;
    const float * src = taps + ((size_t) tap * seq_ctx + r0 + row) * d;
    half * dst = out + ((size_t) row * nt + tap) * d;
    for (int i = c; i < d; i += blockDim.x) dst[i] = __float2half_rn(src[i]);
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
    cudaFree(q_), cudaFree(k_), cudaFree(v_), cudaFree(q16_), cudaFree(kb_), cudaFree(vb_), cudaFree(attn16_);
    cudaFree(attn_), cudaFree(proj_), cudaFree(conv_out_), cudaFree(logits_), cudaFree(normed16_), cudaFree(gate_);
    cudaFreeHost(logits_h_), cudaFreeHost(gate_h_), cudaFreeHost(ids_h_);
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

void Drafter::alloc_slots(engine::Stage & st, int n_slots, int seq_ctx, int)
{
    seq_ctx_ = seq_ctx, n_slots_ = n_slots;
    const size_t kv_n = (size_t) 2 * c_.n_layer * n_slots * seq_ctx * c_.kv_dim();
    kv_ = engine::dmalloc<half>(kv_n, false);
    const int nt = (int) c_.target_layers.size();
    taps_ = engine::dmalloc<float>((size_t) nt * seq_ctx * c_.d_model, false);
    const int B = c_.block_size;
    enc_in_ = engine::dmalloc<half>((size_t) kTile * nt * c_.d_model, false);
    enc_out_ = engine::dmalloc<float>((size_t) kTile * c_.d_model, false);
    enc_norm16_ = engine::dmalloc<half>((size_t) kTile * c_.d_model, false);
    k_tmp_ = engine::dmalloc<float>((size_t) kTile * c_.kv_dim(), false);
    v_tmp_ = engine::dmalloc<float>((size_t) kTile * c_.kv_dim(), false);
    ids_d_ = engine::dmalloc<int32_t>(B, false);
    x_ = engine::dmalloc<float>((size_t) B * c_.d_model, false);
    n16_ = engine::dmalloc<half>((size_t) B * c_.d_model, false);
    n2_ = engine::dmalloc<half>((size_t) B * c_.d_model, false);
    dyn_ = engine::dmalloc<float>((size_t) B * c_.conv_dim(), false);
    q_ = engine::dmalloc<float>((size_t) B * c_.q_dim(), false);
    k_ = engine::dmalloc<float>((size_t) B * c_.kv_dim(), false);
    v_ = engine::dmalloc<float>((size_t) B * c_.kv_dim(), false);
    q16_ = engine::dmalloc<half>((size_t) B * c_.q_dim(), false);
    kb_ = engine::dmalloc<half>((size_t) B * c_.kv_dim(), false);
    vb_ = engine::dmalloc<half>((size_t) B * c_.kv_dim(), false);
    attn16_ = engine::dmalloc<half>((size_t) B * c_.q_dim(), false);
    attn_ = engine::dmalloc<float>((size_t) B * c_.q_dim(), false);
    proj_ = engine::dmalloc<float>((size_t) B * c_.d_model, false);
    conv_out_ = engine::dmalloc<float>((size_t) B * c_.d_model, false);
    logits_ = engine::dmalloc<float>((size_t) B * c_.n_vocab, false);
    normed16_ = engine::dmalloc<half>((size_t) B * c_.d_model, false);
    gate_ = engine::dmalloc<float>((size_t) B * c_.selector_rank, false);
    TRUSS_CUDA(cudaMallocHost(&logits_h_, (size_t) B * c_.n_vocab * sizeof(float)));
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
    const size_t stride = (size_t) seq_ctx_ * c_.kv_dim();
    return kv_ + (((size_t) l * n_slots_ + slot) * stride);
}

half * Drafter::v_cache(int slot, int l) const
{
    const size_t stride = (size_t) seq_ctx_ * c_.kv_dim();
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
    if (T > seq_ctx_) throw std::runtime_error("dflash2: tap rows over the slot's context");
    TRUSS_CUDA(cudaMemcpyAsync(taps_ + ((size_t) k * seq_ctx_ + 0) * c_.d_model, res,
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
        gather_taps_kernel<<<dim3(cnt, nt), 256, 0, st.gpu().s>>>(taps_, enc_in_, tap_row0 + r0, cnt, nt, d, seq_ctx_);
        lin.lin(w_.fc, enc_in_, cnt, enc_out_);
        enc_norm_->forward(st.gpu(), enc_out_, cnt, nullptr, enc_norm16_);
        for (int l = 0; l < c_.n_layer; ++l) {
            const Layer & L = w_.layers[l];
            lin.lin(L.wk, enc_norm16_, cnt, k_tmp_);
            lin.lin(L.wv, enc_norm16_, cnt, v_tmp_);
            qkv_prepare(nullptr, k_tmp_, v_tmp_, nullptr, lin.f32(L.k_norm), nullptr, nullptr, nullptr, k_cache(slot, l),
                        v_cache(slot, l), pos0 + r0, cnt, c_.n_head, c_.n_head_kv, c_.head_dim, c_.rope_dims,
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
    const int d = c_.d_model, qd = c_.q_dim();
    TRUSS_CUDA(cudaMemcpyAsync(ids_d_, ids, (size_t) B * 4, cudaMemcpyHostToDevice, g.s));
    target_.embed_ids(st, ids_d_, B, x_);
    for (int l = 0; l < c_.n_layer; ++l) {
        const Layer & L = w_.layers[l];
        attn_norm_[l]->forward(g, x_, B, nullptr, n16_);
        lin.lin(L.attn_conv_proj, n16_, B, dyn_);
        conv_apply_h(n16_, dyn_, lin.f32(L.attn_conv_base), 0, B, d, c_.conv_kernel, c_.groups(), n2_, g.s);
        lin.lin(L.wq, n2_, B, q_);
        lin.lin(L.wk, n2_, B, k_);
        lin.lin(L.wv, n2_, B, v_);
        qkv_prepare(q_, k_, v_, lin.f32(L.q_norm), lin.f32(L.k_norm), q16_, kb_, vb_, nullptr, nullptr, 0, B,
                    c_.n_head, c_.n_head_kv, c_.head_dim, c_.rope_dims, c_.rope_base, pos, c_.rms_eps, g.s);
        attention_block(q16_, k_cache(slot, l), v_cache(slot, l), pos, kb_, vb_, B, c_.n_head, c_.n_head_kv,
                        c_.head_dim, c_.sliding_window, attn_, g.s);
        cast_h(attn_, attn16_, (size_t) B * qd, g.s);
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
    target_.head_raw(st, normed16_, B, logits_);
    lin.lin(w_.selector_hidden, normed16_, B, gate_);
    sc.release(mark);
}

int Drafter::selector(int B, int anchor, int32_t * out, int n, float min_p)
{
    const int V = c_.n_vocab, K = c_.selector_top_k, R = c_.selector_rank;
    std::vector<int> cand(K), prev_cand(K);
    std::vector<float> unary(K), prev(R), succ(R), score(K);
    int prev_choice = 0, made = 0;
    for (int i = 1; i < B && made < n; ++i) {
        const float * row = logits_h_ + (size_t) i * V;
        std::vector<int> idx(V);
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) {
            if (row[a] != row[b]) return row[a] > row[b];
            return a < b;
        });
        for (int k = 0; k < K; ++k) {
            cand[k] = idx[k];
            unary[k] = row[idx[k]];
        }
        const int pred_id = i == 1 ? anchor : prev_cand[prev_choice];
        q4k_row((const uint8_t *) w_.selector_prev->data + (size_t) pred_id * w_.selector_prev->bytes / V, prev.data());
        for (int r = 0; r < R; ++r) prev[r] *= gate_h_[(size_t) i * R + r];
        float best = -INFINITY;
        int best_k = 0;
        for (int k = 0; k < K; ++k) {
            q4k_row((const uint8_t *) w_.selector_next->data + (size_t) cand[k] * w_.selector_next->bytes / V,
                    succ.data());
            float dot = 0.f;
            for (int r = 0; r < R; ++r) dot += succ[r] * prev[r];
            score[k] = dot + unary[k];
            if (score[k] > best) best = score[k], best_k = k;
        }
        if (min_p > 0.f) {
            float sum = 0.f;
            for (int k = 0; k < K; ++k) sum += std::exp(score[k] - best);
            if (1.f / sum < min_p) break;
        }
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
    TRUSS_CUDA(cudaMemcpyAsync(logits_h_, logits_, (size_t) B * c_.n_vocab * sizeof(float), cudaMemcpyDeviceToHost,
                               st.gpu().s));
    TRUSS_CUDA(cudaMemcpyAsync(gate_h_, gate_, (size_t) B * c_.selector_rank * sizeof(float), cudaMemcpyDeviceToHost,
                               st.gpu().s));
    TRUSS_CUDA(cudaStreamSynchronize(st.gpu().s));
    return selector(B, next, out, n, min_p_);
}

void Drafter::ck_buffers(int slot, std::vector<std::pair<float *, size_t>> & out)
{
    for (int l = 0; l < c_.n_layer; ++l) {
        const size_t n = (size_t) seq_ctx_ * c_.kv_dim();   // half elements; the checkpoint counts floats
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

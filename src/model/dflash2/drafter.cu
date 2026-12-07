#include "model/dflash2/drafter.h"

#include "engine/stage.h"
#include "model/dflash2/kernels.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace truss::dflash2 {
namespace {

constexpr int kTile = 256;   // encoder rows per pass

// out[t][tap*d + c] = half(taps[tap][r0 + t][c]) — the target's tap buffer at its fixed tap_rows stride
__global__ void gather_taps_kernel(const float * __restrict__ taps, half * __restrict__ out, int r0, int T, int nt,
                                   int d, int tap_rows)
{
    const int tap = blockIdx.y, row = blockIdx.x, c = threadIdx.x;
    const float * src = taps + ((size_t) tap * tap_rows + r0 + row) * d;
    half * dst = out + ((size_t) row * nt + tap) * d;
    for (int i = c; i < d; i += blockDim.x) dst[i] = __float2half_rn(src[i]);
}

}  // namespace

Drafter::Drafter(engine::Stage & st, Target & target, const Config & c, const Weights & w, const float * taps,
                 int tap_rows, float min_p, const std::vector<int32_t> * vocab)
    : st_(st), target_(target), c_(c), w_(w), taps_(taps), tap_rows_(tap_rows), vocab_(vocab), min_p_(min_p)
{
}

Drafter::~Drafter()
{
    cudaFreeHost(ids_h_);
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

size_t Drafter::scratch_bytes(int T)
{
    // the encoder tiles at kTile rows (one tile's fc quantization is the peak); the block is B rows + the head
    return (size_t) std::min(T, kTile) * 12288 + (4ull << 20);
}

void Drafter::alloc_slots(engine::Stage & st, int n_slots, int seq_ctx, int)
{
    (void) seq_ctx;
    n_slots_ = n_slots;
    ring_ = c_.sliding_window;   // the K/V ring wraps at the sliding window, not the context
    head_rows_ = target_.head_rows();
    const size_t kv_n = (size_t) 2 * c_.n_layer * n_slots * ring_ * c_.kv_dim();
    kv_ = st.gpu().alloc<half>(kv_n);
    const int nt = (int) c_.target_layers.size();
    const int B = c_.block_size;
    enc_in_ = st.gpu().alloc<half>((size_t) kTile * nt * c_.d_model);
    enc_out_ = st.gpu().alloc<float>((size_t) kTile * c_.d_model);
    enc_norm16_ = st.gpu().alloc<half>((size_t) kTile * c_.d_model);
    k_tmp_ = st.gpu().alloc<float>((size_t) kTile * c_.kv_dim());
    v_tmp_ = st.gpu().alloc<float>((size_t) kTile * c_.kv_dim());
    ids_d_ = st.gpu().alloc<int32_t>(B);
    x_ = st.gpu().alloc<float>((size_t) B * c_.d_model);
    n16_ = st.gpu().alloc<half>((size_t) B * c_.d_model);
    n2_ = st.gpu().alloc<half>((size_t) B * c_.d_model);
    dyn_ = st.gpu().alloc<float>((size_t) B * c_.conv_dim());
    q_ = st.gpu().alloc<float>((size_t) B * c_.q_dim());
    k_ = st.gpu().alloc<float>((size_t) B * c_.kv_dim());
    v_ = st.gpu().alloc<float>((size_t) B * c_.kv_dim());
    q16_ = st.gpu().alloc<half>((size_t) B * c_.q_dim());
    kb_ = st.gpu().alloc<half>((size_t) B * c_.kv_dim());
    vb_ = st.gpu().alloc<half>((size_t) B * c_.kv_dim());
    attn16_ = st.gpu().alloc<half>((size_t) B * c_.q_dim());
    attn_ = st.gpu().alloc<float>((size_t) B * c_.q_dim());
    attn_part_ = st.gpu().alloc<float>((size_t) B * c_.n_head * kDfAttnSplits * (c_.head_dim + 2));
    proj_ = st.gpu().alloc<float>((size_t) B * c_.d_model);
    conv_out_ = st.gpu().alloc<float>((size_t) B * c_.d_model);
    logits_ = st.gpu().alloc<float>((size_t) B * head_rows_);
    normed16_ = st.gpu().alloc<half>((size_t) B * c_.d_model);
    gate_ = st.gpu().alloc<float>((size_t) B * c_.selector_rank);
    TRUSS_CUDA(cudaMallocHost(&ids_h_, (size_t) B * sizeof(int32_t)));
    // the selector runs on the device: the Q8_0 codebooks are uploaded once (rows by token id) plus the lattice
    // scratch; the logits/gate never leave the device
    sel_prev_dev_ = st.gpu().alloc<uint8_t>(w_.selector_prev->bytes);
    sel_next_dev_ = st.gpu().alloc<uint8_t>(w_.selector_next->bytes);
    TRUSS_CUDA(cudaMemcpy(sel_prev_dev_, w_.selector_prev->data, w_.selector_prev->bytes, cudaMemcpyHostToDevice));
    TRUSS_CUDA(cudaMemcpy(sel_next_dev_, w_.selector_next->data, w_.selector_next->bytes, cudaMemcpyHostToDevice));
    if (vocab_ && !vocab_->empty()) {
        vocab_dev_ = st.gpu().alloc<uint32_t>(head_rows_);
        TRUSS_CUDA(cudaMemcpy(vocab_dev_, vocab_->data(), (size_t) head_rows_ * sizeof(int32_t),
                              cudaMemcpyHostToDevice));
    }
    cand_ = st.gpu().alloc<uint32_t>((size_t) B * c_.selector_top_k);
    vals_ = st.gpu().alloc<float>((size_t) B * c_.selector_top_k);
    score_ = st.gpu().alloc<float>((size_t) B * 16 * 16);
    out_dev_ = st.gpu().alloc<int32_t>(B);
    made_dev_ = st.gpu().alloc<int32_t>(1);
    tree_tok_dev_ = st.gpu().alloc<int32_t>(B);
    tree_par_dev_ = st.gpu().alloc<int32_t>(B);
    tree_dep_dev_ = st.gpu().alloc<int32_t>(B);
    tree_made_dev_ = st.gpu().alloc<int32_t>(1);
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
    const size_t stride = (size_t) ring_ * c_.kv_dim();
    return kv_ + (((size_t) l * n_slots_ + slot) * stride);
}

half * Drafter::v_cache(int slot, int l) const
{
    const size_t stride = (size_t) ring_ * c_.kv_dim();
    return kv_ + ((size_t) c_.n_layer * n_slots_ + (size_t) l * n_slots_ + slot) * stride;
}

void Drafter::reset(engine::Stage &, int slot)
{
    if (slot >= 0 && slot < (int) s_.size()) s_[slot].len = 0;
}

void Drafter::encode(engine::Stage & st, int slot, int pos0, int T)
{
    blocks::Linear & lin = st.lin();
    engine::Gpu & g = st.gpu();
    Scratch & sc = *g.sc;
    const size_t mark = sc.mark();
    const int nt = (int) c_.target_layers.size(), d = c_.d_model;
    for (int r0 = 0; r0 < T; r0 += kTile) {
        const int cnt = std::min(kTile, T - r0);
        gather_taps_kernel<<<dim3(cnt, nt), 256, 0, g.s>>>(taps_, enc_in_, r0, cnt, nt, d, tap_rows_);
        lin.lin(w_.fc, enc_in_, cnt, enc_out_);
        enc_norm_->forward(g, enc_out_, cnt, nullptr, enc_norm16_);
        for (int l = 0; l < c_.n_layer; ++l) {
            const Layer & L = w_.layers[l];
            lin.lin(L.wk, enc_norm16_, cnt, k_tmp_);
            lin.lin(L.wv, enc_norm16_, cnt, v_tmp_);
            qkv_prepare(nullptr, k_tmp_, v_tmp_, nullptr, lin.f32(L.k_norm), nullptr, nullptr, nullptr,
                        k_cache(slot, l), v_cache(slot, l), pos0 + r0, ring_, cnt, c_.n_head, c_.n_head_kv,
                        c_.head_dim, c_.rope_dims, c_.rope_base, pos0 + r0, c_.rms_eps, g.s);
        }
    }
    s_[slot].len = pos0 + T;
    sc.release(mark);
}

void Drafter::on_commit(engine::Stage & st, const engine::Chunk & c)
{
    encode(st, c.slot, c.pos0, c.T);
}

void Drafter::on_accept(engine::Stage & st, int slot, int n, const engine::Window & w)
{
    encode(st, slot, w.pos0, n);   // the accepted rows are the window's first n: tap rows [0, n)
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
        qkv_prepare(q_, k_, v_, lin.f32(L.q_norm), lin.f32(L.k_norm), q16_, kb_, vb_, nullptr, nullptr, 0, ring_, B,
                    c_.n_head, c_.n_head_kv, c_.head_dim, c_.rope_dims, c_.rope_base, pos, c_.rms_eps, g.s);
        attention_block(q16_, k_cache(slot, l), v_cache(slot, l), s_[slot].len, ring_, kb_, vb_, B, c_.n_head,
                        c_.n_head_kv, c_.head_dim, c_.sliding_window, attn_, attn_part_, g.s);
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

void Drafter::run_lattice(engine::Stage & st, int slot, int32_t next, int pos, int B)
{
    ids_h_[0] = next;
    for (int i = 1; i < B; ++i) ids_h_[i] = c_.mask_id;
    run_block(st, slot, pos, ids_h_, B);
    // the selector on the device: top-K the logits, map draft-vocab rows to token ids, score the predecessor/
    // successor lattice over the uploaded Q8_0 codebooks
    topk16_big(logits_, head_rows_, B, vals_, cand_, st.gpu().s);
    if (vocab_ && !vocab_->empty()) map_ids(cand_, vocab_dev_, B * c_.selector_top_k, st.gpu().s);
    dflash_lattice(cand_, vals_, gate_, c_.selector_rank, sel_next_dev_, sel_prev_dev_, (uint32_t) next, B,
                   c_.selector_rank, score_, st.gpu().s);
}

int Drafter::draft(engine::Stage & st, int slot, int32_t next, int pos, int n, int32_t * out, const Sampling & s, int)
{
    (void) s;
    if (n > c_.block_size - 1) n = c_.block_size - 1;
    if (n <= 0) return 0;
    const int B = c_.block_size;
    run_lattice(st, slot, next, pos, B);
    // walk the lattice into a greedy chain; only the tokens and their count cross back to the host
    dflash_chain(cand_, score_, n, out_dev_, made_dev_, min_p_, st.gpu().s);
    int32_t made = 0;
    TRUSS_CUDA(cudaMemcpyAsync(out, out_dev_, (size_t) n * sizeof(int32_t), cudaMemcpyDeviceToHost, st.gpu().s));
    TRUSS_CUDA(cudaMemcpyAsync(&made, made_dev_, sizeof(int32_t), cudaMemcpyDeviceToHost, st.gpu().s));
    TRUSS_CUDA(cudaStreamSynchronize(st.gpu().s));
    return made;
}

int Drafter::draft_tree(engine::Stage & st, int slot, int32_t next, int pos, int n, int32_t * tok, int32_t * par,
                        int32_t * dep, const Sampling & s, int)
{
    (void) s;
    if (n > c_.block_size - 1) n = c_.block_size - 1;
    if (n <= 0) return 0;
    const int B = c_.block_size;
    run_lattice(st, slot, next, pos, B);
    // the greedy tree: the score rows are already log-scale (inv_temp 1), pruned by the drafter's min_p
    dflash_tree(cand_, score_, (uint32_t) next, B, n, tree_tok_dev_, tree_par_dev_, tree_dep_dev_, tree_made_dev_, 1.f,
                min_p_, st.gpu().s);
    int32_t made = 0;
    // the tree holds at most n + 1 nodes (the anchor + n drafts): copy them all; `made` says how many were written
    TRUSS_CUDA(cudaMemcpyAsync(tok, tree_tok_dev_, (size_t) (n + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, st.gpu().s));
    TRUSS_CUDA(cudaMemcpyAsync(par, tree_par_dev_, (size_t) (n + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, st.gpu().s));
    TRUSS_CUDA(cudaMemcpyAsync(dep, tree_dep_dev_, (size_t) (n + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, st.gpu().s));
    TRUSS_CUDA(cudaMemcpyAsync(&made, tree_made_dev_, sizeof(int32_t), cudaMemcpyDeviceToHost, st.gpu().s));
    TRUSS_CUDA(cudaStreamSynchronize(st.gpu().s));
    return made;
}

void Drafter::ck_buffers(int slot, std::vector<std::pair<float *, size_t>> & out)
{
    for (int l = 0; l < c_.n_layer; ++l) {
        const size_t n = (size_t) ring_ * c_.kv_dim();   // half elements; the checkpoint counts floats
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
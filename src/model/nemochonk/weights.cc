#include "model/nemochonk/weights.h"

#include "formats/binder.h"

#include <stdexcept>
#include <string>

namespace truss::nemochonk {

namespace {

blocks::GdpWeights bind_gdp(formats::Binder & b, const std::string & p, const Config & c)
{
    const int64_t d = c.d_model, q = (int64_t) c.gdp_heads * c.gdp_key, v = (int64_t) c.gdp_heads * c.gdp_value, r = c.gdp_steps;
    blocks::GdpWeights w;
    w.q = b.need(p + "gdp_q", { d, q });
    w.k = b.need(p + "gdp_k", { d, q * r });
    w.v = b.need(p + "gdp_v", { d, v * r });
    w.gate = b.need(p + "gdp_gate", { d, v });
    w.out = b.need(p + "gdp_out", { v, d });
    w.conv = b.need(p + "gdp_conv.weight", { c.gdp_conv, q + q * r + v * r });
    w.ab = b.need(p + "gdp_ab.weight", { d, c.gdp_heads * (1 + r) });
    w.a = b.need(p + "gdp_a", { c.gdp_heads });
    w.dt_bias = b.need(p + "gdp_dt_bias", { c.gdp_heads });
    w.norm = b.need(p + "gdp_norm.weight", { v });
    return w;
}

blocks::SharedKvWeights bind_attn(formats::Binder & b, const std::string & p, const Config & c)
{
    const int64_t d = c.d_model, q = (int64_t) c.n_head * c.head_dim, kv = (int64_t) c.n_head_kv * c.head_dim, i = c.index_dim;
    blocks::SharedKvWeights w;
    w.q = b.need(p + "attn_q", { d, q });
    w.k = b.need(p + "attn_k", { d, kv });
    w.v = b.need(p + "attn_v", { d, kv });
    w.out = b.need(p + "attn_output", { q, d });
    w.idx_q = b.need(p + "indexer_q.weight", { d, c.index_heads * i });
    w.idx_k = b.need(p + "indexer_k.weight", { d, i });
    w.idx_w = b.need(p + "indexer_w.weight", { d, c.index_heads });
    w.idx_q_norm = b.need(p + "indexer_q_norm.weight", { d });
    w.idx_q_bias = b.need(p + "indexer_q_norm.bias", { d });
    w.idx_k_norm = b.need(p + "indexer_k_norm.weight", { i });
    w.idx_k_bias = b.need(p + "indexer_k_norm.bias", { i });
    return w;
}

blocks::LatentMoeWeights bind_moe(formats::Binder & b, const std::string & p, const Config & c)
{
    const int64_t d = c.d_model, z = c.latent, f = c.d_ff_exp;
    blocks::LatentMoeWeights w;
    w.router = b.need(p + "ffn_gate_inp.weight", { d, c.n_expert });
    w.bias = b.need(p + "exp_probs_b.bias", { c.n_expert });
    w.norm = b.need(p + "ffn_latent_norm.weight", { z });
    w.down = b.need(p + "ffn_latent_down", { d, z });
    w.up = b.need(p + "ffn_latent_up", { z, d });
    w.exp_up = b.experts(p + "ffn_up_exps", z, f, c.n_expert);
    w.exp_down = b.experts(p + "ffn_down_exps", f, z, c.n_expert);
    w.shared = { b.need(p + "ffn_up_shexp", { d, f }), b.need(p + "ffn_down_shexp", { f, d }) };
    return w;
}

Layer bind_layer(formats::Binder & b, const std::string & p, const Config & c, const BlockKind & kind)
{
    const int64_t d = c.d_model, s = c.streams;
    Layer L;
    L.attn_norm = b.need(p + "attn_norm.weight", { d });
    L.attn_res = b.need(p + "attn_res.weight", { s, 3 });
    if (kind.mixer == Mixer::Gdp) L.gdp = bind_gdp(b, p, c);
    else L.attn = bind_attn(b, p, c);
    if (kind.ffn == Ffn::None) return L;
    L.ffn_norm = b.need(p + "ffn_norm.weight", { d });
    L.ffn_res = b.need(p + "ffn_res.weight", { s, 3 });
    if (kind.ffn == Ffn::Dense) {
        L.dense = { b.need(p + "ffn_up", { d, c.d_ff }), b.need(p + "ffn_down", { c.d_ff, d }) };
        return L;
    }
    L.moe_norm = b.need(p + "moe_norm.weight", { d });
    L.moe_res = b.need(p + "moe_res.weight", { s });
    L.moe = bind_moe(b, p, c);
    return L;
}

}  // namespace

Weights bind(const gguf::File & f, const Config & c)
{
    formats::Binder b(f, "nemochonk");
    const int64_t d = c.d_model;
    Weights w;
    w.token_embd = b.need("token_embd.weight", { d, c.n_vocab });
    if (w.token_embd->type != gguf::Type::Q8_0) throw std::runtime_error("nemochonk: token_embd.weight must be Q8_0");
    w.output = b.need("output", { d, c.n_vocab });
    w.final_norm = b.need("output_norm.weight", { d });
    w.final_res = b.need("output_res.weight", { c.streams });
    for (int l = 0; l < c.n_layer; ++l) w.layers.push_back(bind_layer(b, "blk." + std::to_string(l) + ".", c, c.blocks[l]));
    if (c.n_mtp > 0) {
        MtpWeights & m = w.mtp;
        m.proj = b.need("mtp.eh_proj", { 2 * d, d });
        m.norm_e = b.need("mtp.enorm.weight", { d });
        m.norm_h = b.need("mtp.hnorm.weight", { d });
        m.norm_out = b.need("mtp.output_norm.weight", { d });
        m.block.attn_norm = b.need("mtp.attn_norm.weight", { d });
        m.block.ffn_norm = b.need("mtp.ffn_norm.weight", { d });
        m.block.moe_norm = b.need("mtp.moe_norm.weight", { d });
        m.block.attn = bind_attn(b, "mtp.", c);
        m.block.moe = bind_moe(b, "mtp.", c);
    }
    b.check_all_used();
    return w;
}

}  // namespace truss::nemochonk

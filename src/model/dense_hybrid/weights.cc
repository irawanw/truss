// Tensor names and shapes: docs/reference/model-dense-hybrid.md (ggml order, contiguous dimension first, as stored).
// A dense matrix is bound under its bare name when the file holds a trellis group (`attn_q.m3_trellis` + its scales,
// as PAW-27B-X3.1 does) or under `<name>.weight` when it holds a plain tensor, so a converter that changes the format
// of one matrix does not change this file.
#include "model/dense_hybrid/weights.h"

#include "formats/binder.h"

#include <initializer_list>
#include <stdexcept>
#include <string>

namespace truss::dense_hybrid {

namespace {

using formats::Binder;

const gguf::Tensor * mat(Binder & b, const gguf::File & f, Weights & w, const std::string & name,
                         std::initializer_list<int64_t> dims)
{
    const gguf::Tensor * t = f.find(name + ".m3_trellis") || f.find(name) ? b.need(name, dims)
                                                                         : b.need(name + ".weight", dims);
    // Linear uploads a dense matrix as a trellis group, as Q8_0, or as itself (plain_, fp32: blocks::Linear
    // lin32 / lin32_multi). A family file that stores one as fp32 - PAW-27B-X3.1's ssm_alpha / ssm_beta - goes
    // through as it stands (I13 M1b): requantizing it here cost ~0.4% per weight on the SSM's own gates.
    // Anything else 2-D (an fp16 matrix, which no block reads as fp32) is still requantized once, to Q8_0.
    if (!t->trellis && t->type != gguf::Type::Q8_0 && t->type != gguf::Type::F32 && t->shape.size() == 2) {
        auto h = std::make_unique<Q8HostTensor>();
        h->build(t);
        w.q8.push_back(std::move(h));
        return w.q8.back()->tensor();
    }
    return t;
}

Layer bind_layer(Binder & b, const gguf::File & f, Weights & w, const Config & c, int l)
{
    const std::string p = "blk." + std::to_string(l) + ".";
    const int64_t d = c.d_model;
    Layer L;
    L.mixer = c.mixer[l];
    L.op_norm = b.need(p + "attn_norm.weight", { d });
    L.post_norm = b.need(p + "post_attention_norm.weight", { d });

    if (L.mixer == Mixer::GDN) {
        blocks::GdnWeights & g = L.gdn;
        g.qkv = mat(b, f, w, p + "attn_qkv", { d, c.conv_dim() });
        g.gate = mat(b, f, w, p + "attn_gate", { d, c.value_dim() });
        g.conv1d = b.need(p + "ssm_conv1d.weight", { c.ssm_conv, c.conv_dim() });
        g.dt_bias = b.need(p + "ssm_dt.bias", { c.ssm_v_heads });
        g.a = b.need(p + "ssm_a", { c.ssm_v_heads });
        // the two projections into the SSM's raw alpha / beta: matrices, so through mat() - they are fp32 in
        // PAW-27B-X3.1, and Gdn multiplies them with the same lin_multi as its other projections
        g.beta = mat(b, f, w, p + "ssm_beta", { d, c.ssm_v_heads });
        g.alpha = mat(b, f, w, p + "ssm_alpha", { d, c.ssm_v_heads });
        g.norm = b.need(p + "ssm_norm.weight", { c.ssm_state });
        g.out = mat(b, f, w, p + "ssm_out", { c.value_dim(), d });
    } else {
        AttnWeights & a = L.attn;
        a.q = mat(b, f, w, p + "attn_q", { d, (int64_t) 2 * c.q_all() });
        a.k = mat(b, f, w, p + "attn_k", { d, c.kv_all() });
        a.v = mat(b, f, w, p + "attn_v", { d, c.kv_all() });
        a.out = mat(b, f, w, p + "attn_output", { c.q_all(), d });
        a.q_norm = b.need(p + "attn_q_norm.weight", { c.head_dim });
        a.k_norm = b.need(p + "attn_k_norm.weight", { c.head_dim });
    }

    blocks::DenseFfnWeights & m = L.dense;
    m.gate = mat(b, f, w, p + "ffn_gate", { d, c.d_ff });
    m.up = mat(b, f, w, p + "ffn_up", { d, c.d_ff });
    m.down = mat(b, f, w, p + "ffn_down", { c.d_ff, d });
    return L;
}

}  // namespace

Weights bind(const gguf::File & f, const Config & c)
{
    Binder b(f, "dense_hybrid");
    Weights w;
    const int64_t d = c.d_model;
    w.token_embd = b.need("token_embd.weight", { d, c.n_vocab });
    w.output = f.find("output.weight") ? b.need("output.weight", { d, c.n_vocab }) : w.token_embd;   // tied
    w.final_norm = b.need("output_norm.weight", { d });
    w.ne_tlut = b.maybe("mach1.ne_tlut", { 2, 512 });
    for (int l = 0; l < c.n_layer; ++l) w.layers.push_back(bind_layer(b, f, w, c, l));
    b.check_all_used();   // a converter that adds, drops or reshapes a tensor fails here, naming it
    return w;
}

MtpWeights bind_mtp(const gguf::File & f, const Config & c)
{
    Binder b(f, "dense_hybrid-mtp");
    MtpWeights m;
    const int64_t d = c.d_model;
    const std::string l = "mtp.layers.0.";
    m.fc = b.need("mtp.fc.weight", { 2 * d, d });
    m.pre_emb_norm = b.need("mtp.pre_fc_norm_embedding.weight", { d });
    m.pre_hid_norm = b.need("mtp.pre_fc_norm_hidden.weight", { d });
    m.input_norm = b.need(l + "input_layernorm.weight", { d });
    m.post_norm = b.need(l + "post_attention_layernorm.weight", { d });
    m.final_norm = b.need("mtp.norm.weight", { d });
    m.attn.q = b.need(l + "self_attn.q_proj.weight", { d, 2 * c.q_all() });
    m.attn.k = b.need(l + "self_attn.k_proj.weight", { d, c.kv_all() });
    m.attn.v = b.need(l + "self_attn.v_proj.weight", { d, c.kv_all() });
    m.attn.out = b.need(l + "self_attn.o_proj.weight", { c.q_all(), d });
    m.attn.q_norm = b.need(l + "self_attn.q_norm.weight", { c.head_dim });
    m.attn.k_norm = b.need(l + "self_attn.k_norm.weight", { c.head_dim });
    m.mlp.gate = b.need(l + "mlp.gate_proj.weight", { d, c.d_ff });
    m.mlp.up = b.need(l + "mlp.up_proj.weight", { d, c.d_ff });
    m.mlp.down = b.need(l + "mlp.down_proj.weight", { c.d_ff, d });
    b.check_all_used();
    return m;
}

}  // namespace truss::dense_hybrid

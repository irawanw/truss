// Names and shapes: docs/reference/model-dflash2.md (ggml order, contiguous dimension first). The two selector
// codebooks are the only tensors not uploaded: they are read a row at a time on the host, exactly as the reference's
// ggml_get_rows does. The converter (tools/tk-pack/qwen4_dflash2.py) stores every matrix Q8_0 and every norm / conv
// base F32, so no on-the-fly conversion is needed here.
#include "model/dflash2/weights.h"

#include "formats/binder.h"

#include <stdexcept>
#include <string>

namespace truss::dflash2 {

namespace {

using formats::Binder;

const gguf::Tensor * mat(Binder & b, const std::string & name, std::initializer_list<int64_t> dims)
{
    const gguf::Tensor * t = b.need(name + ".weight", dims);
    if (t->type != gguf::Type::F32 && t->type != gguf::Type::Q8_0)
        throw std::runtime_error("dflash2: " + name + " is neither F32 nor Q8_0");
    return t;
}

}  // namespace

Weights bind(const gguf::File & f, const Config & c)
{
    Binder b(f, "dflash2");
    Weights w;
    const int64_t d = c.d_model, ff = c.d_ff, r = c.selector_rank;
    w.fc = mat(b, "fc", { (int64_t) c.target_layers.size() * d, d });
    w.enc_norm = b.need("enc.output_norm.weight", { d });
    w.out_norm = b.need("output_norm.weight", { d });
    w.selector_hidden = mat(b, "selector_hidden", { d, r });
    w.selector_prev = b.need("selector_predecessor.weight", { r, c.n_vocab });
    w.selector_next = b.need("selector_successor.weight", { r, c.n_vocab });

    for (int l = 0; l < c.n_layer; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        Layer L;
        L.attn_norm = b.need(p + "attn_norm.weight", { d });
        L.q_norm = b.need(p + "attn_q_norm.weight", { c.head_dim });
        L.k_norm = b.need(p + "attn_k_norm.weight", { c.head_dim });
        L.ffn_norm = b.need(p + "ffn_norm.weight", { d });
        L.attn_conv_base = b.need(p + "attn_conv_base.weight", { d, c.conv_kernel, 2 });
        L.ffn_conv_base = b.need(p + "ffn_conv_base.weight", { d, c.conv_kernel, 2 });
        L.wq = mat(b, p + "attn_q", { d, c.q_dim() });
        L.wk = mat(b, p + "attn_k", { d, c.kv_dim() });
        L.wv = mat(b, p + "attn_v", { d, c.kv_dim() });
        L.wo = mat(b, p + "attn_output", { c.q_dim(), d });
        L.gate = mat(b, p + "ffn_gate", { d, ff });
        L.up = mat(b, p + "ffn_up", { d, ff });
        L.down = mat(b, p + "ffn_down", { ff, d });
        L.attn_conv_proj = mat(b, p + "attn_conv_proj", { d, c.conv_dim() });
        L.ffn_conv_proj = mat(b, p + "ffn_conv_proj", { d, c.conv_dim() });
        w.layers.push_back(L);
    }
    b.check_all_used();
    return w;
}

}  // namespace truss::dflash2

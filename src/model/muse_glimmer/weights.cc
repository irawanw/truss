#include "model/muse_glimmer/weights.h"

#include "formats/binder.h"

#include <stdexcept>
#include <string>

namespace truss::muse_glimmer {

Weights bind(const gguf::File & f, const Config & c)
{
    formats::Binder b(f, "muse_glimmer");
    const int64_t d = c.d_model, qd = (int64_t) c.n_head * c.head_dim, kd = (int64_t) c.n_head_kv * c.head_dim;
    Weights w;
    w.token_embd = b.need("token_embd.weight", { d, c.n_vocab });
    w.embd_norm = b.need("token_embd_norm.weight", { d });
    w.final_norm = b.need("output_norm.weight", { d });
    w.output = b.need("output.weight", { d, c.n_vocab });
    for (const blocks::T t : { w.token_embd, w.output })
        if (t->type != gguf::Type::Q8_0) throw std::runtime_error("muse_glimmer: " + t->name + " must be Q8_0");
    for (int l = 0; l < c.n_layer; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        Layer L;
        L.attn_norm = b.need(p + "attn_norm.weight", { d });
        L.attn_post = b.need(p + "post_attention_norm.weight", { d });
        L.ffn_norm = b.need(p + "ffn_norm.weight", { d });
        L.ffn_post = b.need(p + "post_ffw_norm.weight", { d });
        L.attn = { b.need(p + "attn_q", { d, qd }), b.need(p + "attn_k", { d, kd }), b.need(p + "attn_v", { d, kd }),
                   b.need(p + "attn_gate", { d, qd }), b.need(p + "attn_output", { qd, d }) };
        L.ffn = { b.need(p + "ffn_gate", { d, c.d_ff }), b.need(p + "ffn_up", { d, c.d_ff }),
                  b.need(p + "ffn_down", { c.d_ff, d }) };
        w.layers.push_back(L);
    }
    b.check_all_used();
    return w;
}

}  // namespace truss::muse_glimmer

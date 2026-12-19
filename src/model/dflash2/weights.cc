// Names and shapes: docs/reference/model-dflash2.md (ggml order, contiguous dimension first). The two selector
// lookups are the only tensors not uploaded: they are read a row at a time on the host, exactly as the reference's
// ggml_get_rows does.
#include "model/dflash2/weights.h"

#include "formats/binder.h"

#include <stdexcept>
#include <string>

namespace truss::dflash2 {

namespace {

using formats::Binder;

const gguf::Tensor * mat(Binder & b, const std::string & name, std::initializer_list<int64_t> dims, Weights & w)
{
    const gguf::Tensor * t = b.need(name + ".weight", dims);
    if (t->shape.size() == 2 && t->type != gguf::Type::F32 && t->type != gguf::Type::Q8_0) {
        auto h = std::make_unique<dense_hybrid::Q8HostTensor>();
        h->build(t);
        w.q8.push_back(std::move(h));
        return w.q8.back()->tensor();
    }
    return t;
}

}  // namespace

Weights bind(const gguf::File & f, const Config & c)
{
    Binder b(f, "dflash2");
    Weights w;
    const int64_t d = c.d_model, ff = c.d_ff, r = c.selector_rank;
    w.fc = mat(b, "fc", { (int64_t) c.target_layers.size() * d, d }, w);
    w.enc_norm = b.need("enc.output_norm.weight", { d });
    w.out_norm = b.need("output_norm.weight", { d });
    w.selector_hidden = mat(b, "selector_hidden", { d, r }, w);
    w.selector_prev = b.need("selector_predecessor.weight", { r, c.n_vocab });
    w.selector_next = b.need("selector_successor.weight", { r, c.n_vocab });

    for (int l = 0; l < c.n_layer; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        Layer L;
        L.attn_norm = b.need(p + "attn_norm.weight", { d });
        L.q_norm = b.need(p + "attn_q_norm.weight", { c.head_dim });
        L.k_norm = b.need(p + "attn_k_norm.weight", { c.head_dim });
        L.ffn_norm = b.need(p + "ffn_norm.weight", { d });
        const std::string ext = f.find(p + "attn_conv_base.weight") ? ".weight" : "";   // the converters differ
        L.attn_conv_base = b.need(p + "attn_conv_base" + ext, { d, c.conv_kernel, 2 });
        L.ffn_conv_base = b.need(p + "ffn_conv_base" + ext, { d, c.conv_kernel, 2 });
        L.wq = mat(b, p + "attn_q", { d, c.q_dim() }, w);
        L.wk = mat(b, p + "attn_k", { d, c.kv_dim() }, w);
        L.wv = mat(b, p + "attn_v", { d, c.kv_dim() }, w);
        L.wo = mat(b, p + "attn_output", { c.q_dim(), d }, w);
        L.gate = mat(b, p + "ffn_gate", { d, ff }, w);
        L.up = mat(b, p + "ffn_up", { d, ff }, w);
        L.down = mat(b, p + "ffn_down", { ff, d }, w);
        L.attn_conv_proj = mat(b, p + "attn_conv_proj", { d, c.conv_dim() }, w);
        L.ffn_conv_proj = mat(b, p + "ffn_conv_proj", { d, c.conv_dim() }, w);
        w.layers.push_back(L);
    }
    b.check_all_used();
    return w;
}

std::unique_ptr<DrafterPack> open_pack(std::unique_ptr<gguf::File> file, int n_vocab, int d_model, int n_layer)
{
    auto p = std::make_unique<DrafterPack>();
    p->file = std::move(file);
    p->config = Config::from_gguf(*p->file);
    p->weights = bind(*p->file, p->config);
    const Config & c = p->config;
    if (c.n_vocab != n_vocab || c.d_model != d_model)
        throw std::runtime_error("dflash2: the drafter (vocabulary " + std::to_string(c.n_vocab) + ", width " +
                                 std::to_string(c.d_model) + ") is not for this target (" + std::to_string(n_vocab) +
                                 ", " + std::to_string(d_model) + ")");
    for (int l : c.target_layers)
        if (l <= 0 || l > n_layer)
            throw std::runtime_error("dflash2: target layer " + std::to_string(l) + " outside the target's " +
                                     std::to_string(n_layer) + " layers");
    return p;
}

}  // namespace truss::dflash2

#include "model/dflash2/config.h"

#include <stdexcept>

namespace truss::dflash2 {

namespace {

struct Keys {
    const std::string p;
    const gguf::File & f;
    bool has(const char * k) const { return f.get(p + k) != nullptr; }
    std::runtime_error miss(const char * k) const { return std::runtime_error("dflash2 config: " + p + k + " missing"); }
    int i(const char * k) const { if (!has(k)) throw miss(k); return (int) f.get_int(p + k); }
    double d(const char * k) const { if (!has(k)) throw miss(k); return f.get_float(p + k); }
    bool b(const char * k) const
    {
        if (!has(k)) throw miss(k);
        return std::get<bool>(*f.get(p + k));
    }
};

}  // namespace

Config Config::from_gguf(const gguf::File & f)
{
    Config c;
    c.arch = f.get_string("general.architecture");
    if (c.arch != "dflash" && c.arch != "dflash2")
        throw std::runtime_error("dflash2 config: architecture is " + c.arch + ", not dflash or dflash2");
    const Keys k{ c.arch + ".", f };

    c.n_layer = k.i("block_count");
    c.d_model = k.i("embedding_length");
    c.d_ff = k.i("feed_forward_length");
    c.n_ctx_train = k.has("context_length") ? k.i("context_length") : 0;
    c.n_head = k.i("attention.head_count");
    c.n_head_kv = k.i("attention.head_count_kv");
    c.head_dim = k.i("attention.key_length");
    if (k.has("attention.value_length") && k.i("attention.value_length") != c.head_dim)
        throw std::runtime_error("dflash2 config: key_length != value_length");
    c.rms_eps = (float) k.d("attention.layer_norm_rms_epsilon");
    c.rope_base = (float) k.d("rope.freq_base");
    c.rope_dims = k.has("rope.dimension_count") ? k.i("rope.dimension_count") : c.head_dim;
    if (c.rope_dims <= 0 || c.rope_dims % 2 || c.rope_dims > c.head_dim)
        throw std::runtime_error("dflash2 config: rope dimension_count outside (0, head_dim] or odd");
    if (k.has("rope.dimension_sections")) {
        long long sum = 0;
        for (int64_t v : f.get_ints(k.p + "rope.dimension_sections")) sum += v;
        if (2 * sum != c.rope_dims)
            throw std::runtime_error("dflash2 config: rope sections do not cover dimension_count");
    }
    c.causal = k.has("attention.causal") ? k.b("attention.causal") : true;
    c.sliding_window = k.has("attention.sliding_window") ? k.i("attention.sliding_window") : 0;

    if (k.has("global_window")) c.global_window = k.i("global_window");
    for (auto [key, out] : { std::pair{ "global_layers", &c.global_layers }, { "no_rope_layers", &c.no_rope_layers } })
        if (k.has(key))
            for (int64_t l : f.get_ints(k.p + key)) out->push_back((int) l);

    c.block_size = k.i("block_size");
    c.conv_kernel = k.i("conv_kernel_size");
    c.conv_group = k.i("conv_group_size");
    c.selector_rank = k.i("selector_rank");
    c.selector_top_k = k.i("selector_top_k");
    for (int64_t l : f.get_ints(k.p + "target_layers")) c.target_layers.push_back((int) l);

    if (c.n_layer <= 0 || c.d_model <= 0 || c.d_ff <= 0 || c.n_head <= 0 || c.n_head_kv <= 0 || c.head_dim <= 0)
        throw std::runtime_error("dflash2 config: a shape is not positive");
    if (c.n_head % c.n_head_kv) throw std::runtime_error("dflash2 config: head_count not divisible by head_count_kv");
    if (c.conv_group <= 0 || c.d_model % c.conv_group)
        throw std::runtime_error("dflash2 config: embedding_length not divisible by conv_group_size");
    if (c.conv_kernel < 1) throw std::runtime_error("dflash2 config: conv_kernel_size under 1");
    if (c.causal && (!c.global_layers.empty() || !c.no_rope_layers.empty()))
        throw std::runtime_error("dflash2 config: per-layer windows and rope need the block drafter");
    if (c.block_size < 2) throw std::runtime_error("dflash2 config: block_size under 2");
    if (c.selector_top_k <= 0 || c.selector_rank <= 0) throw std::runtime_error("dflash2 config: selector shape");
    if (c.selector_top_k * (c.selector_top_k + 1) > c.d_model)
        throw std::runtime_error("dflash2 config: selector lattice does not fit the hidden size");
    if (c.target_layers.empty()) throw std::runtime_error("dflash2 config: target_layers is empty");

    if (k.has("vocab_size")) c.n_vocab = k.i("vocab_size");
    else if (const auto * v = f.get("tokenizer.ggml.tokens")) c.n_vocab = (int) std::get<std::vector<std::string>>(*v).size();
    if (c.n_vocab <= 0) throw std::runtime_error("dflash2 config: no vocab_size or tokenizer.ggml.tokens to size the vocabulary");
    if (const auto * v = f.get("tokenizer.ggml.mask_token_id")) c.mask_id = (int) std::get<int64_t>(*v);
    else throw std::runtime_error("dflash2 config: tokenizer.ggml.mask_token_id missing");
    return c;
}

}  // namespace truss::dflash2

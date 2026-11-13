#include "model/dense_hybrid/config.h"

#include <stdexcept>

namespace truss::dense_hybrid {

namespace {

// the file's keys, all under `<arch>.`: a missing one is named, never defaulted
struct Keys {
    const std::string p;
    const gguf::File & f;

    bool has(const char * k) const { return f.get(p + k) != nullptr; }
    std::runtime_error miss(const char * k) const
    {
        return std::runtime_error("dense_hybrid config: " + p + k + " is not in the file");
    }
    int i(const char * k) const
    {
        if (!has(k)) throw miss(k);
        return (int) f.get_int(p + k);
    }
    double d(const char * k) const
    {
        if (!has(k)) throw miss(k);
        return f.get_float(p + k);
    }
    std::string s(const char * k) const
    {
        if (!has(k)) throw miss(k);
        return f.get_string(p + k);
    }
};

std::runtime_error fail(const std::string & why) { return std::runtime_error("dense_hybrid config: " + why); }

}  // namespace

int Config::attn_layers() const
{
    int n = 0;
    for (Mixer m : mixer) n += m == Mixer::ATTENTION;
    return n;
}

Config Config::from_gguf(const gguf::File & f)
{
    Config c;
    c.arch = f.get_string("general.architecture");
    const Keys k{ c.arch + ".", f };

    c.n_layer = k.i("block_count");
    c.d_model = k.i("embedding_length");
    c.d_ff = k.i("feed_forward_length");
    c.n_vocab = k.has("vocab_size") ? k.i("vocab_size") : (int) f.at("token_embd.weight").shape.at(1);
    c.n_ctx_train = k.has("context_length") ? k.i("context_length") : 0;
    c.rms_eps = (float) k.d("attention.layer_norm_rms_epsilon");
    if (c.n_layer <= 0 || c.d_model <= 0 || c.d_ff <= 0 || c.n_vocab <= 0)
        throw fail("block_count / embedding_length / feed_forward_length / vocab_size must be positive");

    c.n_head = k.i("attention.head_count");
    c.n_head_kv = k.i("attention.head_count_kv");
    c.head_dim = k.i("attention.key_length");
    if (k.i("attention.value_length") != c.head_dim) throw fail("attention.key_length != attention.value_length");
    if (c.n_head <= 0 || c.n_head_kv <= 0 || c.n_head % c.n_head_kv)
        throw fail("attention.head_count " + std::to_string(c.n_head) + " not a multiple of head_count_kv " +
                   std::to_string(c.n_head_kv));

    c.rope_base = (float) k.d("rope.freq_base");
    c.rope_dims = k.i("rope.dimension_count");
    if (c.rope_dims <= 0 || c.rope_dims % 2 || c.rope_dims > c.head_dim)
        throw fail("rope.dimension_count " + std::to_string(c.rope_dims) + " outside (0, head_dim = " +
                   std::to_string(c.head_dim) + "], or odd");
    if (k.has("rope.dimension_sections")) {
        c.rope_sections = f.get_ints(k.p + "rope.dimension_sections");
        long long sum = 0;
        for (int64_t v : c.rope_sections) sum += v;
        if (2 * sum != c.rope_dims)
            throw fail("rope.dimension_sections sums to " + std::to_string(sum) + " pairs, rope.dimension_count is " +
                       std::to_string(c.rope_dims / 2));
    }

    // which layers are attention: an explicit list wins, else the interval (attention on every interval-th layer)
    if (k.has("attention.recurrent_layers")) {
        const auto & recurrent = f.get_bools(k.p + "attention.recurrent_layers");
        if ((int) recurrent.size() != c.n_layer)
            throw fail("attention.recurrent_layers has " + std::to_string(recurrent.size()) + " entries, block_count is " +
                       std::to_string(c.n_layer));
        for (bool r : recurrent) c.mixer.push_back(r ? Mixer::GDN : Mixer::ATTENTION);
    } else {
        c.full_attention_interval = k.i("full_attention_interval");
        if (c.full_attention_interval <= 0) throw fail("full_attention_interval " + std::to_string(c.full_attention_interval));
        for (int l = 0; l < c.n_layer; ++l)
            c.mixer.push_back((l + 1) % c.full_attention_interval == 0 ? Mixer::ATTENTION : Mixer::GDN);
    }
    if (c.attn_layers() == 0) throw fail("no attention layer among " + std::to_string(c.n_layer) + " layers");

    c.ssm_conv = k.i("ssm.conv_kernel");
    c.ssm_state = k.i("ssm.state_size");
    c.ssm_groups = k.i("ssm.group_count");
    c.ssm_v_heads = k.i("ssm.time_step_rank");
    c.ssm_inner = k.i("ssm.inner_size");
    if (c.ssm_inner != c.value_dim())
        throw fail("ssm.inner_size " + std::to_string(c.ssm_inner) + " != state_size * time_step_rank " +
                   std::to_string(c.value_dim()));
    if (c.ssm_conv < 2) throw fail("ssm.conv_kernel " + std::to_string(c.ssm_conv));

    // the tensor layout and the dense codec the blocks decode; both are tagged under paw. (the file-format prefix,
    // shared by every paw model), rht_block under the architecture
    const Keys pf{ "paw.", f };
    c.format_version = pf.has("format_version") ? pf.i("format_version") : 0;
    c.rht_block = k.has("rht_block") ? k.i("rht_block") : 0;
    c.x3_rewrite = pf.has("x3_rewrite") ? pf.s("x3_rewrite") : "";
    if (c.format_version != 3)
        throw fail("format_version " + std::to_string(c.format_version) + ": this family reads the v3 tensor layout");
    if (c.x3_rewrite != "mul1-v1")
        throw fail("x3_rewrite '" + c.x3_rewrite + "': blocks::Linear decodes the mul1-v1 trellis codec");
    return c;
}

}  // namespace truss::dense_hybrid

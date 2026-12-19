#include "model/muse_glimmer/config.h"

#include <stdexcept>
#include <string>

namespace truss::muse_glimmer {

Config Config::from_gguf(const gguf::File & f)
{
    const auto key = [](const char * k) { return "muse-glimmer." + std::string(k); };
    const auto I = [&](const char * k) { return (int) f.get_int(key(k)); };
    const auto F = [&](const char * k) { return (float) f.get_float(key(k)); };
    Config c;
    c.n_layer = I("block_count");
    c.d_model = I("embedding_length");
    c.d_ff = I("feed_forward_length");
    c.n_ctx_train = I("context_length");
    c.n_vocab = (int) f.at("token_embd.weight").shape.at(1);
    c.n_head = I("attention.head_count");
    c.n_head_kv = I("attention.head_count_kv");
    c.head_dim = I("attention.key_length");
    c.window = I("attention.sliding_window");
    c.rms_eps = F("attention.layer_norm_rms_epsilon");
    c.post_eps = F("attention.post_norm_rms_epsilon");
    c.qk_scale = F("attention.qk_scale");
    c.rope_base = F("rope.freq_base");
    c.logit_scale = F("logit_scale");
    c.logit_cap = F("final_logit_softcapping");
    for (bool b : f.get_bools(key("attention.sliding_window_pattern"))) c.local.push_back(b);
    if ((int) c.local.size() != c.n_layer)
        throw std::runtime_error("muse_glimmer config: sliding_window_pattern has " + std::to_string(c.local.size()) +
                                 " entries for " + std::to_string(c.n_layer) + " layers");
    if (c.window < 1 || c.logit_cap <= 0.f) throw std::runtime_error("muse_glimmer config: no window or no logit cap");
    return c;
}

}  // namespace truss::muse_glimmer

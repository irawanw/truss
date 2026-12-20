#include "model/nemochonk/config.h"

#include <sstream>
#include <stdexcept>
#include <string>

namespace truss::nemochonk {

namespace {

BlockKind block_kind(const std::string & s)
{
    const bool gdp = s[0] == 'M', attn = s[0] == '*';
    const char f = s.size() > 1 ? s[1] : 0;
    if ((!gdp && !attn) || s.size() > 2 || (f && f != '-' && f != 'E'))
        throw std::runtime_error("nemochonk config: block kind '" + s + "'");
    return { gdp ? Mixer::Gdp : Mixer::Attention, f == '-' ? Ffn::Dense : f == 'E' ? Ffn::Moe : Ffn::None };
}

}  // namespace

Config Config::from_gguf(const gguf::File & f)
{
    const auto key = [](const char * k) { return "nemochonk." + std::string(k); };
    const auto I = [&](const char * k) { return (int) f.get_int(key(k)); };
    const auto F = [&](const char * k) { return (float) f.get_float(key(k)); };
    Config c;
    c.n_layer = I("block_count");
    c.d_model = I("embedding_length");
    c.d_ff = I("feed_forward_length");
    c.n_ctx_train = I("context_length");
    c.n_vocab = (int) f.at("token_embd.weight").shape.at(1);
    c.streams = I("residual_streams");
    c.n_head = I("attention.head_count");
    c.n_head_kv = I("attention.head_count_kv");
    c.head_dim = I("attention.key_length");
    c.index_heads = I("attention.indexer.head_count");
    c.index_dim = I("attention.indexer.key_length");
    c.index_top_k = I("attention.indexer.top_k");
    c.index_eps = F("attention.indexer.norm_epsilon");
    c.gdp_heads = I("gdp.head_count");
    c.gdp_key = I("gdp.key_length");
    c.gdp_value = I("gdp.value_length");
    c.gdp_conv = I("gdp.conv_kernel");
    c.gdp_steps = I("gdp.householder");
    c.n_expert = I("expert_count");
    c.n_expert_used = I("expert_used_count");
    c.d_ff_exp = I("expert_feed_forward_length");
    c.latent = I("expert_latent_length");
    c.route_scale = F("expert_weights_scale");
    c.relu_clamp = F("activation_clamp");
    c.n_mtp = I("nextn_predict_layers");
    c.mtp_depth = I("nextn_depth");
    c.rms_eps = F("attention.layer_norm_rms_epsilon");
    std::istringstream pattern(f.get_string(key("layer_pattern")));
    for (std::string s; pattern >> s;) c.blocks.push_back(block_kind(s));
    if ((int) c.blocks.size() != c.n_layer)
        throw std::runtime_error("nemochonk config: layer_pattern has " + std::to_string(c.blocks.size()) +
                                 " blocks, block_count is " + std::to_string(c.n_layer));
    return c;
}

}  // namespace truss::nemochonk

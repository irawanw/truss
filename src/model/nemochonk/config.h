// NemoChonk (Nano 95B A7B) hyperparameters, from GGUF metadata "nemochonk.*" (tools/tk-pack/nemochonk.py writes them).
#pragma once
#include "formats/gguf.h"

#include <vector>

namespace truss::nemochonk {

enum class Mixer { Gdp, Attention };
enum class Ffn { None, Dense, Moe };
struct BlockKind { Mixer mixer; Ffn ffn; };

struct Config {
    int n_layer = 0, d_model = 0, d_ff = 0, n_vocab = 0, n_ctx_train = 0, streams = 0;
    std::vector<BlockKind> blocks;   // [n_layer], from layer_pattern: "M" | "*", then "-" | "E" | nothing, per block
    int n_head = 0, n_head_kv = 0, head_dim = 0, index_heads = 0, index_dim = 0, index_top_k = 0;
    int gdp_heads = 0, gdp_key = 0, gdp_value = 0, gdp_conv = 0, gdp_steps = 0;
    int n_expert = 0, n_expert_used = 0, d_ff_exp = 0, latent = 0;
    int n_mtp = 0, mtp_depth = 0;    // the draft block and how many tokens it chains
    float rms_eps = 0, index_eps = 0, route_scale = 0, relu_clamp = 0;

    static Config from_gguf(const gguf::File & f);   // throws on a missing key or an unknown block kind
};

}  // namespace truss::nemochonk

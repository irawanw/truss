// Muse Glimmer 1.5 hyperparameters, from GGUF metadata "muse-glimmer.*" (tools/tk-pack/muse_glimmer.py writes them).
#pragma once
#include "formats/gguf.h"

#include <vector>

namespace truss::muse_glimmer {

struct Config {
    int n_layer = 0, d_model = 0, d_ff = 0, n_vocab = 0, n_ctx_train = 0;
    int n_head = 0, n_head_kv = 0, head_dim = 0, window = 0;
    float rope_base = 0, rms_eps = 0, post_eps = 0, qk_scale = 0, logit_scale = 0, logit_cap = 0;
    std::vector<bool> local;   // [n_layer] sliding window + rope; false: full attention without positions

    static Config from_gguf(const gguf::File & f);
};

}  // namespace truss::muse_glimmer

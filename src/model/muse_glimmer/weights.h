// The tensors of a Muse Glimmer pack (ggml order). The converter folds the checkpoint's centred norms (weight + 1) and
// writes a vector of ones for the scaleless embedding norm, so every norm here is y = w * x / rms(x).
#pragma once
#include "blocks/attn_gated_gqa.h"
#include "blocks/ffn_dense.h"
#include "model/muse_glimmer/config.h"

#include <vector>

namespace truss::muse_glimmer {

struct Layer {
    blocks::T attn_norm = nullptr, attn_post = nullptr, ffn_norm = nullptr, ffn_post = nullptr;
    blocks::GatedGqaWeights attn;
    blocks::DenseFfnWeights ffn;
};

struct Weights {
    blocks::T token_embd = nullptr, embd_norm = nullptr, final_norm = nullptr, output = nullptr;
    std::vector<Layer> layers;
};

Weights bind(const gguf::File & f, const Config & c);

}  // namespace truss::muse_glimmer

// This family's weight views: the blocks' structs plus the two norms of a layer. Names and shapes:
// docs/reference/model-dense-hybrid.md.
#pragma once
#include "blocks/ffn_dense.h"
#include "blocks/weights.h"
#include "model/dense_hybrid/config.h"
#include "model/dense_hybrid/globals.cuh"

#include <memory>
#include <vector>

namespace truss::dense_hybrid {

struct AttnWeights {   // dense causal attention: the same matrices as qwen4exp's DSA layers without the indexer
    blocks::T q = nullptr, k = nullptr, v = nullptr, out = nullptr, q_norm = nullptr, k_norm = nullptr;
};

struct Layer {
    Mixer mixer = Mixer::GDN;
    blocks::T op_norm = nullptr, post_norm = nullptr;   // attn_norm.weight, post_attention_norm.weight
    blocks::GdnWeights gdn;                             // the GDN layers
    AttnWeights attn;                                   // the attention layers
    blocks::DenseFfnWeights dense;
};

struct Weights {
    // the layer matrices this file stores as fp32/fp16, requantized so blocks::Linear can take them
    // (globals.cuh): they must outlive the stage that uploads them, and the family owns this struct
    std::vector<std::unique_ptr<Q8HostTensor>> q8;
    blocks::T token_embd = nullptr, output = nullptr, final_norm = nullptr;
    blocks::T ne_tlut = nullptr;   // bound, never read: the legacy rt codec table (tqllm src/paw_gguf.cpp:118)
    std::vector<Layer> layers;
};

Weights bind(const gguf::File & f, const Config & c);

}  // namespace truss::dense_hybrid

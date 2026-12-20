// The tensors of a NemoChonk pack (ggml order). The converter folds the residual's logits into factor tables
// [streams, 3] = read, keep, write (kernels/wide).
#pragma once
#include "blocks/attn_shared_kv.h"
#include "blocks/ffn_relu2.h"
#include "blocks/gdp.h"
#include "blocks/moe_latent.h"
#include "model/nemochonk/config.h"

#include <vector>

namespace truss::nemochonk {

struct Layer {
    blocks::T attn_norm = nullptr, attn_res = nullptr, ffn_norm = nullptr, ffn_res = nullptr;
    blocks::T moe_norm = nullptr, moe_res = nullptr;   // the routing rows: their own read of the block's input streams
    blocks::GdpWeights gdp;
    blocks::SharedKvWeights attn;
    blocks::Relu2FfnWeights dense;
    blocks::LatentMoeWeights moe;
};

struct MtpWeights {   // the draft block: proj [norm_e(embedding) | norm_h(hidden)] -> attention + MoE on one stream
    blocks::T proj = nullptr, norm_e = nullptr, norm_h = nullptr, norm_out = nullptr;
    Layer block;      // no residual factors: a plain residual
};

struct Weights {
    blocks::T token_embd = nullptr, output = nullptr, final_norm = nullptr, final_res = nullptr;
    std::vector<Layer> layers;
    MtpWeights mtp;   // empty when Config::n_mtp is 0
};

Weights bind(const gguf::File & f, const Config & c);   // throws naming the tensor on any mismatch or unused tensor

}  // namespace truss::nemochonk

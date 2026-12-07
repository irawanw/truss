// The DFlash2 drafter's weight views: its own file, every matrix through blocks::Linear (Q8_0 as stored, or plain
// fp32), the two selector codebooks left as the file's Q8_0 rows (uploaded to the device as whole tables, decoded by
// token id).
#pragma once
#include "formats/gguf.h"
#include "model/dflash2/config.h"

#include <vector>

namespace truss::dflash2 {

struct Layer {
    const gguf::Tensor * attn_norm = nullptr, * q_norm = nullptr, * k_norm = nullptr, * ffn_norm = nullptr;
    const gguf::Tensor * attn_conv_base = nullptr, * ffn_conv_base = nullptr;
    const gguf::Tensor * wq = nullptr, * wk = nullptr, * wv = nullptr, * wo = nullptr;
    const gguf::Tensor * gate = nullptr, * up = nullptr, * down = nullptr;
    const gguf::Tensor * attn_conv_proj = nullptr, * ffn_conv_proj = nullptr;
};

struct Weights {
    const gguf::Tensor * fc = nullptr, * enc_norm = nullptr, * out_norm = nullptr;
    const gguf::Tensor * selector_hidden = nullptr;
    const gguf::Tensor * selector_prev = nullptr, * selector_next = nullptr;   // device rows by token id
    std::vector<Layer> layers;
};

Weights bind(const gguf::File & f, const Config & c);

}  // namespace truss::dflash2

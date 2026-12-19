// The DFlash2 drafter's weight views: its own file, every matrix through blocks::Linear (Q8 after a one-time
// K-quant decode, or plain fp32), the two selector lookups left as the file's rows (Q8_0 or Q4_K).
#pragma once
#include "formats/gguf.h"
#include "model/dense_hybrid/globals.cuh"
#include "model/dflash2/config.h"

#include <memory>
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
    std::vector<std::unique_ptr<dense_hybrid::Q8HostTensor>> q8;   // keeps the converted matrices alive
    const gguf::Tensor * fc = nullptr, * enc_norm = nullptr, * out_norm = nullptr;
    const gguf::Tensor * selector_hidden = nullptr;
    const gguf::Tensor * selector_prev = nullptr, * selector_next = nullptr;   // the file's rows, by token id
    std::vector<Layer> layers;
};

Weights bind(const gguf::File & f, const Config & c);

struct DrafterPack {   // an opened drafter file; the weights point into it
    std::unique_ptr<gguf::File> file;
    Config config;
    Weights weights;
};
// Binds `file` and checks that it drafts for a target of this shape (throws otherwise).
std::unique_ptr<DrafterPack> open_pack(std::unique_ptr<gguf::File> file, int n_vocab, int d_model, int n_layer);

}  // namespace truss::dflash2

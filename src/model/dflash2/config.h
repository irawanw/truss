// The DFlash2 drafter's hparams, all from its own file's `dflash.*` or `dflash2.*` keys (docs/reference/model-dflash2.md).
#pragma once
#include "formats/gguf.h"

#include <algorithm>
#include <string>
#include <vector>

namespace truss::dflash2 {

struct Config {
    std::string arch;
    int n_layer = 0, d_model = 0, d_ff = 0, n_vocab = 0, n_ctx_train = 0;
    int n_head = 0, n_head_kv = 0, head_dim = 0, rope_dims = 0;
    int block_size = 0, conv_kernel = 0, conv_group = 0;
    int selector_rank = 0, selector_top_k = 0, mask_id = 0;
    int sliding_window = 0;
    int global_window = 0;            // the window of global_layers (0: the whole context)
    std::vector<int> global_layers;   // layers that see global_window instead of sliding_window
    std::vector<int> no_rope_layers;  // layers whose q and k are not rotated
    float rms_eps = 0.f, rope_base = 0.f;
    bool causal = true;
    std::vector<int> target_layers;   // target layer *inputs* the encoder fuses (llama's t_layer_inp)

    int q_dim() const { return n_head * head_dim; }
    int kv_dim() const { return n_head_kv * head_dim; }
    int groups() const { return d_model / conv_group; }
    int conv_dim() const { return 2 * conv_kernel * groups(); }
    static bool has(const std::vector<int> & v, int l) { return std::find(v.begin(), v.end(), l) != v.end(); }
    int window(int l) const { return has(global_layers, l) ? global_window : sliding_window; }
    int rope(int l) const { return has(no_rope_layers, l) ? 0 : rope_dims; }   // rotated dims of a head

    static Config from_gguf(const gguf::File & f);
};

}  // namespace truss::dflash2

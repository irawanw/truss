// dense_hybrid: every hparam comes from the file's `<arch>.*` keys (docs/reference/model-dense-hybrid.md). The arch
// prefix is general.architecture, so a new model of this shape needs no code here - only a registry line.
#pragma once
#include "blocks/gdn.h"
#include "formats/gguf.h"

#include <string>
#include <vector>

namespace truss::dense_hybrid {

enum class Mixer { GDN, ATTENTION };

struct Config {
    std::string arch;                 // general.architecture, also the key prefix
    int n_layer = 0, d_model = 0, n_vocab = 0, d_ff = 0, n_ctx_train = 0;
    float rms_eps = 0.f;

    int n_head = 0, n_head_kv = 0, head_dim = 0;
    int full_attention_interval = 0;
    float rope_base = 0.f;
    int rope_dims = 0;                       // NEOX rope on the first rope_dims of head_dim
    std::vector<int64_t> rope_sections;      // mrope axes (validated, unused for text)

    int ssm_conv = 0, ssm_state = 0, ssm_groups = 0, ssm_v_heads = 0, ssm_inner = 0;

    int format_version = 0, rht_block = 0;   // the converter's tags; both checked
    std::string x3_rewrite;

    std::vector<Mixer> mixer;                // [n_layer]

    bool is_attn(int l) const { return mixer[l] == Mixer::ATTENTION; }
    int key_dim() const { return ssm_state * ssm_groups; }
    int value_dim() const { return ssm_state * ssm_v_heads; }
    int conv_dim() const { return 2 * key_dim() + value_dim(); }
    int q_all() const { return n_head * head_dim; }
    int kv_all() const { return n_head_kv * head_dim; }
    int attn_layers() const;

    // This architecture's gated output norm is norm(core) * gamma * silu(z) - measured against the reference engine
    // stage by stage - where the kernel's default gate is the bare sigmoid.
    blocks::GdnDims gdn_dims() const
    {
        return { d_model, ssm_groups, ssm_v_heads, ssm_state, ssm_conv, rms_eps, true };
    }
    static Config from_gguf(const gguf::File & f);
};

}  // namespace truss::dense_hybrid

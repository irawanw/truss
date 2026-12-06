// dflash2 binding (host, no CUDA): the converted Qwen4-35B-A3B DFlash2 GGUF (tools/tk-pack/qwen4_dflash2.py)
// loads, Config::from_gguf reads every hparam, bind() checks all 81 tensors against weights.cc's shapes and uses
// each exactly once. Prints the hparams and the tensor catalog; the codebook rows (n_vocab) are asserted because
// the selector reads them a row at a time on the host.
#include "formats/gguf.h"
#include "model/dflash2/config.h"
#include "model/dflash2/weights.h"

#include <cstdio>
#include <string>
#include <vector>

using namespace truss;

static std::string shape_str(const gguf::Tensor * t)
{
    std::string s = t->name + " " + std::to_string(t->shape.size()) + "d [";
    for (size_t i = 0; i < t->shape.size(); ++i) s += (i ? "," : "") + std::to_string(t->shape[i]);
    return s + "]";
}

int main(int argc, char ** argv)
{
    const std::string path = argc > 1 ? argv[1]
                                      : "/home/green-gpu/ML_projects/qwen4/20261207_selfopt/data/dflash2/qwen4-dflash2-q8.gguf";
    try {
        auto f = gguf::File::open(path);
        const dflash2::Config c = dflash2::Config::from_gguf(*f);
        const dflash2::Weights w = dflash2::bind(*f, c);

        std::printf("dflash2: %s  %zu tensors\n", path.c_str(), f->tensors().size());
        std::printf("  layers %d  d_model %d  d_ff %d  heads %d/%d  head_dim %d  rope_dims %d\n", c.n_layer, c.d_model,
                    c.d_ff, c.n_head, c.n_head_kv, c.head_dim, c.rope_dims);
        std::printf("  block %d  conv %d/%d (groups %d, dim %d)  selector %d/top-%d  window %d  causal %d\n", c.block_size,
                    c.conv_kernel, c.conv_group, c.groups(), c.conv_dim(), c.selector_rank, c.selector_top_k, c.sliding_window,
                    (int) c.causal);
        std::printf("  vocab %d  mask %d  eps %g  rope_base %g  target layers:", c.n_vocab, c.mask_id, (double) c.rms_eps,
                    (double) c.rope_base);
        for (int l : c.target_layers) std::printf(" %d", l);
        std::printf("\n");

        int fails = 0;
        const auto bad = [&](bool ok, const char * what) {
            if (!ok) {
                std::printf("  FAIL: %s\n", what);
                ++fails;
            }
        };
        bad(f->tensors().size() == 81, "81 tensors");
        bad(c.n_layer == 5 && c.d_model == 2048 && c.d_ff == 6144, "layer/dims");
        bad(c.n_head == 16 && c.n_head_kv == 2 && c.head_dim == 128, "heads");
        bad(c.block_size == 8 && c.conv_kernel == 2 && c.conv_group == 16, "block/conv");
        bad(c.selector_rank == 256 && c.selector_top_k == 16, "selector");
        bad(c.causal && c.sliding_window == 2048, "causal/window");
        bad(c.n_vocab == 248320 && c.mask_id == 248077, "vocab/mask");
        bad(c.target_layers == std::vector<int>({ 19, 23, 27, 31, 35 }), "target layers");
        bad(w.layers.size() == (size_t) c.n_layer, "5 layers bound");
        // the codebooks: rows by token id, the host reads them one row at a time
        bad(w.selector_prev->shape == std::vector<int64_t>({ c.selector_rank, c.n_vocab }), "predecessor rows");
        bad(w.selector_next->shape == std::vector<int64_t>({ c.selector_rank, c.n_vocab }), "successor rows");
        for (const gguf::Tensor * t : { w.fc, w.selector_hidden, w.layers[0].wk, w.layers[0].attn_conv_base,
                                        w.selector_prev })
            std::printf("  %s\n", shape_str(t).c_str());

        std::printf("dflash2 bind: %s\n", fails ? "FAIL" : "PASS");
        return fails ? 1 : 0;
    } catch (const std::exception & e) {
        std::printf("dflash2 bind: %s  FAIL\n", e.what());
        return 1;
    }
}

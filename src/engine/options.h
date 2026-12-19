// Every engine option, model-agnostic, with the TRACKER row behind each default. apply_env() reads the TRUSS_* knobs
// on top (the C API and the benches both call it, so a config benched is the config served).
#pragma once
#include "blocks/linear.h"
#include "runtime/moe_exec.h"

#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace truss::engine {

struct Options {
    blocks::Activations act = blocks::Activations::Q8_1;
    // routed counts [layer][expert] (tk-profile; n_layer + 1 layers with a drafter): the hot set; empty: index order
    std::vector<float> expert_usage;
    runtime::MoeOptions moe;          // residency, CPU tier, doorbell, hints, admission (runtime/moe_exec.h)
    size_t ring_bytes_override = 0;   // TRUSS_RING_GB
    int spec_rows = 0;                // > 0: verify windows of up to spec_rows (<= Family::max_spec_rows()) rows
    // Drafter selection (TRUSS_DRAFTER / TRUSS_DFLASH2; the server sets these from its own config): "dflash2" loads
    // the DFlash2 block drafter from dflash2_path. Empty: the family's default (the MTP head when a drafter file is
    // given). The bench forces the block's anchor + 7 window when this is "dflash2".
    std::string drafter, dflash2_path;
    // rows the prompt path's buffers are sized for (0: max_chunk). They are carved from the expert ring's spare
    // region, so rows past the prompt's real length evict cached experts for the whole run (TRACKER #70)
    int prefill_rows = 0;
    bool kv_int8 = false;             // attention K/V as int8 + fp16 scale per 64 (Strata's KV, TRACKER #87)
    bool int8_prefill = true;         // int8 prompt GEMMs, in the families that support them (model-muse-glimmer.md)
    bool tf_kv8 = false;              // X3.2 S7: TensorFold Row8 kv8 cache (TRUSS_TF_KV8; fused8 readers, TRUSS_TF_KV8_FUSE=0 = legacy kernels)
    bool tf_kv8_fuse = true;          // S7 fused8 pipe/rows2/pairs8 readers (only with tf_kv8)
    bool direct_tables = true;        // per-token tables (PLE) read with O_DIRECT, not page faults (TRACKER #88)
    // E6 (TRACKER #114): the K/V caches' unused tail lent to the expert ring (one slot only)
    bool kv_lend = false;
    // Layer split over two devices: layers [0, layer_split) on layer_split_device (-1: the current device too, a
    // test), the rest, the head and the drafter on the current device (TRACKER #154)
    int layer_split = 0, layer_split_device = -1;
    float layer_split_frac = 0.5f;
    // More than two stages (10-22, the 4-GPU test): TRUSS_LAYER_SPLITS="8,14,20" stage boundaries, ascending, and
    // TRUSS_SPLIT_DEVICES="0,1,2,3" one device per stage (layer order; the last runs the head and the drafter).
    // Set, they replace layer_split / layer_split_device.
    std::vector<int> layer_splits, split_devices;
    int slots = 1;                    // independent sequences (n_ctx / slots positions each)
    // I3 (Stage I3, docs/lanes/I3-results.md): cross-slot batched passes. Off (default): every pass runs one slot,
    // exactly as before, and no Chunk.row_slot path is reachable. On: Pipeline::xrows() may run a pass whose rows each
    // belong to a different slot; nothing else changes.
    bool xslot = false;
    // I5 (Stage I5): inside a cross-slot pass, batch the mixer's stateful kernels (GDN conv + delta rule, the DSA
    // rope/qkv/index/select/attention chain, PLE conv) into ONE launch per kernel that indexes each row's own slot
    // state on the device, instead of one call per row. Only read when xslot is on; TRUSS_XSLOT_MIXER=0 keeps the I3
    // per-row path for the A/B.
    bool xslot_mixer = true;
    // I10 (docs/lanes/BRIEF-I10.md, TRUSS_XSLOT_PP2=1): two cross-slot groups ping-pong across the two stages from two
    // threads. It permits Pipeline::xrows(..., pp2 = true), which keeps head() inside the last stage's hold: with two
    // drivers the residual (small_.res) is the one buffer the next group's last-stage pass would rewrite before the
    // first group's head ran. Only read when xslot is on; default off, so every existing path (and golden) is intact.
    bool xslot_pp2 = false;
    // called once the weights are on the device: the owner drops the model file's pages (TRACKER #72)
    std::function<void()> after_upload;
};

void apply_env(Options & o);

}  // namespace truss::engine

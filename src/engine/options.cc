#include "engine/options.h"

#include <cstdlib>
#include <sstream>
#include <string>
#include <type_traits>

namespace truss::engine {

void apply_env(Options & o)
{
    auto f = [](const char * k, auto & v) {
        if (const char * e = std::getenv(k)) v = (std::remove_reference_t<decltype(v)>) std::atof(e);
    };
    runtime::MoeOptions & m = o.moe;
    f("TRUSS_CPU_SHARE", m.cpu_share);
    f("TRUSS_CPU_THREADS", m.cpu_threads);
    f("TRUSS_CPU_DYNAMIC", m.cpu_dynamic);     // Strata's split
    f("TRUSS_CPU_TRELLIS", m.cpu_trellis);     // CPU tier from the pack's own bytes
    f("TRUSS_PCIE_GBPS", m.pcie_gbps);
    f("TRUSS_PCIE_FRAC", m.pcie_frac);         // fixed PCIe share of the misses
    f("TRUSS_ADAPT_EVERY", m.adapt_every);     // adaptive tier
    f("TRUSS_ADAPT_SWAPS", m.adapt_swaps);
    f("TRUSS_ADAPT_MIN", m.adapt_min);
    f("TRUSS_ADAPT_DECAY", m.adapt_decay);
    f("TRUSS_HINT_K", m.hint_k);               // pre-gated prefetch width
    f("TRUSS_HINT_MIN_ROWS", m.hint_min_rows);
    f("TRUSS_HINT_FAR_ONLY", m.hint_far_only); // 1: the hints only start far experts' NVMe reads
    f("TRUSS_TAIL_SKIP", m.tail_skip);         // route tail skip rank (0 off; CPU tier decode only, #192)
    f("TRUSS_SKIP_WEIGHT", m.skip_weight);     // weight-share skip: missed expert under this share of its row's K weights, every row (PolyStrata #34, D10)
    f("TRUSS_ADMIT_IDLE", m.admit_idle);       // admission on the idle link, experts per pass
    f("TRUSS_ADMIT_MIN", m.admit_min);
    f("TRUSS_ADMIT_DECAY", m.admit_decay);
    f("TRUSS_PLAN_ALPHA", m.plan_alpha);       // hot-set ranking: usage / bytes^alpha
    f("TRUSS_SPLIT_ROWS", m.split_rows);       // E7: short prompt chunks split cold experts CPU / PCIe
    f("TRUSS_SPLIT_T", m.split_t);
    f("TRUSS_SPLIT_MS_ROW", m.split_ms_row);
    // the far tier (docs/PLAN-20261024-ds41-nvme-tier.md): TRUSS_FAR = the far set, n_layer x n_expert uint8 (1: read
    // from the NVMe, no host copy; model layers, expert order); unset: no far tier, the engine as before
    if (const char * e = std::getenv("TRUSS_FAR")) m.far_path = e;
    if (const char * e = std::getenv("TRUSS_FAR_CACHE_GB")) m.far_cache_bytes = (size_t) (std::atof(e) * 1e9);
    f("TRUSS_FAR_THREADS", m.far_threads);
    f("TRUSS_FAR_PIECE_KB", m.far_piece_kb);   // far read pieces (0: one reader per expert)
    f("TRUSS_FAR_WAIT_US", m.far_wait_us);     // decode: how long a layer waits for its far reads before skipping
    f("TRUSS_FAR_DROP", m.far_drop);           // 1: never route to the far set (E2's file as E1)
    f("TRUSS_KV_LEND", o.kv_lend);             // E6
    f("TRUSS_PREFILL_ROWS", o.prefill_rows);
    f("TRUSS_PREFILL_INT8", o.int8_prefill);   // 0: fp16 prompt GEMMs
    f("TRUSS_KV_INT8", o.kv_int8);             // Strata's int8 KV
    f("TRUSS_TF_KV8", o.tf_kv8);               // X3.2 S7: TensorFold Row8 kv8 cache
    if (const char * e = std::getenv("TRUSS_TF_KV8_FUSE"); e && !std::atoi(e)) o.tf_kv8_fuse = false;   // S7: legacy-kernel kv8 reader
    if (const char * e = std::getenv("TRUSS_ACT"))   // dense activations: fp16 (W8A16, KL 0.040) or else q8_1 (0.065)
        o.act = std::string(e) == "fp16" ? blocks::Activations::FP16 : blocks::Activations::Q8_1;
    f("TRUSS_LAYER_SPLIT", o.layer_split);             // two devices: layers [0, N) on TRUSS_LAYER_SPLIT_DEVICE
    f("TRUSS_LAYER_SPLIT_DEVICE", o.layer_split_device);
    f("TRUSS_LAYER_SPLIT_FRAC", o.layer_split_frac);
    auto ints = [](const char * k, std::vector<int> & v) {   // "8,14,20"
        if (const char * e = std::getenv(k)) {
            v.clear();
            std::stringstream ss(e);
            for (std::string t; std::getline(ss, t, ',');)
                if (!t.empty()) v.push_back(std::atoi(t.c_str()));
        }
    };
    ints("TRUSS_LAYER_SPLITS", o.layer_splits);
    ints("TRUSS_SPLIT_DEVICES", o.split_devices);
    f("TRUSS_SLOTS", o.slots);                 // sequence slots
    // I3: one decode pass carrying rows of SEVERAL slots (Pipeline::xrows). Default off: every existing path is the
    // ordinary one-slot-per-pass engine, so the golden run is unchanged until someone sets this.
    if (const char * e = std::getenv("TRUSS_XSLOT"); e && std::atoi(e)) o.xslot = true;
    // I5: one batched launch per stateful mixer kernel inside a cross-slot pass; =0 reruns the I3 per-row calls (A/B)
    if (const char * e = std::getenv("TRUSS_XSLOT_MIXER"); e) o.xslot_mixer = std::atoi(e) != 0;
    // I10: permit the two-group ping-pong (xrows(..., pp2): head inside the last stage's hold). Default off.
    if (const char * e = std::getenv("TRUSS_XSLOT_PP2"); e) o.xslot_pp2 = std::atoi(e) != 0;
    // I10b: pp2 puts a second driver thread on the same stage, so two passes are queued on one compute stream at once.
    // The ring copies a stage's driver issues for its next pass can overwrite a ring slot the OTHER group's queued
    // kernels (enqueued earlier, run later) still read, so the copies must wait behind their pass's compute point -
    // exactly the gate I7h added as a debug knob (TRUSS_DOORBELL_SERIAL=4). pp2 turns it on for its own stages.
    if (o.xslot_pp2) m.copy_gate = true;
    if (const char * e = std::getenv("TRUSS_PLE_DIRECT"); e && !std::atoi(e)) o.direct_tables = false;   // A/B
    if (const char * e = std::getenv("TRUSS_RING_GB")) o.ring_bytes_override = (size_t) (std::atof(e) * (1ull << 30));
    // a fixed VRAM budget for the routed experts instead of "all free memory": a test beside another GPU job (#118)
    if (const char * e = std::getenv("TRUSS_EXPERT_GB")) m.expert_budget = (size_t) (std::atof(e) * (1ull << 30));
    // E7 (E6 option c, D8): GiB of the ring kept as a FIFO cache; the rest is refilled with the plan's next cold
    // experts as pinned residents after a prompt. Unset = 0 = off: the ring is FIFO-only, byte-identical to before.
    if (const char * e = std::getenv("TRUSS_PIN_FILL")) m.pin_fill = (size_t) (std::atof(e) * (1ull << 30));
    // the drafter selection: "dflash2" + the block drafter's own GGUF (the benches; the server sets these from config)
    if (const char * e = std::getenv("TRUSS_DRAFTER")) o.drafter = e;
    if (const char * e = std::getenv("TRUSS_DFLASH2")) o.dflash2_path = e;
}

}  // namespace truss::engine

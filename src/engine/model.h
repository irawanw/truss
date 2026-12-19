// What a model family implements (docs/ENGINE.md). Two levels:
//   Family  one per loaded model file: hyperparameters the engine needs, and a StageModel per layer range
//   StageModel  the layers [lb, le) of one stage on one device: its blocks, embed, the layer loop, the head
// plus, optionally, a Drafter (speculative drafts, e.g. Flash-Next's MTP block) living on the last stage.
//
// A family is composition only: it creates blocks (src/blocks/), lists the tensors they read, and calls them in
// order. Slots, verify windows, checkpoints, the layer split, expert residency and the C API are the engine's.
#pragma once
#include "engine/block.h"
#include "formats/gguf.h"
#include "runtime/moe_exec.h"
#include "runtime/moe_kernels.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace truss::engine {

class Stage;

// Image rows of a prompt (ViT output, merge-block order): host f32 [n][cols], rows [row0, row0 + n) of the prompt
// the embed replaces. nh x nw = n is the image's grid in LLM tokens (patch grid / 2).
struct ImageIn {
    const float * embeds = nullptr;
    int row0 = 0, n = 0, cols = 0, nh = 0, nw = 0;
};

// The multimodal rows of a chunk (all default = the text path):
//   img    host f32 [img_n][img_cols], the ViT output, replaces the embed rows [img_row0, img_row0 + img_n)
//   pos3   absolute [3][pos3_stride] mrope positions, row pos3_row0 is this chunk's first row (nullptr: 1-D)
//   rope_delta  added to pos0 for rope only (cache rows and DSA block indices stay linear)
//   flat   1-D images (nh == 1: DS41's spans) of the whole call, rows absolute in the call; flat_row0 = this chunk's
//          first row in the call. A model copies the rows of each image that fall in [flat_row0, flat_row0 + T)
struct ChunkExtra {
    const float * img = nullptr;
    int img_row0 = 0, img_n = 0, img_cols = 0;
    const int * pos3 = nullptr;
    int pos3_stride = 0, pos3_row0 = 0, rope_delta = 0;
    const ImageIn * flat = nullptr;
    int n_flat = 0, flat_row0 = 0;
};

// one chunk of tokens on one stage
struct Chunk {
    const int32_t * tokens = nullptr;          // host
    int pos0 = 0, T = 0;
    int slot = 0;
    bool tentative = false;                    // a verify window (accept() commits)
    bool stream = false;                       // a prompt chunk in stream mode (else fetch-sized)
    const int32_t * next = nullptr;            // lookahead: the next chunk's tokens (prefetch of per-token tables)
    int next_T = 0;
    ChunkExtra x;                              // image rows / 3-D positions (text: defaults)
    // cross-slot batched pass (Options::xslot, I3): row t of this chunk is one step of sequence slot row_slot[t] at
    // position row_pos[t] (device int[T] + host mirrors). Null: every row is `slot` at pos0 + t - every existing path.
    const int * row_slot = nullptr, * row_pos = nullptr;
    const int * row_slot_h = nullptr, * row_pos_h = nullptr;
};
using LayerHook = std::function<void(int layer, const float * res, int T)>;   // parity tests: residual after a layer

class Drafter {
public:
    virtual ~Drafter() = default;
    // after a committed chunk on the last stage (residual rows of the chunk in the stage's res)
    virtual void on_commit(Stage &, const Chunk &) = 0;
    // after accept(n) of a verify window: the n rows' commit may be deferred to the next draft()
    virtual void on_accept(Stage &, int slot, int n, const Window & w) = 0;
    virtual void flush(Stage &, int /*slot*/) {}                     // run a deferred commit now
    virtual void park(Stage &, int /*slot*/) {}                      // the stage switches away from / back to slot
    virtual void unpark(Stage &, int /*slot*/) {}
    // up to n drafts after `next` (the token at position pos) into out; returns how many
    struct Sampling {
        const void * params = nullptr;          // sampling::SampleParams, nullptr: greedy
        uint64_t counter = 0;
        float * q = nullptr;
    };
    // rope_delta: multimodal position offset of the drafts' rope (0 for text: rope position = pos + t)
    virtual int draft(Stage &, int slot, int32_t next, int pos, int n, int32_t * out, const Sampling & s,
                      int rope_delta = 0) = 0;
    // the tree verify's draft side: up to n tree nodes after `next` (the token at position pos), parent-before-child:
    // tok[i] the node's token, par[i] its parent's row (-1 at the root), dep[i] its depth (0 at the root); returns how
    // many nodes were written (the root counts; tok/par/dep need n + 1 entries). The default: the drafter has no tree
    // (0), and the caller drafts a chain with draft().
    virtual int draft_tree(Stage &, int /*slot*/, int32_t /*next*/, int /*pos*/, int /*n*/, int32_t * /*tok*/,
                           int32_t * /*par*/, int32_t * /*dep*/, const Sampling & /*s*/, int /*rope_delta*/ = 0)
    {
        return 0;
    }
    // the model's per-draft confidence p_i (the acceptance probability of draft i, the DeepInfer recipe): the
    // varlen verify schedule uses them. nullptr: no confidence (the fixed-length schedule).
    virtual const float * draft_confidence(int * n) const { *n = 0; return nullptr; }
    virtual Stateful * state() = 0;                                  // its per-slot state (registered with the stage)
};

class StageModel {
public:
    virtual ~StageModel() = default;
    // B1: CUDA-graph decode support. A family whose decode kernels take position-dependent values (pos0, splits)
    // by value describes them here; the engine's GraphStep captures one T=1 step and refreshes the values per
    // call. Empty pos_funcs: graph mode unsupported (the caller runs eager).
    struct GraphInfo {
        struct PosFunc { void * func; int arg, nargs; };   // a kernel taking pos0 by value (arg-th of nargs args)
        std::vector<PosFunc> pos_funcs;
        std::function<int64_t(int pos)> epoch;   // re-capture when epoch(pos) changes (nullptr: capture once)
        // X3.2: around a capture (on = true before it, false after), and the host work before every launch (a
        // per-token table read into a pinned stage the graph copies from); nullptr: none
        std::function<void(int pos, bool on)> capture;
        std::function<void(int slot, int32_t tok)> before;
    };
    virtual GraphInfo graph_info() const { return {}; }
    // tensors to upload (stage.lin().add) and the ones linear's a16 scratch is not sized for; host_rows: a table kept
    // in pinned host memory (an untied embedding), nullptr: none
    virtual void add_tensors(Stage &) = 0;
    virtual const gguf::Tensor * host_rows() const { return nullptr; }
    virtual std::vector<const gguf::Tensor *> no_w16() const { return {}; }
    // the stage's routed-expert layers in store order (a drafter's last), and the expert kernels; empty: dense model
    virtual std::vector<runtime::MoeLayer> moe_layers() const { return {}; }
    virtual runtime::MoeKernels moe_kernels() const { return {}; }
    // peak temporaries of a chunk of T rows. decode: the decode path's (the small scratch: a few rows, the decode
    // only buffers); prompt: the prompt path's (a chunk of rows). They differ: the decode path stacks the grouped
    // output LoRA's rows, the prompt path does not.
    virtual size_t scratch_bytes(int T, bool decode) const = 0;
    virtual int extra_buffers() const { return 0; }   // extra [rows][res_width] buffers per buffer set (a drafter's)
    virtual void build(Stage &) = 0;                  // create the blocks (weights are on the device by now)
    // the stage's expert runtime exists (after build(): its memory plan needs the blocks' state allocated first):
    // create the blocks that run routed experts
    virtual void bind_experts(Stage &) {}
    virtual void embed(Stage &, const Chunk &, float * res) = 0;                      // first stage only
    virtual void layers(Stage &, const Chunk &, float * res, const LayerHook & hook) = 0;   // lb .. le - 1
    virtual void head(Stage &, const float * rows, int n, float * logits, bool draft) = 0;   // last stage only
    virtual Drafter * drafter() { return nullptr; }
    virtual std::vector<Stateful *> states() = 0;     // its blocks' per-slot states, in layer order
    // host-resident per-token tables (Flash-Next's PLE): host ms gathering rows, calls, rows read, and the reader's
    // wait / phase split (added to the arguments; reset zeroes the model's counters)
    virtual void table_stats(double & /*ms*/, long & /*calls*/, long & /*rows*/, bool /*reset*/, double * /*wait_ms*/,
                             double * /*phase_ms*/) {}
};

struct DrafterFiles {          // a speculative drafter's inputs (truss_params.mtp etc.)
    std::string path;
    std::vector<int32_t> vocab;
    float min_p = 0.f;
};

class Family {
public:
    // Optional capture of a mixer's intermediates, for comparing this engine against another one row for row:
    // (layer, stage, device rows, T, width, rows_are_fp16). A bench sets it before the stages are built; families
    // that do not implement it ignore it, and no timed path sets one, so honouring it costs a null check per stage.
    using StageHook = std::function<void(int layer, int stage, const void * rows, int T, int width, bool fp16)>;
    void set_stage_hook(StageHook h) { stage_hook_ = std::move(h); }
    const StageHook & stage_hook() const { return stage_hook_; }

    virtual ~Family() = default;
    virtual int n_layer() const = 0;
    virtual int n_vocab() const = 0;
    virtual int n_expert() const { return 0; }        // routed experts per layer (0: dense)
    virtual int res_width() const = 0;                // floats per residual row
    virtual int max_spec_rows() const { return 8; }   // the widest verify window (8: moe::MAX_ROWS); <= FETCH_ROWS
    // the time of a speculative round verifying `rows` rows, in any unit: the drafts' confidence then picks each
    // round's width (pipeline_slots.cu). 0: every draft is verified
    virtual float round_cost(int /*rows*/) const { return 0.f; }
    virtual int chunk_align() const { return 1; }     // prompt chunks are a multiple of this
    virtual bool has_drafter() const { return false; }
    virtual std::unique_ptr<StageModel> stage(int lb, int le, int n_ctx) const = 0;

private:
    StageHook stage_hook_;
};

// general.architecture -> family (src/model/registry.cc); throws for an unknown architecture
std::unique_ptr<Family> open_family(const gguf::File & f, const DrafterFiles & drafter);

}  // namespace truss::engine

// Routed-expert weights of every MoE layer on one GPU. Three tiers:
//   hot    a static set (usage-ranked, ExpertStore::plan) resident for the whole run;
//   ring   one device region that holds either recently fetched cold experts (decode: a FIFO cache) or, during a
//          prompt chunk, two whole-layer slots (every cold expert of layer l streams into slot l % 2 while layer l - 1
//          computes) plus the chunk's own large buffers (spare(): scratch, MoE workspace, residual);
//   host   every cold expert in pinned host memory, per layer [expert: gate | up | down] in expert order;
//   far    (optional, TRUSS_FAR: docs/PLAN-20261024-ds41-nvme-tier.md) cold experts with NO host copy: read from the
//          mapped pack on the NVMe into a FarCache slot (expert_far.h) when routed or hinted, copied to the ring from
//          there. Prompt chunks never route to them (MoeExec masks their router bias), so the stream slots hold no far
//          expert; decode copies one only once far_ready() holds its slot (fetch() waits for one it was not told of).
//
// Device layout: one arena [hot experts, first half of the layers][ring][hot experts, second half], each expert's
// three projections contiguous. Every ProjView has the ring start as its base and shift 4: meta offsets count 32-byte
// units, so int32 reaches +-64 GiB. Two meta tables per (layer, projection): the stream table (cold experts at their
// fixed place in slot l % 2, built once) and the ring table (cold experts where the FIFO put them, rewritten by
// fetch()). weights(l) returns the table of the current mode.
//
// Protocol (compute = the caller's stream; copies run on the store's own stream):
//   prompt chunk:  begin_stream(compute); prefetch(0), prefetch(1); per layer acquire(l) -> kernel -> release(l) ->
//                  prefetch(l + 2). spare() is valid until the next fetch().
//   decode step / verify window: per layer, routing to the host -> fetch(l, ids, n, compute) -> acquire(l) -> kernel.
// Switching mode waits for all compute queued so far (the ring and the slots share memory), and a switch to stream
// mode drops the ring's contents. Why a ring: on held-out routing a FIFO of recently fetched experts halves the misses
// of a static set of the same size (10,000 slots: 74 -> 38 per token; FIFO = LRU within 3%, TRACKER #57).
#pragma once
#include "formats/trellis_table.h"
#include "kernels/moe/moe_weights.cuh"
#include "runtime/expert_far.h"

#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace truss::runtime {

// gate, up, down of one layer; experts of two matrices: up, nullptr, down (every loop over the three skips a nullptr)
using ExpertLayer = std::array<const formats::ExpertTable *, 3>;

class ExpertStore {
public:
    using HotSet = std::vector<std::vector<uint8_t>>;                 // [layer][expert] = 1: resident

    struct Sizes {
        size_t ring_bytes = 4ull << 30;   // decode FIFO (grown to fit the prompt path)
        size_t stream_extra = 0;          // bytes a prompt chunk borrows after the two slots (spare())
        // plan(): experts ranked by usage / bytes^plan_alpha. 1 = routed mass per byte (the profile's knapsack
        // optimum); 0 = by usage: on real 256K routing it cut LRU-ring misses 234 -> 208/pass and miss bytes
        // 501 -> 388 MB/pass at equal VRAM (the profile's mass on small rarely-routed experts does not show up,
        // and our most-routed experts are the large high-K ones; TRACKER #90)
        double plan_alpha = 0.0;
        // E7 (E6 option c, D8): bytes of the ring kept free for the FIFO; after a prompt the rest (ring - pin_fill)
        // is refilled with the plan's next cold experts as pinned residents (0 = off: the ring is FIFO-only)
        size_t pin_fill = 0;
        // the far tier: [layer][expert] = 1: no host copy, read from the NVMe (null: none). plan() never makes one
        // hot and the stream slots leave them out (a prompt chunk does not route to them).
        const std::vector<std::vector<uint8_t>> * far = nullptr;
        size_t far_cache_bytes = 6ull << 30;   // its pinned slots
        int far_threads = 8;                   // its NVMe reader threads
        size_t far_piece_bytes = 1u << 20;     // a read cut in pieces for all readers (FarCache::Config)
    };
    // ring = max(ring_bytes, 2 x the largest cold layer + stream_extra), 256-aligned
    static size_t ring_size(const std::vector<ExpertLayer> & layers, const HotSet & hot, const Sizes & z);
    static size_t device_bytes(const std::vector<ExpertLayer> & layers, const HotSet & hot, const Sizes & z);

    // The hot set whose device_bytes fit `budget`. With `usage` (routed counts, [layer][expert] flattened): every
    // layer first gets its top `floor` experts by count / bytes^plan_alpha, then greedy in that order over all layers; the
    // floor (steps of 8) with the most hot usage wins, since a layer with few hot experts makes the stream slots
    // large. Without usage: the same count per layer, index order.
    static HotSet plan(const std::vector<ExpertLayer> & layers, size_t budget, const Sizes & z,
                       const std::vector<float> & usage = {});
    // E7: the cold experts in plan()'s order (usage / bytes^alpha, descending; index order without usage), for the
    // ring's after-prompt refill. Hot experts are skipped.
    static std::vector<std::pair<int, int>> fill_order(const std::vector<ExpertLayer> & layers, const HotSet & hot,
                                                       const std::vector<float> & usage = {}, double alpha = 0.0);
    // usage file: n_layer * n_expert little-endian float32, layer-major (flashnext_truss_usage.py writes it)
    static std::vector<float> load_usage(const std::string & path, int n_layer, int n_expert);

    // fill must not list far experts (Sizes::far)
    ExpertStore(const std::vector<ExpertLayer> & layers, const HotSet & hot, const Sizes & z,
                std::vector<std::pair<int, int>> fill = {});
    ~ExpertStore();
    // The cold copy is page-locked by a background thread that start_pinning() starts (the owner calls it after its
    // own CUDA setup); wait_pinned() starts it if needed and blocks until it is done. Copies before that are pageable.
    void start_pinning();
    void wait_pinned();
    ExpertStore(const ExpertStore &) = delete;
    ExpertStore & operator=(const ExpertStore &) = delete;

    moe::Weights weights(int layer) const;                        // meta table of the current mode
    void begin_stream(cudaStream_t compute);                       // prompt chunk starts: stream mode
    // decode starts: ring mode (the ring starts empty over the slots). Called by the thread that enqueues kernels
    // before weights(): with a doorbell driver, fetch() runs on another thread later (TRACKER #61)
    void begin_ring();
    void * spare() const { return spare_; }                        // stream mode: stream_extra bytes after the slots
    void prefetch(int layer);                                      // all cold experts of the layer into slot l % 2
    // E7 (TRACKER #117): only the cold experts ids[0 .. n) (host, repeats allowed) into their places in slot l % 2,
    // after the routing of a short prompt chunk is known; the kernel must not read the others (masked ids). One still
    // in the ring outside the stream area is copied on the device. Returns the bytes copied from the host.
    size_t prefetch_some(int layer, const int * ids, int n);
    // ring mode: make ids[0 .. n) (host) resident, copying the missing ones; true when it queued any copy (ring
    // entries or meta tables), false when every id was already on the device (nothing for the GPU to wait for)
    bool fetch(int layer, const int * ids, int n, cudaStream_t compute);
    // Pre-gated prefetch (after fetch(layer, ...), before acquire): start copying the experts `ids` predicts for
    // layer + 1, behind this layer's copies, so PCIe works while this layer and the next one's attention compute.
    // Never evicts an expert the last fetch() needs (stops instead); wrong guesses only cost bandwidth and ring room.
    // far_only (MoeOptions::hint_far_only): only the far guesses are acted on (their NVMe reads start a layer early;
    // a far expert already in its slot is copied as before), host experts are left to fetch() and the CPU tier.
    void prefetch_hint(int layer, const int * ids, int n, bool far_only = false);
    // Doorbell decode (qwen4exp::Forward): fetch(l, ids, n, nullptr) skips the wait on compute (the doorbell that
    // gave the ids already orders it), and signal(l, flag, seq) queues, behind every copy issued so far, a write of
    // seq to the device word flag, which a spin kernel on the compute stream waits for instead of acquire().
    void signal(int layer, int * flag, int seq);
    // I7h (TRUSS_DOORBELL_SERIAL=1/4): the copy stream waits behind a compute-stream event the CALLER recorded, at
    // a point it knows cannot sit behind the go wait these copies feed - unlike wait_compute() called at fetch()
    // time from the driver thread, which races behind that very wait_plan and would cycle.
    void gate(cudaEvent_t ev);
    void upload(void * dst, const void * src, size_t bytes);         // a small copy (pinned src) on the copy stream
    void acquire(int layer, cudaStream_t compute);                 // compute waits for layer l's copies
    void release(int layer, cudaStream_t compute);                 // compute is done with slot l % 2 (stream mode)
    // TRUSS_STREAM_PROFILE=1: stream-mode measurements, harvested at every mode switch. busy_ms = PCIe transfer
    // time of the layer prefetches; wait_ms = compute-stream time spent waiting at acquire() (exposed stream).
    void stream_stats(double & busy_ms, double & wait_ms, bool reset = false) const;

    size_t device_bytes() const { return device_bytes_; }
    size_t cold_bytes() const { return cold_total_; }                // pinned host bytes, streamed once per chunk
    size_t ring_bytes() const { return ring_; }
    size_t stream_area() const { return (size_t) stream_end_; }   // what a prompt chunk evicts (slots + buffers)
    int layers() const { return (int) layers_.size(); }
    // expert e of layer l is readable by the GPU now: hot, or in the ring (ring mode; a queued copy counts, since the
    // compute that reads it waits for the copy stream)
    bool on_device(int l, int e) const
    {
        const Layer & Y = layers_[l];
        return Y.cold_off[e] < 0 || (Y.ring_at[e] >= 0 && !Y.pend[e]);
    }

    // I7b audit (TRUSS_MOE_AUDIT): this layer's table has changes that are on the copy stream but not yet known to
    // order ahead of the compute side (dirty = not uploaded, up = uploaded unordered) - a gemm reading the table now
    // can see stale offsets
    bool meta_pending(int l) const { return layers_[l].meta_dirty || layers_[l].meta_up; }
    // I7c (TRUSS_MOE_AUDIT=2): do the ring slots this pass's GPU gemm reads hold the routed experts' bytes?
    void audit_checksum(int l, const int * ids, int n, int seq);

    // Strata's adaptive tier (TRACKER #78), between decode passes: copy the cold experts `le` (layer, expert) into the
    // ring (FIFO eviction) on the copy stream, after the compute queued on `compute` so far (no kernel can read a
    // slot being overwritten). Evicted experts stop being on the device at once; admitted ones count only once
    // their copies have landed (poll_admitted). A no-op while the previous batch is in flight.
    void admit(const std::vector<std::pair<int, int>> & le, cudaStream_t compute);
    void poll_admitted();                                          // promote the batch whose copies have landed
    bool admitting() const { return !adm_.empty(); }
    // Admission on the idle link (TRACKER #113), driver thread only. claim(l, e) takes a ring slot for a cold expert
    // without copying it, never evicting an expert the last fetch() needs (its kernel may be running); the expert is
    // not on the device until its copy lands. admit_step() copies the claimed experts in PIECE-byte pieces, one piece
    // in flight at a time and only while no demand copy is in flight, so a demand fetch queues behind at most one
    // piece. A fetch() that needs a claimed expert copies the rest of it at once. The meta table is no longer copied
    // per mutation: ring_put() marks the layer dirty and fetch()/prefetch_hint()/acquire() upload it once, behind all
    // copies queued so far on copy_ and before the event/flag the compute side waits on (TRACKER 129, 1.A).
    // Returns whether admit_step() issued a copy.
    static constexpr size_t PIECE = 1 << 20;
    bool claim(int l, int e);
    bool admit_step();
    size_t admit_backlog() const { return adm_backlog_; }       // claimed bytes not issued yet
    // E7 (E6 option c, D8): after begin_ring() switches back to ring mode, fill the ring's free space (ring -
    // Sizes::pin_fill) with `fill`'s cold experts as pinned residents. pin_step() (driver thread) reserves the top
    // [ring_hi_, ring_) region and queues one claim per expert; admit_step() copies them piecewise like any claim,
    // so a decode step that needs one before it landed fetches it normally and never waits for the fill. Pinned
    // experts leave the device on the next begin_stream(). pin_pending() stays true until every copy has landed.
    bool pin_pending() const { return pin_active_.load(std::memory_order_acquire); }
    void pin_step();
    // E6 (TRACKER #114): device regions lent to the ring (the unused tails of the KV caches). The ring is one virtual
    // offset space: [0, ring_bytes) is its own region, then each segment; an entry never straddles a region and the
    // head skips to the next one as it does at the ring's end. reclaim(j, lo) makes the first lo bytes of segment j
    // unusable again (evicting what lies there) before the owner writes them; lowering lo lends them back. The
    // caller orders its writes after the copy stream (fence()). Driver-thread work (fetch, claim) must be idle.
    int add_segment(uint8_t * ptr, size_t bytes);
    void reclaim(int j, size_t lo);
    void fence(cudaStream_t compute);                           // compute waits for every copy issued so far
    size_t lent_bytes() const;                                  // usable segment bytes now
    std::string admit_debug() const                             // TRUSS_DRIVER_DEBUG watchdog line
    {
        return "claims " + std::to_string(claims_.size()) + " landing " + std::to_string(landing_.size()) +
               " piece_out " + std::to_string(piece_out_) + " demand_out " + std::to_string(demand_out_) +
               " backlog " + std::to_string(adm_backlog_) + " mode " + std::to_string((int) mode_);
    }
    long admit_landed() const { return adm_landed_; }
    long admitted() const { return adm_total_; }
    size_t bytes_of(int l, int e) const { return layers_[l].bytes[e]; }
    // pinned host copy of projection p (gate, up, down) of a cold expert; nullptr for a hot one (it has none). The CPU
    // tier reads the pack's trellis bytes from here (cpu::TrellisExpert): the same bytes PCIe copies.
    const uint8_t * host_part(int l, int e, int p) const
    {
        const Layer & Y = layers_[l];
        return Y.cold_off[e] < 0 ? nullptr : Y.host + Y.cold_off[e] + Y.part[p][e];
    }

    struct Stats {                                                  // ring mode, since construction
        long fetch_calls = 0, experts_asked = 0, misses = 0;   // misses: fetched on demand
        size_t bytes = 0;                                      // demand bytes
        long hinted = 0;                                       // copied by prefetch_hint
        size_t hint_bytes = 0;
        long adapt_copies = 0;                                 // copied by the adaptive tier's admissions
        size_t adapt_bytes = 0;
        size_t admit_bytes = 0;                                // copied by admit_step() / claim flushes
        long admitted_claims = 0;                              // claims fully issued
    };
    const Stats & stats() const { return stats_; }

    // The far tier (driver thread, ring mode). far_ready(): true when the far expert's bytes are in a slot, which it
    // then holds for the next fetch() of the layer (released once that copy has run); else it queues the read as
    // demand and waits until `deadline` at most (a past deadline: no wait). The caller skips an expert it got false
    // for; its read goes on, so a later token finds it.
    bool has_far() const { return far_ != nullptr; }
    bool is_far(int l, int e) const { return !layers_[l].far.empty() && layers_[l].far[e]; }
    bool far_ready(int l, int e, std::chrono::steady_clock::time_point deadline);
    void far_skipped(long n) { far_st_.skipped += n; }
    struct FarStats {
        long routed = 0, ring_hits = 0, ready = 0, waited_ok = 0, skipped = 0, fetch_waits = 0;
        double wait_ms = 0;
    };
    const FarStats & far_stats() const { return far_st_; }
    std::string far_report() const;                               // "" without a far tier
    // the CPU tier's experts (the driver's decision, counted there)
    void add_cpu_experts(long n) { cpu_experts_.fetch_add(n, std::memory_order_relaxed); }
    long cpu_experts() const { return cpu_experts_.load(std::memory_order_relaxed); }
    // The adaptive tier's admissions: how often each admitted expert was routed again before it left the ring
    // (the reuse that pays for its copy). The histogram: [reuses] -> how many experts.
    std::string adapt_reuse_report() const;

private:
    struct Layer {
        size_t cold = 0;                                            // cold bytes, all projections
        const uint8_t * host = nullptr;                             // pinned [cold expert: gate | up | down]
        std::vector<int64_t> cold_off;                              // [expert] byte offset in host / slot, -1: hot
        std::vector<size_t> bytes;                                  // [expert] gate + up + down
        std::array<std::vector<size_t>, 3> part;                    // [p][expert] offset of projection p in the expert
        int32_t * stream_meta[3] = {}, * ring_meta[3] = {};         // device (K, offset in 32-byte units)
        int32_t * ring_meta_host = nullptr;                         // pinned mirror of ring_meta, [3][n_expert][2]
        bool meta_dirty = false;                                    // ring_meta_host changed; uploaded by the next fetch/hint/acquire (1.A)
        bool meta_up = false;                                       // I7b: a meta upload sits on the copy stream since the last
                                                                    // fetch() of this layer reported it - a fetch() that finds this
                                                                    // must report a copy (the compute side reads the table)
        std::vector<int64_t> ring_at;                               // [expert] byte offset in the ring, -1: absent
        std::vector<int8_t> fill;                                   // [expert] I7c audit: how the slot was filled -
                                                                    // 0 claim, 1 hint, 2 adapt, 3 demand fetch, -1 absent
        std::vector<uint8_t> pend;                                  // [expert] admitted, copy not known to have landed
        std::vector<uint8_t> ref;                                   // [expert] ring entry used since it was copied in
        std::vector<uint32_t> adapt_hits;                           // [expert] the adaptive tier's admission: the reuses
        std::vector<uint8_t> adapt_set;                             // [expert] the adaptive tier admitted it
        const half * suh[3] = {}, * svh[3] = {};
        int n_expert = 0;
        std::vector<uint8_t> far;                                   // [expert] far (no host copy); empty: none
        std::vector<const uint8_t *> far_ptr;                       // [expert] its held FarCache slot, until copied
    };
    struct RingEntry {
        int layer, expert;
        int64_t off;
    };
    enum class Mode { STREAM, RING };

    void wait_compute(cudaStream_t compute);                        // copy stream waits for all compute queued so far
    struct Segment {
        uint8_t * ptr;
        int64_t vbase, size, lo;                                // virtual start, bytes, unusable front bytes
    };
    std::vector<Segment> segs_;
    int64_t stream_end_ = 0;                                    // a prompt chunk's slots + buffers: [0, stream_end_)
    int64_t vend_ = 0;                                          // end of the virtual space (ring_ without segments)
    uint8_t * real(int64_t v) const;                            // device address of virtual offset v
    // the usable region holding v: [*b, *e); false when v lies in no usable region
    bool region(int64_t v, int64_t * b, int64_t * e) const;
    int64_t next_region(int64_t v, int64_t need) const;         // start of the next usable region after v's with room
    void drop(const RingEntry & r);                             // forget an evicted entry
    // hint: refuse (false) to evict a protected expert; copy false: claim the slot only (claim())
    // adapt: the adaptive tier's admission (its own counter: the demand fetches are the misses)
    bool ring_put(int layer, int expert, bool hint = false, bool copy = true, bool adapt = false);
    struct Claim {
        int layer, expert;
        int64_t off;
        size_t done;                                            // bytes issued
    };
    std::deque<Claim> claims_;                                  // claim() order
    std::vector<std::pair<cudaEvent_t, std::vector<std::pair<int, int64_t>>>> landing_;   // last-piece event, claims
    cudaEvent_t piece_ev_ = nullptr, demand_ev_ = nullptr, fence_ev_ = nullptr;
    static constexpr int LANDING_EVENTS = 256;
    bool piece_out_ = false, demand_out_ = false;
    std::vector<cudaEvent_t> ev_pool_;
    size_t adm_backlog_ = 0;
    // admit_step() (driver thread, idle loops) against begin_stream() / begin_ring() (the thread that enqueues): a
    // prompt chunk must not start while a piece is being issued into what becomes its stream slots
    std::mutex adm_mu_;
    long adm_landed_ = 0;
    void claim_issue(Claim & c, size_t upto);                   // copy c's bytes [done, upto)
    void claim_flush(int layer, int expert);                    // fetch(): the rest of a claimed expert now
    std::vector<int> protect_;                                  // layer, experts the last fetch() needs
    // [layer] experts prefetch_hint() queued since that layer's last fetch(): their copies may still be in flight, so
    // a fetch() that needs one reports a copy (the GPU must wait for the copy stream)
    std::vector<std::vector<int>> hinted_;
    std::vector<std::pair<int, int>> adm_;                      // the admit() batch in flight
    cudaEvent_t adm_ev_ = nullptr;
    long adm_total_ = 0;
    int protect_layer_ = -1;

    std::map<uint32_t, long> adapt_reuse_;                // the adaptive tier's admissions: reuses -> experts
    bool adapt_reuse_on_ = false;                         // TRUSS_ADAPT_REUSE: the reuse histogram (off: it costs a
                                                        // counter per routed expert)
    std::atomic<long> cpu_experts_{ 0 };                   // the CPU tier's experts (the driver's decision)
    std::vector<Layer> layers_;
    std::unique_ptr<FarCache> far_;
    FarStats far_st_;
    const uint8_t * far_src(int l, int e);                      // a far expert's held slot (fetch(): waits for one)
    void init_far(const std::vector<ExpertLayer> & layers, const Sizes & z);   // constructor: slots + FarCache
    // A far slot is released once the copy that reads it has run: far_copied() records an event behind that copy and
    // far_poll_release() (driver thread: far_ready(), far_src()'s wait) releases the slots whose events have passed.
    // Not cudaLaunchHostFunc, and no cudaEventCreate after load: both take a context-wide driver write lock, and a
    // blocking device-to-host copy on the thread that enqueues (the caller reading logits) holds that lock while the
    // GPU waits for this very fetch (E2 bench hung 10-25 01:52 and 02:06, TRACKER 281). The events are made in
    // init_far(); with all of them in flight the newest hold takes the expert and its event is recorded again.
    struct FarHold {
        cudaEvent_t ev;
        std::vector<std::pair<int, int>> le;                    // (layer, expert) released when ev has passed
    };
    static constexpr int FAR_EVENTS = 512;
    std::deque<FarHold> far_held_;                              // copy order = event order
    std::vector<cudaEvent_t> far_ev_pool_;
    void far_copied(int l, int e);                              // release its slot behind the copy just queued
    void far_poll_release();
    uint8_t * base_ = nullptr;                                     // ring start
    size_t ring_ = 0, slot_ = 0;
    void * spare_ = nullptr;
    int64_t head_ = 0;                                             // next free ring byte (FIFO)
    std::deque<RingEntry> fifo_;
    Mode mode_ = Mode::RING;
    // E7 pinned refill (E6 option c, D8): fill_[]'s cold experts land at the top of the ring, [ring_hi_, ring_), and
    // the FIFO's own region shrinks to [0, ring_hi_); ring_put() can never evict a pinned expert.
    std::vector<std::pair<int, int>> fill_;                     // the plan's cold experts, in order
    std::vector<RingEntry> pins_;                               // the pinned residents
    size_t fill_pos_ = 0, pin_bytes_ = 0, pin_budget_ = 0;
    std::atomic<bool> pin_active_{ false };                     // armed by begin_ring(); cleared when every copy landed
    bool pin_queued_ = false;                                   // pin_step() queued every claim the budget allows
    int64_t ring_hi_ = 0;                                       // top of the FIFO's region (== ring_ when nothing pinned)
    std::chrono::steady_clock::time_point pin_t0_;
    void pin_report(const char * tag);                          // E7: one line when the refill lands (or a prompt supersedes it)
    std::vector<void *> device_, pinned_;
    uint8_t * host_region_ = nullptr;                              // every layer's cold copy: anonymous, registered
    size_t host_region_bytes_ = 0;
    bool kept_ = false;                                            // host_region_ maps the keeper's copy (cold_keep.h)
    std::unique_ptr<std::atomic<uint8_t>[]> reg_ok_;               // [layer] its cold copy is page-locked
    std::thread reg_thread_;                                       // page-locks the cold copy after the constructor
    std::atomic<bool> reg_stop_{ false };
    // TRUSS_STREAM_PROFILE=1: per-chunk stream measurements. Events are created in the ctor only when enabled.
    bool stream_prof_ = false;
    std::vector<cudaEvent_t> prof_pool_;                          // timing events, taken in order, all returned at harvest
    size_t prof_used_ = 0;
    std::vector<std::pair<cudaEvent_t, cudaEvent_t>> busy_ev_, wait_ev_;
    mutable double prof_busy_ms_ = 0, prof_wait_ms_ = 0;
    cudaEvent_t prof_take() { return prof_pool_[prof_used_++]; }
    void prof_harvest();                                           // syncs the open pairs (chunk boundary only)
    cudaStream_t copy_ = nullptr;
    cudaEvent_t copied_[2] = {}, released_[2] = {}, compute_mark_ = nullptr;
    bool released_recorded_[2] = {};
    size_t device_bytes_ = 0, cold_total_ = 0;
    Stats stats_;
    // pinned ring of the words signal() copies: a queued copy reads its source when it runs, so each call gets its
    // own word (the copy stream never lags SIGNAL_RING calls behind)
    static constexpr int SIGNAL_RING = 1024;
    int * signal_src_ = nullptr;
    int signal_next_ = 0;
};

}  // namespace truss::runtime

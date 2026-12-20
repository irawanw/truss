// MoeExec: construction, the per-call dispatch, the stream path and the between-pass policies. The doorbell driver
// is in moe_driver.cu, the fetch / doorbell / split paths in moe_paths.cu, the CPU tier loaders in cpu_tier.cc.
#include "runtime/moe_exec_state.h"

#include "engine/limits.h"
#include "kernels/dense/q8_gemm.cuh"
#include "kernels/ffn/ffn_ops.cuh"
#include "runtime/doorbell.cuh"

#include <immintrin.h>

#include <algorithm>
#include <tuple>

namespace truss::runtime {

using engine::require;

MoeExec::MoeExec(engine::Gpu & g, const MoeKernels & k, std::vector<MoeLayer> layers, int n_expert, int topk,
                 const std::vector<float> & usage, size_t stream_extra, const MoeOptions & o, int max_rows,
                 std::shared_ptr<cpu::ExpertPool> pool, std::shared_ptr<std::mutex> pool_mu, engine::Profile * prof)
    : g_(g), k_(k), layers_(std::move(layers)), E_(n_expert), K_(topk), o_(o), prof_(prof)
{
    require(k_.topk == K_, "expert kernels' top-k differs from the model's");
    const char * sv = std::getenv("TRUSS_DOORBELL_SERIAL");   // I7h debug knob (docs/lanes/BRIEF-I7h.md)
    if (sv) {
        const int s = std::atoi(sv);
        serial_go_ = s == 1 || s == 2;
        serial_gate_ = s == 1 || s == 4;
    }
    // I10b: pp2 forces the gate (Options::xslot_pp2 -> MoeOptions::copy_gate). Set here, before setup_doorbells()
    // starts the driver thread, so the driver never reads a half-written flag. serial_go_ stays as the env left it:
    // the gate alone closes the ring window, and go would cost the wait_plan overlap.
    if (o.copy_gate && !serial_gate_) {
        serial_gate_ = true;
        std::fprintf(stderr, "moe: the copy gate is on (pp2): this stage's ring copies wait behind its own pass\n");
    }
    (void) max_rows;
    window_ws_ = g_.alloc<unsigned char>(k_.window_ws());
    route_arrive_ = g_.alloc<unsigned>(1);   // B2: the fused lone-router kernel's self-resetting CTA counter (zeroed)
    k_.window_init(window_ws_, g_.s);
    const auto side_env_on = [](const char * n) { const char * e = std::getenv(n); return e && std::atoi(e); };
    if (side_env_on("TRUSS_SHARED_SIDE") || side_env_on("TRUSS_TF_DEC_STREAMS")) {   // X3.2: before any capture
        TRUSS_CUDA(cudaStreamCreateWithFlags(&side_, cudaStreamNonBlocking));
        TRUSS_CUDA(cudaEventCreateWithFlags(&side_fork_, cudaEventDisableTiming));
        TRUSS_CUDA(cudaEventCreateWithFlags(&side_join_, cudaEventDisableTiming));
        dense::reserve_split_ws(side_);
    }
    TRUSS_CUDA(cudaMallocHost(&ids_host_, sizeof(int) * 2 * std::max(engine::FETCH_ROWS, o_.split_rows) * K_));
    std::vector<ExpertLayer> tables;
    for (const MoeLayer & L : layers_) tables.push_back(L.tables);
    size_t budget = o_.expert_budget;
    if (!budget) {
        size_t free_b, total_b;
        TRUSS_CUDA(cudaMemGetInfo(&free_b, &total_b));
        size_t MARGIN = 768ull << 20;   // cuBLAS workspaces, the CUDA context's growth
        if (const char * e = std::getenv("TRUSS_VRAM_MARGIN_MB"); e && std::atoi(e) > 0)   // X3.2 opt-in
            MARGIN = (size_t) std::atoi(e) << 20;
        require(free_b > MARGIN, "no device memory left for the routed experts");
        budget = (size_t) ((double) (free_b - MARGIN) * std::min(1.0, std::max(0.05, o_.budget_frac)));
        const double gb = 1073741824.0;
        std::fprintf(stderr, "VRAM: %.2f GiB total, %.2f GiB in use before the experts; routed experts get %.2f GiB "
                             "(margin %.2f)\n", total_b / gb, (total_b - free_b) / gb, budget / gb, MARGIN / gb);
    }
    load_far();
    ExpertStore::Sizes z;
    if (!far_.empty()) {
        z.far = &far_;
        z.far_cache_bytes = o_.far_drop ? 0 : (size_t) (o_.far_cache_bytes * far_share_);   // drop: no slots
        z.far_threads = o_.far_threads;
        z.far_piece_bytes = (size_t) o_.far_piece_kb << 10;
    }
    z.ring_bytes = o_.ring_bytes;
    z.plan_alpha = o_.plan_alpha;
    z.stream_extra = stream_extra;
    z.pin_fill = o_.doorbell ? o_.pin_fill : 0;   // E7: the refill runs on the driver, which owns the ring in doorbell mode
    const ExpertStore::HotSet hot = ExpertStore::plan(tables, budget, z, usage);
    for (const auto & h : hot) n_hot_ += (int) std::count(h.begin(), h.end(), 1);
    engine::load_mark("expert plan");
    std::vector<std::pair<int, int>> fill;
    if (z.pin_fill) fill = ExpertStore::fill_order(tables, hot, usage, z.plan_alpha);
    if (!far_.empty())   // the refill copies from the host copy, which far experts are not in
        fill.erase(std::remove_if(fill.begin(), fill.end(), [&](const auto & x) { return far_[x.first][x.second] != 0; }),
                   fill.end());
    store_ = std::make_unique<ExpertStore>(tables, hot, z, std::move(fill));
    engine::load_mark("expert store (hot upload + cold copy; page-locking continues in the background)");
    if (!o_.cpu_dir.empty()) load_cpu_tier(hot, usage);
    else if (o_.cpu_trellis) load_cpu_tier_trellis(hot, usage);
    if (cpu_tier_) {
        if (pool) cpu_tier_->pool = pool;
        else cpu_tier_->pool = std::make_shared<cpu::ExpertPool>(o_.cpu_threads, k_.d_model, k_.d_ff, k_.swiglu_limit,
                                                                  k_.relu_clamp);
        cpu_tier_->pool_mu = pool_mu;
    }
    engine::load_mark("CPU tier");
    all_resident_ = n_hot_ == n_store() * E_ && !cpu_tier_;
    cpu_dynamic_ = o_.cpu_dynamic && cpu_tier_ && o_.doorbell;
    pcie_ms_byte_ = 1.0 / (o_.pcie_gbps * 1e6);
    if (o_.adapt_every > 0) route_usage_.assign((size_t) n_store() * E_, 0.f);
    admit_idle_ = cpu_tier_ && o_.doorbell ? o_.admit_idle : 0;
    if (admit_idle_ > 0) admit_u_.assign((size_t) n_store() * E_, 0.f);
    if (cpu_tier_ && o_.last_stage) aux_ = cpu::plan_aux(cpu_tier_->pool->worker_cpus());   // a split: the last stage places
    if (const char * rt = o_.last_stage ? std::getenv("TRUSS_ROUTE_TRACE") : nullptr) {   // one stage writes it
        route_trace_ = std::fopen(rt, "wb");
        require(route_trace_ != nullptr, std::string("cannot write ") + rt);
        const int32_t hdr[3] = { n_store(), E_, K_ };
        std::fwrite(hdr, 4, 3, route_trace_);
        for (int l = 0; l < n_store(); ++l)
            for (int e = 0; e < E_; ++e) {
                const int32_t b = (int32_t) store_->bytes_of(l, e);
                const uint8_t h = store_->host_part(l, e, 0) == nullptr;
                std::fwrite(&b, 4, 1, route_trace_), std::fwrite(&h, 1, 1, route_trace_);
            }
    }
    setup_doorbells();
}

MoeExec::~MoeExec()
{
    if (g_.device >= 0) cudaSetDevice(g_.device);
    if (side_) cudaStreamSynchronize(side_), cudaStreamDestroy(side_);
    if (side_fork_) cudaEventDestroy(side_fork_);
    if (side_join_) cudaEventDestroy(side_join_);
    if (route_trace_) std::fclose(route_trace_);
    if (store_ && store_->has_far()) std::fprintf(stderr, "%s\n", store_->far_report().c_str());
    if (driver_.joinable()) {
        {
            std::lock_guard<std::mutex> l(dq_mu_);
            driver_stop_ = true;
        }
        dq_cv_.notify_all();
        driver_.join();
        if (watchdog_.joinable()) watchdog_.join();
    }
    if (prof_ && prof_->on())   // where the two threads that matter ran: the caller launches, the driver plans and copies
        std::fprintf(stderr, "threads: caller %ld, driver %ld on cpu %d; aux %s\n", (long) caller_tid_,
                     (long) driver_tid_.load(), drv_cpu_.load(), aux_.on ? aux_.text.c_str() : "off");
    for (Bell & b : bells_)
        for (void * p : { (void *) b.ids, (void *) b.pred, (void *) b.mids, (void *) b.w, (void *) b.x, (void *) b.y,
                          (void *) b.doorbell, (void *) b.cpu_done, (void *) b.plan, (void *) b.need_copy })
            if (p) cudaFreeHost(p);
    if (ids_host_) cudaFreeHost(ids_host_);
    for (uint8_t * p : far_dev_) cudaFree(p);
    for (auto & a : far_bias_) for (float * p : a) if (p) cudaFree(p);
    if (cpu_tier_)
        for (void * p : { (void *) cpu_tier_->x, (void *) cpu_tier_->w, (void *) cpu_tier_->y, (void *) cpu_tier_->ids })
            if (p) cudaFreeHost(p);
}

void MoeExec::start_pinning()
{
    store_->start_pinning();   // last: it holds the driver lock for ~3 s
    if (!aux_.text.empty()) std::fprintf(stderr, "%s\n", aux_.text.c_str());
    if (aux_.on) {   // after start_pinning: its thread moves too
        while (!driver_tid_.load()) std::this_thread::yield();
        place_threads();
    }
}

// TRUSS_AUX_CPUS: the caller (this thread, which launches the passes) on its own CPU, every thread but the workers,
// the driver and the caller on the aux set (Strata's --aux-cpus). At start, at each prompt chunk, when another thread
// starts calling and every 512 passes: the server's threads and CUDA's come and go.
void MoeExec::place_threads()
{
    const pid_t me = cpu::this_tid();
    if (me != caller_tid_ && aux_.caller_cpu >= 0) cpu::pin_self(aux_.caller_cpu);
    caller_tid_ = me;
    std::vector<pid_t> keep = cpu_tier_->pool->worker_tids();
    keep.push_back(driver_tid_.load());
    if (aux_.caller_cpu >= 0) keep.push_back(me);
    const int n = cpu::sweep_aux(aux_, keep);
    if (!aux_placed_) std::fprintf(stderr, "TRUSS_AUX_CPUS: %d threads moved to the aux set\n", n);
    aux_placed_ = true;
}

void MoeExec::after_chunk_aux(bool stream)
{
    if (aux_.on && (stream || cpu::this_tid() != caller_tid_ || ++aux_passes_ % 512 == 0)) place_threads();
}

void MoeExec::run(const Call & c)
{
    const int T = c.T, l = c.sl;
    const bool hint = c.pred_logits != nullptr;   // the block asked wants_hint() and computed them
    // all resident (a model that fits the card, e.g. LFM2.5-24B on 24 GB): nothing to copy or plan, the window kernel
    // runs straight after the routing (no publish / plan wait / hint: -0.4 ms per LFM decode step, TRACKER #165)
    const bool resident = !c.stream && all_resident_ && T <= moe::MAX_ROWS;
    const bool door = !resident && !c.stream && o_.doorbell && T <= cpu::MAX_ROWS;   // no host sync: the driver serves this FFN
    const bool cpu_on = cpu_tier_ && layers_[l].cpu_ok;
    static const bool route_publish = [] { const char * e = std::getenv("TRUSS_ROUTE_PUBLISH"); return e && std::atoi(e); }();
    const bool fused = door && route_publish && c.fused_route_ok && !(o_.far_drop && !far_.empty());   // it has no mask
    // a prompt chunk with a far tier (every call with far_drop): the far experts' bias is masked, so the router picks
    // the next experts instead
    const bool far_chunk = (c.stream || o_.far_drop) && !far_.empty() && !far_[l].empty();
    const float * bias = far_chunk ? far_masked_bias(l, c.bias) : c.bias;
    // S10c (TRUSS_TF_DEC_STREAMS=1): FITQ fork points moved before the router -- the producer-early fork
    // (cuda_batch_blocks.zig:271-272, joined :317) over the shared-expert fork (cuda_batch_side.zig:156-159,
    // cuda_moe_native.zig:52/68-69): the shared expert's input (c.x) and gate (computed with the router
    // projection in moe.cu) are ready before route_softmax, so it runs on the side stream beside the router
    // and the window kernel; the join is waited after the window, as in the default TRUSS_SHARED_SIDE path.
    static const int dec_streams = [] { const char * e = std::getenv("TRUSS_TF_DEC_STREAMS"); return e ? std::atoi(e) : 0; }();
    static const int shared_side_pre = [] { const char * e = std::getenv("TRUSS_SHARED_SIDE"); return e ? std::atoi(e) : 0; }();
    const bool early_fork = dec_streams && resident && shared_side_pre && side_ && c.shared && T == 1 && !fused &&
                            !c.pre_routed && !far_chunk && c.n_vl == 0 && !(layers_[l].profiled && prof_ && prof_->on());
    if (early_fork) {
        TRUSS_CUDA(cudaEventRecord(side_fork_, g_.s));
        TRUSS_CUDA(cudaStreamWaitEvent(side_, side_fork_, 0));
        const cudaStream_t main = g_.s;
        g_.s = side_;
        try {
            c.shared();
        } catch (...) {
            g_.s = main;
            throw;
        }
        g_.s = main;
        TRUSS_CUDA(cudaEventRecord(side_join_, side_));
    }
    if (!fused && !c.pre_routed) c.route(c.logits, bias, T, E_, K_, c.ids, c.wts, g_.s);   // fused launches do it
    if (far_chunk && (c.pre_routed || !bias)) mask_far_ids(c.ids, T * K_, far_dev_[l], g_.s);   // no bias to mask
    if (c.n_vl > 0) {   // image rows: the same rule over their rows with the image bias
        require(!fused && !c.pre_routed && c.bias_vl, "MoeExec: image rows need the plain route with bias_vl");
        const float * bv = far_chunk ? far_masked_bias(l, c.bias_vl) : c.bias_vl;
        for (int i = 0; i < c.n_vl; ++i) {
            const int a = c.vl[2 * i], b = c.vl[2 * i + 1];
            require(0 <= a && a < b && b <= T, "MoeExec: image rows out of the call's rows");
            c.route(c.logits + (size_t) a * E_, bv, b - a, E_, K_, c.ids + (size_t) a * K_, c.wts + (size_t) a * K_, g_.s);
        }
    }
    if (route_counts_) ffn::count(c.ids, T * K_, route_counts_ + (size_t) l * E_, g_.s);
    bool shared_done = early_fork;
    auto shared = [&] {
        if (c.shared) c.shared();
        shared_done = true;
    };
    const int ml = layers_[l].model_layer;
    engine::Profile * const pf = layers_[l].profiled ? prof_ : nullptr;
    // (window-kernel-first launch order measured the same: 131.2 vs 131.0 tok/s, 12-10)
    static const int shared_side = [] { const char * e = std::getenv("TRUSS_SHARED_SIDE"); return e ? std::atoi(e) : 0; }();
    if (early_fork) {   // S10c: window on main beside the already-forked shared expert; join waited after it
        k_.window(store_->weights(l), c.x, c.ids, c.wts, T, c.routed, window_ws_, g_.s);
        TRUSS_CUDA(cudaStreamWaitEvent(g_.s, side_join_, 0));
        shared_done = true;
    } else if (resident && shared_side && side_ && c.shared && T == 1 && !(pf && pf->on())) {   // X3.2: fork / join around the window
        TRUSS_CUDA(cudaEventRecord(side_fork_, g_.s));
        TRUSS_CUDA(cudaStreamWaitEvent(side_, side_fork_, 0));
        const cudaStream_t main = g_.s;
        g_.s = side_;   // the shared expert's launches (Linear and the ffn ops read g.s per call) go to the side stream
        try {
            c.shared();
        } catch (...) {
            g_.s = main;
            throw;
        }
        g_.s = main;
        TRUSS_CUDA(cudaEventRecord(side_join_, side_));
        k_.window(store_->weights(l), c.x, c.ids, c.wts, T, c.routed, window_ws_, g_.s);   // no scratch alloc here
        TRUSS_CUDA(cudaStreamWaitEvent(g_.s, side_join_, 0));
        shared_done = true;
    } else if (resident) {
        k_.window(store_->weights(l), c.x, c.ids, c.wts, T, c.routed, window_ws_, g_.s);
    } else if (door) {
        run_doorbell(c, cpu_on, fused, hint);
        shared_done = true;   // run_doorbell ran it between the publish and the plan wait
    } else if (!c.stream) {
        run_fetch(c, hint);
    } else if (split_chunk_) {
        run_split(c);
    } else {   // whole layers stream ahead (prefetch(l + 2) while this layer computes)
        store_->acquire(l, g_.s);
        // the prefill in row pieces: the workspace (the per-pair activations) is a piece, not the chunk, so the
        // prompt path's buffers do not scale with the chunk's rows (TRACKER #201). The pieces are exact: the prefill
        // kernels' arithmetic is per (expert, row) and the routing order inside a piece is the same.
        for (int r0 = 0; r0 < T; r0 += c.moe_rows) {
            const int rb = std::min(c.moe_rows, T - r0);
            k_.prefill(store_->weights(l), c.x + (size_t) r0 * k_.d_model, c.ids + (size_t) r0 * K_,
                       c.wts + (size_t) r0 * K_, rb, c.routed + (size_t) r0 * k_.d_model, c.moe_ws, c.moe_rows, g_.s);
        }
        store_->release(l, g_.s);
        if (l + 2 < n_store()) store_->prefetch(l + 2);   // a drafter's layer streams after the last layer
    }
    if (pf) pf->record(ml, 4, g_.s);   // shared expert (the doorbell path ran it before its wait) + the CPU join
    if (!shared_done) shared();
    if (pf) pf->record(ml, 5, g_.s);   // the CPU tier's join (its spin is the section)
    if (cpu_rows_ < 0) {   // doorbell path: wait for the CPU tier's rows (mapped) and add them
        // I7: ONE kernel for the flag and the reads - the old spin_until + add_mapped pair let the reader hit stale
        // L2 lines of the reused b.y (host writes are only acquired by a system-scope fence in the READING kernel).
        runtime::spin_add_mapped(c.routed, bells_[l].y, -cpu_rows_ * k_.d_model, bells_[l].cpu_done, bells_[l].seq,
                                 g_.s);
        cpu_rows_ = 0;
    }
    // recorded on every path: elapsed time between a recorded and a never-recorded event reads garbage
    if (pf) pf->record(ml, 11, g_.s), pf->record(ml, 12, g_.s);
    if (cpu_rows_) {   // the CPU experts' sum joins the routed output
        float * yc = g_.sc->alloc((size_t) cpu_rows_ * k_.d_model);
        cpu_tier_->pool->wait();
        TRUSS_CUDA(cudaMemcpyAsync(yc, cpu_tier_->y, sizeof(float) * cpu_rows_ * k_.d_model, cudaMemcpyHostToDevice, g_.s));
        ffn::add(c.routed, yc, cpu_rows_ * k_.d_model, g_.s);
        cpu_rows_ = 0;
    }
    if (pool_lock_.owns_lock()) pool_lock_.unlock();
}

void MoeExec::lock_pool()
{
    if (cpu_tier_->pool_mu && !pool_lock_.owns_lock()) pool_lock_ = std::unique_lock<std::mutex>(*cpu_tier_->pool_mu);
}

// Strata's adapt() (generate.cpp): the most-routed missing experts (decayed count >= adapt_min) of every store layer,
// at most adapt_swaps, into the ring; then counts x adapt_decay. The driver must be idle: it writes route_usage and
// plans from the ring that admit() changes. A caller that does not sync between passes (ds41_kl queues a whole
// sequence's decode steps) would race it, so wait for every queued FFN first; after a synced pass this returns at once.
void MoeExec::adapt_tick()
{
    if (o_.adapt_every <= 0 || ++decode_passes_ % o_.adapt_every != 0) return;
    drain_jobs();
    store_->poll_admitted();
    if (store_->admitting()) return;   // the previous batch is still being copied
    std::vector<std::tuple<float, int, int>> cand;
    for (int l = 0; l < n_store(); ++l)
        for (int e = 0; e < E_; ++e) {
            const float u = route_usage_[(size_t) l * E_ + e];
            if (u >= o_.adapt_min && !store_->on_device(l, e)) cand.emplace_back(u, l, e);
        }
    const size_t n = std::min(cand.size(), (size_t) o_.adapt_swaps);
    std::partial_sort(cand.begin(), cand.begin() + (ptrdiff_t) n, cand.end(),
                      [](const auto & a, const auto & b) { return std::get<0>(a) > std::get<0>(b); });
    std::vector<std::pair<int, int>> le;
    for (size_t i = 0; i < n; ++i) le.push_back({ std::get<1>(cand[i]), std::get<2>(cand[i]) });
    store_->admit(le, g_.s);
    for (float & u : route_usage_) u *= o_.adapt_decay;
}

bool MoeExec::set_option(const std::string & name, double v)
{
    drain_jobs();   // the driver reads skip_weight / tail_skip / pcie_frac / hint_k while it plans
    if (name == "skip_weight") o_.skip_weight = (float) v;
    else if (name == "tail_skip") o_.tail_skip = (int) v;
    else if (name == "pcie_frac") o_.pcie_frac = (float) v;
    else if (name == "hint_k") o_.hint_k = (int) v;
    // I7c addendum: the A/B knobs must be switchable between arms in ONE load. serve() reads cpu_dynamic_ and
    // admit_idle_ per pass (the drain above holds off the driver), so these are live like pcie_frac/hint_k.
    else if (name == "cpu_dynamic") cpu_dynamic_ = ((int) v != 0) && cpu_tier_ && o_.doorbell;
    else if (name == "admit_idle") {
        admit_idle_ = ((int) v) > 0 && cpu_tier_ && o_.doorbell ? (int) v : 0;
        if (admit_idle_ > 0 && admit_u_.empty()) admit_u_.assign((size_t) n_store() * E_, 0.f);
    }
    else if (name == "hint_min_rows") o_.hint_min_rows = (int) v;
    else if (name == "hint_far_only") o_.hint_far_only = v != 0;
    else if (name == "adapt_every") {
        o_.adapt_every = (int) v;
        if (o_.adapt_every > 0 && route_usage_.empty()) route_usage_.assign((size_t) n_store() * E_, 0.f);
    }
    else if (name == "adapt_swaps") o_.adapt_swaps = (int) v;
    else if (name == "adapt_min") o_.adapt_min = (float) v;
    else if (name == "adapt_decay") o_.adapt_decay = (float) v;
    else return false;
    return true;
}

// Wait until the driver has finished every queued decode FFN. begin_stream() switches the store's mode on the host at
// once, while a decode job queued just before may not have been served yet: its fetch() then threw "outside ring
// mode" (the served hangs of 2026-10-12). The GPU reaches the doorbells on its own, so this wait ends.
void MoeExec::drain_jobs()
{
    while (jobs_done_.load(std::memory_order_acquire) < jobs_pushed_.load(std::memory_order_acquire)) _mm_pause();
}

void MoeExec::check_driver()
{
    if (driver_error_) {
        std::exception_ptr e = driver_error_;
        driver_error_ = nullptr;
        std::rethrow_exception(e);
    }
}

void MoeExec::sequence_reset()
{
    if (route_trace_) {   // the driver is idle between passes; the marker separates sequences
        const int32_t h[2] = { -1, 0 };
        std::fwrite(h, 4, 2, route_trace_);
    }
}

void MoeExec::profile_routes(bool on)
{
    if (on && !route_counts_) route_counts_ = g_.alloc<float>((size_t) n_store() * E_);   // zeroed
    if (!on && route_counts_) {
        g_.sync();
        g_.free(route_counts_);
        route_counts_ = nullptr;
    }
}

std::vector<float> MoeExec::route_counts()
{
    std::vector<float> out((size_t) n_store() * E_, 0.f);
    if (route_counts_) {
        g_.sync();
        TRUSS_CUDA(cudaMemcpy(out.data(), route_counts_, out.size() * 4, cudaMemcpyDeviceToHost));
    }
    return out;
}

cpu::ExpertPool * MoeExec::pool() const { return cpu_tier_ ? cpu_tier_->pool.get() : nullptr; }
std::shared_ptr<cpu::ExpertPool> MoeExec::shared_pool() const { return cpu_tier_ ? cpu_tier_->pool : nullptr; }

void MoeExec::driver_ms(double out[3], long & n, bool reset)
{
    for (int i = 0; i < 3; ++i) out[i] = drv_ms_[i];
    n = drv_n_;
    if (reset) {
        for (double & v : drv_ms_) v = 0;
        drv_n_ = 0;
    }
}

void MoeExec::dyn_stats(long & cpu, long & pcie, double & ms_expert, double & ms_call) const
{
    cpu = dyn_cpu_, pcie = dyn_pcie_, ms_expert = cpu_ms_expert_, ms_call = cpu_ms_call_;
}

void MoeExec::split_stats(long long out[3]) const
{
    out[0] = split_host_bytes_, out[1] = split_cpu_experts_, out[2] = split_gpu_experts_;
}

void MoeExec::lend(void * base, size_t bytes, size_t row_bytes)
{
    const int j = store_->add_segment(static_cast<uint8_t *>(base), bytes);
    if (j >= 0) kv_seg_.push_back({ j, row_bytes });
}

// E6: positions [0, upto) (and one 4,096 step ahead) belong to the caches before anything writes them; with shrink,
// positions past that are lent back (a new sequence, a restore)
void MoeExec::kv_reserve(int upto, bool shrink, int n_ctx)
{
    if (kv_seg_.empty()) return;
    constexpr int STEP = 4096;
    const int R = std::min(n_ctx, (upto + STEP - 1) / STEP * STEP + STEP);
    if (R == kv_reserved_ || (R < kv_reserved_ && !shrink)) return;
    for (const auto & [j, row] : kv_seg_) store_->reclaim(j, (size_t) R * row);
    if (R > kv_reserved_) store_->fence(g_.s);   // copies into the reclaimed rows land before the caches are written
    kv_reserved_ = R;
}

// ---- the far tier (ExpertStore far experts, docs/PLAN-20261024-ds41-nvme-tier.md) ----

namespace {
__global__ void mask_far_kernel(int * ids, int n, const uint8_t * far)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && ids[i] >= 0 && far[ids[i]]) ids[i] = -1;   // -1: the expert kernels skip the pair (term 0)
}
}  // namespace

void MoeExec::mask_far_ids(int * ids, int n, const uint8_t * far_dev, cudaStream_t s)
{
    mask_far_kernel<<<(n + 255) / 256, 256, 0, s>>>(ids, n, far_dev);
    TRUSS_CUDA(cudaGetLastError());
}

void MoeExec::load_far()
{
    if (o_.far_path.empty()) return;
    FILE * f = std::fopen(o_.far_path.c_str(), "rb");
    require(f != nullptr, "TRUSS_FAR: cannot open " + o_.far_path);
    std::vector<uint8_t> m;
    for (int ch; (ch = std::fgetc(f)) != EOF;) m.push_back((uint8_t) ch);
    std::fclose(f);
    require(!m.empty() && m.size() % E_ == 0, "TRUSS_FAR: " + o_.far_path + " is not n_layer x " + std::to_string(E_) + " bytes");
    const int n_layer = (int) (m.size() / E_);
    long total = 0, mine = 0;
    for (uint8_t v : m) total += v != 0;
    far_.assign(n_store(), {});
    for (int l = 0; l < n_store(); ++l) {
        const int ml = layers_[l].model_layer;
        if (ml >= n_layer || !layers_[l].cpu_ok) continue;   // a drafter's layer: never far
        far_[l].assign(m.begin() + (size_t) ml * E_, m.begin() + (size_t) (ml + 1) * E_);
        for (uint8_t & v : far_[l]) v = v != 0, mine += v;
    }
    if (!mine) {   // none on this stage
        far_.clear();
        return;
    }
    far_share_ = (double) mine / (double) total;
    far_dev_.assign(n_store(), nullptr);
    far_bias_.assign(n_store(), { nullptr, nullptr });
    far_bias_src_.assign(n_store(), { nullptr, nullptr });
    for (int l = 0; l < n_store(); ++l) {
        if (far_[l].empty()) far_[l].assign(E_, 0);
        TRUSS_CUDA(cudaMalloc(&far_dev_[l], E_));
        TRUSS_CUDA(cudaMemcpy(far_dev_[l], far_[l].data(), E_, cudaMemcpyHostToDevice));
    }
    std::fprintf(stderr, "far tier: %ld of %ld far experts on this stage (%s), %.2f GB of slots\n", mine, total,
                 o_.far_path.c_str(), o_.far_drop ? 0.0 : o_.far_cache_bytes * far_share_ / 1e9);   // drop: none
}

const float * MoeExec::far_masked_bias(int l, const float * bias)
{
    if (!bias) return nullptr;
    auto & src = far_bias_src_[l];
    int k = 0;
    while (k < 2 && src[k] && src[k] != bias) ++k;
    require(k < 2, "MoeExec: more than two selection biases on one layer");
    if (src[k] != bias) {   // once per (layer, bias): the block's biases are weights, they do not change
        std::vector<float> h(E_);
        TRUSS_CUDA(cudaMemcpyAsync(h.data(), bias, sizeof(float) * E_, cudaMemcpyDeviceToHost, g_.s));
        TRUSS_CUDA(cudaStreamSynchronize(g_.s));
        for (int e = 0; e < E_; ++e)
            if (far_[l][e]) h[e] = -1e30f;
        if (!far_bias_[l][k]) TRUSS_CUDA(cudaMalloc(&far_bias_[l][k], sizeof(float) * E_));
        TRUSS_CUDA(cudaMemcpyAsync(far_bias_[l][k], h.data(), sizeof(float) * E_, cudaMemcpyHostToDevice, g_.s));
        TRUSS_CUDA(cudaStreamSynchronize(g_.s));   // h leaves scope
        src[k] = bias;
    }
    return far_bias_[l][k];
}

}  // namespace truss::runtime

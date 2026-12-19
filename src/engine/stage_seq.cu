// engine::Stage: the sequence calls - one chunk, the head, verify-window accept, checkpoint / restore / reset, slot
// selection, the stage lock and the layer-split hand-off. The blocks' per-slot states do the model-specific part
// (engine/block.h); everything here is the same for every model.
#include "engine/stage.h"

#include "engine/limits.h"

#include <cstdio>

namespace truss::engine {

void Stage::select(int k)
{
    require(k >= 0 && k < (int) slots_.size(), "select(" + std::to_string(k) + "): no such slot");
    if (k == slot_) return;
    if (last_ && slots_[slot_].open) {   // which window leaked, and for which slot
        std::fprintf(stderr, "engine: select(%d) with slot %d open (vw pos %d T %d last_T %d); open:", k, slot_,
                     slots_[slot_].vw.pos0, slots_[slot_].vw.T, slots_[slot_].last_T);
        for (int i = 0; i < (int) slots_.size(); ++i)
            if (slots_[i].open) std::fprintf(stderr, " %d(pos %d T %d)", i, slots_[i].vw.pos0, slots_[i].vw.T);
        std::fprintf(stderr, "\n");
        std::fflush(stderr);
    }
    require(!(last_ && slots_[slot_].open), "select() inside the last stage's verify window");
    if (Drafter * d = model_->drafter()) {
        d->park(*this, slot_);
        d->unpark(*this, k);
    }
    slot_ = k;
}

void Stage::settle()
{
    SlotState & s = slots_[slot_];
    if (!s.defer_n) return;
    const int n = s.defer_n;
    s.defer_n = 0;
    accept(n);
}

void Stage::commit_tokens(const int32_t * tokens, int n)
{
    for (Stateful * s : states_) s->commit(*this, slot_, tokens, n);
}

// One chunk of the model at positions pos0 .. pos0 + T - 1 on this stage. tentative: a verify window (accept()
// commits it). next: the following chunk's tokens, for blocks that prefetch per-token tables.
void Stage::run_chunk(const int32_t * tokens, int pos0, int T, const LayerHook & hook, bool tentative,
                      const int32_t * next_tokens, int next_T, const ChunkExtra & x)
{
    SlotState & ss = slots_[slot_];
    require(T > 0 && T <= max_chunk_, "chunk of " + std::to_string(T) + " tokens (max " + std::to_string(max_chunk_) + ")");
    require(pos0 + T <= seq_ctx_, "sequence longer than n_ctx" + std::string(slots_.size() > 1 ? " / slots" : ""));
    require(!ss.open, "run()/verify() before accept() of the previous verify()");
    if (Drafter * d = model_->drafter()) d->flush(*this, slot_);   // it reads res, which this chunk rewrites
    if (moe_) moe_->check_driver();
    kv_reserve(pos0 + T, false);
    const bool stream = !fetch_mode(T);
    if (moe_) moe_->after_chunk_aux(stream);
    if (stream)
        require(T <= prefill_rows_, "prompt chunk of " + std::to_string(T) + " tokens over prefill_rows (" +
                                        std::to_string(prefill_rows_) + "); raise Options::prefill_rows");
    if (stream && moe_) moe_->drain_jobs();   // before begin_stream: a queued decode FFN must fetch in ring mode
    if (!stream) {
        use(small_);
        if (moe_) moe_->begin_ring(), moe_->adapt_tick();
    } else {   // the ring becomes the stream slots and this chunk's buffers
        if (moe_) moe_->begin_stream(g_.s);
        use(big_);
    }
    const bool split = moe_ && moe_->split_chunk(stream, T);   // E7: per-layer copies after the routing, no prefetch
    if (moe_) moe_->set_split(split);
    g_.sc->reset();
    const Chunk c{ tokens, pos0, T, slot_, tentative, stream, next_tokens, next_T, x };
    ss.rope_delta = x.rope_delta;
    const size_t row_bytes = sizeof(float) * (size_t) T * fam_.res_width();
    if (first_) {
        model_->embed(*this, c, cur_.res);
    } else {   // the previous stage's residual rows (its out_host, behind its out_ready)
        spin_until("run_chunk: the previous stage's hand-off", *prev,
                   [&] { return prev->handed.load(std::memory_order_acquire) > taken.load(); });
        TRUSS_CUDA(cudaStreamWaitEvent(g_.s, prev->out_ready_, 0));
        TRUSS_CUDA(cudaMemcpyAsync(cur_.res, prev->out_host_, row_bytes, cudaMemcpyHostToDevice, g_.s));
        TRUSS_CUDA(cudaEventRecord(in_taken_, g_.s));
        taken.fetch_add(1, std::memory_order_release);
    }
    if (stream && !split && moe_)
        for (int l = 0; l < std::min(2, moe_->n_store()); ++l) moe_->prefetch(l);
    model_->layers(*this, c, cur_.res, hook);
    if (!last_) {   // hand the residual rows on, once the next stage has taken the previous ones
        if (next) {
            spin_until("run_chunk: the next stage taking the hand-off", *next,
                       [&] { return next->taken.load(std::memory_order_acquire) >= handed.load(); });
            TRUSS_CUDA(cudaStreamWaitEvent(g_.s, next->in_taken_, 0));
        }
        TRUSS_CUDA(cudaMemcpyAsync(out_host_, cur_.res, row_bytes, cudaMemcpyDeviceToHost, g_.s));
        TRUSS_CUDA(cudaEventRecord(out_ready_, g_.s));
        handed.fetch_add(1, std::memory_order_release);
    }
    prof_->flush(T, -1);
    ss.last_T = T;
    if (tentative) {
        ss.open = true;
        ss.vw_tokens.assign(tokens, tokens + T);
        ss.vw = { pos0, T, ss.vw_tokens.data() };
        return;
    }
    commit_tokens(tokens, T);
    if (Drafter * d = model_->drafter()) d->on_commit(*this, c);
}

// I3 (Options::xslot): one pass carrying rows of SEVERAL slots - row t is one step of sequence slot row_slot[t] at
// position row_pos[t]. Decode-size (fetch) only: the rows are the size a decode pass has, so the small buffers, the
// MoE ring mode and the hand-off are exactly run_chunk's decode path; what differs is that the chunk names a slot and
// a position per row (Chunk.row_slot / row_pos, model.h) instead of one for the chunk, each row's token commits to
// its own slot, and no verify window / drafter / 3-D position exists on this path.
// I4: `hook` is run_chunk's LayerHook (residual after each layer, device rows, with a g.sync() before it) - only the
// xslot bench passes one, to dump a row's hidden state after a layer and bisect a cross-slot pass by layer.
void Stage::run_rows(const int32_t * tokens, const int * row_slot, const int * row_pos, int T, const LayerHook & hook,
                     bool tentative)
{
    require(o_.xslot, "run_rows() needs Options::xslot (TRUSS_XSLOT=1)");
    require(T > 0 && T <= max_chunk_, "cross-slot pass of " + std::to_string(T) + " rows (max " +
                                          std::to_string(max_chunk_) + ")");
    SlotState & ss = slots_[slot_];
    require(!ss.open, "run_rows() before accept() of the previous verify()");
    int pmin = row_pos[0], pmax = row_pos[0];
    for (int t = 0; t < T; ++t) {
        require(row_slot[t] >= 0 && row_slot[t] < (int) slots_.size(), "run_rows(): no such slot");
        require(row_pos[t] + 1 <= seq_ctx_, "cross-slot row past this slot's seq_ctx");
        if (tentative) {   // I8: one GROUP of rows per slot (its verify window): slots ascending, positions consecutive
            if (t) {
                require(row_slot[t] >= row_slot[t - 1], "run_rows(): tentative rows must be grouped by slot, ascending");
                if (row_slot[t] == row_slot[t - 1])
                    require(row_pos[t] == row_pos[t - 1] + 1,
                            "run_rows(): tentative rows of one slot must sit at consecutive positions");
            }
        } else
            for (int u = 0; u < t; ++u)
                require(row_slot[u] != row_slot[t], "run_rows(): two rows of one pass name the same slot");
        pmin = std::min(pmin, row_pos[t]), pmax = std::max(pmax, row_pos[t]);
    }
    if (moe_) moe_->check_driver();
    kv_reserve(pmax + 1, false);
    use(small_);
    if (moe_) moe_->begin_ring(), moe_->adapt_tick(), moe_->set_split(false);
    g_.sc->reset();
    // the kernels index the rows by slot / position on the device: stage both arrays below everything the layers need
    int * dev = g_.sc->alloc<int>(2 * (size_t) T);
    TRUSS_CUDA(cudaMemcpyAsync(dev, row_slot, sizeof(int) * T, cudaMemcpyHostToDevice, g_.s));
    TRUSS_CUDA(cudaMemcpyAsync(dev + T, row_pos, sizeof(int) * T, cudaMemcpyHostToDevice, g_.s));
    const Chunk c{ tokens, pmin, T, row_slot[0], tentative, false, nullptr, 0, ChunkExtra{},
                   dev, dev + T, row_slot, row_pos };
    const size_t row_bytes = sizeof(float) * (size_t) T * fam_.res_width();
    if (first_) {
        model_->embed(*this, c, cur_.res);
    } else {
        spin_until("run_rows: the previous stage's hand-off", *prev,
                   [&] { return prev->handed.load(std::memory_order_acquire) > taken.load(); });
        TRUSS_CUDA(cudaStreamWaitEvent(g_.s, prev->out_ready_, 0));
        TRUSS_CUDA(cudaMemcpyAsync(cur_.res, prev->out_host_, row_bytes, cudaMemcpyHostToDevice, g_.s));
        TRUSS_CUDA(cudaEventRecord(in_taken_, g_.s));
        taken.fetch_add(1, std::memory_order_release);
    }
    model_->layers(*this, c, cur_.res, hook);
    if (!last_) {
        if (next) {
            spin_until("run_rows: the next stage taking the hand-off", *next,
                       [&] { return next->taken.load(std::memory_order_acquire) >= handed.load(); });
            TRUSS_CUDA(cudaStreamWaitEvent(g_.s, next->in_taken_, 0));
        }
        TRUSS_CUDA(cudaMemcpyAsync(out_host_, cur_.res, row_bytes, cudaMemcpyDeviceToHost, g_.s));
        TRUSS_CUDA(cudaEventRecord(out_ready_, g_.s));
        handed.fetch_add(1, std::memory_order_release);
    }
    prof_->flush(T, -1);
    ss.last_T = T;   // head(0, T) reads this pass's rows, like after run_chunk
    if (tentative) {   // I8: open each involved slot's verify window over its group (row0: its rows in the residual)
        for (int t0 = 0; t0 < T; ) {
            int t1 = t0 + 1;
            while (t1 < T && row_slot[t1] == row_slot[t0]) ++t1;
            SlotState & sr = slots_[row_slot[t0]];
            require(!sr.open, "run_rows(): slot " + std::to_string(row_slot[t0]) + " already has an open verify window");
            sr.vw_tokens.assign(tokens + t0, tokens + t1);
            sr.vw = { row_pos[t0], t1 - t0, sr.vw_tokens.data() };
            sr.vw.row0 = t0;
            sr.open = true;
            t0 = t1;
        }
        return;   // nothing commits: accept(n) commits each window's first n rows
    }
    for (int t = 0; t < T; ++t)   // each row's token is committed to its OWN slot
        for (Stateful * s : states_) s->commit(*this, row_slot[t], tokens + t, 1);
}

void Stage::head(int first, int n, float * logits)
{
    require(first >= 0 && n > 0 && first + n <= slots_[slot_].last_T, "head rows outside the last chunk");
    if (moe_) moe_->check_driver();
    g_.sc->reset();   // run()'s temporaries are dead; the residual is not in the scratch
    model_->head(*this, cur_.res + (size_t) first * fam_.res_width(), n, logits, false);
}

// Commit the first n rows of the open verify window: every recurrent state as if only those rows had run. n == 0 is
// the full rollback (a round that died before its pick(), review C2): the window ran tentative, so the state before
// it is still in place and each snapshot only goes back where it came from.
void Stage::accept(int n)
{
    SlotState & ss = slots_[slot_];
    require(ss.open, "accept() without verify()");
    require(n >= 0 && n <= ss.vw.T, "accept(" + std::to_string(n) + ") of a " + std::to_string(ss.vw.T) + "-row window");
    ss.open = false;
    for (Stateful * s : states_) s->accept(*this, slot_, n, ss.vw);
    commit_tokens(ss.vw.tokens, n);
    ss.last_T = n;
    // nothing committed (n == 0): nothing new is parked for the drafter
    if (Drafter * d = model_->drafter()) d->on_accept(*this, slot_, n, ss.vw);
}

// Sequence checkpoint: every recurrent piece of the committed sequence copied to pinned host memory (no VRAM taken
// from the experts). Position-indexed caches need no copy: rows past the checkpoint are rewritten before any query
// reads them, as after a verify window.
void Stage::checkpoint(int pos)
{
    SlotState & ss = slots_[slot_];
    require(!ss.open, "checkpoint() inside a verify window");
    if (Drafter * d = model_->drafter()) d->flush(*this, slot_);
    std::vector<std::pair<float *, size_t>> bufs;
    for (Stateful * s : states_) s->ck_buffers(slot_, bufs);
    Checkpoint & ck = ss.ck;
    if (!ck.pinned) {
        for (const auto & b : bufs) ck.bytes += b.second * sizeof(float);
        TRUSS_CUDA(cudaMallocHost(&ck.pinned, ck.bytes));
    }
    size_t at = 0;
    for (const auto & [d, n] : bufs) {
        TRUSS_CUDA(cudaMemcpyAsync(ck.pinned + at, d, n * sizeof(float), cudaMemcpyDeviceToHost, g_.s));
        at += n * sizeof(float);
    }
    g_.sync();
    ck.host.clear();
    for (Stateful * s : states_) s->ck_save(slot_, ck.host);
    ck.valid = true, ck.pos = pos;
}

int Stage::restore()
{
    SlotState & ss = slots_[slot_];
    require(!ss.open, "restore() inside a verify window");
    Checkpoint & ck = ss.ck;
    if (!ck.valid) return -1;
    std::vector<std::pair<float *, size_t>> bufs;
    for (Stateful * s : states_) s->ck_buffers(slot_, bufs);
    size_t at = 0;
    for (const auto & [d, n] : bufs) {
        TRUSS_CUDA(cudaMemcpyAsync(d, ck.pinned + at, n * sizeof(float), cudaMemcpyHostToDevice, g_.s));
        at += n * sizeof(float);
    }
    g_.sync();
    size_t h = 0;
    for (Stateful * s : states_) s->ck_load(slot_, ck.host, h);
    ss.last_T = 0;
    kv_reserve(ck.pos, true);
    return ck.pos;
}

void Stage::reset()
{
    for (Stateful * s : states_) s->reset(*this, slot_);
    SlotState & ss = slots_[slot_];
    ss.last_T = 0, ss.open = false, ss.defer_n = 0, ss.rope_delta = 0;
    kv_reserve(0, true);
}

int Stage::draft(int32_t nxt, int pos, int n, int32_t * out, const Drafter::Sampling & s, int rope_delta)
{
    Drafter * d = model_->drafter();
    require(d != nullptr, "draft() needs a drafter");
    require(!slots_[slot_].open, "draft() before accept()");
    return d->draft(*this, slot_, nxt, pos, n, out, s, rope_delta);
}

const float * Stage::draft_confidence(int * n) const
{
    Drafter * d = model_->drafter();
    if (!d) {
        *n = 0;
        return nullptr;
    }
    return d->draft_confidence(n);
}

// Take hand-offs up to `up_to` that the previous stage wrote and this stage never read (its request threw between
// the write and the read): the stage lock grants a later ticket only once taken + 1 reaches it, so an untaken
// hand-off wedges every slot behind it. Only up to a hand-off the calling request produced itself (C1).
void Stage::drain_handoffs(long up_to)
{
    if (!robust_on()) return;   // C1 fix off
    long n = 0;
    while (taken.load(std::memory_order_relaxed) < up_to) {
        TRUSS_CUDA(cudaEventRecord(in_taken_, g_.s));
        taken.fetch_add(1, std::memory_order_release);
        ++n;
    }
    if (n) std::fprintf(stderr, "layer split: stage %d took %ld abandoned hand-off(s)\n", g_.device, n);
}

void Stage::acquire(long ticket)
{
    const bool tr = rt::on();
    const int64_t t0 = tr ? rt::now() : 0;
    rt_prev_stage_ = rt::ctx().stage;
    lk.lock(ticket, [this] { return taken.load(std::memory_order_acquire) + 1; });
    rt::ctx().stage = trace_stage;
    if (tr) {
        rt::push({ t0, rt::now() - t0, trace_stage == 0 ? rt::kLockFront : rt::kLockLast, rt::ctx().slot, trace_stage,
                   rt::kKindHost, rt::ctx().round });
        rt_held_t0_ = rt::now();
        rt::stage_begin(rt_st, g_.s, g_.device, trace_stage);   // the device takes this section over here
    }
}

void Stage::release()
{
    if (rt::on()) {
        rt::stage_end(rt_st);   // before the lock drops: what is queued now is this section's work
        rt::push({ rt_held_t0_, rt::now() - rt_held_t0_, trace_stage == 0 ? rt::kHeldFront : rt::kHeldLast,
                   rt::ctx().slot, trace_stage, rt::kKindHost, rt::ctx().round });
    }
    rt::ctx().stage = rt_prev_stage_;   // acquire stores this whether or not the trace is on; both sides match
    lk.unlock();
}

}  // namespace truss::engine

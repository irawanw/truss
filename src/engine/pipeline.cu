// engine::Pipeline: construction (one stage, or a layer split), the selected-slot calls and the diagnostics. The
// concurrent slot calls prompt() and round() are in pipeline_prompt.cu / pipeline_round.cu.
#include "engine/pipeline.h"

#include "engine/limits.h"

namespace truss::engine {

Pipeline::Pipeline(const Family & fam, int n_ctx, int max_chunk, const Options & oo) : fam_(fam)
{
    Options o = oo;
    if (o.slots > 1 && o.kv_lend) {
        std::fprintf(stderr, "TRUSS_SLOTS=%d: TRUSS_KV_LEND off (it lends one sequence's unused K/V tail)\n", o.slots);
        o.kv_lend = false;
    }
    const int S = o.layer_split, L = fam.n_layer();
    if (!o.layer_splits.empty()) {   // N stages (TRUSS_LAYER_SPLITS / TRUSS_SPLIT_DEVICES): one CPU pool, shared
        const std::vector<int> & cut = o.layer_splits;
        require(o.split_devices.size() == cut.size() + 1, "TRUSS_SPLIT_DEVICES: one device per stage");
        int cur = 0;
        TRUSS_CUDA(cudaGetDevice(&cur));
        // the last stage's calls run without a device guard (each_stage, head, accept), as in the two-stage split
        require(o.split_devices.back() == cur, "TRUSS_SPLIT_DEVICES: the last stage must be the current device (" +
                                                   std::to_string(cur) + ")");
        for (size_t i = 0; i < cut.size(); ++i)
            require(cut[i] > (i ? cut[i - 1] : 0) && cut[i] < L, "TRUSS_LAYER_SPLITS: ascending, inside the model");
        auto mu = std::make_shared<std::mutex>();
        std::shared_ptr<cpu::ExpertPool> pool;
        Stage * prev = nullptr;
        for (size_t i = 0; i <= cut.size(); ++i) {
            const int lb = i ? cut[i - 1] : 0, le = i < cut.size() ? cut[i] : L, d = o.split_devices[i];
            DeviceGuard g(d);
            auto st = std::make_unique<Stage>(fam, n_ctx, max_chunk, o, StageSpec{ lb, le, d, 1.0, pool, mu });
            if (!pool && st->moe()) pool = st->moe()->shared_pool();
            if (prev) st->prev = prev, prev->next = st.get();
            prev = st.get();
            std::fprintf(stderr, "layer split: layers %d-%d on device %d (%d experts resident)%s\n", lb, le - 1, d,
                         st->n_hot(), i == cut.size() ? ", head and drafter" : "");
            if (i < cut.size()) front_.push_back(std::move(st));
            else m_ = std::move(st);
        }
    } else if (S <= 0 || S >= L) {
        m_ = std::make_unique<Stage>(fam, n_ctx, max_chunk, o, StageSpec{ 0, L, -1, 1.0, nullptr, nullptr });
    } else {
        int cur = 0;
        TRUSS_CUDA(cudaGetDevice(&cur));
        const int d0 = o.layer_split_device >= 0 ? o.layer_split_device : cur;
        StageSpec a{ 0, S, d0, d0 == cur ? (double) o.layer_split_frac : 1.0, nullptr, std::make_shared<std::mutex>() };
        {
            DeviceGuard g(d0);
            front_.push_back(std::make_unique<Stage>(fam, n_ctx, max_chunk, o, a));
        }
        Stage & f = *front_.back();
        StageSpec b{ S, L, cur, 1.0, f.moe() ? f.moe()->shared_pool() : nullptr, a.pool_mu };
        m_ = std::make_unique<Stage>(fam, n_ctx, max_chunk, o, b);
        m_->prev = &f, f.next = m_.get();
        std::fprintf(stderr, "layer split: layers 0-%d on device %d (%d experts resident), layers %d-%d, head and "
                             "drafter on device %d (%d resident)\n",
                     S - 1, d0, f.n_hot(), S, L - 1, cur, m_->n_hot());
    }
    // TRUSS_ROUND_TRACE: which stage is which (0 the front one, 1 the last) and the device each runs on
    for (auto & p : front_) p->trace_stage = 0;
    m_->trace_stage = 1;
    int dev = m_->device();
    if (dev < 0) cudaGetDevice(&dev);
    rt::set_stage_device(1, dev);
    if (!front_.empty()) rt::set_stage_device(0, front_[0]->device());
    seq_pos_.assign(std::max(1, o.slots), 0);
    rope_delta_.assign(seq_pos_.size(), 0);
    rope_delta_ck_.assign(seq_pos_.size(), 0);
    round_ns_ = std::make_unique<std::atomic<long long>[]>(seq_pos_.size());
    for (size_t i = 0; i < seq_pos_.size(); ++i) round_ns_[i] = 0;
    seq_ctx_ = m_->seq_ctx();
    if (o.slots > 1) std::fprintf(stderr, "sequence slots: %d x %d positions\n", o.slots, seq_ctx_);
}

Pipeline::~Pipeline()
{
    int d = 0;
    cudaGetDevice(&d);
    rt::close();   // TRUSS_ROUND_TRACE: flush and join the sampler BEFORE any stage dies (its events)
    m_.reset();    // the last stage first: its driver may share the first stage's CPU pool
    front_.clear();
    cudaSetDevice(d);
}

int Pipeline::fetch_rows() { return FETCH_ROWS; }

void Pipeline::select(int k)
{
    require(k >= 0 && k < (int) seq_pos_.size(), "select(" + std::to_string(k) + "): " +
                                                     std::to_string(seq_pos_.size()) + " slots");
    active_ = k;
}

void Pipeline::run(const int32_t * tokens, int T, const LayerHook & hook, const int32_t * next, int next_T)
{
    if (next) require(next == tokens + T && next_T > 0, "lookahead must follow the chunk");
    const int slot = active_, pos = seq_pos_[slot];
    long ticket = 0;
    each_stage([&](Stage & m) {
        Held<Stage> h(m, ticket);
        m.select(slot);
        m.settle();
        m.run_chunk(tokens, pos, T, hook, false, next, next_T, ChunkExtra{ nullptr, 0, 0, 0, nullptr, 0, 0,
                                                                           rope_delta_[slot] });
        ticket = m.handed.load();
    });
    seq_pos_[slot] += T;
}

void Pipeline::reserve_kv(int upto)
{
    each_stage([&](Stage & m) { m.kv_reserve(upto, false); });
}

void Pipeline::run_prompt(const int32_t * tokens, int n, int step, const std::function<void(int)> & done)
{
    prompt(active_, tokens, n, step, nullptr, nullptr, done);
}

void Pipeline::head(int first, int n, float * logits)
{
    const int slot = active_;   // one snapshot (H2)
    Held<Stage> h(*m_, 0);
    m_->select(slot);
    m_->head(first, n, logits);
}

void Pipeline::xrows(const int32_t * tokens, const int * row_slot, int T, float * logits, const LayerHook & hook,
                     bool pp2)
{
    require(m_->opts().xslot, "xrows() needs Options::xslot (TRUSS_XSLOT=1)");
    require(!pp2 || m_->opts().xslot_pp2, "xrows(pp2) needs Options::xslot_pp2 (TRUSS_XSLOT_PP2=1)");
    require(!pp2 || !hook, "xrows(pp2) takes no LayerHook (the I4 dump is single-threaded)");
    require(T > 0 && T <= FETCH_ROWS, "xrows(): a cross-slot pass is decode-size (T <= " +
                                          std::to_string(FETCH_ROWS) + ", got " + std::to_string(T) + ")");
    // one position per row: each row's slot's own cursor, and the rows' text positions are what the mixers rope with
    std::vector<int> pos(T);
    for (int t = 0; t < T; ++t) {
        require(row_slot[t] >= 0 && row_slot[t] < (int) seq_pos_.size(), "xrows(): no such slot");
        for (int u = 0; u < t; ++u)
            require(row_slot[u] != row_slot[t], "xrows(): two rows of one pass name the same slot");
        require(rope_delta_[row_slot[t]] == 0, "xrows(): a multimodal slot has no per-row rope position yet");
        pos[t] = seq_pos_[row_slot[t]];
    }
    long ticket = 0;
    // I10 (pp2): the head goes under the SAME hold as the pass. small_.res is one buffer per stage (stage.cu:141-150)
    // and the stage lock is what keeps the two groups' last-stage passes apart; a second hold would let the other
    // group's pass be enqueued in between and rewrite the rows this head is about to read.
    const bool head_in_hold = pp2 && logits != nullptr;
    each_stage([&](Stage & m) {
        Held<Stage> h(m, ticket);
        m.select(row_slot[0]);   // the pass belongs to no single slot; the stage's selection only carries head()/state
        m.settle();
        m.run_rows(tokens, row_slot, pos.data(), T, hook);   // hook: I4's per-layer dump, nullptr on every timed pass
        if (head_in_hold && m.last()) m.head(0, T, logits);
        ticket = m.handed.load();
    });
    for (int t = 0; t < T; ++t) seq_pos_[row_slot[t]] += 1;
    if (logits && !head_in_hold) {
        Held<Stage> h(*m_, 0);
        m_->select(row_slot[0]);
        m_->head(0, T, logits);
    }
}

// I8: one cross-slot VERIFY pass (tk-bench-xslot --drafts). Rows grouped by slot, ascending; a group = that slot's
// rows at seq_pos_[slot] + 0.. (1 token + its drafts). run_rows(tentative) opens a verify window per group; the
// blocks snapshot each involved slot's state. Positions do NOT advance here - xaccept() commits and advances.
void Pipeline::xverify(const int32_t * tokens, const int * row_slot, int T, float * logits)
{
    require(m_->opts().xslot, "xverify() needs Options::xslot (TRUSS_XSLOT=1)");
    require(!m_->opts().xslot_mixer, "xverify() runs the per-row state path: TRUSS_XSLOT_MIXER=0");
    require(T > 0 && T <= FETCH_ROWS, "xverify(): a cross-slot pass is decode-size (T <= " +
                                          std::to_string(FETCH_ROWS) + ", got " + std::to_string(T) + ")");
    const int sr = m_->spec_rows();
    require(sr > 0, "xverify() needs Options::spec_rows > 0 (the verify-window row buffers)");
    xv_.clear();
    std::vector<int> pos(T);
    for (int t = 0; t < T; ) {
        const int r = row_slot[t];
        require(r >= 0 && r < (int) seq_pos_.size(), "xverify(): no such slot");
        require(xv_.empty() || xv_.back().slot < r, "xverify(): rows must be grouped by slot, slots ascending");
        int c = 0;
        while (t + c < T && row_slot[t + c] == r) ++c;
        require(c <= sr, "xverify(): slot " + std::to_string(r) + " carries " + std::to_string(c) +
                             " rows (spec_rows " + std::to_string(sr) + ")");
        for (int u = 0; u < c; ++u) pos[t + u] = seq_pos_[r] + u;
        xv_.push_back({ r, t, c });
        t += c;
    }
    long ticket = 0;
    each_stage([&](Stage & m) {
        Held<Stage> h(m, ticket);
        for (const Xv & x : xv_) {   // apply the previous pass's deferred accepts on every involved slot first
            m.select(x.slot);
            m.settle();
        }
        m.select(xv_[0].slot);   // the pass belongs to no single slot; the selection only carries head()/state
        m.run_rows(tokens, row_slot, pos.data(), T, nullptr, true);
        ticket = m.handed.load();
    });
    if (logits) {
        Held<Stage> h(*m_, 0);
        m_->select(xv_[0].slot);
        m_->head(0, T, logits);
    }
}

// commit each involved slot's first n rows of the open cross-slot pass (n_of_slot indexed by slot). The last stage
// accepts now, in slot order (its select() refuses to leave an open window); the front stages accept on each slot's
// next visit (settle), like accept()'s defer.
void Pipeline::xaccept(const int * n_of_slot)
{
    require(!xv_.empty(), "xaccept() without xverify()");
    {
        Held<Stage> h(*m_, 0);
        for (const Xv & x : xv_) {
            m_->select(x.slot);
            m_->accept(n_of_slot[x.slot]);
        }
    }
    for (auto & p : front_)
        for (const Xv & x : xv_) p->set_defer(x.slot, n_of_slot[x.slot]);
    for (const Xv & x : xv_) seq_pos_[x.slot] += n_of_slot[x.slot];
    xv_.clear();
}

void Pipeline::verify(const int32_t * tokens, int T)
{
    require(m_->spec_rows() && T <= m_->spec_rows(),
            "verify() of " + std::to_string(T) + " rows (spec_rows " + std::to_string(m_->spec_rows()) + ")");
    const int slot = active_, pos = seq_pos_[slot];
    long ticket = 0;
    each_stage([&](Stage & m) {
        Held<Stage> h(m, ticket);
        m.select(slot);
        m.settle();
        m.run_chunk(tokens, pos, T, nullptr, true, nullptr, 0,
                    ChunkExtra{ nullptr, 0, 0, 0, nullptr, 0, 0, rope_delta_[slot] });
        ticket = m.handed.load();
    });
}

// the last stage now (its rollback and drafter commit are queued, no host wait); the earlier stages' rollbacks run
// with this slot's next call there (defer), off the draft's critical path
void Pipeline::accept(int n)
{
    const int slot = active_;
    {
        Held<Stage> h(*m_, 0);
        m_->select(slot);
        m_->accept(n);
    }
    for (auto & p : front_) p->set_defer(slot, n);
    seq_pos_[slot] += n;
}

int Pipeline::draft(int32_t next, int n, int32_t * out)
{
    const int slot = active_;
    Held<Stage> h(*m_, 0);
    m_->select(slot);
    return m_->draft(next, seq_pos_[slot], n, out, ds_);
}

void Pipeline::set_draft_sampling(const void * params, uint64_t counter, float * q) { ds_ = { params, counter, q }; }

void Pipeline::reset(int slot)
{
    if (m_->moe()) m_->moe()->sequence_reset();
    each_stage([slot](Stage & m) {
        Held<Stage> h(m, 0);
        m.select(slot);
        m.reset();
    });
    seq_pos_.at(slot) = 0;
    rope_delta_.at(slot) = 0;
}
void Pipeline::reset() { reset(active_); }

void Pipeline::checkpoint(int slot)
{
    const int pos = seq_pos_.at(slot);
    rope_delta_ck_.at(slot) = rope_delta_.at(slot);
    each_stage([&](Stage & m) {
        Held<Stage> h(m, 0);
        m.select(slot);
        m.settle();
        m.checkpoint(pos);
    });
}
void Pipeline::checkpoint() { checkpoint(active_); }

int Pipeline::restore(int slot)
{
    int p = -1;
    each_stage([&](Stage & m) {
        Held<Stage> h(m, 0);
        m.select(slot);
        m.settle();
        p = m.restore();
    });
    if (p >= 0) seq_pos_.at(slot) = p, rope_delta_.at(slot) = rope_delta_ck_.at(slot);
    return p;
}
int Pipeline::restore() { return restore(active_); }

}  // namespace truss::engine

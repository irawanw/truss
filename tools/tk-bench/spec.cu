// Speculative (MTP) greedy decode vs plain greedy decode on the full model: the same prompt, N generated tokens each
// way; the token sequences must be identical (verify windows, rollback and the MTP cache must not change the
// output), and the speculative run's speed and tokens per verify pass are printed. Exit code 1 on a mismatch.
// Several prompts (@a.i32,@b.i32,...): each runs plain + spec in turn in one process (reset between), one line per
// prompt, and the breakdown below sums the spec phases of all of them (TRACKER #84: a change of numerics changes the
// greedy text of one prompt, and with it the tokens per pass and the experts per pass; a set of prompts averages
// that out). TRUSS_BENCH_PLAIN=0 skips the plain runs (no identity check, faster sweeps).
// usage: tk-bench-spec <model.gguf> <mtp.gguf> @prompt.i32[,@prompt2.i32...] [tokens=128] [drafts=3] [usage file|-]
//                      [n_ctx=65536] [chunk=8192] [draft vocab ids file|-] [cpu tier dir|-] [draft min p=0]
#include "core/cuda_check.h"
#include <cuda_profiler_api.h>
#include <sys/prctl.h>
#include "kernels/sampling/argmax.cuh"
#include "engine/model.h"
#include "engine/pipeline.h"
#include "runtime/expert_store.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using namespace truss;

namespace {

std::vector<int32_t> read_ids(const char * arg)
{
    if (arg[0] != '@') throw std::runtime_error(std::string("prompt must be @file.i32: ") + arg);
    FILE * f = std::fopen(arg + 1, "rb");
    if (!f) throw std::runtime_error(std::string("cannot open ") + (arg + 1));
    std::vector<int32_t> v;
    int32_t t;
    while (std::fread(&t, 4, 1, f) == 1) v.push_back(t);
    std::fclose(f);
    return v;
}

bool oracle_on()   // TRUSS_BENCH_ORACLE=1 (see the decode loop)
{
    static const bool on = std::getenv("TRUSS_BENCH_ORACLE") && std::atoi(std::getenv("TRUSS_BENCH_ORACLE"));
    return on;
}

// TRUSS_BENCH_COPY=<cap>: gated copy-draft lane. The algorithm is a faithful port of Cinference's
// PromptLookup (src/models/qwen3_5/program/speculative/prompt_lookup.{h,cpp} @383e5db): three windows
// {8,4,2} map every window of the stream (prompt ++ emitted) to its LATEST ending position (end+1, so 0
// marks empty); a round hashes its last-`size` suffix INCLUDING the anchor (windows are indexed only up
// to the token before the anchor, so a match is an earlier occurrence of the suffix), longest window
// first; the match extends backwards past the window (kMatchFloor 8, kMatchLimit 128) and continues
// periodically past the anchor (out[j] = out[j-period]). Per-window EMA estimate (decay .9, priors
// hits 1 / misses 3, clamp [.01,.97], long-match boost 1.0 per token past the floor) feeds confident()
// (>= .96). The MERGE GATE is our offline-validated rule (tools/poc_prompt_lookup_replay.py on real
// x31 traffic): the copy chain replaces the MTP chain only when the 8-gram window matched, the
// long-match passed the floor, or the estimate is confident - AND the proposal is longer than the MTP
// chain. w4/w2-only matches never fire: they accepted 0.63-0.86 rows per proposal on every corpus we
// replayed, below MTP's ~1.75; w8 accepted 3.0-7.9. MTP draft cost is still paid (f.draft ran), so the
// speed shown is a lower bound for a trained-drafter-free engine integration.
struct GatedLookup {
    static constexpr int KW[3] = {8, 4, 2}, KFLOOR = 8, KLIM = 128;
    static constexpr double KDECAY = 0.9, KPRIOR_H = 1.0, KPRIOR_M = 3.0, KMIN = 0.01, KMAX = 0.97,
                             KWEIGHT = 1.0, KCONF = 0.96;
    std::vector<int32_t> s;                       // the stream; the anchor is s.back()
    std::unordered_map<uint64_t, int> tab[3];     // window hash -> latest end+1 (0 = empty)
    double est[3][2] = {};                        // per-window EMA: hits, misses
    size_t indexed = 0; int32_t indexed_last = 0;
    std::vector<int32_t> prop; int pwin = -1, pmatch = 0;
    long rounds = 0, props = 0, fires = 0, conf = 0, acc = 0, acc_full = 0;
    GatedLookup(size_t reserve_n) { s.reserve(reserve_n + 16); for (auto & t : tab) t.reserve(reserve_n * 2); }
    static uint64_t whash(const int32_t * t, int len)   // mirrors window_hash: value irrelevant, equality matters
    {
        uint64_t h = 0x9e3779b97f4a7c15ull ^ (uint64_t) len;
        for (int i = 0; i < len; ++i) { h = (h ^ (uint64_t) (uint32_t) t[i]) * 0xff51afd7ed558ccdull; h ^= h >> 32; }
        return h;
    }
    void index_until(size_t end)
    {
        for (size_t pos = indexed; pos < end; ++pos)
            for (int w = 0; w < 3; ++w)
                if (pos + 1 >= (size_t) KW[w]) tab[w][whash(&s[pos + 1 - KW[w]], KW[w])] = (int) pos + 1;
        if (end > indexed) { indexed = end; indexed_last = s[end - 1]; }
    }
    void push(const int32_t * t, size_t k) { s.insert(s.end(), t, t + k); }   // emitted tokens enter the stream
    const std::vector<int32_t> & propose(int cap)   // stream = the context; s.back() is the round's anchor
    {
        prop.clear(); pwin = -1; pmatch = 0; ++rounds;
        const size_t n = s.size();
        if (indexed > n || (indexed && s[indexed - 1] != indexed_last)) {   // context forked/rewound: rebuild
            for (auto & t : tab) t.clear();
            for (auto & e : est) e[0] = e[1] = 0.0;
            indexed = 0;
        }
        if (n < 2 || cap == 0) return prop;
        index_until(n - 1);                                                 // windows end before the anchor
        for (int w = 0; w < 3; ++w) {
            const int size = KW[w];
            if ((int) n < size + 1) continue;
            const auto it = tab[w].find(whash(&s[n - size], size));
            if (it == tab[w].end() || it->second == 0) continue;
            const int end = it->second - 1;
            if (std::memcmp(&s[(size_t) end + 1 - size], &s[n - size], sizeof(int32_t) * (size_t) size) != 0)
                continue;                                                    // hash collision guard
            int match = size;
            while (match < KLIM && match <= end && s[(size_t) (end - match)] == s[n - 1 - (size_t) match]) ++match;
            const int period = (int) n - 1 - end;
            prop.resize((size_t) cap);
            for (int j = 0; j < cap; ++j) {
                const size_t src = (size_t) (end + 1 + j);
                prop[(size_t) j] = src < n ? s[src] : prop[(size_t) (j - period)];   // periodic continuation
            }
            pwin = w; pmatch = match;
            return prop;
        }
        return prop;
    }
    double logp() const
    {
        if (pwin < 0) return 0.0;
        const double boost = KWEIGHT * (double) std::max(0, pmatch - KFLOOR);
        const double p = (est[pwin][0] + KPRIOR_H + boost)
                         / (est[pwin][0] + est[pwin][1] + KPRIOR_H + KPRIOR_M + boost);
        return std::log(std::min(std::max(p, KMIN), KMAX));
    }
    bool confident() const { return pwin >= 0 && logp() >= std::log(KCONF); }
    bool gate() const { return pwin == 0 || pmatch > KFLOOR || confident(); }   // see the header rule
    void observe(const int32_t * committed, int k)   // the tokens committed AFTER the anchor (his decode.cpp:756)
    {
        if (pwin < 0) return;
        const int lim = std::min((int) prop.size(), k); int hits = 0;
        while (hits < lim && prop[(size_t) hits] == committed[hits]) ++hits;
        est[pwin][0] = KDECAY * est[pwin][0] + (double) hits;
        est[pwin][1] = KDECAY * est[pwin][1] + (hits < lim ? 1.0 : 0.0);
        pwin = -1;
    }
};

struct Greedy {   // argmax of logit rows on the device, copied back
    int vocab;
    float * logits;
    int * d_ids;
    int * h_ids;
    explicit Greedy(int v) : vocab(v)
    {
        TRUSS_CUDA(cudaMalloc(&logits, sizeof(float) * v * 9));
        TRUSS_CUDA(cudaMalloc(&d_ids, sizeof(int) * 9));
        TRUSS_CUDA(cudaMallocHost(&h_ids, sizeof(int) * 9));
    }
    std::vector<float> row(engine::Pipeline & f, int r)   // one logits row of the last rows() call, on the host
    {
        std::vector<float> h((size_t) vocab);
        TRUSS_CUDA(cudaMemcpyAsync(h.data(), logits + (size_t) r * vocab, sizeof(float) * vocab, cudaMemcpyDeviceToHost,
                                   f.stream()));
        TRUSS_CUDA(cudaStreamSynchronize(f.stream()));
        return h;
    }
    void rows(engine::Pipeline & f, int first, int n, int32_t * out)
    {
        f.head(first, n, logits);
        for (int r = 0; r < n; ++r) sampling::argmax(logits + (size_t) r * vocab, vocab, d_ids + r, f.stream());
        TRUSS_CUDA(cudaMemcpyAsync(h_ids, d_ids, sizeof(int) * n, cudaMemcpyDeviceToHost, f.stream()));
        TRUSS_CUDA(cudaStreamSynchronize(f.stream()));
        std::copy(h_ids, h_ids + n, out);
    }
};

void prompt(engine::Pipeline & f, const std::vector<int32_t> & tok, int chunk)
{
    // chunks with the PLE lookahead (the following chunk's reads start during this one); a layer split runs its
    // stages a chunk apart
    f.run_prompt(tok.data(), (int) tok.size(), chunk);
}

}  // namespace


// TRUSS_STACK_SIGNAL=1: SIGUSR1 makes every thread print its backtrace (raw addresses + /proc/self/maps base of
// the executable) to stderr: a hang probe where ptrace / cuda-gdb cannot attach (TRACKER #115)
#include <dirent.h>
#include <execinfo.h>
#include <signal.h>
#include <sys/syscall.h>
#include <unistd.h>
namespace {
void dump_self(int)
{
    void * f[48];
    const int n = backtrace(f, 48);
    char h[64];
    const int k = std::snprintf(h, sizeof h, "== tid %ld\n", (long) syscall(SYS_gettid));
    (void) !write(2, h, (size_t) k);
    backtrace_symbols_fd(f, n, 2);
}
void dump_all(int sig)
{
    const long self = syscall(SYS_gettid);
    if (DIR * d = opendir("/proc/self/task")) {
        while (dirent * e = readdir(d)) {
            const long t = std::atol(e->d_name);
            if (t > 0 && t != self) syscall(SYS_tgkill, getpid(), t, SIGUSR2), usleep(20000);
        }
        closedir(d);
    }
    dump_self(sig);
}
}  // namespace

int main(int argc, char ** argv)
{
    // TRUSS_PTRACE_ANY=1: any process of this user may attach (cuda-gdb -p) though ptrace_scope is 1 (hang hunting,
    // TRACKER #115)
    if (const char * e = std::getenv("TRUSS_PTRACE_ANY"); e && std::atoi(e)) prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY);
    if (const char * e = std::getenv("TRUSS_STACK_SIGNAL"); e && std::atoi(e)) {
        void * pre[1];
        backtrace(pre, 1);   // loads libgcc's unwinder now, not inside a handler
        signal(SIGUSR1, dump_all);
        signal(SIGUSR2, dump_self);
    }
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s <model.gguf> <mtp.gguf> @prompt.i32 [tokens] [drafts] [usage|-] [n_ctx] [chunk]\n",
                     argv[0]);
        return 2;
    }
    try {
        const auto file = gguf::File::open(argv[1]);
        if (const char * ov = std::getenv("TRUSS_EXPERT_OVERLAY")) {   // X3.1 experts over the served GGUF (#118)
            file->overlay_list(ov);   // a comma list: the experts, then the Engram tables
            std::fprintf(stderr, "expert overlay %s: %zu tensors replaced\n", ov, file->overlaid());
        }
        std::vector<std::vector<int32_t>> prompts;
        {
            const std::string list = argv[3];
            for (size_t a = 0; a <= list.size();) {
                const size_t b = std::min(list.find(',', a), list.size());
                prompts.push_back(read_ids(list.substr(a, b - a).c_str()));
                a = b + 1;
            }
        }
        size_t longest = 0;
        for (const auto & p : prompts) longest = std::max(longest, p.size());
        const bool do_plain = !(std::getenv("TRUSS_BENCH_PLAIN") && std::atoi(std::getenv("TRUSS_BENCH_PLAIN")) == 0);
        const int N = argc > 4 ? std::atoi(argv[4]) : 128;
        int nd = argc > 5 ? std::atoi(argv[5]) : 3;
        // TRUSS_BENCH_COPY=<cap[,cap2,...]>: gated copy lane, proposal cap per prompt (a value list A/Bs gated
        // copy vs no-copy in ONE process = ONE model load; 0 = off for that prompt). Last value repeats.
        std::vector<int> copy_ns;
        if (const char * e = std::getenv("TRUSS_BENCH_COPY")) {
            const std::string_view s(e);
            size_t a = 0;
            while (a <= s.size()) {
                const size_t b = s.find(',', a);
                copy_ns.push_back(std::atoi(std::string(s.substr(a, b == s.npos ? s.npos : b - a)).c_str()));
                if (b == s.npos) break;
                a = b + 1;
            }
        }
        const int n_ctx = argc > 7 ? std::atoi(argv[7]) : 65536, chunk = argc > 8 ? std::atoi(argv[8]) : 8192;
        const std::string draft_vocab = argc > 9 && std::string(argv[9]) != "-" ? argv[9] : "";
        const float min_p = argc > 11 ? std::atof(argv[11]) : 0.f;
        const std::string cpu_dir = argc > 10 && std::string(argv[10]) != "-" ? argv[10] : "";
        engine::DrafterFiles df;   // filled below, then the family is opened with it
        df.path = argv[2];
        df.min_p = min_p;
        engine::Options o;
        // the prompt path's VRAM is sized by the prompt, not by max_chunk: a chunk cap above the prompt's real
        // length holds cached experts out of the ring's spare region for the whole run (TRACKER #70)
        const int step = (int) std::min<size_t>(chunk, longest);
        o.prefill_rows = step;
        if (!draft_vocab.empty()) {
            FILE * fv = std::fopen(draft_vocab.c_str(), "rb");
            if (!fv) throw std::runtime_error("cannot open " + draft_vocab);
            int32_t t;
            while (std::fread(&t, 4, 1, fv) == 1) df.vocab.push_back(t);
            std::fclose(fv);
        }
        o.moe.doorbell = !(argc > 12 && std::string(argv[12]) == "sync");
        o.moe.cpu_dir = cpu_dir;
        engine::apply_env(o);   // TRUSS_CPU_*, TRUSS_PCIE_*, TRUSS_ADAPT_*, TRUSS_HINT_K, TRUSS_RING_GB, TRUSS_PREFILL_ROWS, TRUSS_DRAFTER
        if (o.drafter == "dflash2") {   // the DFlash2 block drafter: its own file, up to anchor + 7 (block_size 8)
            if (o.dflash2_path.empty()) throw std::runtime_error("TRUSS_DRAFTER=dflash2 needs TRUSS_DFLASH2=<path>");
            df.path = o.dflash2_path;
            nd = std::min(nd, 7);   // the drafts argument, as the server's --drafts (was forced to 7)
        }
        o.spec_rows = nd + 1;
        const auto fam = engine::open_family(*file, df);
        if (argc > 6 && std::string(argv[6]) != "-")
            o.expert_usage = runtime::ExpertStore::load_usage(argv[6], fam->n_layer(), fam->n_expert());   // the drafter: the stage adds
                                                                                               // the mean layer
        // Drop the shards the moment upload() is done: they peak near 47 GB resident, and load_cpu_tier()'s vector
        // would otherwise allocate on top of that and the kernel would OOM us (TRACKER #72).
        o.after_upload = [&] { file->release_pages(); };
        Greedy g(fam->n_vocab());   // before the engine: its expert budget takes the memory left
        engine::Pipeline f(*fam, n_ctx, chunk, o);
        f.wait_pinned();   // timed runs start with the cold copy page-locked, as before the background locking
        file->release_pages();
        std::printf("experts: %d resident, ring %.2f GB (a prompt chunk takes %.2f GB of it); drafts %d\n", f.hot_experts(),
                    f.experts()->ring_bytes() / 1e9, f.experts()->stream_area() / 1e9, nd);

        // per prompt: plain greedy (unless TRUSS_BENCH_PLAIN=0), then speculative; every counter below is read and
        // reset around the spec phase only, and summed over the prompts
        struct Sum {
            double spec_s = 0, plain_s = 0, ms_draft = 0, ms_verify = 0, ms_head = 0, sect[6] = {}, m4[4] = {}, d3[3] = {};
            double hw[4] = {};   // host wall per pass stage (launch..sync): draft, verify, head, accept
            double ple_wait = 0, ple_phase[3] = {};   // decode collect: read wait + phases
            double s_busy = 0, s_wait = 0;            // prefill stream: prefetch copy busy + exposed acquire wait
            double ple_ms = 0, cpu_wait_us = 0, pre_s = 0, pre_ple = 0, pre_wait = 0, pre_phase[3] = {};
            long pre_tok = 0;
            long passes = 0, tokens = 0, drafted = 0, accepted = 0, dn = 0, ple_calls = 0, ple_rows = 0, cpu_waits = 0;
            long long item_us = 0, ph[4] = {}, sh[4] = {};
            long asked = 0, misses = 0, hinted = 0;
            double bytes = 0, hint_bytes = 0, adm_bytes = 0;
            long adm_n = 0;
            long copy_rounds = 0, copy_props = 0, copy_acc = 0, copy_acc_full = 0, copy_fires = 0, copy_conf = 0;
            int identical = 0, compared = 0;
        } S;
        cudaEvent_t e0, e1;
        TRUSS_CUDA(cudaEventCreate(&e0));
        TRUSS_CUDA(cudaEventCreate(&e1));
        for (size_t pi = 0; pi < prompts.size(); ++pi) {
            const std::vector<int32_t> & tok = prompts[pi];
            std::vector<int32_t> ref;
            std::vector<float> plain_gap;
            int32_t t;
            double plain = 0;
            if (do_plain) {
                f.reset();
                prompt(f, tok, step);
                g.rows(f, (int) (tok.size() - 1) % step, 1, &t);
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < N; ++i) {
                    ref.push_back(t);
                    f.run(&t, 1);
                    g.rows(f, 0, 1, &t);
                    if (oracle_on()) {   // the plain top-1 - top-2 logit gap of output i + 1 (a near tie flips easily)
                        std::vector<float> h = g.row(f, 0);
                        std::nth_element(h.begin(), h.begin() + 1, h.end(), std::greater<float>());
                        plain_gap.push_back(h[0] - h[1]);
                    }
                }
                plain = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            }

            // speculative (the prompt read is timed: prefill tok/s)
            f.reset();
            double ple0;
            long pc0, pr0;
            f.table_stats(ple0, pc0, pr0, true);
            const auto tp = std::chrono::steady_clock::now();
            prompt(f, tok, step);
            g.rows(f, (int) (tok.size() - 1) % step, 1, &t);
            const double pre = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp).count();
            double pre_ple;   // the prompt's PLE host gather (synchronous table reads), part of `pre`
            double pre_wait = 0;   // of which: collect() blocked on the PleReader's SSD reads
            double pre_phase[3] = {};   // and collect's host phases: hits put / miss copy+put / miss map+insert
            f.table_stats(pre_ple, pc0, pr0, true, &pre_wait, pre_phase);
            f.cpu_stats(true);
            f.cpu_shape_reset();
            double sect[6], m4[4], d3[3], pm;
            long dn, pc, pr;
            f.section_ms(sect, true);
            f.section_moe_ms(m4, true);
            f.driver_ms(d3, dn, true);
            f.table_stats(pm, pc, pr, true);
            const long long item0 = f.cpu_item_us();
            long long ph0[4];
            f.cpu_phase_us(ph0);
            std::vector<int32_t> got;
            // gated copy-draft lane (TRUSS_BENCH_COPY=<cap>): per prompt, stream = prompt ++ emitted, anchor pushed
            const int copy_cap = copy_ns.empty() ? 0 : std::min(8, copy_ns[std::min<size_t>(pi, copy_ns.size() - 1)]);
            std::unique_ptr<GatedLookup> glk;
            if (copy_cap > 0) {
                glk = std::make_unique<GatedLookup>(tok.size() + (size_t) N);
                glk->push(tok.data(), tok.size());
                glk->push(&t, 1);   // the first generated token is the first round's anchor
            }
            const runtime::ExpertStore::Stats st0 = f.experts()->stats();
            int passes = 0;
            long drafted = 0, accepted = 0;
            // device-side time per section (events bracket device work; host waits excluded): splits GPU compute from
            // driver/CPU/PCIe stalls (TRACKER #61: pass-time breakdown without nsys, which needs root here).
            float ms_draft = 0.f, ms_verify = 0.f, ms_head = 0.f;
            // TRUSS_BENCH_PROFRANGE=1: the decode loops are the only cudaProfilerApi range (nsys --capture-range)
            const bool prange = std::getenv("TRUSS_BENCH_PROFRANGE") && std::atoi(std::getenv("TRUSS_BENCH_PROFRANGE"));
            static FILE * passlog = std::getenv("TRUSS_BENCH_PASSLOG") ? std::fopen(std::getenv("TRUSS_BENCH_PASSLOG"), "w") : nullptr;
            if (prange) TRUSS_CUDA(cudaProfilerStart());
            const auto t0 = std::chrono::steady_clock::now();
            while ((int) got.size() < N) {
                const auto tA = std::chrono::steady_clock::now();
                int32_t win[9], best[9];
                win[0] = t;
                TRUSS_CUDA(cudaEventRecord(e0, f.stream()));
                int nw = f.draft(t, nd, win + 1);
                // TRUSS_BENCH_ORACLE=1: the drafts are the plain run's next tokens (every draft right): a mismatch
                // then comes from the verify window's numerics or commit, never from a rejected row's rollback
                const bool oracle = oracle_on();
                if (oracle && do_plain) {
                    const int g0 = (int) got.size();
                    nw = std::max(0, std::min(nd, N - 1 - g0));
                    for (int k = 0; k < nw; ++k) win[1 + k] = ref[g0 + 1 + k];
                }
                bool copy_used = false;
                if (glk) {   // gated: the copy chain replaces the MTP chain only when the gate passes and it is longer
                    const int nc = (int) glk->propose(copy_cap).size();
                    if (nc > 0) {
                        ++glk->props;
                        if (glk->confident()) ++glk->conf;
                        if (glk->gate() && nc > nw) {
                            nw = nc;
                            std::copy(glk->prop.begin(), glk->prop.begin() + nc, win + 1);
                            copy_used = true;
                            ++glk->fires;
                        }
                    }
                }
                TRUSS_CUDA(cudaEventRecord(e1, f.stream()));
                TRUSS_CUDA(cudaEventSynchronize(e1));
                { float m = 0; TRUSS_CUDA(cudaEventElapsedTime(&m, e0, e1)); ms_draft += m; }
                const auto tB = std::chrono::steady_clock::now();
                TRUSS_CUDA(cudaEventRecord(e0, f.stream()));
                f.verify(win, nw + 1);
                TRUSS_CUDA(cudaEventRecord(e1, f.stream()));
                TRUSS_CUDA(cudaEventSynchronize(e1));
                { float m = 0; TRUSS_CUDA(cudaEventElapsedTime(&m, e0, e1)); ms_verify += m; }
                const auto tC = std::chrono::steady_clock::now();
                TRUSS_CUDA(cudaEventRecord(e0, f.stream()));
                g.rows(f, 0, nw + 1, best);
                TRUSS_CUDA(cudaEventRecord(e1, f.stream()));
                TRUSS_CUDA(cudaEventSynchronize(e1));
                { float m = 0; TRUSS_CUDA(cudaEventElapsedTime(&m, e0, e1)); ms_head += m; }
                const auto tD = std::chrono::steady_clock::now();
                int j = 0;
                while (j < nw && best[j] == win[j + 1]) ++j;
                if (oracle && do_plain && j < nw && (int) got.size() + j + 1 < N) {   // the first window row that differs
                    const int at = (int) got.size() + j + 1;
                    std::vector<float> h = g.row(f, j);
                    std::printf("oracle: output %d: window row %d of %d says %d (logit %.4f), plain %d (logit %.4f); "
                                "plain top-2 gap %.4f\n", at, j, nw + 1, best[j], h[best[j]], win[j + 1], h[win[j + 1]],
                                plain_gap[at - 1]);
                }
                f.accept(j + 1);
                for (int i = 0; i <= j; ++i) got.push_back(win[i]);
                t = best[j];
                if (glk) {   // his licensed span = accepted drafts + the target bonus, contiguous (decode.cpp:745-759)
                    int32_t obs[9];
                    for (int i = 0; i < j; ++i) obs[i] = win[1 + i];
                    obs[j] = t;
                    glk->observe(obs, j + 1);        // reads the proposal; next propose() clears it
                    glk->push(obs, (size_t) j + 1);  // the bonus token is next round's anchor
                    if (copy_used) glk->acc += j, glk->acc_full += (j == nw);
                }
                ++passes, drafted += nw, accepted += j;
                if (passlog) {   // TRUSS_BENCH_PASSLOG: one line per pass (A/B at equal window sizes)
                    const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
                    std::fprintf(passlog, "%d %d %.3f %.3f %.3f %.3f\n", nw + 1, j, ms(tA, tB), ms(tB, tC), ms(tC, tD),
                                 ms(tA, std::chrono::steady_clock::now()));
                }
                S.hw[0] += std::chrono::duration<double, std::milli>(tB - tA).count();
                S.hw[1] += std::chrono::duration<double, std::milli>(tC - tB).count();
                S.hw[2] += std::chrono::duration<double, std::milli>(tD - tC).count();
                S.hw[3] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tD).count();
            }
            const double spec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (prange) TRUSS_CUDA(cudaProfilerStop());
            got.resize(N);
            int same = 0;
            if (do_plain)
                while (same < N && got[same] == ref[same]) ++same;
            std::printf("prompt %zu (%zu tokens): prefill %.0f tok/s (%.2f s, PLE host gather %.2f s, of which reads %.2f s), ",
                        pi, tok.size(), tok.size() / pre, pre, pre_ple / 1e3, pre_wait / 1e3);
            std::printf("       prefill sections ms: ple+hc %.0f + mixer %.0f + hc %.0f + moe %.0f + shared %.0f + join %.0f\n",
                        sect[0], sect[1], sect[2], sect[3], sect[4], sect[5]);
            if (do_plain) std::printf("plain %.1f tok/s, ", N / plain);
            std::printf("spec %.1f tok/s, %.2f tokens/pass", N / spec, (double) N / passes);
            if (do_plain) std::printf(", identical %d of %d", same, N);
            std::printf("\n");
            // accumulate
            S.pre_s += pre, S.pre_tok += (long) tok.size(), S.pre_ple += pre_ple / 1e3, S.pre_wait += pre_wait / 1e3;
            for (int k = 0; k < 3; ++k) S.pre_phase[k] += pre_phase[k] / 1e3;
            if (const char * dp = std::getenv("TRUSS_BENCH_DUMP")) {   // the spec tokens, appended per prompt
                FILE * fd = std::fopen(dp, pi ? "ab" : "wb");
                if (fd) std::fwrite(got.data(), 4, std::min<size_t>(got.size(), N), fd), std::fclose(fd);
            }
            if (const char * dp = std::getenv("TRUSS_BENCH_DUMP_PLAIN"); dp && do_plain) {   // the plain tokens, likewise
                FILE * fd = std::fopen(dp, pi ? "ab" : "wb");
                if (fd) std::fwrite(ref.data(), 4, std::min<size_t>(ref.size(), N), fd), std::fclose(fd);
            }
            S.spec_s += spec, S.plain_s += plain, S.passes += passes, S.tokens += N, S.drafted += drafted;
            S.accepted += accepted, S.ms_draft += ms_draft, S.ms_verify += ms_verify, S.ms_head += ms_head;
            if (glk)
                S.copy_rounds += glk->rounds, S.copy_props += glk->props, S.copy_acc += glk->acc,
                S.copy_acc_full += glk->acc_full, S.copy_fires += glk->fires, S.copy_conf += glk->conf;
            if (do_plain) S.identical += same, S.compared += N;
            double pw = 0, pp[3] = {};
            f.table_stats(pm, pc, pr, true, &pw, pp);
            double sb = 0, sw = 0;
            f.experts()->stream_stats(sb, sw, true);
            S.s_busy += sb, S.s_wait += sw;
            S.ple_wait += pw;
            for (int k = 0; k < 3; ++k) S.ple_phase[k] += pp[k];
            f.section_ms(sect);
            f.section_moe_ms(m4);
            f.driver_ms(d3, dn);
            for (int k = 0; k < 6; ++k) S.sect[k] += sect[k];
            for (int k = 0; k < 4; ++k) S.m4[k] += m4[k];
            for (int k = 0; k < 3; ++k) S.d3[k] += d3[k];
            S.dn += dn, S.ple_ms += pm, S.ple_calls += pc, S.ple_rows += pr;
            const auto cs = f.cpu_stats();
            S.cpu_wait_us += cs.first, S.cpu_waits += cs.second;
            S.item_us += f.cpu_item_us() - item0;
            long long ph[4], sh[4];
            f.cpu_phase_us(ph);
            f.cpu_shape(sh);
            for (int k = 0; k < 4; ++k) S.ph[k] += ph[k] - ph0[k], S.sh[k] += sh[k];
            const runtime::ExpertStore::Stats & st = f.experts()->stats();
            S.asked += st.experts_asked - st0.experts_asked, S.misses += st.misses - st0.misses;
            S.hinted += st.hinted - st0.hinted;
            S.bytes += st.bytes - st0.bytes, S.hint_bytes += st.hint_bytes - st0.hint_bytes;
            S.adm_bytes += (double) (st.admit_bytes - st0.admit_bytes), S.adm_n += st.admitted_claims - st0.admitted_claims;
        }
        TRUSS_CUDA(cudaEventDestroy(e0));
        TRUSS_CUDA(cudaEventDestroy(e1));

        const double passes = (double) S.passes;
        if (do_plain) std::printf("plain: %ld tokens in %.2f s = %.1f tok/s\n", S.tokens, S.plain_s, S.tokens / S.plain_s);
        std::printf("prefill: %ld prompt tokens in %.2f s = %.0f tok/s (PLE host gather %.2f s, of which reads %.2f s; "
                    "phases hits %.2f copy+put %.2f insert %.2f)\n",
                    S.pre_tok, S.pre_s, S.pre_tok / S.pre_s, S.pre_ple, S.pre_wait, S.pre_phase[0], S.pre_phase[1],
                    S.pre_phase[2]);
        std::printf("spec : %ld tokens in %.2f s = %.1f tok/s, %ld passes (%.2f tokens/pass), drafts accepted %ld of %ld\n",
                    S.tokens, S.spec_s, S.tokens / S.spec_s, S.passes, S.tokens / passes, S.accepted, S.drafted);
        if (S.copy_props) {   // gated copy lane: proposals vs gated uses; gated rounds vs MTP-only rounds
            const long mtp_rounds = S.passes - S.copy_fires;
            const long mtp_tokens = S.tokens - (S.copy_acc + S.copy_fires);
            std::printf("gated copy (cap %d): proposed %ld, gate fired %ld of %ld rounds (%.0f%%), confident %ld; "
                        "gated rounds accepted %ld rows (%.2f/round, full-cap %ld); gated %.2f tok/round, "
                        "MTP-only %.2f tok/round\n",
                        *std::max_element(copy_ns.begin(), copy_ns.end()), S.copy_props, S.copy_fires, S.copy_rounds,
                        100.0 * S.copy_fires / S.copy_rounds, S.copy_conf, S.copy_acc,
                        S.copy_fires ? (double) S.copy_acc / S.copy_fires : 0.0, S.copy_acc_full,
                        S.copy_fires ? (double) (S.copy_acc + S.copy_fires) / S.copy_fires : 0.0,
                        mtp_rounds ? (double) mtp_tokens / mtp_rounds : 0.0);
        }
        std::printf("       per pass: %.1f cold experts routed, %.1f fetched on demand (%.1f MB), %.1f prefetched (%.1f MB)\n",
                    S.asked / passes, S.misses / passes, S.bytes / 1e6 / passes, S.hinted / passes,
                    S.hint_bytes / 1e6 / passes);
        if (f.kv_lent()) std::printf("       KV lent to the expert ring at the end: %.2f GB\n", f.kv_lent() / 1e9);
        {
            long long sp[3];
            f.split_stats(sp);
            if (sp[1] + sp[2])
                std::printf("       E7 split prompts: %.2f GB copied, cold experts %lld to the CPU, %lld to the GPU\n", sp[0] / 1e9,
                            sp[1], sp[2]);
        }
        if (S.adm_n || S.adm_bytes)
            std::printf("       admission on the idle link: %.1f experts/pass issued (%.1f MB/pass), %ld landed in all\n",
                        S.adm_n / passes, S.adm_bytes / 1e6 / passes, f.experts()->admit_landed());
        if (S.cpu_waits) {
            std::printf("       CPU tier: %.2f ms/pass in wait over %ld waits (items sum %.2f ms/pass)\n",
                        S.cpu_wait_us / 1e3 / passes, S.cpu_waits, S.item_us / 1e3 / passes);
            std::printf("       CPU phases ms/pass: gate/up %.2f + silu %.2f + h-quant %.2f + down %.2f\n",
                        S.ph[0] / 1e3 / passes, S.ph[1] / 1e3 / passes, S.ph[2] / 1e3 / passes, S.ph[3] / 1e3 / passes);
            std::printf("       CPU calls/pass %.1f: %.1f distinct experts, %.1f slots, R = %.2f rows/expert\n",
                        S.sh[0] / passes, S.sh[1] / passes, S.sh[2] / passes, S.sh[2] / (double) std::max(1LL, S.sh[1]));
        }
        {
            long dc = 0, dp = 0;
            double ce = 0, cc = 0;
            f.dyn_stats(dc, dp, ce, cc);
            if (dc + dp)
                std::printf("       dynamic split (whole run): %ld misses to the CPU, %ld over PCIe; CPU call %.3f + %.3f ms/expert\n",
                            dc, dp, cc, ce);
        }
        std::printf("       device ms/pass: draft %.2f + verify %.2f + head %.2f = %.2f (rest: host stalls/gaps)\n",
                    S.ms_draft / passes, S.ms_verify / passes, S.ms_head / passes,
                    (S.ms_draft + S.ms_verify + S.ms_head) / passes);
        if (S.s_busy + S.s_wait)
            std::printf("       prefill stream: prefetch copies %.2f s busy, acquire waits %.2f s exposed\n",
                        S.s_busy / 1e3, S.s_wait / 1e3);
        std::printf("       host ms/pass: draft-window %.2f + verify-window %.2f + head-window %.2f + accept %.2f = %.2f\n",
                    S.hw[0] / passes, S.hw[1] / passes, S.hw[2] / passes, S.hw[3] / passes,
                    (S.hw[0] + S.hw[1] + S.hw[2] + S.hw[3]) / passes);
        if (S.sect[0] > 0)
            std::printf("       layer device ms/pass: ple+hc_mix %.2f + mixer %.2f + hc_mix %.2f + routed MoE %.2f "
                        "+ shared %.2f + cpu join/combine %.2f = %.2f\n",
                        S.sect[0] / passes, S.sect[1] / passes, S.sect[2] / passes, S.sect[3] / passes,
                        S.sect[4] / passes, S.sect[5] / passes,
                        (S.sect[0] + S.sect[1] + S.sect[2] + S.sect[3] + S.sect[4] + S.sect[5]) / passes);
        if (S.m4[0] + S.m4[1] + S.m4[2] + S.m4[3] > 0)
            std::printf("       routed MoE ms/pass: router+publish %.2f + wait for the host plan %.2f + wait for copies %.2f "
                        "+ expert kernel %.2f\n", S.m4[0] / passes, S.m4[1] / passes, S.m4[2] / passes, S.m4[3] / passes);
        if (S.ple_calls)
            std::printf("       PLE host gather ms/pass: %.2f (%.1f calls, %.0f table rows; wait %.2f, phases hits %.2f "
                        "copy+put %.2f insert %.2f)\n", S.ple_ms / passes, S.ple_calls / passes, S.ple_rows / passes,
                        S.ple_wait / passes, S.ple_phase[0] / passes, S.ple_phase[1] / passes, S.ple_phase[2] / passes);
        if (S.dn)
            std::printf("       driver ms/pass: split %.2f + CPU start %.2f + copies and plan %.2f (%.1f layers/pass)\n",
                        S.d3[0] / passes, S.d3[1] / passes, S.d3[2] / passes, S.dn / passes);
        if (!do_plain) {
            std::printf("tokens identical to plain greedy: not checked (TRUSS_BENCH_PLAIN=0)\n");
            return 0;
        }
        std::printf("tokens identical to plain greedy: %d of %d  %s\n", S.identical, S.compared,
                    S.identical == S.compared ? "PASS" : "FAIL");
        return S.identical == S.compared ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}

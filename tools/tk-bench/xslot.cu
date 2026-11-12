// Stage I3/I4 (docs/LANES-EXECUTOR.md): are rows of SEVERAL sequence slots in ONE pass cheaper than one pass per slot,
// and when a cross-slot row's token differs from that slot decoding alone - is it a BUG or just reduction order?
//
// Loads the model with the served split (TRUSS_LAYER_SPLIT=24 on device 1, so TRUSS_LAYER_SPLIT_DEVICE=1 and
// CUDA_VISIBLE_DEVICES=1,2 as the live server has them), gives S sequence slots S different real prompts, then for
// S = 1, 2, 4, 8 runs decode passes where ONE pass carries one row of each of the S slots (Pipeline::xrows, gated by
// Options::xslot / TRUSS_XSLOT). Greedy argmax, no drafts and no MTP: this measures the pass, not speculation.
//
// Correctness gate (two modes):
//   free (default, I3): row r's token at every step must equal the token slot r produced decoding ALONE. A single
//     divergence changes what the two arms feed themselves afterwards, so one early flip can cascade.
//   --teacher (I4): every step feeds BOTH arms the SOLO arm's token, so a mismatch cannot cascade. For every row and
//     step the bench logs both argmax ids (device and host), the solo arm's top1-top2 logit margin and the max
//     |logit diff| over the vocabulary. A mismatch with a big solo margin (> 0.5) is a bug; a mismatch whose margin is
//     tiny is the argmax sitting on a tie that fp reduction order can flip.
//
// Layer bisect (I4, env TRUSS_XSLOT_DUMP = "all" | "none" | a comma list of GLOBAL layer indices): after the teacher
// gate found its first mismatching step k, the bench replays BOTH arms to step k-1 and k and captures each row's
// residual after every layer (Pipeline::xrows / Pipeline::run's LayerHook, which only runs while this is set), then
// prints per layer the max |solo - batched| over the rows: the first layer over 1e-2 names the block. With
// TRUSS_XSLOT_DUMP_DIR set it also writes the raw rows to <dir>/xdump-<S>-step<step>-l<layer>-r<row>-<arm>.f32.
//
// Timing: per-pass ms (mean/median/min/max) for the batched arm and, as the baseline, the same S slots run as S solo
// passes; both aggregate tok/s and per-slot tok/s. The section split (TRUSS_PROFILE_SECTIONS / TRUSS_SECT_CSV) is
// printed per S per arm, and each phase prints how many CSV lines each stage has written so far, so the per-stage
// files (TRUSS_SECT_CSV.d0 / .d1) can be sliced per phase. The teacher gate and the dump are NOT timed and never run
// inside a timed phase.
//
// usage: tk-bench-xslot <model.gguf> <prompts> [steps=64] [n_ctx=196608] [chunk=8192] [usage|-] [sizes=1,2,4,8]
//                       [plen=1024] [warm=8] [--teacher] [--gate-log=<path>]
// I8 flags:
//   --mtp=<path>   the MTP drafter's gguf (enables drafts; needs --drafts with a nonzero entry).
//   --drafts=<list>  per size (same length as sizes): drafts per slot per pass. A config with d > 0 runs ONE pass
//              per step over S*(1+d) rows (1 + d per slot, Pipeline::xverify), greedily accepts each slot's draft
//              prefix and takes the bonus token (Pipeline::xaccept). Reported per config: pass_ms, aggregate tok/s
//              (accepted tokens per pass / pass time) and the acceptance rate (accepted / proposed drafts). Its
//              gate: every emitted token vs the solo reference, teacher-resynced on a mismatch (no cascade).
//   <prompts>  comma-separated prompt entries; each is a raw int32-id file (@path, as tk-bench-decode takes) with an
//              optional slice: @path[:off[:len]]. Slot r uses entry r % n_entries, so ONE entry with an offset per
//              slot (e.g. "@code.i32:0,@code.i32:4096,...") is fine; the served prompts come from lanes-e2/w1/in.
//   --teacher  the non-cascading gate above (implies the free gate is replaced by it).
//   --gate-log=<path>  where the per-row per-step CSV goes (default: <dir of TRUSS_SECT_CSV>/xslot-gate.csv, else
//              ./xslot-gate.csv, and it is only written with --teacher).
#include "core/cuda_check.h"
#include "engine/model.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "formats/gguf.h"
#include "kernels/sampling/argmax.cuh"
#include "runtime/expert_store.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <fcntl.h>    // I7g: stderr_to() - the per-run SPLIT audit files
#include <unistd.h>

using namespace truss;

namespace {

struct Stat {
    double mean = 0, med = 0, lo = 0, hi = 0;
    void feed(std::vector<double> v)
    {
        std::sort(v.begin(), v.end());
        double s = 0;
        for (double x : v) s += x;
        mean = s / v.size(), med = v[v.size() / 2], lo = v.front(), hi = v.back();
    }
};

// one prompt entry: "@file[:off[:len]]" (the ids are raw int32s, like tk-bench-decode's @file)
std::vector<int32_t> load_entry(const std::string & spec, int plen)
{
    std::string s = spec[0] == '@' ? spec.substr(1) : spec;
    size_t o = std::string::npos, l = std::string::npos;
    const size_t c2 = s.rfind(':');
    if (c2 != std::string::npos) {
        l = std::strtoul(s.c_str() + c2 + 1, nullptr, 10);
        const size_t c1 = s.rfind(':', c2 - 1);
        if (c1 != std::string::npos) o = std::strtoul(s.c_str() + c1 + 1, nullptr, 10);
        s = s.substr(0, c1 != std::string::npos ? c1 : c2);
    }
    FILE * fp = std::fopen(s.c_str(), "rb");
    if (!fp) throw std::runtime_error("cannot open prompt file " + s);
    std::fseek(fp, 0, SEEK_END);
    const long bytes = std::ftell(fp);
    std::fseek(fp, 0, SEEK_SET);
    const long have = bytes / 4;
    if (o == std::string::npos) o = 0;
    if (l == std::string::npos || l == 0) l = plen;
    if ((long) o >= have) throw std::runtime_error(s + ": offset past the end of the file (" + std::to_string(have) +
                                                    " ids)");
    l = std::min<long>(l, have - (long) o);
    std::vector<int32_t> v(l);
    std::fseek(fp, (long) o * 4, SEEK_SET);
    if (std::fread(v.data(), 4, l, fp) != (size_t) l) throw std::runtime_error(s + ": short read");
    std::fclose(fp);
    if (l < plen) std::fprintf(stderr, "xslot: %s has %ld ids from offset %ld, less than plen %d\n", s.c_str(), l, o,
                               plen);
    return v;
}

long count_lines(const std::string & p)
{
    FILE * fp = std::fopen(p.c_str(), "rb");
    if (!fp) return -1;
    long n = 0;
    int c;
    while ((c = fgetc(fp)) != EOF) n += c == '\n';
    std::fclose(fp);
    return n;
}

std::vector<std::string> split(const char * s, char sep)
{
    std::vector<std::string> out;
    std::string cur;
    for (const char * p = s;; ++p) {
        if (*p == sep || !*p) {
            if (!cur.empty()) out.push_back(cur);
            cur.clear();
            if (!*p) break;
        } else cur += *p;
    }
    return out;
}

// the top two of one logits row, ties broken to the LOWER id (so both arms are judged the same way)
struct Top2 {
    int i1 = 0, i2 = 0;
    float v1 = -1e30f, v2 = -1e30f;
    float margin() const { return v1 - v2; }
};
Top2 top2(const float * v, int n)
{
    Top2 t;
    for (int i = 0; i < n; ++i) {
        const float x = v[i];
        if (x > t.v1) {
            t.v2 = t.v1, t.i2 = t.i1;
            t.v1 = x, t.i1 = i;
        } else if (x > t.v2) {
            t.v2 = x, t.i2 = i;
        }
    }
    return t;
}

// TRUSS_XSLOT_DUMP: "all" / "none" / "" -> every / no layer, else a comma list of GLOBAL layer indices
std::vector<int> parse_layers(const char * s, int n_layer)
{
    std::vector<int> out;
    if (!s || !*s || !strcmp(s, "none") || !strcmp(s, "0n")) return out;
    if (!strcmp(s, "all")) {
        out.resize(n_layer);
        for (int i = 0; i < n_layer; ++i) out[i] = i;
        return out;
    }
    for (const auto & e : split(s, ',')) {
        const int v = std::atoi(e.c_str());
        if (v >= 0 && v < n_layer) out.push_back(v);
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

}  // namespace

// I7g: with TRUSS_MOE_AUDIT=3 the engine prints one SPLIT line per MoE call to stderr; the two solo runs of the
// noise floor need their lines apart, so the bench points fd 2 at its own file per run and resets the engine's
// per-run line budget (moe_serve.cu) at each swap.
extern "C" void truss_moe_split_audit_reset();
int stderr_to(const std::string & path)   // fd 2 -> path; returns the saved fd (-1 if the open failed)
{
    std::fflush(stderr);
    const int save = ::dup(2);
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return -1;
    ::dup2(fd, 2);
    ::close(fd);
    return save;
}
void stderr_back(int save)
{
    std::fflush(stderr);
    ::dup2(save, 2);
    ::close(save);
}

int main(int argc, char ** argv)
{
    if (argc < 3) {
        std::fprintf(stderr,
                     "usage: %s <model.gguf> <prompts> [steps] [n_ctx] [chunk] [usage|-] [sizes] [plen] [warm] "
                     "[--teacher] [--gate-log=<path>]\n",
                     argv[0]);
        return 2;
    }
    // ---- flags (anywhere in the line); everything else is positional, in the order above
    bool teacher = false, solo2 = false;   // solo2 (I5): the noise floor - the solo arm twice, compared with itself
    std::string gate_log_opt, mtp_path;    // I8: --mtp=<path> + --drafts=<list> (one entry per size)
    std::vector<int> drafts;
    std::vector<const char *> pos;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--teacher")) teacher = true;
        else if (!strcmp(argv[i], "--solo2")) solo2 = teacher = true;   // needs run 1's logits, so it implies teacher
        else if (!strncmp(argv[i], "--gate-log=", 11)) gate_log_opt = argv[i] + 11;
        else if (!strcmp(argv[i], "--gate-log")) { /* the path is the next arg */ }
        else if (!strncmp(argv[i], "--mtp=", 6)) mtp_path = argv[i] + 6;
        else if (!strncmp(argv[i], "--drafts=", 9))
            for (const auto & s : split(argv[i] + 9, ',')) drafts.push_back(std::atoi(s.c_str()));
        else pos.push_back(argv[i]);
    }
    if (pos.size() < 2) {
        std::fprintf(stderr, "xslot: needs <model.gguf> and <prompts>\n");
        return 2;
    }
    auto pa = [&](size_t i) { return i < pos.size() ? pos[i] : nullptr; };   // positional accessor
    try {
        const int steps = pa(2) ? std::atoi(pa(2)) : 64;
        const int n_ctx = pa(3) ? std::atoi(pa(3)) : 196608, chunk = pa(4) ? std::atoi(pa(4)) : 8192;
        const int plen = pa(7) ? std::atoi(pa(7)) : 1024;
        const int warm = pa(8) ? std::atoi(pa(8)) : 8;
        std::vector<int> sizes;
        for (const auto & s : split(pa(6) ? pa(6) : "1,2,4,8", ',')) sizes.push_back(std::atoi(s.c_str()));
        if (sizes.empty()) throw std::runtime_error("no sizes");
        if (drafts.empty()) drafts.assign(sizes.size(), 0);
        engine::require(drafts.size() == sizes.size(), "--drafts needs one entry per size");
        const int maxd = *std::max_element(drafts.begin(), drafts.end());
        engine::require(maxd == 0 || !mtp_path.empty(), "--drafts with a nonzero entry needs --mtp=<path>");
        for (size_t i = 0; i < sizes.size(); ++i)
            engine::require(sizes[i] * (1 + drafts[i]) <= engine::Pipeline::fetch_rows(),
                            "xslot: S * (1 + d) must fit one decode-size pass (S=" + std::to_string(sizes[i]) +
                                " d=" + std::to_string(drafts[i]) + ")");

        const auto file = gguf::File::open(pa(0));
        if (const char * ov = std::getenv("TRUSS_EXPERT_OVERLAY")) file->overlay_list(ov);   // X3.1 experts (#118)
        engine::DrafterFiles df;   // I8: empty path = no drafter at all (the d=0 arms)
        df.path = mtp_path;
        const auto fam = engine::open_family(*file, df);
        const int n_vocab = fam->n_vocab(), n_layer = fam->n_layer(), res_w = fam->res_width();

        engine::Options o;
        engine::apply_env(o);   // the served env: TRUSS_LAYER_SPLIT(+_DEVICE), TRUSS_ACT, TRUSS_PCIE_FRAC, ...
        o.xslot = true;         // this bench exists to measure the cross-slot pass; everything else keeps the default
        if (maxd > 0) {
            o.spec_rows = 1 + maxd;   // the verify windows' raw-row buffers (1 token + d drafts per slot)
            o.xslot_mixer = false;    // a tentative cross-slot pass runs the per-row state path (I3)
        }
        const int smax = *std::max_element(sizes.begin(), sizes.end());
        o.slots = std::max(o.slots, smax);
        engine::require(o.slots >= smax, "xslot: TRUSS_SLOTS must cover the largest S");
        engine::require(smax <= engine::Pipeline::fetch_rows(), "xslot: S must fit one decode-size pass");
        if (pa(5) && std::string(pa(5)) != "-")
            o.expert_usage = runtime::ExpertStore::load_usage(pa(5), fam->n_layer(), fam->n_expert());

        std::vector<std::vector<int32_t>> prompts;
        for (const auto & e : split(pa(1), ',')) prompts.push_back(load_entry(e, plen));
        if (prompts.empty()) throw std::runtime_error("no prompts");
        std::fprintf(stderr, "xslot: %d prompt entries, %d ids each, S in {", (int) prompts.size(), plen);
        for (size_t i = 0; i < sizes.size(); ++i) std::fprintf(stderr, "%s%d", i ? "," : "", sizes[i]);
        std::fprintf(stderr, "}, %d steps%s", steps, teacher ? " + teacher gate" : "");
        if (maxd > 0) {
            std::fprintf(stderr, ", drafts per size {");
            for (size_t i = 0; i < drafts.size(); ++i) std::fprintf(stderr, "%s%d", i ? "," : "", drafts[i]);
            std::fprintf(stderr, "} (MTP %s, spec_rows %d)", mtp_path.c_str(), o.spec_rows);
        }
        std::fprintf(stderr, "\n");

        // I4 layer bisect: which layers to capture, and where the raw rows go (empty dir: summary only)
        std::vector<int> dump_layers = parse_layers(std::getenv("TRUSS_XSLOT_DUMP"), n_layer);
        std::string dump_dir = std::getenv("TRUSS_XSLOT_DUMP_DIR") ? std::getenv("TRUSS_XSLOT_DUMP_DIR") : "";
        std::fprintf(stderr, "xslot: TRUSS_XSLOT_DUMP=%s -> %d of %d layers, raw dir %s\n",
                     std::getenv("TRUSS_XSLOT_DUMP") ? std::getenv("TRUSS_XSLOT_DUMP") : "(unset)",
                     (int) dump_layers.size(), n_layer, dump_dir.empty() ? "(none)" : dump_dir.c_str());

        float * logits;
        int * next_d, * next_h;
        TRUSS_CUDA(cudaMalloc(&logits, sizeof(float) * (size_t) smax * n_vocab));
        TRUSS_CUDA(cudaMalloc(&next_d, sizeof(int) * smax));
        TRUSS_CUDA(cudaMallocHost(&next_h, sizeof(int) * smax));
        cudaStream_t dstream = nullptr;   // the dump's own non-blocking stream: never the legacy one
        TRUSS_CUDA(cudaStreamCreateWithFlags(&dstream, cudaStreamNonBlocking));
        engine::Pipeline f(*fam, n_ctx, chunk, o);
        std::printf("xslot: %d of %d experts resident, ring %.2f GB, %d slots x %d positions\n", f.hot_experts(),
                    fam->n_expert() * fam->n_layer(), f.experts()->ring_bytes() / 1e9, f.slots(), f.seq_ctx());

        const std::string csv = std::getenv("TRUSS_SECT_CSV") ? std::getenv("TRUSS_SECT_CSV") : "";
        auto phase = [&](const char * what, int S) {
            if (csv.empty()) return;
            std::fflush(nullptr);   // the stages' CSV streams live in THIS process: flush them before counting lines
            std::printf("xslot: phase %s S=%d csv_lines d0=%ld d1=%ld\n", what, S, count_lines(csv + ".d0"),
                        count_lines(csv + ".d1"));
            std::fflush(stdout);
        };
        auto sections = [&](const char * arm, int S, double passes) {
            double s6[6], s4[4];
            f.section_ms(s6, true), f.section_moe_ms(s4, true);
            std::printf("xslot: S=%d %s sect/pass ms ple_attn_mix=%.3f mixer=%.3f hc_mix=%.3f moe_total=%.3f "
                        "shared=%.3f combine=%.3f | moe router=%.3f wait_plan=%.3f wait_copies=%.3f expert=%.3f\n",
                        S, arm, s6[0] / passes, s6[1] / passes, s6[2] / passes, s6[3] / passes, s6[4] / passes,
                        s6[5] / passes, s4[0] / passes, s4[1] / passes, s4[2] / passes, s4[3] / passes);
        };

        std::vector<int32_t> cur(smax), row_slot(smax);
        std::vector<int32_t> tok(smax);
        std::vector<std::vector<int32_t>> ref((size_t) smax);
        std::vector<float> xh((size_t) smax * n_vocab);   // the batched arm's logits, host copy (teacher mode)
        // the gate CSV (teacher mode only): one line per S, row and step
        std::string gate_log = gate_log_opt;
        if (gate_log.empty() && teacher)
            gate_log = csv.empty() ? "xslot-gate.csv" : csv.substr(0, csv.find_last_of('/') + 1) + "xslot-gate.csv";
        FILE * glog = teacher ? std::fopen(gate_log.c_str(), "w") : nullptr;
        if (teacher)
            std::printf("xslot: teacher gate ON, per-row per-step log %s (%s)\n", gate_log.c_str(),
                        glog ? "open" : "CANNOT OPEN");
        if (glog)
            std::fprintf(glog, "S,row,step,solo_tok,x_tok,solo_host_top1,solo_margin,x_host_top1,x_margin,max_logit_"
                               "diff,match\n");
        // I5: the noise-floor log, same columns, next to the gate log
        FILE * s2log = nullptr;
        std::string s2dir;   // I7g: where the two solo runs' SPLIT stderr files go (the solo2 CSV's directory)
        if (solo2 && !gate_log.empty()) {
            std::string p2 = gate_log;
            const size_t at = p2.find("xslot-gate.csv");
            if (at != std::string::npos) p2.replace(at, 14, "xslot-solo2.csv");   // <dir>/xslot-solo2.csv
            else p2 += ".solo2.csv";
            const size_t sl = p2.find_last_of('/');
            s2dir = sl == std::string::npos ? "." : p2.substr(0, sl);
            s2log = std::fopen(p2.c_str(), "w");
            std::printf("xslot: solo2 (noise floor) ON, per-row per-step log %s (%s)\n", p2.c_str(),
                        s2log ? "open" : "CANNOT OPEN");
            if (s2log)
                std::fprintf(s2log, "S,row,step,solo_tok,x_tok,solo_host_top1,solo_margin,x_host_top1,x_margin,"
                                    "max_logit_diff,match\n");
        }

        for (size_t ci = 0; ci < sizes.size(); ++ci) {
            const int S = sizes[ci], d = drafts[ci];   // I8: d drafts per slot per pass (0: the pure xrows arm)
            for (int r = 0; r < S; ++r) row_slot[r] = r;
            std::vector<const std::vector<int32_t> *> p((size_t) S);
            for (int r = 0; r < S; ++r) p[r] = &prompts[r % prompts.size()];

            // --- the reference: each slot decoding ALONE, greedy, no drafts. In teacher mode also keep the logits
            //     that produced each token: they give the solo top1-top2 margin and the max |logit diff|.
            const size_t step_vocab = (size_t) S * n_vocab;
            std::vector<float> solo_h(teacher ? (size_t) steps * step_vocab : 0);
            phase("reference-solo", S);
            // I7g: solo run 1's SPLIT audit lines get their own file, so the two runs can be diffed
            int save_a = -1;
            if (solo2 && !s2dir.empty()) {
                truss_moe_split_audit_reset();
                save_a = stderr_to(s2dir + "/solo-a.stderr");
            }
            for (int r = 0; r < S; ++r) {
                f.reset(r);
                f.prompt(r, p[r]->data(), (int) p[r]->size(), chunk, nullptr, nullptr);
                f.select(r);
                f.head(((int) p[r]->size() - 1) % chunk, 1, logits);
                sampling::argmax(logits, n_vocab, next_d, f.stream());
                TRUSS_CUDA(cudaMemcpyAsync(next_h, next_d, 4, cudaMemcpyDeviceToHost, f.stream()));
                TRUSS_CUDA(cudaStreamSynchronize(f.stream()));
                int32_t t = *next_h;
                ref[r].clear();
                for (int i = 0; i < steps; ++i) {   // one slot, one row per pass: the S=1 path the server uses
                    f.select(r);
                    f.run(&t, 1);
                    f.head(0, 1, logits);
                    if (teacher)   // the logits of THIS step, for step i's margin / logit-diff comparison
                        TRUSS_CUDA(cudaMemcpyAsync(&solo_h[(size_t) i * step_vocab + (size_t) r * n_vocab], logits,
                                                   sizeof(float) * n_vocab, cudaMemcpyDeviceToHost, f.stream()));
                    sampling::argmax(logits, n_vocab, next_d, f.stream());
                    TRUSS_CUDA(cudaMemcpyAsync(next_h, next_d, 4, cudaMemcpyDeviceToHost, f.stream()));
                    TRUSS_CUDA(cudaStreamSynchronize(f.stream()));
                    t = *next_h;
                    ref[r].push_back(t);
                }
            }
            if (save_a >= 0) stderr_back(save_a);   // I7g: run 1's SPLIT lines end with the file

            // --- the batched arm: one pass per step, one row per slot; every row checked against its own reference
            const auto restart = [&](void) {
                for (int r = 0; r < S; ++r) {
                    f.reset(r);
                    f.prompt(r, p[r]->data(), (int) p[r]->size(), chunk, nullptr, nullptr);
                    f.select(r);
                    f.head(((int) p[r]->size() - 1) % chunk, 1, logits);
                    sampling::argmax(logits, n_vocab, next_d, f.stream());
                    TRUSS_CUDA(cudaMemcpyAsync(next_h, next_d, 4, cudaMemcpyDeviceToHost, f.stream()));
                    TRUSS_CUDA(cudaStreamSynchronize(f.stream()));
                    cur[r] = *next_h;
                }
            };

            // --- I8: MTP drafts on the cross-slot pass. Each pass: d greedy drafts per slot (the MTP block), ONE
            //     verify pass over the grouped rows (1 + d per slot), accept each slot's draft prefix whose token
            //     equals that row's argmax, plus the bonus token. Gate: emitted tokens vs the solo reference,
            //     teacher-resynced on a mismatch so nothing cascades.
            if (d > 0) {
                constexpr int WW = 9;   // 1 + up to 8 drafts per slot
                std::vector<int32_t> win((size_t) S * WW), toks(smax);
                std::vector<int> rslot(smax), nwr(smax), nacc(smax), kpos(smax, 0);
                long emitted = 0, acc = 0, prop = 0, bad = 0;
                int bad_r = -1, bad_i = -1, bad_got = -1, bad_want = -1;
                const auto draft_pass = [&](bool check) -> double {
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int r = 0; r < S; ++r) {   // the drafter chains d rows per slot (greedy, min_p off)
                        f.select(r);
                        win[(size_t) r * WW] = cur[r];
                        nwr[r] = f.draft(cur[r], d, win.data() + (size_t) r * WW + 1);
                    }
                    int T = 0;   // grouped rows: slot ascending, that slot's window first
                    for (int r = 0; r < S; ++r)
                        for (int j = 0; j <= nwr[r]; ++j) {
                            toks[T] = win[(size_t) r * WW + j];
                            rslot[T] = r;
                            ++T;
                        }
                    f.xverify(toks.data(), rslot.data(), T, logits);
                    for (int t = 0; t < T; ++t)
                        sampling::argmax(logits + (size_t) t * n_vocab, n_vocab, next_d + t, f.stream());
                    TRUSS_CUDA(cudaMemcpyAsync(next_h, next_d, sizeof(int) * T, cudaMemcpyDeviceToHost, f.stream()));
                    TRUSS_CUDA(cudaStreamSynchronize(f.stream()));
                    int base = 0;
                    for (int r = 0; r < S; ++r) {   // greedy prefix accept: draft j counts iff row j-1's argmax = it
                        int a = 0;
                        while (a < nwr[r] && next_h[base + a] == win[(size_t) r * WW + 1 + a]) ++a;
                        const int32_t bonus = next_h[base + a];   // row a's argmax: the free token after the prefix
                        nacc[r] = 1 + a;
                        base += 1 + nwr[r];
                        acc += a, prop += nwr[r], emitted += 1 + a;
                        bool resync = false;
                        if (check) {   // emitted token j (1..a+1) vs ref[k + j - 1]; k = rows committed after the prompt
                            for (int j = 1; j <= a + 1; ++j) {
                                const int32_t got = j <= a ? win[(size_t) r * WW + j] : bonus;
                                if (kpos[r] < steps) {
                                    if (got != ref[r][kpos[r]] && bad == 0)
                                        bad_r = r, bad_i = kpos[r], bad_got = got, bad_want = ref[r][kpos[r]];
                                    resync = resync || got != ref[r][kpos[r]];   // a mismatch: feed the teacher's token
                                    bad += got != ref[r][kpos[r]];
                                }
                                ++kpos[r];
                            }
                        }
                        cur[r] = resync ? ref[r][std::min(kpos[r] - 1, steps - 1)] : bonus;
                    }
                    f.xaccept(nacc.data());
                    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                };
                restart();
                phase("mtp-warm", S);
                for (int i = 0; i < warm; ++i) draft_pass(false);
                phase("mtp-timed", S);
                restart();
                std::fill(kpos.begin(), kpos.end(), 0);
                emitted = acc = prop = bad = 0;
                bad_r = bad_i = bad_got = bad_want = -1;
                std::vector<double> ms;
                for (int i = 0; i < steps; ++i) ms.push_back(draft_pass(true));
                Stat x;
                x.feed(ms);
                const double tok_pass = (double) emitted / steps;
                std::printf("xslot: S=%d d=%d arm=mtp pass_ms mean=%.3f median=%.3f min=%.3f max=%.3f tok/pass=%.2f "
                            "tok_s_agg=%.1f tok_s_per_slot=%.1f accept_rate=%.3f acc_per_pass=%.2f drafts_pass=%.2f\n",
                            S, d, x.mean, x.med, x.lo, x.hi, tok_pass, 1e3 * tok_pass / x.mean,
                            1e3 * tok_pass / x.mean / S, prop ? (double) acc / prop : 0.0, (double) acc / steps,
                            (double) prop / steps);
                std::printf("xslot: S=%d d=%d mtp gate emitted=%ld mismatches=%ld %s\n", S, d, emitted, bad,
                            bad ? "FIRST MISMATCH" : "OK (every emitted token = that slot decoding alone)");
                if (bad)
                    std::printf("xslot: S=%d d=%d mtp gate first mismatch row=%d ref_index=%d got=%d want=%d\n", S, d,
                                bad_r, bad_i, bad_got, bad_want);
                sections("mtp", S, steps);
                phase("mtp-end", S);
                std::fflush(stdout);
                continue;   // the xrows/teacher/dump/solo2/solo body answers the d=0 questions
            }

            restart();
            phase("xrows-warm", S);
            for (int i = 0; i < warm; ++i) {
                for (int r = 0; r < S; ++r) tok[r] = cur[r];
                f.xrows(tok.data(), row_slot.data(), S, logits);
                for (int r = 0; r < S; ++r)
                    sampling::argmax(logits + (size_t) r * n_vocab, n_vocab, next_d + r, f.stream());
                TRUSS_CUDA(cudaMemcpyAsync(next_h, next_d, sizeof(int) * S, cudaMemcpyDeviceToHost, f.stream()));
                TRUSS_CUDA(cudaStreamSynchronize(f.stream()));
                for (int r = 0; r < S; ++r) cur[r] = next_h[r];
            }
            phase("xrows-timed", S);
            restart();   // the timed arm starts where the reference did, so the positions match its steps
            long bad = 0;
            int bad_row = -1, bad_step = -1, bad_got = -1, bad_want = -1;
            std::vector<double> ms;
            for (int i = 0; i < steps; ++i) {
                for (int r = 0; r < S; ++r) tok[r] = cur[r];
                const auto t0 = std::chrono::steady_clock::now();
                f.xrows(tok.data(), row_slot.data(), S, logits);
                for (int r = 0; r < S; ++r)
                    sampling::argmax(logits + (size_t) r * n_vocab, n_vocab, next_d + r, f.stream());
                TRUSS_CUDA(cudaMemcpyAsync(next_h, next_d, sizeof(int) * S, cudaMemcpyDeviceToHost, f.stream()));
                TRUSS_CUDA(cudaStreamSynchronize(f.stream()));
                ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                for (int r = 0; r < S; ++r) {
                    cur[r] = next_h[r];
                    if (next_h[r] != ref[r][i] && bad == 0)
                        bad_row = r, bad_step = i, bad_got = next_h[r], bad_want = ref[r][i];
                    bad += next_h[r] != ref[r][i];
                }
            }
            Stat x;
            x.feed(ms);
            std::printf("xslot: S=%d arm=xrows pass_ms mean=%.3f median=%.3f min=%.3f max=%.3f tok_s_agg=%.1f "
                        "tok_s_per_slot=%.1f\n",
                        S, x.mean, x.med, x.lo, x.hi, 1e3 * S / x.mean, 1e3 / x.mean);
            std::printf("xslot: S=%d gate rows=%d mismatches=%ld %s\n", S, S * steps, bad,
                        bad ? "FIRST MISMATCH" : "OK (every row = that slot alone)");
            if (bad)
                std::printf("xslot: S=%d gate first mismatch row=%d step=%d batched=%d alone=%d\n", S, bad_row, bad_step,
                            bad_got, bad_want);
            sections("xrows", S, steps);
            phase("xrows-end", S);

            // ================= I4: the TEACHER gate - both arms fed the solo arm's token, so nothing cascades ====
            int first_bad_step = -1;
            int first_big_step = -1;   // I6: first mismatch with solo margin > 0.5 - the BUG step; the dump prefers
                                       // it, so an early near-tie cannot hide the big-margin step
            if (teacher && S >= 1) {
                phase("teacher-gate", S);
                restart();   // the batched arm starts where the reference did: same prompt, same position
                long t_bad = 0, t_small = 0, t_big = 0, t_tie = 0;
                double max_margin_bad = 0, max_diff_all = 0, max_diff_bad = 0;
                int b_row = -1, b_step = -1, b_got = -1, b_want = -1;
                double b_margin = 0, b_diff = 0;
                for (int i = 0; i < steps; ++i) {
                    for (int r = 0; r < S; ++r)   // the teacher: the SOLO arm's own token at this step
                        tok[r] = i == 0 ? cur[r] : ref[r][i - 1];
                    f.xrows(tok.data(), row_slot.data(), S, logits);
                    for (int r = 0; r < S; ++r)
                        sampling::argmax(logits + (size_t) r * n_vocab, n_vocab, next_d + r, f.stream());
                    TRUSS_CUDA(cudaMemcpyAsync(next_h, next_d, sizeof(int) * S, cudaMemcpyDeviceToHost, f.stream()));
                    TRUSS_CUDA(cudaMemcpyAsync(xh.data(), logits, sizeof(float) * step_vocab, cudaMemcpyDeviceToHost,
                                               f.stream()));
                    TRUSS_CUDA(cudaStreamSynchronize(f.stream()));
                    for (int r = 0; r < S; ++r) {
                        const float * sl = &solo_h[(size_t) i * step_vocab + (size_t) r * n_vocab];
                        const float * xl = xh.data() + (size_t) r * n_vocab;
                        const Top2 st = top2(sl, n_vocab), xt = top2(xl, n_vocab);
                        double md = 0;
                        for (int v = 0; v < n_vocab; ++v) md = std::max<double>(md, std::fabs(sl[v] - xl[v]));
                        const int want = ref[r][i], got = next_h[r];
                        const bool mismatch = got != want;
                        if (mismatch) {
                            t_bad++;
                            t_small += st.margin() < 0.05f;
                            t_big += st.margin() > 0.5f;
                            t_tie += xt.i1 == st.i1;   // the host argmax of both rows agree: the flip is the kernel's tie
                            max_margin_bad = std::max(max_margin_bad, (double) st.margin());
                            max_diff_bad = std::max(max_diff_bad, md);
                            if (first_bad_step < 0) first_bad_step = i;
                            if (first_big_step < 0 && st.margin() > 0.5f) first_big_step = i;
                            if (b_row < 0)
                                b_row = r, b_step = i, b_got = got, b_want = want, b_margin = st.margin(), b_diff = md;
                        }
                        max_diff_all = std::max(max_diff_all, md);
                        if (glog)
                            std::fprintf(glog, "%d,%d,%d,%d,%d,%d,%.6g,%d,%.6g,%.6g,%d\n", S, r, i, want, got, st.i1,
                                         st.margin(), xt.i1, xt.margin(), md, mismatch ? 0 : 1);
                    }
                }
                if (glog) std::fflush(glog);
                std::printf("xslot: S=%d teacher rows=%d mismatches=%ld margin_lt_0.05=%ld margin_gt_0.5=%ld "
                            "host_argmax_agree=%ld max_solo_margin_of_mismatch=%.4f max_logit_diff_all=%.6g "
                            "max_logit_diff_of_mismatch=%.6g\n",
                            S, S * steps, t_bad, t_small, t_big, t_tie, max_margin_bad, max_diff_all, max_diff_bad);
                std::printf("xslot: S=%d teacher verdict %s\n", S,
                            t_bad == 0       ? "EXACT (every row = that slot alone, fed the same tokens)"
                            : t_big ?        "BUG (a mismatch with solo margin > 0.5)"
                            : t_bad == t_small ? "REDUCTION ORDER (every mismatch has solo margin < 0.05)"
                                     : "MIXED (mismatches between margin 0.05 and 0.5)");
                if (b_row >= 0)
                    std::printf("xslot: S=%d teacher first mismatch row=%d step=%d batched=%d alone=%d "
                                "solo_margin=%.4f max_logit_diff=%.6g\n",
                                S, b_row, b_step, b_got, b_want, b_margin, b_diff);
                phase("teacher-end", S);
            }

            // ================= I4: the layer bisect - replay both arms and dump each row's residual ================
            if (teacher && !dump_layers.empty() && first_bad_step >= 0) {
                const int bad_k = first_big_step >= 0 ? first_big_step : first_bad_step;   // I6: dump the BUG step
                const int st_lo = std::max(0, bad_k - 1), st_hi = bad_k;   // k-1 as the control
                const int n_steps = st_hi - st_lo + 1;
                std::printf("xslot: S=%d dump steps %d..%d (first mismatch step=%d, first margin>0.5 step=%d), %d "
                            "layers%s\n",
                            S, st_lo, st_hi, first_bad_step, first_big_step, (int) dump_layers.size(),
                            dump_dir.empty() ? "" : (", raw to " + dump_dir).c_str());
                phase("dump-replay", S);
                // one capture block per (step, layer, arm): [step - st_lo][layer][row][res_w]
                std::vector<float> capA((size_t) n_steps * dump_layers.size() * S * res_w),
                    capB(capA.size());
                auto slot_of = [&](std::vector<float> & cap, int si, size_t li, int row) {
                    return cap.data() + ((size_t) si * dump_layers.size() + li) * S * res_w + (size_t) row * res_w;
                };
                // the hook fires per stage thread for that stage's GLOBAL layers, after a g.sync() of its stream.
                // cur_cap / cur_row0 say which arm is running and where its row t belongs: the batched pass has row t
                // = t, a solo pass has one row, the slot we are replaying.
                std::vector<float> * cur_cap = nullptr;
                int cur_step = -1, cur_row0 = 0;
                auto hook = [&](int layer, const float * res, int T) {
                    if (cur_step < st_lo || cur_step > st_hi || !cur_cap) return;
                    const int si = cur_step - st_lo;
                    auto it = std::lower_bound(dump_layers.begin(), dump_layers.end(), layer);
                    if (it == dump_layers.end() || *it != layer) return;
                    const size_t li = (size_t)(it - dump_layers.begin());
                    for (int t = 0; t < T; ++t) {
                        TRUSS_CUDA(cudaMemcpyAsync(slot_of(*cur_cap, si, li, cur_row0 + t), res + (size_t) t * res_w,
                                                   sizeof(float) * res_w, cudaMemcpyDeviceToHost, dstream));
                        TRUSS_CUDA(cudaStreamSynchronize(dstream));
                    }
                };
                // arm B: the batched pass, teacher-fed, steps 0..st_hi. The teacher token is the REFERENCE run's
                // token, not this replay's own next token: with a hook set the layer's closing combine runs
                // unfolded, so a replay's own tokens could drift and the two arms would no longer share their inputs.
                restart();
                for (int i = 0; i <= st_hi; ++i) {
                    for (int r = 0; r < S; ++r) tok[r] = i == 0 ? cur[r] : ref[r][i - 1];
                    cur_cap = &capB, cur_step = i, cur_row0 = 0;
                    f.xrows(tok.data(), row_slot.data(), S, nullptr, hook);
                    cur_step = -1, cur_cap = nullptr;
                }
                // arm A: the same teacher-fed tokens, one solo pass per slot, captured the same way
                for (int r = 0; r < S; ++r) {
                    f.reset(r);
                    f.prompt(r, p[r]->data(), (int) p[r]->size(), chunk, nullptr, nullptr);
                    f.select(r);
                    for (int i = 0; i <= st_hi; ++i) {
                        const int32_t t = i == 0 ? cur[r] : ref[r][i - 1];
                        f.select(r);
                        cur_cap = &capA, cur_step = i, cur_row0 = r;
                        f.run(&t, 1, hook);
                        cur_step = -1, cur_cap = nullptr;
                    }
                }
                phase("dump-end", S);
                // compare: per step and layer, the max |solo - batched| over the rows, and the first layer over 1e-2
                for (int si = 0; si < n_steps; ++si) {
                    const int step = st_lo + si;
                    int first_over = -1, first_over_row = -1;
                    double first_over_diff = 0;
                    for (size_t li = 0; li < dump_layers.size(); ++li) {
                        double worst = 0;
                        int worst_row = 0;
                        for (int r = 0; r < S; ++r) {
                            const float * a = slot_of(capA, si, li, r), * b = slot_of(capB, si, li, r);
                            double d = 0;
                            for (int k = 0; k < res_w; ++k) d = std::max<double>(d, std::fabs(a[k] - b[k]));
                            if (d > worst) worst = d, worst_row = r;
                            if (!dump_dir.empty()) {
                                char path[1024];
                                std::snprintf(path, sizeof path, "%s/xdump-S%d-step%d-l%zu-r%d-%s.f32",
                                              dump_dir.c_str(), S, step, dump_layers[li], r, "solo");
                                FILE * fp = std::fopen(path, "wb");
                                if (fp) {
                                    std::fwrite(a, sizeof(float), res_w, fp);
                                    std::fclose(fp);
                                }
                                std::snprintf(path, sizeof path, "%s/xdump-S%d-step%d-l%zu-r%d-%s.f32",
                                              dump_dir.c_str(), S, step, dump_layers[li], r, "xrows");
                                fp = std::fopen(path, "wb");
                                if (fp) {
                                    std::fwrite(b, sizeof(float), res_w, fp);
                                    std::fclose(fp);
                                }
                            }
                        }
                        std::printf("xslot: S=%d dump step=%d layer=%zu max_abs_diff=%.6g worst_row=%d\n", S, step,
                                    dump_layers[li], worst, worst_row);
                        if (first_over < 0 && worst > 1e-2)
                            first_over = dump_layers[li], first_over_row = worst_row, first_over_diff = worst;
                    }
                    if (first_over >= 0)
                        std::printf("xslot: S=%d dump step=%d FIRST LAYER OVER 1e-2: layer=%d row=%d diff=%.6g\n", S,
                                    step, first_over, first_over_row, first_over_diff);
                    else
                        std::printf("xslot: S=%d dump step=%d NO LAYER OVER 1e-2 (max stays under the fp16-act floor)\n",
                                    S, step);
                }
            }

            // --- the baseline: the same S slots as S solo passes of one row each. The teacher gate and the dump ran
            // real passes between the two arms, so their section time is dropped here, before the baseline starts.
            // --- I5 step 2 / I6 fix: the NOISE FLOOR. The solo arm runs a SECOND time, same slots, same prompt, and
            //     its logits are compared with the first run's - solo vs solo, no batched pass anywhere. Whatever this
            //     prints is what the bench's own nondeterminism is worth, so it is the floor the teacher gate has to
            //     beat. Same CSV columns as the gate (run 1 in the solo_* columns, run 2 in the x_* ones).
            //     I6: run 2 is TEACHER-FED exactly like the gate - step i consumes run 1's token ref[r][i-1], never
            //     its own. A self-fed run 2 is NOT a floor: one near-tie flip at step k changes what run 2 feeds
            //     itself from k on, so the rows after k compare two DIFFERENT inputs (a cascade: x_tok(t) ==
            //     solo_tok(t-1)) and the max diff prices the cascade, not the noise.
            if (solo2) {
                phase("reference-solo2", S);
                int save_b = -1;   // I7g: solo run 2's SPLIT lines get their own file
                if (!s2dir.empty()) {
                    truss_moe_split_audit_reset();
                    save_b = stderr_to(s2dir + "/solo-b.stderr");
                }
                long n_bad = 0;
                double n_max = 0, n_max_bad = 0;
                std::vector<float> one((size_t) n_vocab);
                for (int r = 0; r < S; ++r) {
                    f.reset(r);
                    f.prompt(r, p[r]->data(), (int) p[r]->size(), chunk, nullptr, nullptr);
                    f.select(r);
                    f.head(((int) p[r]->size() - 1) % chunk, 1, logits);
                    sampling::argmax(logits, n_vocab, next_d, f.stream());
                    TRUSS_CUDA(cudaMemcpyAsync(next_h, next_d, 4, cudaMemcpyDeviceToHost, f.stream()));
                    TRUSS_CUDA(cudaStreamSynchronize(f.stream()));
                    const int32_t t0 = *next_h;   // the prompt's next token = step 0's feed, exactly as the gate feeds
                    for (int i = 0; i < steps; ++i) {   // run 2 fed RUN 1's token every step (teacher)
                        const int32_t fed = i == 0 ? t0 : ref[r][i - 1];
                        f.select(r);
                        f.run(&fed, 1);
                        f.head(0, 1, logits);
                        TRUSS_CUDA(cudaMemcpyAsync(one.data(), logits, sizeof(float) * n_vocab, cudaMemcpyDeviceToHost,
                                                   f.stream()));
                        sampling::argmax(logits, n_vocab, next_d, f.stream());
                        TRUSS_CUDA(cudaMemcpyAsync(next_h, next_d, 4, cudaMemcpyDeviceToHost, f.stream()));
                        TRUSS_CUDA(cudaStreamSynchronize(f.stream()));
                        const float * sl = &solo_h[(size_t) i * step_vocab + (size_t) r * n_vocab];
                        const Top2 st = top2(sl, n_vocab), xt = top2(one.data(), n_vocab);
                        double md = 0;
                        for (int v = 0; v < n_vocab; ++v) md = std::max<double>(md, std::fabs(sl[v] - one[v]));
                        const int want = ref[r][i], got = *next_h;   // run 1's token vs run 2's same-input argmax
                        const bool mismatch = got != want;
                        n_bad += mismatch;
                        n_max = std::max(n_max, md);
                        if (mismatch) n_max_bad = std::max(n_max_bad, md);
                        if (s2log)
                            std::fprintf(s2log, "%d,%d,%d,%d,%d,%d,%.6g,%d,%.6g,%.6g,%d\n", S, r, i, want, got, st.i1,
                                         st.margin(), xt.i1, xt.margin(), md, mismatch ? 0 : 1);
                    }
                }
                if (save_b >= 0) stderr_back(save_b);   // I7g: run 2's SPLIT lines end with the file
                if (s2log) std::fflush(s2log);
                std::printf("xslot: S=%d arm=solo2 (noise floor, teacher-fed) rows=%d mismatches=%ld max_logit_diff=%"
                            ".6g max_logit_diff_of_mismatch=%.6g\n",
                            S, S * steps, n_bad, n_max, n_max_bad);
            }

            double d6[6], d4[4];
            f.section_ms(d6, true), f.section_moe_ms(d4, true);
            restart();
            phase("solo-warm", S);
            std::vector<double> solo1;
            for (int i = 0; i < warm; ++i) {
                const auto t0 = std::chrono::steady_clock::now();
                for (int r = 0; r < S; ++r) {
                    f.select(r);
                    f.run(&cur[r], 1);
                    f.head(0, 1, logits + (size_t) r * n_vocab);
                    sampling::argmax(logits + (size_t) r * n_vocab, n_vocab, next_d, f.stream());
                    TRUSS_CUDA(cudaMemcpyAsync(next_h, next_d, 4, cudaMemcpyDeviceToHost, f.stream()));
                    TRUSS_CUDA(cudaStreamSynchronize(f.stream()));
                    cur[r] = *next_h;
                }
                solo1.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
            phase("solo-timed", S);
            restart();
            ms.clear();
            for (int i = 0; i < steps; ++i) {
                const auto t0 = std::chrono::steady_clock::now();
                for (int r = 0; r < S; ++r) {
                    f.select(r);
                    f.run(&cur[r], 1);
                    f.head(0, 1, logits + (size_t) r * n_vocab);
                    sampling::argmax(logits + (size_t) r * n_vocab, n_vocab, next_d, f.stream());
                    TRUSS_CUDA(cudaMemcpyAsync(next_h, next_d, 4, cudaMemcpyDeviceToHost, f.stream()));
                    TRUSS_CUDA(cudaStreamSynchronize(f.stream()));
                    cur[r] = *next_h;
                }
                ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
            Stat s;
            s.feed(ms);
            std::printf("xslot: S=%d arm=solo group_ms mean=%.3f median=%.3f min=%.3f max=%.3f pass_ms=%.3f "
                        "tok_s_agg=%.1f tok_s_per_slot=%.1f\n",
                        S, s.mean, s.med, s.lo, s.hi, s.mean / S, 1e3 * S / s.mean, 1e3 * S / s.mean);
            sections("solo", S, (double) steps * S);
            phase("solo-end", S);
            std::printf("xslot: S=%d speedup xrows/solo = %.3f\n", S, s.mean / x.mean);
            std::fflush(stdout);
        }
        if (glog) std::fclose(glog);
        cudaStreamDestroy(dstream);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}

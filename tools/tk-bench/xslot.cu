// Stage I3 (docs/LANES-EXECUTOR.md): are rows of SEVERAL sequence slots in ONE pass cheaper than one pass per slot?
//
// Loads the model with the served split (TRUSS_LAYER_SPLIT=24 on device 1, so TRUSS_LAYER_SPLIT_DEVICE=1 and
// CUDA_VISIBLE_DEVICES=1,2 as the live server has them), gives S sequence slots S different real prompts, then for
// S = 1, 2, 4, 8 runs decode passes where ONE pass carries one row of each of the S slots (Pipeline::xrows, gated by
// Options::xslot / TRUSS_XSLOT). Greedy argmax, no drafts and no MTP: this measures the pass, not speculation.
//
// Correctness gate: for every S, row r's token at every step must equal the token slot r produced decoding ALONE
// (the S=1 path on that slot, same prompt, same step). The first mismatch is printed with its row, step and tokens.
//
// Timing: per-pass ms (mean/median/min/max) for the batched arm and, as the baseline, the same S slots run as S solo
// passes; both aggregate tok/s and per-slot tok/s. The section split (TRUSS_PROFILE_SECTIONS / TRUSS_SECT_CSV) is
// printed per S per arm, and each phase prints how many CSV lines each stage has written so far, so the per-stage
// files (TRUSS_SECT_CSV.d0 / .d1) can be sliced per phase.
//
// usage: tk-bench-xslot <model.gguf> <prompts> [steps=64] [n_ctx=196608] [chunk=8192] [usage|-] [sizes=1,2,4,8]
//                       [plen=1024] [warm=8]
//   <prompts>  comma-separated prompt entries; each is a raw int32-id file (@path, as tk-bench-decode takes) with an
//              optional slice: @path[:off[:len]]. Slot r uses entry r % n_entries, so ONE entry with an offset per
//              slot (e.g. "@code.i32:0,@code.i32:4096,...") is fine; the served prompts come from lanes-e2/w1/in.
#include "core/cuda_check.h"
#include "engine/model.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "formats/gguf.h"
#include "kernels/sampling/argmax.cuh"
#include "runtime/expert_store.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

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

}  // namespace

int main(int argc, char ** argv)
{
    if (argc < 3) {
        std::fprintf(stderr,
                     "usage: %s <model.gguf> <prompts> [steps] [n_ctx] [chunk] [usage|-] [sizes] [plen] [warm]\n",
                     argv[0]);
        return 2;
    }
    try {
        const int steps = argc > 3 ? std::atoi(argv[3]) : 64;
        const int n_ctx = argc > 4 ? std::atoi(argv[4]) : 196608, chunk = argc > 5 ? std::atoi(argv[5]) : 8192;
        const int plen = argc > 8 ? std::atoi(argv[8]) : 1024;
        const int warm = argc > 9 ? std::atoi(argv[9]) : 8;
        std::vector<int> sizes;
        for (const auto & s : split(argc > 7 ? argv[7] : "1,2,4,8", ',')) sizes.push_back(std::atoi(s.c_str()));
        if (sizes.empty()) throw std::runtime_error("no sizes");

        const auto file = gguf::File::open(argv[1]);
        if (const char * ov = std::getenv("TRUSS_EXPERT_OVERLAY")) file->overlay_list(ov);   // X3.1 experts (#118)
        const auto fam = engine::open_family(*file, {});
        const int n_vocab = fam->n_vocab();

        engine::Options o;
        engine::apply_env(o);   // the served env: TRUSS_LAYER_SPLIT(+_DEVICE), TRUSS_ACT, TRUSS_PCIE_FRAC, ...
        o.xslot = true;         // this bench exists to measure the cross-slot pass; everything else keeps the default
        const int smax = *std::max_element(sizes.begin(), sizes.end());
        o.slots = std::max(o.slots, smax);
        engine::require(o.slots >= smax, "xslot: TRUSS_SLOTS must cover the largest S");
        engine::require(smax <= engine::Pipeline::fetch_rows(), "xslot: S must fit one decode-size pass");
        if (argc > 6 && std::string(argv[6]) != "-")
            o.expert_usage = runtime::ExpertStore::load_usage(argv[6], fam->n_layer(), fam->n_expert());

        std::vector<std::vector<int32_t>> prompts;
        for (const auto & e : split(argv[2], ',')) prompts.push_back(load_entry(e, plen));
        if (prompts.empty()) throw std::runtime_error("no prompts");
        std::fprintf(stderr, "xslot: %d prompt entries, %d ids each, S in {", (int) prompts.size(), plen);
        for (size_t i = 0; i < sizes.size(); ++i) std::fprintf(stderr, "%s%d", i ? "," : "", sizes[i]);
        std::fprintf(stderr, "}, %d steps\n", steps);

        float * logits;
        int * next_d, * next_h;
        TRUSS_CUDA(cudaMalloc(&logits, sizeof(float) * (size_t) smax * n_vocab));
        TRUSS_CUDA(cudaMalloc(&next_d, sizeof(int) * smax));
        TRUSS_CUDA(cudaMallocHost(&next_h, sizeof(int) * smax));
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
        for (int S : sizes) {
            for (int r = 0; r < S; ++r) row_slot[r] = r;
            std::vector<const std::vector<int32_t> *> p((size_t) S);
            for (int r = 0; r < S; ++r) p[r] = &prompts[r % prompts.size()];

            // --- the reference: each slot decoding ALONE, greedy, no drafts
            phase("reference-solo", S);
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
                    sampling::argmax(logits, n_vocab, next_d, f.stream());
                    TRUSS_CUDA(cudaMemcpyAsync(next_h, next_d, 4, cudaMemcpyDeviceToHost, f.stream()));
                    TRUSS_CUDA(cudaStreamSynchronize(f.stream()));
                    t = *next_h;
                    ref[r].push_back(t);
                }
            }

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

            // --- the baseline: the same S slots as S solo passes of one row each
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
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}

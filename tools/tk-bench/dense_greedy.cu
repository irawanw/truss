// I13: greedy generation with a dense_hybrid model, printing the generated token ids (tk-bench-decode prints only
// timings, and an exact-match gate needs the ids). Prompt = int32 ids from @file (the same files the tqLLM server is
// fed as text, which it re-tokenizes to the identical stream).
// usage: tk-bench-dense <model.gguf> @ids.i32 [steps=128] [n_ctx=8192] [chunk=2048] [ids_out|-] [top2 file|-]
// top2 file: one line per generated token "step id top1_id top2_id margin" - the argmax margin of the step, for
// telling a real mismatch from a near-tie between two backends.
#include "core/cuda_check.h"
#include "engine/model.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "kernels/sampling/argmax.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace truss;

namespace {

// the two largest logits of one row and their difference
void top2(const float * v, int n, int & i1, int & i2, float & m)
{
    i1 = i2 = 0;
    float b1 = -1e30f, b2 = -1e30f;
    for (int i = 0; i < n; ++i) {
        const float x = v[i];
        if (x > b1) { b2 = b1; i2 = i1; b1 = x; i1 = i; }
        else if (x > b2) { b2 = x; i2 = i; }
    }
    m = b1 - b2;
}

}  // namespace

// The residual stream after every layer of the pass, for the first and the last row: the stream's own norm, and the
// norm of what the layer added to it (the change since the previous layer, which is that layer's mixer output - a
// layer's FFN is added by the next layer's norm). A mixer or a norm that is mis-scaled shows up as one layer whose
// contribution is out of proportion to the stream it writes into; a correct model's profile is flat to mildly
// rising. Written through the engine's LayerHook, which the engine calls after every layer with a sync before it.
struct LayerDump {
    std::ofstream out;
    std::ofstream rows;   // "<file>.rows": the full last row after every layer, for a vector-for-vector compare
    const int d;
    std::vector<float> prev[2];

    LayerDump(const char * path, int d_model) : out(path), d(d_model)
    {
        if (!out) throw std::runtime_error(std::string("cannot write ") + path);
        if (std::string(path) != "/dev/null")   // no side file for a disabled dump: /dev/null.rows is not writable
            rows.open((std::string(path) + ".rows").c_str());
        if (!rows) throw std::runtime_error(std::string("cannot write ") + std::string(path) + ".rows");
        out.precision(5);
        rows.precision(7);
    }

    void operator()(int l, const float * res, int T)
    {
        const int pick[2] = { 0, T - 1 };
        for (int k = 0; k < 2; ++k) {
            std::vector<float> cur(d);
            TRUSS_CUDA(cudaMemcpy(cur.data(), res + (size_t) pick[k] * d, (size_t) d * sizeof(float),
                                  cudaMemcpyDeviceToHost));
            double n2 = 0, dn2 = 0;
            for (int i = 0; i < d; ++i) {
                n2 += (double) cur[i] * cur[i];
                if (!prev[k].empty()) dn2 += std::pow((double) cur[i] - prev[k][i], 2);
            }
            out << l << ' ' << T << ' ' << k << ' ' << std::sqrt(n2) << ' '
                << (prev[k].empty() ? 0. : std::sqrt(dn2)) << '\n';
            if (k == 1 && rows) {   // one vector per layer per pass: the row the next token is sampled from
                rows << l << ' ' << T << ' ' << pick[k];
                for (int i = 0; i < d; ++i) rows << ' ' << cur[i];
                rows << '\n';
            }
            prev[k] = std::move(cur);
        }
    }
};

// TRUSS_TF_DUMP=FILE: teacher-forced argmax at every prompt position, the same line format tqllm's
// TQLLM_DEBUG=tf_dump:FILE writes (qwen35.cpp:3687) - "pos argmax next_prompt_token". Comparing the two dumps
// position by position separates quantization noise (agreement >95%) from a forward-pass bug (<70%).
// One mixer layer's intermediates, for the stage-by-stage comparison against the reference engine: "<stage> <row>
// v..." for the last `keep` rows of each pass, the same shape the reference's dump uses. Only the layer named at
// construction is written; every other layer's call returns without touching the device. Stage ids are the ones
// documented in blocks/gdn.h.
struct StageDump {
    std::ofstream out;
    const int layer_want, keep;

    StageDump(const char * path, int layer, int keep_rows) : out(path), layer_want(layer), keep(keep_rows)
    {
        if (!out) throw std::runtime_error(std::string("cannot write ") + path);
        out.precision(7);
    }

    void operator()(int layer, int stage, const void * rows, int T, int width, bool fp16)
    {
        if (layer != layer_want || !out) return;
        std::vector<float> all((size_t) T * width);
        if (fp16) {
            std::vector<half> h(all.size());
            TRUSS_CUDA(cudaMemcpy(h.data(), rows, h.size() * sizeof(half), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < h.size(); ++i) all[i] = __half2float(h[i]);
        } else {
            TRUSS_CUDA(cudaMemcpy(all.data(), rows, all.size() * sizeof(float), cudaMemcpyDeviceToHost));
        }
        for (int r = T - keep < 0 ? 0 : T - keep; r < T; ++r) {
            out << stage << ' ' << r;
            for (int i = 0; i < width; ++i) out << ' ' << all[(size_t) r * width + i];
            out << '\n';
        }
        out.flush();   // a run that dies mid-pass still leaves what it got to
    }
};

void tf_dump(engine::Pipeline & f, const engine::Family & fam, const std::vector<int32_t> & tok, const char * path,
             int * next_d, int * next_h)
{
    std::ofstream out(path);
    if (!out) throw std::runtime_error(std::string("cannot write ") + path);
    const int V = fam.n_vocab(), tile = 32, n = (int) tok.size();
    float * lbuf;
    TRUSS_CUDA(cudaMalloc(&lbuf, (size_t) tile * V * sizeof(float)));   // head() writes device memory
    for (int r = 0; r < n; r += tile) {
        const int cnt = std::min(tile, n - r);
        f.head(r, cnt, lbuf);
        for (int i = 0; i < cnt; ++i) {
            sampling::argmax(lbuf + (size_t) i * V, V, next_d, f.stream());
            TRUSS_CUDA(cudaMemcpyAsync(next_h, next_d, 4, cudaMemcpyDeviceToHost, f.stream()));
            TRUSS_CUDA(cudaStreamSynchronize(f.stream()));
            out << (r + i) << ' ' << *next_h << ' ' << (r + i + 1 < n ? tok[r + i + 1] : -1) << '\n';
        }
    }
    TRUSS_CUDA(cudaFree(lbuf));
    std::printf("  tf_dump %s: %d positions\n", path, n);
}

struct SpecStats {
    long long drafted = 0, accepted = 0;
    int rounds = 0;
    std::vector<int32_t> draft0;
};

// Drafts then verifies a block: round() writes one target-logit row per drafted position, so win[j] is verified
// against wlogits[j-1]; keep is the anchor plus the matching prefix.
static SpecStats run_spec(engine::Pipeline & f, int vocab, int steps, int drafts, int * next_d, int * next_h,
                          std::vector<int32_t> & gen)
{
    SpecStats s;
    float * wlogits = nullptr;
    TRUSS_CUDA(cudaMalloc(&wlogits, sizeof(float) * (size_t) (drafts + 1) * vocab));
    std::vector<int32_t> win(drafts + 1);
    while ((int) gen.size() < steps) {
        const int32_t last = gen.back();
        const int keep = f.round(0, last, drafts, win.data(), wlogits, {}, [&](int nw) {
            int k = 1;
            for (int j = 1; j <= nw; ++j) {
                sampling::argmax(wlogits + (size_t) (j - 1) * vocab, vocab, next_d, f.stream());
                TRUSS_CUDA(cudaMemcpyAsync(next_h, next_d, 4, cudaMemcpyDeviceToHost, f.stream()));
                TRUSS_CUDA(cudaStreamSynchronize(f.stream()));
                if (*next_h != win[j]) break;
                ++k;
            }
            return k;
        });
        if (s.rounds == 0)
            for (int j = 1; j <= drafts; ++j) s.draft0.push_back(win[j]);
        ++s.rounds;
        s.drafted += drafts;
        s.accepted += keep - 1;
        for (int j = 1; j < keep; ++j) gen.push_back(win[j]);
        sampling::argmax(wlogits + (size_t) (keep - 1) * vocab, vocab, next_d, f.stream());
        TRUSS_CUDA(cudaMemcpyAsync(next_h, next_d, 4, cudaMemcpyDeviceToHost, f.stream()));
        TRUSS_CUDA(cudaStreamSynchronize(f.stream()));
        gen.push_back(*next_h);
        if ((int) gen.size() > steps) gen.resize(steps);
    }
    cudaFree(wlogits);
    return s;
}

static void write_ids(const char * path, const std::vector<int32_t> & gen)
{
    std::string line;
    for (int32_t t : gen) line += std::to_string(t) + " ";
    if (path && std::string(path) != "-") {
        std::ofstream os(path);
        if (!os) throw std::runtime_error(std::string("cannot write ") + path);
        os << line << "\n";
    }
    std::printf("IDS %s\n", line.c_str());
}

int main(int argc, char ** argv)
{
    if (argc < 3 || argv[2][0] != '@') {
        std::fprintf(stderr,
                     "usage: %s <model.gguf> @ids.i32 [steps] [n_ctx] [chunk] [ids_out|-] [top2|-] [layer_dump|-] [stage_dump|-] [drafter|-] [drafts]\n",
                     argv[0]);
        return 2;
    }
    try {
        const auto file = gguf::File::open(argv[1]);
        engine::DrafterFiles df;
        if (argc > 10 && std::string(argv[10]) != "-") df.path = argv[10];
        const auto fam = engine::open_family(*file, df);
        std::vector<int32_t> tok;
        {
            FILE * fp = std::fopen(argv[2] + 1, "rb");
            if (!fp) throw std::runtime_error(std::string("cannot open ") + (argv[2] + 1));
            int32_t t;
            while (std::fread(&t, 4, 1, fp) == 1) tok.push_back(t);
            std::fclose(fp);
        }
        const int n = (int) tok.size(), steps = argc > 3 ? std::atoi(argv[3]) : 128;
        const int n_ctx = argc > 4 ? std::atoi(argv[4]) : 8192, chunk = argc > 5 ? std::atoi(argv[5]) : 2048;
        if (n + steps > n_ctx) throw std::runtime_error("prompt + steps exceed n_ctx");
        engine::Options o;
        engine::apply_env(o);
        const int drafts = argc > 11 ? std::atoi(argv[11]) : 7;
        if (!df.path.empty()) o.spec_rows = drafts + 1;
        if (o.slots != 1) throw std::runtime_error("tk-bench-dense runs one lane; TRUSS_SLOTS must be 1");

        float * logits;
        int * next_d, * next_h;
        TRUSS_CUDA(cudaMalloc(&logits, sizeof(float) * fam->n_vocab()));
        TRUSS_CUDA(cudaMalloc(&next_d, sizeof(int)));
        TRUSS_CUDA(cudaMallocHost(&next_h, sizeof(int)));
        // argv[9] = FILE: layer 0's mixer intermediates, the last 4 rows of every pass (StageDump above). It has to
        // be installed before the stages are built, because that is where the mixers pick the hook up.
        const bool want_stages = argc > 9 && std::string(argv[9]) != "-";
        StageDump stages(want_stages ? argv[9] : "/dev/null", 0, 4);
        if (want_stages)
            fam->set_stage_hook(
                [&stages](int l, int s, const void * p, int T, int w, bool f16) { stages(l, s, p, T, w, f16); });
        engine::Pipeline f(*fam, n_ctx, chunk, o);
        std::printf("dense_hybrid: %d layers, d=%d, vocab %d, %d tokens, %d steps, n_ctx %d, chunk %d\n",
                    fam->n_layer(), fam->res_width(), fam->n_vocab(), n, steps, n_ctx, chunk);

        const bool want_top2 = argc > 7 && std::string(argv[7]) != "-";
        std::ofstream top2_out(want_top2 ? argv[7] : "/dev/null");
        if (!top2_out) throw std::runtime_error(std::string("cannot write ") + argv[7]);

        // argv[8] = FILE: the residual stream after every layer of the prompt pass, rows 0 and T-1 (LayerDump above)
        const bool want_layers = argc > 8 && std::string(argv[8]) != "-";
        LayerDump layers(want_layers ? argv[8] : "/dev/null", fam->res_width());
        const auto p0 = std::chrono::steady_clock::now();
        // n fits one chunk, so run() is the same pass run_prompt would do. The hook has to be a copyable callable,
        // and LayerDump owns an ofstream plus the previous layer's rows, so it is captured by reference.
        if (want_layers)
            f.run(tok.data(), n, [&](int l, const float * r, int T) { layers(l, r, T); });
        else
            f.run_prompt(tok.data(), n, chunk);
        if (const char * tf = std::getenv("TRUSS_TF_DUMP")) tf_dump(f, *fam, tok, tf, next_d, next_h);
        f.head((n - 1) % chunk, 1, logits);
        sampling::argmax(logits, fam->n_vocab(), next_d, f.stream());
        TRUSS_CUDA(cudaMemcpyAsync(next_h, next_d, 4, cudaMemcpyDeviceToHost, f.stream()));
        TRUSS_CUDA(cudaStreamSynchronize(f.stream()));
        const double pms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - p0).count();
        std::vector<int32_t> gen;
        std::vector<float> margins;
        std::vector<float> row(fam->n_vocab());
        TRUSS_CUDA(cudaMemcpy(row.data(), logits, sizeof(float) * fam->n_vocab(), cudaMemcpyDeviceToHost));
        int t1, t2;
        float margin;
        top2(row.data(), fam->n_vocab(), t1, t2, margin);
        gen.push_back(*next_h);
        margins.push_back(margin);
        top2_out << "0 " << *next_h << " " << t1 << " " << t2 << " " << margin << "\n";
        std::printf("  prefill %d tokens: %.0f ms (%.0f tok/s), first id %d (margin %.4f)\n", n, pms, 1e3 * n / pms,
                    *next_h, margin);

        const auto d0 = std::chrono::steady_clock::now();
        if (!df.path.empty()) {
            const SpecStats s = run_spec(f, fam->n_vocab(), steps, drafts, next_d, next_h, gen);
            std::printf("  spec: %d rounds, drafted %lld, accepted %lld (%.1f%%), %.2f accepted/round\n", s.rounds,
                        s.drafted, s.accepted, s.drafted ? 100.0 * s.accepted / s.drafted : 0.0,
                        s.rounds ? (double) s.accepted / s.rounds : 0.0);
            std::printf("DRAFT0");
            for (int32_t t : s.draft0) std::printf(" %d", t);
            std::printf("\n");
        } else {
            for (int i = 1; i < steps; ++i) {
                const int32_t t = *next_h;
                if (want_layers)
                    f.run(&t, 1, [&](int l, const float * r, int T) { layers(l, r, T); });
                else
                    f.run(&t, 1);
                f.head(0, 1, logits);
                sampling::argmax(logits, fam->n_vocab(), next_d, f.stream());
                TRUSS_CUDA(cudaMemcpyAsync(next_h, next_d, 4, cudaMemcpyDeviceToHost, f.stream()));
                TRUSS_CUDA(cudaStreamSynchronize(f.stream()));
                TRUSS_CUDA(cudaMemcpy(row.data(), logits, sizeof(float) * fam->n_vocab(), cudaMemcpyDeviceToHost));
                top2(row.data(), fam->n_vocab(), t1, t2, margin);
                gen.push_back(*next_h);
                margins.push_back(margin);
                top2_out << i << " " << *next_h << " " << t1 << " " << t2 << " " << margin << "\n";
            }
        }
        const double dms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - d0).count();
        std::printf("  decode %d steps: %.1f ms (%.2f ms/step, %.2f tok/s)\n", steps, dms, dms / steps,
                    1e3 * steps / dms);
        std::printf("  min argmax margin %.4f at step %zu\n",
                    *std::min_element(margins.begin(), margins.end()),
                    std::min_element(margins.begin(), margins.end()) - margins.begin());
        write_ids(argc > 6 ? argv[6] : nullptr, gen);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}

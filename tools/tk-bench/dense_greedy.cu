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

int main(int argc, char ** argv)
{
    if (argc < 3 || argv[2][0] != '@') {
        std::fprintf(stderr, "usage: %s <model.gguf> @ids.i32 [steps] [n_ctx] [chunk] [ids_out|-] [top2|-]\n", argv[0]);
        return 2;
    }
    try {
        const auto file = gguf::File::open(argv[1]);
        const auto fam = engine::open_family(*file, {});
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
        if (o.slots != 1) throw std::runtime_error("tk-bench-dense runs one lane; TRUSS_SLOTS must be 1");

        float * logits;
        int * next_d, * next_h;
        TRUSS_CUDA(cudaMalloc(&logits, sizeof(float) * fam->n_vocab()));
        TRUSS_CUDA(cudaMalloc(&next_d, sizeof(int)));
        TRUSS_CUDA(cudaMallocHost(&next_h, sizeof(int)));
        engine::Pipeline f(*fam, n_ctx, chunk, o);
        std::printf("dense_hybrid: %d layers, d=%d, vocab %d, %d tokens, %d steps, n_ctx %d, chunk %d\n",
                    fam->n_layer(), fam->res_width(), fam->n_vocab(), n, steps, n_ctx, chunk);

        const bool want_top2 = argc > 7 && std::string(argv[7]) != "-";
        std::ofstream top2_out(want_top2 ? argv[7] : "/dev/null");
        if (!top2_out) throw std::runtime_error(std::string("cannot write ") + argv[7]);

        const auto p0 = std::chrono::steady_clock::now();
        f.run_prompt(tok.data(), n, chunk);
        // TRUSS_TF_DUMP=FILE: teacher-forced argmax at every prompt position, the same line format tqllm's
        // TQLLM_DEBUG=tf_dump:FILE writes (qwen35.cpp:3687) - "pos argmax next_prompt_token". Comparing the two
        // dumps position by position separates quantization noise (agreement >95%) from a forward-pass bug (<70%).
        if (const char * tf = std::getenv("TRUSS_TF_DUMP")) {
            std::ofstream tf_out(tf);
            if (!tf_out) throw std::runtime_error(std::string("cannot write ") + tf);
            const int V = fam->n_vocab(), tile = 32;
            float * lbuf;
            TRUSS_CUDA(cudaMalloc(&lbuf, (size_t) tile * V * sizeof(float)));   // head() writes device memory
            for (int r = 0; r < n; r += tile) {
                const int cnt = std::min(tile, n - r);
                f.head(r, cnt, lbuf);
                for (int i = 0; i < cnt; ++i) {
                    sampling::argmax(lbuf + (size_t) i * V, V, next_d, f.stream());
                    TRUSS_CUDA(cudaMemcpyAsync(next_h, next_d, 4, cudaMemcpyDeviceToHost, f.stream()));
                    TRUSS_CUDA(cudaStreamSynchronize(f.stream()));
                    tf_out << (r + i) << ' ' << *next_h << ' ' << (r + i + 1 < n ? tok[r + i + 1] : -1) << '\n';
                }
            }
            TRUSS_CUDA(cudaFree(lbuf));
            std::printf("  tf_dump %s: %d positions\n", tf, n);
        }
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
        for (int i = 1; i < steps; ++i) {
            const int32_t t = *next_h;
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
        const double dms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - d0).count();
        std::printf("  decode %d steps: %.1f ms (%.2f ms/step, %.2f tok/s)\n", steps, dms, dms / steps,
                    1e3 * steps / dms);
        std::printf("  min argmax margin %.4f at step %zu\n",
                    *std::min_element(margins.begin(), margins.end()),
                    std::min_element(margins.begin(), margins.end()) - margins.begin());
        std::string line;
        for (int32_t t : gen) line += std::to_string(t) + " ";
        if (argc > 6 && std::string(argv[6]) != "-") {
            std::ofstream os(argv[6]);
            if (!os) throw std::runtime_error(std::string("cannot write ") + argv[6]);
            os << line << "\n";
        }
        std::printf("IDS %s\n", line.c_str());
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}

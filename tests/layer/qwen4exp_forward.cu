// engine::Pipeline on qwen4exp (the fast layer chain) on the 8-layer slice. The short and long checks against the fp32
// reference run the engine with Activations::FP16 (the same math); the default Q8_1 activations are llama-paw's
// rounding, checked by q8_gemm_test and the full-model KL (tk-parity-kl).
//   short <dump>  12-token llama dump: after every layer, the residual vs llama's l_last and vs the fp32 reference
//                 chain (qwen4exp::reference blocks, FP32 numerics, from llama's hc_init). Gate vs reference 5e-3:
//                 the engine rounds activations to fp16 before each GEMM and fp16 P in attention.
//   stream <dump> all experts resident vs a 2 GiB expert budget (most experts streamed per layer through the
//                 ExpertStore slots): bit-identical residuals.
//   decode <dump> prompt minus its last 32 tokens as chunks, then those 32 as decode steps (1 token each, one step of
//                 3): logits vs one chunk over the whole prompt. The paths differ in kernels (gemv vs GEMM, moe_window
//                 vs moe_prefill, fetched vs streamed experts): gate KL <= 1e-3 and top-1 agreement >= 90%.
//   long <dump>   the 3,659-token dump: the next layer's attention-side mix of the engine's residual (reference
//                 hc_mix) vs llama's hc_mixed; chunked (2,048 + rest) vs one chunk, which must agree to 1e-4
//                 (caches and carried state); timing.
// usage: qwen4exp_forward <slice.gguf> short|stream|decode|long <dump dir>
#include "core/cuda_check.h"
#include "core/device_tensors.h"
#include "core/scratch.h"
#include "model/qwen4exp/config.h"
#include "blocks/ple_hash.h"
#include "engine/pipeline.h"
#include "model/qwen4exp/model.h"
#include "model/qwen4exp/reference.h"
#include "model/qwen4exp/weights.h"
#include "tests/layer/dump.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace truss;
namespace q = truss::qwen4exp;

namespace {

std::vector<float> host(const float * d, size_t n)
{
    std::vector<float> h(n);
    TRUSS_CUDA(cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost));
    return h;
}

// Device-to-host inside a decode run (TRACKER #61): the doorbell driver thread issues its expert copies and go
// words on the copy stream while this thread syncs. A legacy blocking cudaMemcpy here holds libcuda's internal
// write rwlock across its wait (observed: main spinning on clock_gettime inside cuMemcpyDtoH_v2) while the
// driver's cuEventRecord blocks on a read of the same lock (host futex) and the GPU spins on its go word:
// a three-way deadlock. Like the production C API (src/api/truss_c.cu), move with an async copy on the
// engine's stream plus a stream-scoped sync, never a legacy blocking call.
void dtoh_sync(engine::Pipeline & p, void * h, const void * d, size_t bytes)
{
    TRUSS_CUDA(cudaMemcpyAsync(h, d, bytes, cudaMemcpyDeviceToHost, p.stream()));
    TRUSS_CUDA(cudaStreamSynchronize(p.stream()));
}

double rel(const float * a, const float * b, size_t n)
{
    double num = 0, den = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i])) return INFINITY;
        num += (a[i] - (double) b[i]) * (a[i] - (double) b[i]), den += (double) b[i] * b[i];
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

std::string at(const char * base, int l, const char * suffix = "")
{
    return std::string(base) + "-" + std::to_string(l) + suffix;
}

// every layer's residual of one prompt through the engine, in chunks of `chunk`
std::vector<std::vector<float>> run_engine(engine::Pipeline & p, const std::vector<int32_t> & tok, int chunk, int n_layer,
                                           size_t row, double * seconds)
{
    std::vector<std::vector<float>> out(n_layer, std::vector<float>(tok.size() * row));
    const auto t0 = std::chrono::steady_clock::now();
    for (size_t s = 0; s < tok.size(); s += chunk) {
        const int T = (int) std::min<size_t>(chunk, tok.size() - s);
        p.run(tok.data() + s, T, [&](int l, const float * res, int n) {
            TRUSS_CUDA(cudaMemcpy(out[l].data() + s * row, res, (size_t) n * row * 4, cudaMemcpyDeviceToHost));
        });
    }
    TRUSS_CUDA(cudaDeviceSynchronize());
    *seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return out;
}

// the residual's start on the host: token_embd rows (Q8_0 blocks: fp16 scale + 32 int8) in every hc stream
std::vector<float> embed(const q::Config & c, const q::Weights & w, const std::vector<int32_t> & tok)
{
    const int d = c.d_model;
    const size_t row_bytes = (size_t) d / 32 * 34;
    std::vector<float> res(tok.size() * c.hc_dim());
    for (size_t t = 0; t < tok.size(); ++t) {
        const auto * r = reinterpret_cast<const uint8_t *>(w.token_embd->data) + tok[t] * row_bytes;
        for (int b = 0; b < d / 32; ++b) {
            const float s = __half2float(*reinterpret_cast<const half *>(r + b * 34));
            for (int i = 0; i < 32; ++i)
                for (int h = 0; h < c.hc; ++h)
                    res[(t * c.hc + h) * d + b * 32 + i] = (float) reinterpret_cast<const int8_t *>(r + b * 34 + 2)[i] * s;
        }
    }
    return res;
}

// every layer's residual of the reference chain (qwen4exp::reference blocks) from llama's embedding
std::vector<std::vector<float>> reference_chain(const q::Config & c, const q::Weights & w, const DeviceTensors & dev,
                                                const std::vector<int32_t> & tok, const std::vector<float> & init,
                                                ref::Numerics num)
{
    const int T = (int) tok.size();
    const size_t row = c.hc_dim();
    Scratch scratch(6ull << 30);
    const q::reference::Ctx x{ c, dev, scratch, nullptr, num };
    std::vector<std::vector<float>> out;
    float * res;
    TRUSS_CUDA(cudaMalloc(&res, (size_t) T * row * 4));
    TRUSS_CUDA(cudaMemcpy(res, init.data(), init.size() * 4, cudaMemcpyHostToDevice));
    for (int l = 0; l < c.n_layer; ++l) {
        scratch.reset();
        const q::Layer & L = w.layers[l];
        float * mixed = scratch.alloc((size_t) T * c.d_model), * o = scratch.alloc((size_t) T * c.d_model);
        float * inj = scratch.alloc((size_t) T * c.hc);
        if (c.is_ple(l)) {
            std::vector<int32_t> rows((size_t) T * c.ple_heads());
            std::vector<float> emb((size_t) T * c.ple_heads() * c.ple_head_dim);
            blocks::ple_rows(c.ple_dims(), tok.data(), T, rows.data());
            blocks::ple_gather(c.ple_dims(), w.ple_table, w.ple_scale, rows.data(), T, emb.data());
            float * d_emb = scratch.alloc(emb.size());
            TRUSS_CUDA(cudaMemcpy(d_emb, emb.data(), emb.size() * 4, cudaMemcpyHostToDevice));
            q::reference::ple(x, L.ple, d_emb, res, T);
        }
        q::reference::hc_mix(x, L.hc_attn, res, T, mixed, inj);
        if (L.mixer == q::Mixer::GDN) q::reference::gdn(x, L.gdn, mixed, T, o);
        else q::reference::dsa(x, L.dsa, (int) c.compress_ratio[l], mixed, T, o);
        q::reference::hc_combine(x, res, o, inj, T);
        q::reference::hc_mix(x, L.hc_ffn, res, T, mixed, inj);
        q::reference::ffn(x, L.moe, mixed, T, o);
        q::reference::hc_combine(x, res, o, inj, T);
        out.push_back(host(res, (size_t) T * row));
    }
    cudaFree(res);
    return out;
}

std::vector<const gguf::Tensor *> all_but_ple_table(const gguf::File & f, const q::Weights & w)
{
    std::vector<const gguf::Tensor *> up;
    for (const auto & t : f.tensors())
        if (&t != w.ple_table && &t != w.ple_scale) up.push_back(&t);
    return up;
}

double run_timed(engine::Pipeline & p, const std::vector<int32_t> & tok, int chunk)
{
    const auto t0 = std::chrono::steady_clock::now();
    for (size_t s = 0; s < tok.size(); s += chunk) p.run(tok.data() + s, (int) std::min<size_t>(chunk, tok.size() - s));
    TRUSS_CUDA(cudaStreamSynchronize(p.stream()));
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

void require_tokens(int have, int need)
{
    if (have < need)
        throw std::runtime_error("this mode needs a dump of at least " + std::to_string(need) + " tokens (have " +
                                 std::to_string(have) + ")");
}

int main(int argc, char ** argv)
{
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s <slice.gguf> short|stream|cpu|decode|checkpoint|long <dump dir>\n", argv[0]);
        return 2;
    }
    try {
        const auto file = gguf::File::open(argv[1]);
        const q::FamilyT<q::FlashNextShapes> fam(*file, {});
        const q::Config & c = fam.config();
        const q::Weights & w = fam.weights();
        auto fp16 = [] {
            engine::Options o;
            o.act = blocks::Activations::FP16;
            return o;
        };
        const std::string mode = argv[2];
        const test::Dump dump(argv[3]);
        const std::vector<int32_t> tok = dump.tokens();
        const int T = (int) tok.size();
        const size_t row = c.hc_dim();
        int fails = 0;

        if (mode == "short") {
            std::vector<std::vector<float>> eng;
            {
                engine::Pipeline p(fam, 512, 512, fp16());
                double sec;
                eng = run_engine(p, tok, 512, c.n_layer, row, &sec);
            }
            // the fp32 chain, and the same chain with llama-paw's rounding (Q8_1 activations): how much of the
            // engine-vs-llama gap is llama's own quantization
            const DeviceTensors dev(all_but_ple_table(*file, w));
            const std::vector<float> init = embed(c, w, tok);
            const double e_emb = rel(init.data(), dump.get("hc_init").f.data(), init.size());
            std::printf("embedding vs llama hc_init %.1e  %s\n", e_emb, e_emb == 0 ? "PASS" : "FAIL");
            fails += e_emb != 0;
            const std::vector<std::vector<float>> chain[2] = {
                reference_chain(c, w, dev, tok, init, ref::Numerics::FP32),
                reference_chain(c, w, dev, tok, init, ref::Numerics::LLAMA) };
            for (int l = 0; l < c.n_layer; ++l) {
                const std::vector<float> & r = chain[0][l], & rl = chain[1][l], ll = dump.get(at("l_last", l)).f;
                const double e_ref = rel(eng[l].data(), r.data(), r.size()), e_llama = rel(eng[l].data(), ll.data(), r.size());
                const bool ok = e_ref <= 5e-3;
                fails += !ok;
                std::printf("layer %d residual: engine vs fp32 reference %.2e | vs llama: engine %.2e, fp32 reference "
                            "%.2e, reference with llama numerics %.2e  %s\n",
                            l, e_ref, e_llama, rel(r.data(), ll.data(), r.size()), rel(rl.data(), ll.data(), r.size()),
                            ok ? "PASS" : "FAIL");
            }
        } else if (mode == "stream") {
            // All resident vs a 3 GiB budget: prompt chunks stream the cold experts through the ring's two slots, then
            // single-token steps fetch them into the ring. Passes: index-order hot set with a 1 GiB ring; scattered
            // hot set (random usage counts: different hot counts per layer, holes in the expert order) with the
            // smallest ring (the slots), so decode steps wrap and evict. Residuals and step logits must be
            // bit-identical to all resident. Needs > 32 tokens (llama_dump_chunk8).
            const int n_dec = 48, P = T - n_dec, V = c.n_vocab, chunk = 64;   // 48 steps wrap the smallest ring
            require_tokens(T, n_dec + chunk + 1);
            std::mt19937 urng(7);
            std::vector<float> usage((size_t) c.n_layer * c.n_expert);
            for (float & u : usage) u = (float) (urng() % 1000);
            float * d_logits;
            TRUSS_CUDA(cudaMalloc(&d_logits, (size_t) V * 4));
            std::vector<std::vector<float>> all;
            std::vector<float> all_logits;
            for (int pass = 0; pass < 3; ++pass) {
                engine::Options o;
                if (pass) o.moe.expert_budget = 3ull << 30, o.moe.ring_bytes = 1ull << 30;
                if (pass == 2) o.expert_usage = usage, o.moe.ring_bytes = 0;
                engine::Pipeline p(fam, T, chunk, o);
                double t;
                const std::vector<int32_t> prompt(tok.begin(), tok.begin() + P);
                std::vector<std::vector<float>> got = run_engine(p, prompt, chunk, c.n_layer, row, &t);
                std::vector<float> logits((size_t) n_dec * V);
                for (int i = 0; i < n_dec; ++i) {
                    p.run(tok.data() + P + i, 1);
                    p.head(0, 1, d_logits);
                    dtoh_sync(p, logits.data() + (size_t) i * V, d_logits, (size_t) V * 4);
                }
                if (!pass) {
                    all = got, all_logits = logits;
                    std::printf("all resident: %d experts\n", p.hot_experts());
                    continue;
                }
                long diff = 0, ldiff = 0;
                for (int l = 0; l < c.n_layer; ++l)
                    for (size_t i = 0; i < all[l].size(); ++i) diff += all[l][i] != got[l][i];
                for (size_t i = 0; i < logits.size(); ++i) ldiff += logits[i] != all_logits[i];
                const runtime::ExpertStore::Stats & st = p.experts()->stats();
                fails += diff != 0 || ldiff != 0;
                std::printf("3 GiB budget, %s hot set, ring %.2f GB: %d experts resident, %.2f GB streamed per chunk, "
                            "decode fetched %ld experts: %ld residual and %ld logit values differ  %s\n",
                            pass == 1 ? "index-order" : "usage-ranked", p.experts()->ring_bytes() / 1e9, p.hot_experts(),
                            p.cold_bytes() / 1e9, st.misses, diff, ldiff, diff || ldiff ? "FAIL" : "PASS");
            }
            cudaFree(d_logits);
        } else if (mode == "cpu") {
            // CPU tier (needs argv[4] = the q4s dir or "trellis", llama_dump_chunk8; TRUSS_TEST_NO_CPU=1 runs the same without it):
            // with a 3 GiB budget and the rarest half of the non-resident routing mass on the CPU, 16 single-token
            // steps, 4 runs of 4 tokens and 4 verify windows of 4 (accepting every row) must give identical logits,
            // close to all-resident ones.
            if (argc < 5) throw std::runtime_error("cpu mode: pass the q4s directory");
            const int n_dec = 16, P = T - n_dec, V = c.n_vocab;
            require_tokens(T, n_dec + 33);
            std::mt19937 urng(3);
            std::vector<float> usage((size_t) c.n_layer * c.n_expert);
            for (float & u : usage) u = (float) (urng() % 1000);
            float * d_logits;
            TRUSS_CUDA(cudaMalloc(&d_logits, (size_t) n_dec * V * 4));
            std::vector<float> ref((size_t) n_dec * V), step((size_t) n_dec * V), win((size_t) n_dec * V);
            {
                engine::Pipeline p(fam, T, (T + 3) / 4 * 4, engine::Options{});   // all resident: the prompt, then the 16 rows as one chunk
                p.run(tok.data(), P);
                p.run(tok.data() + P, n_dec);
                p.head(0, n_dec, d_logits);
                TRUSS_CUDA(cudaMemcpy(ref.data(), d_logits, ref.size() * 4, cudaMemcpyDeviceToHost));
            }
            std::vector<float> chunk4((size_t) n_dec * V);
            for (int pass = 0; pass < 3; ++pass) {   // 1-token steps, verify windows of 4, plain 4-token runs
                engine::Options o;
                o.moe.expert_budget = 3ull << 30, o.moe.ring_bytes = 0, o.expert_usage = usage;
                // argv[4] = "trellis": the CPU computes from the pinned pack bytes (Options::cpu_trellis): same weights
                // as the GPU, so the KL vs all-resident must be at the level of summation order, far below q4s's
                if (!getenv("TRUSS_TEST_NO_CPU")) {
                    if (std::string(argv[4]) == "trellis") o.moe.cpu_trellis = true;
                    else o.moe.cpu_dir = argv[4];
                }
                o.spec_rows = 4, o.moe.cpu_threads = 8;
                engine::Pipeline p(fam, T, 64, o);
                for (int s0 = 0; s0 < P; s0 += 64) p.run(tok.data() + s0, std::min(64, P - s0));
                std::vector<float> & out = pass == 2 ? chunk4 : pass ? win : step;
                for (int i = 0; i < n_dec;) {
                    if (pass == 2) {
                        p.run(tok.data() + P + i, 4);
                        p.head(0, 4, d_logits);
                        dtoh_sync(p, out.data() + (size_t) i * V, d_logits, (size_t) 4 * V * 4);
                        i += 4;
                    } else if (!pass) {
                        p.run(tok.data() + P + i, 1);
                        p.head(0, 1, d_logits);
                        dtoh_sync(p, out.data() + (size_t) i * V, d_logits, (size_t) V * 4);
                        ++i;
                    } else {
                        p.verify(tok.data() + P + i, 4);
                        p.head(0, 4, d_logits);
                        p.accept(4);
                        dtoh_sync(p, out.data() + (size_t) i * V, d_logits, (size_t) 4 * V * 4);
                        i += 4;
                    }
                }
            }
            // bit-exact: every decode-path op is row-invariant (the router too, dense::f32_gemv, TRACKER #60)
            double dn = 0, dd = 0;
            for (size_t i = 0; i < step.size(); ++i) dn += (double) (step[i] - win[i]) * (step[i] - win[i]), dd += (double) step[i] * step[i];
            const double diff = std::sqrt(dn / std::max(dd, 1e-30));
            auto relv = [&](const std::vector<float> & a, const std::vector<float> & b) {
                double n = 0, d = 0;
                for (size_t i = 0; i < a.size(); ++i) n += (double) (a[i] - b[i]) * (a[i] - b[i]), d += (double) a[i] * a[i];
                return std::sqrt(n / std::max(d, 1e-30));
            };
            std::printf("  steps vs 4-token runs rel %.1e, 4-token runs vs verify windows rel %.1e\n", relv(step, chunk4),
                        relv(chunk4, win));
            double kl = 0;
            int same = 0;
            for (int i = 0; i < n_dec; ++i) {
                const float * a = ref.data() + (size_t) i * V, * b = step.data() + (size_t) i * V;
                const float ma = *std::max_element(a, a + V), mb = *std::max_element(b, b + V);
                double za = 0, zb = 0;
                for (int v = 0; v < V; ++v) za += std::exp(a[v] - ma), zb += std::exp(b[v] - mb);
                for (int v = 0; v < V; ++v) {
                    const double pa = std::exp(a[v] - ma) / za;
                    if (pa > 0) kl += pa * ((a[v] - ma - std::log(za)) - (b[v] - mb - std::log(zb)));
                }
                same += std::max_element(a, a + V) - a == std::max_element(b, b + V) - b;
            }
            kl /= n_dec;
            const bool ok = diff == 0 && relv(step, chunk4) == 0 && kl < 0.05;
            fails += !ok;
            std::printf("%s: 1-token steps vs 4-row windows rel %.1e; vs all-resident GPU: KL %.2e, top-1 %d/%d  %s\n",
                        getenv("TRUSS_TEST_NO_CPU") ? "no CPU tier" : "CPU tier", diff, kl, same, n_dec, ok ? "PASS" : "FAIL");
            cudaFree(d_logits);
        } else if (mode == "checkpoint") {
            // Forward::checkpoint / restore: prompt, checkpoint, 40 other tokens (a 24-token chunk and 16 single
            // steps), restore, then the true continuation one token at a time - its logits must be bit-identical to
            // the same continuation straight after the prompt, and position() back at the checkpoint. Twice, so a
            // restore from an older checkpoint after a newer run is covered too. Needs > 16 tokens.
            const int n_dec = 16, P = T - n_dec, V = c.n_vocab;
            require_tokens(T, n_dec + 1);
            float * d_logits;
            TRUSS_CUDA(cudaMalloc(&d_logits, (size_t) V * 4));
            engine::Pipeline p(fam, T + 64, 2048);
            auto continuation = [&](std::vector<float> & out) {
                out.resize((size_t) n_dec * V);
                for (int i = 0; i < n_dec; ++i) {
                    p.run(tok.data() + P + i, 1);
                    p.head(0, 1, d_logits);
                    dtoh_sync(p, out.data() + (size_t) i * V, d_logits, (size_t) V * 4);
                }
            };
            std::vector<float> want, got;
            p.run(tok.data(), P);
            continuation(want);
            p.reset();
            p.run(tok.data(), P);
            p.checkpoint();
            std::vector<int32_t> other(40);
            for (int i = 0; i < 40; ++i) other[i] = tok[(i * 7 + 3) % P];
            for (int round = 0; round < 2; ++round) {
                p.run(other.data(), 24);
                for (int i = 24; i < 40; ++i) p.run(other.data() + i, 1);
                const int back = p.restore();
                continuation(got);
                long diff = 0;
                for (size_t i = 0; i < got.size(); ++i) diff += got[i] != want[i];
                const bool ok = back == P && diff == 0;
                fails += !ok;
                std::printf("checkpoint at %d, 40 other tokens, restore -> position %d, %d-token continuation: %ld logit "
                            "values differ  %s\n", P, back, n_dec, diff, ok ? "PASS" : "FAIL");
            }
            cudaFree(d_logits);
        } else if (mode == "decode") {
            const int n_dec = 32, P = T - n_dec, V = c.n_vocab;
            float * d_logits;
            TRUSS_CUDA(cudaMalloc(&d_logits, (size_t) n_dec * V * 4));
            std::vector<float> one((size_t) n_dec * V), dec((size_t) n_dec * V);
            {
                engine::Pipeline p(fam, T, (T + 3) / 4 * 4, engine::Options{});
                p.run(tok.data(), T);
                p.head(P, n_dec, d_logits);
                TRUSS_CUDA(cudaMemcpy(one.data(), d_logits, one.size() * 4, cudaMemcpyDeviceToHost));
            }
            double step_ms = 0;
            int steps = 0;
            {
                engine::Pipeline p(fam, T, 2048);
                for (int s0 = 0; s0 < P; s0 += 2048) p.run(tok.data() + s0, std::min(2048, P - s0));
                for (int i = P; i < T;) {
                    const int n = i == P + 10 ? 3 : 1;   // one 3-token step (a verify window)
                    const auto t0 = std::chrono::steady_clock::now();
                    p.run(tok.data() + i, n);
                    p.head(0, n, d_logits);
                    dtoh_sync(p, dec.data() + (size_t) (i - P) * V, d_logits, (size_t) n * V * 4);
                    if (n == 1) step_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), ++steps;
                    i += n;
                }
            }
            double kl = 0;
            int same = 0;
            for (int i = 0; i < n_dec; ++i) {
                const float * a = one.data() + (size_t) i * V, * b = dec.data() + (size_t) i * V;
                const float ma = *std::max_element(a, a + V), mb = *std::max_element(b, b + V);
                double za = 0, zb = 0;
                for (int v = 0; v < V; ++v) za += std::exp(a[v] - ma), zb += std::exp(b[v] - mb);
                double k = 0;
                for (int v = 0; v < V; ++v) {
                    const double la = a[v] - ma - std::log(za), lb = b[v] - mb - std::log(zb);
                    k += std::exp(la) * (la - lb);
                }
                kl += k;
                same += std::max_element(a, a + V) - a == std::max_element(b, b + V) - b;
            }
            kl /= n_dec;
            const bool ok = kl <= 1e-3 && same >= n_dec * 9 / 10;
            fails += !ok;
            std::printf("decode %d tokens after a %d-token prompt: KL vs one chunk %.2e, top-1 same %d/%d, %.1f ms per "
                        "1-token step (%d layers, with head and logits copy)  %s\n", n_dec, P, kl, same, n_dec,
                        step_ms / steps, c.n_layer, ok ? "PASS" : "FAIL");
            cudaFree(d_logits);
        } else if (mode == "long") {
            const int chunk = 2048;
            std::vector<std::vector<float>> one, two;
            double t_one, t_two;
            {
                engine::Pipeline p(fam, T, (T + 3) / 4 * 4, fp16());
                one = run_engine(p, tok, T, c.n_layer, row, &t_one);
            }
            {
                engine::Pipeline p(fam, T, chunk, fp16());
                two = run_engine(p, tok, chunk, c.n_layer, row, &t_two);
            }
            const DeviceTensors dev(all_but_ple_table(*file, w));
            const std::vector<std::vector<float>> chain =
                reference_chain(c, w, dev, tok, embed(c, w, tok), ref::Numerics::FP32);
            Scratch scratch(1ull << 30);
            const q::reference::Ctx x{ c, dev, scratch, nullptr, ref::Numerics::FP32 };
            for (int l = 0; l < c.n_layer; ++l) {
                const size_t n = one[l].size();
                const double e1 = rel(one[l].data(), chain[l].data(), n), e2 = rel(two[l].data(), chain[l].data(), n);
                const double chunked = rel(two[l].data(), one[l].data(), n);
                // cuBLAS picks its algorithm by row count (rel ~2.5e-6 between chunk sizes, q8_gemm_test), which fp16
                // rounding and routing amplify: the chunk gap must stay within the engine's own distance to fp32
                const bool ok = e1 <= 5e-3 && e2 <= 5e-3 && chunked <= std::max(e1, e2);
                fails += !ok;
                std::vector<double> pt;   // per token: rounding noise (median) vs routing near-tie flips (tail)
                for (int t = 0; t < T; ++t) pt.push_back(rel(one[l].data() + (size_t) t * row, chain[l].data() + (size_t) t * row, row));
                std::sort(pt.begin(), pt.end());
                std::printf("layer %d residual vs fp32 reference: one chunk %.2e (per token median %.1e p99 %.1e max %.1e), "
                            "chunked (%d + %d) %.2e; chunked vs one %.2e", l, e1, pt[T / 2], pt[T * 99 / 100], pt.back(),
                            chunk, T - chunk, e2, chunked);
                if (l + 1 < c.n_layer && !c.is_ple(l + 1)) {   // the next layer's mixer input vs llama
                    scratch.reset();
                    float * res = scratch.alloc(n), * mixed = scratch.alloc((size_t) T * c.d_model);
                    TRUSS_CUDA(cudaMemcpy(res, one[l].data(), n * 4, cudaMemcpyHostToDevice));
                    q::reference::hc_mix(x, w.layers[l + 1].hc_attn, res, T, mixed, nullptr);
                    const std::vector<float> got = host(mixed, (size_t) T * c.d_model);
                    std::printf(" | layer %d mixer input vs llama %.2e", l + 1,
                                rel(got.data(), dump.get(at("hc_mixed", l + 1, "#1")).f.data(), got.size()));
                }
                std::printf("  %s\n", ok ? "PASS" : "FAIL");
            }
            std::printf("time with per-layer copies: one chunk %.3f s, chunked %.3f s\n", t_one, t_two);
            {
                engine::Pipeline p(fam, T, chunk);
                run_timed(p, tok, chunk);   // warm-up (cuBLAS heuristics, first-touch)
            }
            for (int ch : { 1024, 2048, 4096 }) {
                const int mc = std::min(ch, (T + 3) / 4 * 4);
                engine::Pipeline p(fam, T, mc);
                const double sec = run_timed(p, tok, mc);
                std::printf("prefill %d tokens in chunks of %d: %.1f ms = %.0f tok/s on %d layers (%.1f us/token/layer)\n",
                            T, mc, sec * 1e3, T / sec, c.n_layer, sec * 1e6 / T / c.n_layer);
            }
        } else {
            throw std::runtime_error("mode must be short, stream, decode or long");
        }
        std::printf("%s\n", fails ? "FAIL" : "PASS");
        return fails ? 1 : 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}

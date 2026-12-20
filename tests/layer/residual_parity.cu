// The engine against saved reference tensors of any family: the residual after every layer, and the logits.
//   <ref dir>/tokens.i32 [T], res_<layer, 2 digits>.f32 [T][res_width], logits.f32 [T][n_vocab]
// The prompt runs as one chunk of `prompt` rows, then `step` rows at a time (the decode path for step <= 32).
// Printed per layer: relative error over all rows of both parts; at the end KL(reference || engine) and top-1.
// usage: residual_parity <model.gguf> <ref dir> [prompt rows, default all] [step, default 1] [fail above mean KL, default 0.01]
#include "core/cuda_check.h"
#include "engine/model.h"
#include "engine/options.h"
#include "engine/stage.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

using namespace truss;

namespace {

template <class V> std::vector<V> load(const std::string & path)
{
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot read " + path);
    std::vector<V> v((size_t) in.tellg() / sizeof(V));
    in.seekg(0);
    in.read(reinterpret_cast<char *>(v.data()), v.size() * sizeof(V));
    return v;
}

double log_sum(const float * x, int n)
{
    const float top = *std::max_element(x, x + n);
    double s = 0;
    for (int i = 0; i < n; ++i) s += std::exp((double) x[i] - top);
    return top + std::log(s);
}

double kl(const float * p, const float * q, int n)
{
    const double lp = log_sum(p, n), lq = log_sum(q, n);
    double s = 0;
    for (int i = 0; i < n; ++i) {
        const double a = p[i] - lp;
        if (a > -30) s += std::exp(a) * (a - (q[i] - lq));
    }
    return s;
}

struct Error { double num[2] = {}, den[2] = {}; };   // [prompt, steps]

}  // namespace

int main(int argc, char ** argv)
{
    if (argc < 3) return std::fprintf(stderr, "usage: %s <model.gguf> <ref dir> [prompt rows] [step] [max KL]\n", argv[0]), 2;
    try {
        const std::string dir = std::string(argv[2]) + "/";
        const std::vector<int32_t> tok = load<int32_t>(dir + "tokens.i32");
        const int T = (int) tok.size(), prompt = argc > 3 ? std::min(T, std::atoi(argv[3])) : T;
        const int step = argc > 4 ? std::atoi(argv[4]) : 1;
        const double limit = argc > 5 ? std::atof(argv[5]) : 0.01;
        const auto file = gguf::File::open(argv[1]);
        const auto fam = engine::open_family(*file, {});
        const int L = fam->n_layer(), W = fam->res_width(), V = fam->n_vocab();
        engine::Options o;
        o.act = blocks::Activations::FP16;
        o.prefill_rows = std::max(prompt, 64);
        engine::apply_env(o);
        const int n_ctx = (T + 1023) / 1024 * 1024;
        engine::Stage st(*fam, n_ctx, o.prefill_rows, o, engine::StageSpec{ 0, L, -1, 1.0, nullptr, nullptr });
        st.select(0);
        st.reset();
        const std::vector<float> want = load<float>(dir + "logits.f32");
        std::vector<Error> err(L);
        std::vector<float> got((size_t) T * W), logits((size_t) T * V);
        float * dev = nullptr;   // the head writes device rows
        TRUSS_CUDA(cudaMalloc(&dev, (size_t) 16 * V * sizeof(float)));
        int at = 0;
        const engine::LayerHook hook = [&](int l, const float * res, int rows) {
            char name[32];
            std::snprintf(name, sizeof name, "res_%02d.f32", l);
            std::ifstream in(dir + name, std::ios::binary);
            if (!in) return;
            std::vector<float> ref((size_t) rows * W);
            in.seekg((std::streamoff) at * W * 4);
            in.read(reinterpret_cast<char *>(ref.data()), ref.size() * 4);
            TRUSS_CUDA(cudaMemcpy(got.data(), res, ref.size() * 4, cudaMemcpyDeviceToHost));
            Error & e = err[l];
            const int part = at >= prompt;
            for (size_t i = 0; i < ref.size(); ++i) {
                const double x = (double) got[i] - ref[i];
                e.num[part] += x * x, e.den[part] += (double) ref[i] * ref[i];
            }
        };
        while (at < T) {
            const int rows = at < prompt ? prompt - at : std::min(step, T - at);
            st.run_chunk(tok.data() + at, at, rows, hook, false);
            for (int r = 0; r < rows; r += 16) {
                const int n = std::min(16, rows - r);
                st.head(r, n, dev);
                st.gpu().sync();
                TRUSS_CUDA(cudaMemcpy(logits.data() + (size_t) (at + r) * V, dev, (size_t) n * V * 4, cudaMemcpyDeviceToHost));
            }
            at += rows;
        }
        for (int l = 0; l < L; ++l)
            std::printf("layer %2d rel err  prompt %.3e  steps %.3e\n", l, std::sqrt(err[l].num[0] / std::max(err[l].den[0], 1e-30)),
                        std::sqrt(err[l].num[1] / std::max(err[l].den[1], 1e-30)));
        double sum[2] = {}, worst = 0;
        int same[2] = {};
        for (int t = 0; t < T; ++t) {
            const float * a = &want[(size_t) t * V], * b = &logits[(size_t) t * V];
            const double k = kl(a, b, V);
            sum[t >= prompt] += k, worst = std::max(worst, k);
            same[t >= prompt] += std::max_element(a, a + V) - a == std::max_element(b, b + V) - b;
        }
        std::printf("prompt %d rows: KL %.5f top-1 %d\n", prompt, sum[0] / prompt, same[0]);
        if (T > prompt) std::printf("steps  %d rows (by %d): KL %.5f top-1 %d\n", T - prompt, step, sum[1] / (T - prompt), same[1]);
        const bool ok = (sum[0] + sum[1]) / T <= limit;
        std::printf("worst row KL %.5f\n%s\n", worst, ok ? "PASS" : "FAIL");
        return !ok;
    } catch (const std::exception & e) {
        return std::fprintf(stderr, "FAIL: %s\n", e.what()), 1;
    }
}

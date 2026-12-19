// attn::gated_gqa_* vs an fp64 CPU reference, Muse Glimmer shape (H 32, HKV 2, D 128, q scale 3.87): the windowed layer
// with rope on a ring that wraps, and the full layer without rope. Chunks, single tokens and verify windows, before and
// after the window fills and the ring wraps; windows up to 16 rows bit-identical to their rows alone. Inputs N(0,1), outputs NaN-filled first. Gate: rel <= 3e-3.
// usage: gated_gqa_test
#include "kernels/attn/gated_gqa.cuh"

#include "core/cuda_check.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using truss::attn::GatedGqaShape;

namespace {

constexpr int D = 128;

template <class X> X * dev(size_t n)
{
    X * p;
    TRUSS_CUDA(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(X)));
    return p;
}

float * up(const std::vector<float> & v)
{
    float * p = dev<float>(v.size());
    TRUSS_CUDA(cudaMemcpy(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice));
    return p;
}

void prep(const GatedGqaShape & s, const float * x, int pos, double * out)
{
    double ss = 0;
    for (int d = 0; d < D; ++d) ss += (double) x[d] * x[d];
    const double r = 1.0 / std::sqrt(ss / D + s.eps);
    for (int i = 0; i < D / 2; ++i) {
        const double ang = s.rope_base > 0 ? pos * std::pow((double) s.rope_base, -2.0 * i / D) : 0.0;
        const double a = x[i] * r, b = x[i + D / 2] * r;
        out[i] = a * std::cos(ang) - b * std::sin(ang), out[i + D / 2] = b * std::cos(ang) + a * std::sin(ang);
    }
}

int run(const char * name, const GatedGqaShape & s, int cap, int n_ctx)
{
    const int H = s.H, HKV = s.HKV, G = H / HKV;
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    const auto randn = [&](size_t n) { std::vector<float> v(n); for (float & x : v) x = nd(rng); return v; };
    const size_t crow = (size_t) HKV * D;
    half * kc = dev<half>(cap * crow), * vc = dev<half>(cap * crow);
    std::vector<double> K(n_ctx * crow), V(n_ctx * crow);   // by absolute position
    const size_t ws_bytes = truss::attn::gated_gqa_workspace_bytes(s, 64, n_ctx);
    char * ws = dev<char>(ws_bytes);
    int fails = 0, pos0 = 0;
    for (int T : { 1, 3, 16, 17, 60, 403, 1, 512, 1, 33, 200, 512, 512, 1, 2, 16, 1 }) {   // sum 2292 + 16
        if (s.block && T > 16) T = 16 * (1 + T / 64);   // a drafter's blocks, and wider ones
        const std::vector<float> q = randn((size_t) T * H * D), k = randn(T * crow), v = randn(T * crow),
                                 gt = randn((size_t) T * H * D);   // a block layer has no gate
        float * dq = up(q), * dk = up(k), * dv = up(v), * dg = up(gt);
        const size_t n = (size_t) T * H * D;
        half * q16 = dev<half>(n), * o16 = dev<half>(n);
        TRUSS_CUDA(cudaMemset(o16, 0xff, n * sizeof(half)));
        truss::attn::gated_gqa_prepare(s, dq, dk, dv, pos0, T, cap, q16, kc, vc, nullptr);
        truss::attn::gated_gqa_attention(s, q16, s.block ? nullptr : dg, kc, vc, pos0, T, cap, o16, ws, ws_bytes, nullptr);
        std::vector<half> got(n);
        TRUSS_CUDA(cudaMemcpy(got.data(), o16, n * sizeof(half), cudaMemcpyDeviceToHost));
        int moved = 0;   // a causal window's rows must have the bits each row gets alone
        if (!s.block && T > 1 && T <= 16)
            for (int i = 0; i < T; ++i) {
                truss::attn::gated_gqa_attention(s, q16 + (size_t) i * H * D, dg + (size_t) i * H * D, kc, vc, pos0 + i, 1, cap,
                                                 o16, ws, ws_bytes, nullptr);
                std::vector<half> one((size_t) H * D);
                TRUSS_CUDA(cudaMemcpy(one.data(), o16, one.size() * sizeof(half), cudaMemcpyDeviceToHost));
                moved += std::memcmp(one.data(), &got[(size_t) i * H * D], one.size() * sizeof(half)) != 0;
            }
        for (int t = 0; t < T; ++t)
            for (int h = 0; h < HKV; ++h) {
                prep(s, &k[(t * (size_t) HKV + h) * D], pos0 + t, &K[((pos0 + t) * (size_t) HKV + h) * D]);
                for (int d = 0; d < D; ++d) V[((pos0 + t) * (size_t) HKV + h) * D + d] = v[(t * (size_t) HKV + h) * D + d];
            }
        double num = 0, den = 0;
        bool nan = false;
#pragma omp parallel for reduction(+ : num, den) reduction(|| : nan) schedule(dynamic)
        for (int t = 0; t < T; ++t) {
            const int pos = pos0 + t, lo = s.window ? std::max(0, pos - s.window + 1) : 0;
            const int hi = s.block ? pos0 + T - 1 : pos;
            std::vector<double> qr(D), p(hi + 1), o(D);
            for (int h = 0; h < H; ++h) {
                prep(s, &q[((size_t) t * H + h) * D], pos, qr.data());
                double mx = -1e300, l = 0;
                for (int c = lo; c <= hi; ++c) {
                    const double * kr = &K[(c * (size_t) HKV + h / G) * D];
                    double a = 0;
                    for (int d = 0; d < D; ++d) a += qr[d] * kr[d];
                    p[c] = a * s.q_scale / std::sqrt((double) D), mx = std::max(mx, p[c]);
                }
                std::fill(o.begin(), o.end(), 0.0);
                for (int c = lo; c <= hi; ++c) {
                    const double w = std::exp(p[c] - mx), * vr = &V[(c * (size_t) HKV + h / G) * D];
                    l += w;
                    for (int d = 0; d < D; ++d) o[d] += w * vr[d];
                }
                for (int d = 0; d < D; ++d) {
                    const size_t at = ((size_t) t * H + h) * D + d;
                    const double want = o[d] / l / (s.block ? 1.0 : 1.0 + std::exp(-(double) gt[at])), g = __half2float(got[at]);
                    nan = nan || std::isnan(g);
                    num += (g - want) * (g - want), den += want * want;
                }
            }
        }
        const double rel = std::sqrt(num / den);
        const bool ok = !nan && rel <= 3e-3 && !moved;
        fails += !ok;
        std::printf("%-6s pos0 %5d T %4d: rel %.2e%s%s  %s\n", name, pos0, T, rel, nan ? " NaN" : "",
                    moved ? " rows differ from single-token" : "", ok ? "PASS" : "FAIL");
        for (void * x : { (void *) dq, (void *) dk, (void *) dv, (void *) dg, (void *) q16, (void *) o16 }) cudaFree(x);
        pos0 += T;
    }
    for (void * x : { (void *) kc, (void *) vc, (void *) ws }) cudaFree(x);
    return fails;
}

}  // namespace

int main()
{
    // window 512 on a ring of 1024 (the plan's 2292 positions wrap it twice), a window on a cache that never wraps and
    // is shorter than window + T - 1 (a context just over the window), and a full layer
    const int fails = run("window", { 32, 2, D, 1e-5f, 3.87f, 5e5f, 512 }, 1024, 4096) +
                      run("flat", { 32, 2, D, 1e-5f, 3.87f, 5e5f, 2048 }, 2304, 2304) +
                      run("full", { 32, 2, D, 1e-5f, 3.87f, 0.f, 0 }, 4096, 4096) +
                      run("block", { 32, 8, D, 1e-5f, 1.f, 5e5f, 256, true }, 4096, 4096) +   // the Muse drafter's shape
                      run("block8", { 16, 2, D, 1e-5f, 1.f, 5e5f, 0, true }, 4096, 4096);
    std::printf("%s\n", fails ? "FAIL" : "ALL PASS");
    return fails != 0;
}

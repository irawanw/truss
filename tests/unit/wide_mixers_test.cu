// The kernels of the wide-residual family against fp64 references on the host, inputs N(0,1):
//   wide::step        write + two reads in one launch; the same rows one at a time are bit-identical
//   gdp::*            conv, recurrence and gated norm over a chunk; chunk = single rows (state and outputs bit-identical)
//   attn::shared_kv_* every row visible, and the indexer's top-k rows; up to EXACT_ROWS rows bit-identical to single rows
// Gate: relative error <= 2e-3 (fp16 outputs and caches).
// usage: wide_mixers_test
#include "core/cuda_check.h"
#include "kernels/attn/shared_kv.cuh"
#include "kernels/ds41/indexer.cuh"
#include "kernels/gdp/gdp.cuh"
#include "kernels/wide/wide_residual.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using namespace truss;

namespace {

std::mt19937 rng(7);
int failures = 0;

std::vector<float> randn(size_t n, float scale = 1.f)
{
    std::normal_distribution<float> d(0.f, scale);
    std::vector<float> v(n);
    for (float & x : v) x = d(rng);
    return v;
}

template <class X> X * dev(size_t n)
{
    X * p;
    TRUSS_CUDA(cudaMalloc(&p, n * sizeof(X)));
    TRUSS_CUDA(cudaMemset(p, 0xff, n * sizeof(X)));
    return p;
}
template <class X> X * up(const std::vector<X> & v)
{
    X * p = dev<X>(v.size());
    TRUSS_CUDA(cudaMemcpy(p, v.data(), v.size() * sizeof(X), cudaMemcpyHostToDevice));
    return p;
}
template <class X> std::vector<X> down(const X * p, size_t n)
{
    std::vector<X> v(n);
    TRUSS_CUDA(cudaMemcpy(v.data(), p, n * sizeof(X), cudaMemcpyDeviceToHost));
    return v;
}
std::vector<half> halves(const std::vector<float> & v)
{
    std::vector<half> h(v.size());
    for (size_t i = 0; i < v.size(); ++i) h[i] = __float2half(v[i]);
    return h;
}
double val(float x) { return x; }
double val(half x) { return __half2float(x); }

template <class X> void near(const char * what, const X * got, const std::vector<double> & want)
{
    const std::vector<X> g = down(got, want.size());
    double num = 0, den = 0;
    for (size_t i = 0; i < want.size(); ++i) num += std::pow(val(g[i]) - want[i], 2), den += want[i] * want[i];
    const double rel = std::sqrt(num / den);
    const bool ok = rel <= 2e-3;   // false for NaN
    std::printf("%-44s rel %.2e  %s\n", what, rel, ok ? "PASS" : "FAIL");
    failures += !ok;
}
template <class X> void equal(const char * what, const X * a, const X * b, size_t n)
{
    const bool ok = !std::memcmp(down(a, n).data(), down(b, n).data(), n * sizeof(X));
    std::printf("%-44s bit-identical  %s\n", what, ok ? "PASS" : "FAIL");
    failures += !ok;
}

void test_wide()
{
    constexpr int T = 5, d = 3072, S = wide::STREAMS;
    const float eps = 1e-5f;
    const auto st = randn((size_t) T * S * d, 3.f), u = randn((size_t) T * d), f = randn(3 * S), rb = randn(S), na = randn(d), nb = randn(d);
    std::vector<double> s1(st.size()), ya((size_t) T * d), yb(ya.size());
    for (int t = 0; t < T; ++t) {
        double sa = 0, sb = 0;
        for (int i = 0; i < d; ++i) {
            double a = 0, b = 0;
            for (int s = 0; s < S; ++s) {
                const size_t at = ((size_t) t * S + s) * d + i;
                s1[at] = (double) f[S + s] * st[at] + (double) f[2 * S + s] * u[(size_t) t * d + i];
                a += f[s] * s1[at], b += rb[s] * s1[at];
            }
            ya[(size_t) t * d + i] = a, yb[(size_t) t * d + i] = b, sa += a * a, sb += b * b;
        }
        for (int i = 0; i < d; ++i)
            ya[(size_t) t * d + i] *= na[i] / std::sqrt(sa / d + eps), yb[(size_t) t * d + i] *= nb[i] / std::sqrt(sb / d + eps);
    }
    float * dst = up(st), * one = up(st), * du = up(u), * df = up(f), * drb = up(rb), * dna = up(na), * dnb = up(nb);
    float * a32 = dev<float>(ya.size()), * b1 = dev<float>(ya.size());
    half * b16 = dev<half>(ya.size()), * b161 = dev<half>(ya.size());
    wide::step(dst, T, d, { du, df }, { df, dna, a32, nullptr }, { drb, dnb, nullptr, b16 }, eps, nullptr);
    near("wide: streams", dst, s1), near("wide: first read", a32, ya), near("wide: second read, fp16", b16, yb);
    for (int t = 0; t < T; ++t)
        wide::step(one + (size_t) t * S * d, 1, d, { du + t * d, df }, { df, dna, b1 + t * d, nullptr },
                   { drb, dnb, nullptr, b161 + t * d }, eps, nullptr);
    equal("wide: rows one at a time", one, dst, s1.size()), equal("wide: their reads", b1, a32, ya.size());
}

void test_gdp()
{
    using gdp::DK;
    using gdp::DV;
    const gdp::Dims s{ 4, 3, 4 };
    constexpr int T = 9;
    const float eps = 1e-5f;
    const auto q = randn((size_t) T * s.q_dim()), k = randn((size_t) T * s.k_dim()), v = randn((size_t) T * s.v_dim());
    const auto ab = randn((size_t) T * s.ab_dim()), gate = randn((size_t) T * s.out_dim()), w = randn((size_t) s.channels() * s.conv);
    const auto hist = randn(s.conv_floats()), dt = randn(s.H), norm = randn(s.out_dim()), st = randn(s.state_floats());
    auto a = randn(s.H);
    for (float & x : a) x = -std::fabs(x) * 0.1f;
    const auto silu = [](double x) { return x / (1 + std::exp(-x)); };
    const auto conv = [&](const std::vector<float> & x, int width, int c0) {
        std::vector<double> y(x.size());
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < width; ++c) {
                double acc = 0;
                for (int j = 0; j < s.conv; ++j) {
                    const int from = t - (s.conv - 1) + j;
                    const double xv = from >= 0 ? x[(size_t) from * width + c] : hist[(size_t) (c0 + c) * (s.conv - 1) + from + s.conv - 1];
                    acc += xv * w[(size_t) (c0 + c) * s.conv + j];
                }
                y[(size_t) t * width + c] = silu(acc);
            }
        return y;
    };
    const auto qa = conv(q, s.q_dim(), 0), ka = conv(k, s.k_dim(), s.q_dim()), va = conv(v, s.v_dim(), s.q_dim() + s.k_dim());
    std::vector<double> S(st.begin(), st.end()), out((size_t) T * s.out_dim());
    const auto unit = [](const double * x) {
        double ss = 1e-6;
        for (int i = 0; i < DK; ++i) ss += x[i] * x[i];
        std::vector<double> y(x, x + DK);
        for (double & e : y) e /= std::sqrt(ss);
        return y;
    };
    for (int h = 0; h < s.H; ++h) {
        double * M = &S[(size_t) h * DK * DV];
        for (int t = 0; t < T; ++t) {
            const float * l = &ab[(size_t) t * s.ab_dim()];
            const double decay = std::exp(a[h] * std::log1p(std::exp((double) l[h] + dt[h])));
            for (int i = 0; i < DK * DV; ++i) M[i] *= decay;
            const auto mem = [&](const std::vector<double> & key, int j) {
                double m = 0;
                for (int i = 0; i < DK; ++i) m += key[i] * M[i * DV + j];
                return m;
            };
            for (int r = 0; r < s.R; ++r) {
                const size_t row = ((size_t) t * s.H + h) * s.R + r;
                const auto key = unit(&ka[row * DK]);
                const double beta = 1 / (1 + std::exp(-(double) l[s.H + h * s.R + r]));
                for (int j = 0; j < DV; ++j) {
                    const double e = beta * (va[row * DV + j] - mem(key, j));
                    for (int i = 0; i < DK; ++i) M[i * DV + j] += key[i] * e;
                }
            }
            const size_t row = (size_t) t * s.H + h;
            const auto key = unit(&qa[row * DK]);
            double ss = 0;
            for (int j = 0; j < DV; ++j) {
                out[row * DV + j] = mem(key, j) / std::sqrt((double) DK) * silu(gate[row * DV + j]);
                ss += out[row * DV + j] * out[row * DV + j];
            }
            for (int j = 0; j < DV; ++j) out[row * DV + j] *= norm[h * DV + j] / std::sqrt(ss / DV + eps);
        }
    }
    float * dw = up(w), * dab = up(ab), * dg = up(gate), * da = up(a), * ddt = up(dt), * dn = up(norm);
    float * res[2][3];
    half * o[2];
    for (int single = 0; single < 2; ++single) {
        float * dq = up(q), * dk = up(k), * dv = up(v), * dh = up(hist), * ds = up(st);
        o[single] = dev<half>(out.size());
        for (int t = 0, n = single ? 1 : T; t < T; t += n) {
            float * tq = dq + (size_t) t * s.q_dim(), * tk = dk + (size_t) t * s.k_dim(), * tv = dv + (size_t) t * s.v_dim();
            gdp::conv_silu(s, tq, tk, tv, dw, dh, n, nullptr);
            gdp::recurrence(s, tq, tk, tv, dab + (size_t) t * s.ab_dim(), dg + (size_t) t * s.out_dim(), da, ddt, dn, eps, ds, ds,
                            o[single] + (size_t) t * s.out_dim(), n, nullptr);
        }
        res[single][0] = dk, res[single][1] = dh, res[single][2] = ds;
    }
    near("gdp: conv rows", res[0][0], ka), near("gdp: state", res[0][2], S), near("gdp: output", o[0], out);
    equal("gdp: rows one at a time, output", o[1], o[0], out.size());
    equal("gdp: their state", res[1][2], res[0][2], S.size()), equal("gdp: their conv rows", res[1][1], res[0][1], hist.size());
}

void test_attention(int pos0, int T, int top_k)
{
    using A = attn::SharedKv;
    const int n = pos0 + T;
    const auto q = randn((size_t) T * A::HEADS * A::D), iq = randn((size_t) T * A::IH * A::ID), iw = randn((size_t) T * A::IH);
    const auto k = halves(randn((size_t) n * A::D)), v = halves(randn((size_t) n * A::D)), ik = halves(randn((size_t) n * A::ID));
    const bool sparse = n > top_k;
    std::vector<int> want_idx((size_t) T * top_k, -1);
    std::vector<double> out((size_t) T * A::HEADS * A::D, 0.0);
    for (int t = 0; t < T; ++t) {
        const int seen = pos0 + t + 1;
        std::vector<int> rows(seen);
        std::iota(rows.begin(), rows.end(), 0);
        if (seen > top_k) {
            std::vector<double> sc(seen, 0.0);
            for (int j = 0; j < seen; ++j)
                for (int h = 0; h < A::IH; ++h) {
                    double dot = 0;
                    for (int i = 0; i < A::ID; ++i) dot += (double) iq[((size_t) t * A::IH + h) * A::ID + i] * val(ik[(size_t) j * A::ID + i]);
                    sc[j] += std::max(dot, 0.0) * iw[(size_t) t * A::IH + h];
                }
            std::stable_sort(rows.begin(), rows.end(), [&](int x, int y) { return sc[x] > sc[y]; });
            rows.resize(top_k);
            std::sort(rows.begin(), rows.end());
        }
        std::copy(rows.begin(), rows.end(), want_idx.begin() + (size_t) t * top_k);
        for (int h = 0; h < A::HEADS; ++h) {
            const size_t at = ((size_t) t * A::HEADS + h) * A::D;
            std::vector<double> p;
            double top = -1e300, sum = 0;
            for (int j : rows) {
                double dot = 0;
                for (int i = 0; i < A::D; ++i) dot += (double) q[at + i] * val(k[(size_t) j * A::D + i]);
                p.push_back(dot / std::sqrt((double) A::D)), top = std::max(top, p.back());
            }
            for (double & x : p) sum += x = std::exp(x - top);
            for (size_t r = 0; r < rows.size(); ++r)
                for (int i = 0; i < A::D; ++i) out[at + i] += p[r] / sum * val(v[(size_t) rows[r] * A::D + i]);
        }
    }
    char name[64];
    const auto label = [&](const char * what) { return std::snprintf(name, sizeof name, "attn %d+%d: %s", pos0, T, what), name; };
    float * dq = up(q), * diq = up(iq), * diw = up(iw), * sc = dev<float>((size_t) T * n);
    half * dk = up(k), * dv = up(v), * dik = up(ik), * o = dev<half>(out.size()), * o1 = dev<half>(out.size());
    int * idx = sparse ? dev<int>(want_idx.size()) : nullptr;
    void * ws = dev<char>(attn::shared_kv_workspace_bytes(T));
    if (sparse) {
        attn::index_scores(diq, diw, dik, pos0, T, sc, nullptr);
        ds41::select_topk(sc, T, n, top_k, idx, nullptr);
        const std::vector<int> got = down(idx, want_idx.size());
        size_t differ = 0;
        for (size_t i = 0; i < got.size(); ++i) differ += got[i] != want_idx[i];
        std::printf("%-44s %zu of %zu ids differ  %s\n", label("selection"), differ, got.size(), differ ? "FAIL" : "PASS");
        failures += differ != 0;
    }
    attn::shared_kv_attention(dq, dk, dv, idx, top_k, pos0, T, o, ws, nullptr);
    near(label("output"), o, out);
    if (T > A::EXACT_ROWS) return;
    for (int t = 0; t < T; ++t)
        attn::shared_kv_attention(dq + (size_t) t * A::HEADS * A::D, dk, dv, sparse ? idx + (size_t) t * top_k : nullptr, top_k,
                                  pos0 + t, 1, o1 + (size_t) t * A::HEADS * A::D, ws, nullptr);
    equal(label("rows one at a time"), o1, o, out.size());
}

}  // namespace

int main()
{
    test_wide();
    test_gdp();
    test_attention(0, 1, 64);
    test_attention(0, 70, 2048);
    test_attention(37, 9, 2048);
    test_attention(250, 16, 64);
    test_attention(50, 90, 64);   // the first rows see fewer than top_k rows
    std::printf("%s\n", failures ? "FAIL" : "PASS");
    return failures != 0;
}

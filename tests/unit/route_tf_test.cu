// X3.2 S3: TF route ports vs the current TRUSS path.
//  - ffn::route_tf (tf_route_topk_warp port) vs ffn::route: ids agreement, weight rel error.
//  - moe::route_plan_tf (plan_rank/offsets/scatter port) vs a host stable counting sort: exact match of
//    e_off, rb_off, pair_pos, pair_tok, pair_w.
// usage: route_tf_test [T ...]
#include "core/cuda_check.h"
#include "kernels/ffn/ffn_ops.cuh"
#include "kernels/moe/moe_prefill.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace truss;

namespace {

constexpr int E = 256, K = 8;

float * upload(const std::vector<float> & v)
{
    float * d;
    TRUSS_CUDA(cudaMalloc(&d, v.size() * 4));
    TRUSS_CUDA(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    return d;
}
int * upload_i(const std::vector<int> & v)
{
    int * d;
    TRUSS_CUDA(cudaMalloc(&d, v.size() * 4));
    TRUSS_CUDA(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    return d;
}
template <class T> T * allocn(size_t n)
{
    T * d;
    TRUSS_CUDA(cudaMalloc(&d, n * sizeof(T)));
    return d;
}
template <class T> std::vector<T> download(const T * d, size_t n)
{
    std::vector<T> v(n);
    TRUSS_CUDA(cudaMemcpy(v.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}

int run_topk(int T, std::mt19937 & rng, bool ties)
{
    std::normal_distribution<float> nd(0.f, 2.f);
    std::vector<float> logits((size_t) T * E);
    for (auto & x : logits) x = ties ? (float) (rng() % 4) * 0.5f : nd(rng);
    float * dl = upload(logits);
    int * ids0 = allocn<int>((size_t) T * K), * ids1 = allocn<int>((size_t) T * K);
    float * w0 = allocn<float>((size_t) T * K), * w1 = allocn<float>((size_t) T * K);
    ffn::route(dl, T, E, K, ids0, w0, nullptr);
    ffn::route_tf(dl, T, E, K, ids1, w1, nullptr);
    TRUSS_CUDA(cudaDeviceSynchronize());
    const auto a = download(ids0, (size_t) T * K), b = download(ids1, (size_t) T * K);
    const auto wa = download(w0, (size_t) T * K), wb = download(w1, (size_t) T * K);
    size_t id_diff = 0;
    double num = 0, den = 0, mx = 0;
    bool finite = true;
    for (size_t i = 0; i < a.size(); ++i) {
        id_diff += a[i] != b[i];
        finite &= std::isfinite(wa[i]) && std::isfinite(wb[i]);
        const double d = (double) wb[i] - (double) wa[i];
        num += d * d;
        den += (double) wa[i] * wa[i];
        mx = std::max(mx, std::fabs(d));
    }
    const double rel = finite ? std::sqrt(num / den) : INFINITY;
    const bool ok = rel <= 1e-5;
    std::printf("topk T=%-5d %s ids differ %zu/%zu wts rel %.3e max %.3e %s\n", T, ties ? "ties " : "rand ",
                id_diff, a.size(), rel, mx, ok ? "PASS" : "FAIL");
    for (void * p : { (void *) dl, (void *) ids0, (void *) ids1, (void *) w0, (void *) w1 }) cudaFree(p);
    return !ok;
}

int run_plan(int T, std::mt19937 & rng)
{
    const int P = T * K;
    std::uniform_int_distribution<int> ed(-1, E);   // ids in [-1, E): some skipped pairs at both ends
    std::uniform_real_distribution<float> ud(0.f, 1.f);
    std::vector<int> ids(P);
    std::vector<float> wts(P);
    for (int i = 0; i < P; ++i) {
        ids[i] = ed(rng);
        wts[i] = ud(rng);
    }
    // host stable counting sort
    std::vector<int> cnt(E, 0);
    for (int e : ids)
        if (e >= 0 && e < E) cnt[e]++;
    std::vector<int> e_off(E + 1, 0), rb_off(E + 1, 0);
    for (int e = 0; e < E; ++e) {
        e_off[e + 1] = e_off[e] + cnt[e];
        rb_off[e + 1] = rb_off[e] + (cnt[e] + 63) / 64;
    }
    std::vector<int> pair_pos(P, -2), pair_tok(P), seen = e_off;
    std::vector<float> pair_w(P);
    for (int p = 0; p < P; ++p) {
        const int e = ids[p];
        if (e >= 0 && e < E) {
            const int dest = seen[e]++;
            pair_pos[p] = dest;
            pair_tok[dest] = p / K;
            pair_w[dest] = wts[p];
        } else
            pair_pos[p] = -1;
    }
    int * d_ids = upload_i(ids);
    float * d_wts = upload(wts);
    const int nblk = (P + 1023) / 1024;
    int * hist = allocn<int>((size_t) nblk * E), * rank = allocn<int>(P);
    int * d_eoff = allocn<int>(E + 1), * d_rboff = allocn<int>(E + 1);
    int * d_ptok = allocn<int>(P), * d_ppos = allocn<int>(P);
    float * d_pw = allocn<float>(P);
    moe::route_plan_tf(d_ids, d_wts, P, E, K, hist, rank, d_eoff, d_rboff, d_ptok, d_pw, d_ppos, nullptr);
    TRUSS_CUDA(cudaDeviceSynchronize());
    int fails = 0;
    auto chk_i = [&](const char * what, const std::vector<int> & got, const std::vector<int> & want) {
        size_t diff = 0;
        for (size_t i = 0; i < want.size(); ++i) diff += got[i] != want[i];
        std::printf("plan T=%-5d %-10s differ %zu/%zu %s\n", T, what, diff, want.size(), diff ? "FAIL" : "PASS");
        fails += diff != 0;
    };
    chk_i("e_off", download(d_eoff, E + 1), e_off);
    chk_i("rb_off", download(d_rboff, E + 1), rb_off);
    chk_i("pair_pos", download(d_ppos, P), pair_pos);
    chk_i("pair_tok", download(d_ptok, P), pair_tok);
    const auto pw = download(d_pw, P);
    size_t diff = 0;
    for (int i = 0; i < P; ++i) diff += pw[i] != pair_w[i];
    std::printf("plan T=%-5d %-10s differ %zu/%zu %s\n", T, "pair_w", diff, (size_t) P, diff ? "FAIL" : "PASS");
    fails += diff != 0;
    for (void * p : { (void *) d_ids, (void *) d_wts, (void *) hist, (void *) rank, (void *) d_eoff, (void *) d_rboff,
                     (void *) d_ptok, (void *) d_ppos, (void *) d_pw })
        cudaFree(p);
    return fails;
}

}  // namespace

int main(int argc, char ** argv)
{
    try {
        std::mt19937 rng(4242);
        int fails = 0;
        std::vector<int> Ts = { 1, 64, 1000, 2048, 4096 };
        if (argc > 1) {
            Ts.clear();
            for (int i = 1; i < argc; ++i) Ts.push_back(std::atoi(argv[i]));
        }
        for (int T : Ts) {
            fails += run_topk(T, rng, false);
            fails += run_plan(T, rng);
        }
        fails += run_topk(64, rng, true);
        std::printf("%s\n", fails ? "FAIL" : "PASS");
        return fails ? 1 : 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}

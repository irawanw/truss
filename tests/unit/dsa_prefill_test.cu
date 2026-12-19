// dsa::select and dsa::attention vs ref::qsa_select and ref::masked_attention (FP32) on random fp16-exact inputs
// shaped like Flash-Next's DSA layers. A chunk is positions pos0 .. pos0 + T - 1 of an n_ctx-token sequence whose
// caches hold every position; the reference runs the whole sequence and the chunk's rows are compared.
//   select     the same blocks, except swaps of blocks whose fp64 scores tie within 1e-5 (the two paths sum in
//              different orders)
//   attention  on the fast op's own selection (so the check is independent of swaps), gated by sigmoid(gate):
//              rel <= 5e-4 overall, <= 2e-3 per query (fp16 P and fp16 output)
// Long contexts are timed only (the reference is O(n_ctx^2 D) in fp64).
// usage: dsa_prefill_test
#include "core/cuda_check.h"
#include "kernels/dsa/dsa_prefill.cuh"
#include "kernels/dsa/dsa_prepare.cuh"
#include "kernels/reference/ref.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <random>
#include <vector>

using namespace truss;
using Shape = dsa::FlashNext;

namespace {

constexpr int H = Shape::H, HKV = Shape::HKV, D = Shape::D, IH = Shape::IH, ID = Shape::ID, R = Shape::RATIO;
constexpr int TOP = Shape::TOP_BLOCKS;

template <class T> T * dalloc(size_t n)
{
    T * p;
    TRUSS_CUDA(cudaMalloc(&p, n * sizeof(T)));
    TRUSS_CUDA(cudaMemset(p, 0xff, n * sizeof(T)));   // NaN / -1 until written
    return p;
}

struct Buf {   // fp16-exact random values, as fp32 (reference) and fp16 (fast op)
    std::vector<float> h;
    float * f = nullptr;
    half * x = nullptr;
    Buf(size_t n, std::mt19937 & rng, float sd)
    {
        std::normal_distribution<float> nd(0.f, sd);
        h.resize(n);
        std::vector<half> hh(n);
        for (size_t i = 0; i < n; ++i) hh[i] = __float2half(nd(rng)), h[i] = __half2float(hh[i]);
        f = dalloc<float>(n);
        x = dalloc<half>(n);
        TRUSS_CUDA(cudaMemcpy(f, h.data(), n * 4, cudaMemcpyHostToDevice));
        TRUSS_CUDA(cudaMemcpy(x, hh.data(), n * 2, cudaMemcpyHostToDevice));
    }
    ~Buf() { cudaFree(f), cudaFree(x); }
};

double rel(const float * a, const float * b, size_t n)
{
    double num = 0, den = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i])) return INFINITY;
        num += (a[i] - (double) b[i]) * (a[i] - (double) b[i]), den += (double) b[i] * b[i];
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

// Strata's int8 KV format of a host cache [cells][HKV][D]: codes + fp16 scale per KV_GROUP values (as qkv_kernel)
struct Q8Cache {
    int8_t * q = nullptr;
    half * s = nullptr;
    Q8Cache(const std::vector<float> & x)
    {
        const size_t n = x.size(), G = dsa::KV_GROUP;
        std::vector<int8_t> hq(n);
        std::vector<half> hs(n / G);
        for (size_t g = 0; g < n / G; ++g) {
            float m = 0.f;
            for (size_t i = 0; i < G; ++i) m = std::max(m, std::fabs(x[g * G + i]));
            hs[g] = __float2half(m / 127.f);
            const float sc = __half2float(hs[g]), inv = sc > 0.f ? 1.f / sc : 0.f;
            for (size_t i = 0; i < G; ++i)
                hq[g * G + i] = (int8_t) std::max(-127.f, std::min(127.f, std::rint(x[g * G + i] * inv)));
        }
        q = dalloc<int8_t>(n), s = dalloc<half>(n / G);
        TRUSS_CUDA(cudaMemcpy(q, hq.data(), n, cudaMemcpyHostToDevice));
        TRUSS_CUDA(cudaMemcpy(s, hs.data(), n / G * 2, cudaMemcpyHostToDevice));
    }
    ~Q8Cache() { cudaFree(q), cudaFree(s); }
};

int run(int n_ctx, int pos0, int T, bool check, std::mt19937 & rng)
{
    const int nb = n_ctx / R;
    Buf q((size_t) n_ctx * H * D, rng, 1.f), k((size_t) n_ctx * HKV * D, rng, 1.f), v(k.h.size(), rng, 1.f);
    Buf gate((size_t) n_ctx * H * D, rng, 1.f), iq((size_t) n_ctx * IH * ID, rng, 1.f), ik((size_t) nb * ID, rng, 1.f);
    int * blocks = dalloc<int>((size_t) T * TOP), * n_blocks = dalloc<int>(T);
    half * out = dalloc<half>((size_t) T * H * D);
    const size_t ws_bytes = dsa::select_workspace_bytes<Shape>(T, n_ctx);
    void * ws = dalloc<unsigned char>(ws_bytes);
    const size_t aws_bytes = dsa::attention_workspace_bytes<Shape>(T);   // split path (T <= SPLIT_ROWS)
    void * aws = aws_bytes ? dalloc<unsigned char>(aws_bytes) : nullptr;
    const half * cq = q.x + (size_t) pos0 * H * D, * ciq = iq.x + (size_t) pos0 * IH * ID;
    const float * cg = gate.f + (size_t) pos0 * H * D;

    cudaEvent_t e[3];
    for (auto & x : e) cudaEventCreate(&x);
    dsa::select<Shape>(ciq, ik.x, pos0, T, blocks, n_blocks, ws, ws_bytes, nullptr);   // warm-up
    dsa::attention<Shape>(cq, cg, k.x, v.x, blocks, n_blocks, pos0, T, out, aws, aws_bytes, nullptr);
    cudaEventRecord(e[0]);
    dsa::select<Shape>(ciq, ik.x, pos0, T, blocks, n_blocks, ws, ws_bytes, nullptr);
    cudaEventRecord(e[1]);
    dsa::attention<Shape>(cq, cg, k.x, v.x, blocks, n_blocks, pos0, T, out, aws, aws_bytes, nullptr);
    cudaEventRecord(e[2]);
    TRUSS_CUDA(cudaEventSynchronize(e[2]));
    float ms_sel, ms_att;
    cudaEventElapsedTime(&ms_sel, e[0], e[1]);
    cudaEventElapsedTime(&ms_att, e[1], e[2]);
    std::printf("n_ctx=%-6d pos0=%-6d T=%-5d select %.2f ms, attention %.2f ms = %.2f us/token/layer", n_ctx, pos0, T,
                ms_sel, ms_att, (ms_sel + ms_att) * 1e3 / T);
    if (!check) {   // the int8 cache's attention time (the gather dequantizes)
        Q8Cache kq(k.h), vq(v.h);
        dsa::KvCache kc;
        kc.kq = kq.q, kc.ks = kq.s, kc.vq = vq.q, kc.vs = vq.s;
        dsa::attention<Shape>(cq, cg, kc, blocks, n_blocks, pos0, T, out, aws, aws_bytes, nullptr);
        cudaEventRecord(e[1]);
        dsa::attention<Shape>(cq, cg, kc, blocks, n_blocks, pos0, T, out, aws, aws_bytes, nullptr);
        cudaEventRecord(e[2]);
        TRUSS_CUDA(cudaEventSynchronize(e[2]));
        float ms8;
        cudaEventElapsedTime(&ms8, e[1], e[2]);
        std::printf(", int8 KV attention %.2f ms", ms8);
    }

    bool ok = true;
    if (check) {
        std::vector<int> hb((size_t) T * TOP), hn(T);
        TRUSS_CUDA(cudaMemcpy(hb.data(), blocks, hb.size() * 4, cudaMemcpyDeviceToHost));
        TRUSS_CUDA(cudaMemcpy(hn.data(), n_blocks, hn.size() * 4, cudaMemcpyDeviceToHost));
        // our cell sets as a mask for the reference; rows before the chunk stay empty
        std::vector<uint8_t> mask((size_t) n_ctx * n_ctx, 0), want((size_t) n_ctx * n_ctx);
        uint8_t * d_sel = dalloc<uint8_t>(mask.size());
        ref::qsa_select(iq.f, ik.f, n_ctx, IH, ID, R, TOP, d_sel, nullptr);
        TRUSS_CUDA(cudaMemcpy(want.data(), d_sel, want.size(), cudaMemcpyDeviceToHost));
        auto score = [&](int p, int b) {
            double s = 0;
            for (int h = 0; h < IH; ++h) {
                double dot = 0;
                for (int i = 0; i < ID; ++i) dot += (double) iq.h[((size_t) p * IH + h) * ID + i] * ik.h[(size_t) b * ID + i];
                s += std::max(dot, 0.0);
            }
            return s;
        };
        long bad_count = 0, swaps = 0;
        double worst_gap = 0;
        for (int t = 0; t < T; ++t) {
            const int p = pos0 + t, seen = (p + 1) / R;
            bad_count += hn[t] != std::min(seen, TOP);
            uint8_t * row = &mask[(size_t) p * n_ctx];
            for (int i = 0; i < hn[t]; ++i) {
                const int b = hb[(size_t) t * TOP + i];
                if (b < 0 || b >= seen || (i && b <= hb[(size_t) t * TOP + i - 1])) { ++bad_count; continue; }
                for (int e2 = 0; e2 < R; ++e2) row[R * b + e2] = 1;
            }
            for (int j = R * seen; j <= p; ++j) row[j] = 1;
            double ours_min = INFINITY, theirs_max = -INFINITY;   // blocks only we keep vs only the reference keeps
            for (int b = 0; b < seen; ++b) {
                const bool o = row[R * b], w = want[(size_t) p * n_ctx + R * b];
                if (o && !w) ours_min = std::min(ours_min, score(p, b));
                if (!o && w) theirs_max = std::max(theirs_max, score(p, b));
            }
            if (ours_min == INFINITY && theirs_max == -INFINITY) continue;
            ++swaps;
            worst_gap = std::max(worst_gap, ours_min == INFINITY || theirs_max == -INFINITY
                                                ? INFINITY
                                                : std::abs(theirs_max - ours_min) / std::max(ours_min, theirs_max));
        }
        TRUSS_CUDA(cudaMemcpy(d_sel, mask.data(), mask.size(), cudaMemcpyHostToDevice));
        float * ref_out = dalloc<float>((size_t) n_ctx * H * D);
        ref::masked_attention(q.f, k.f, v.f, d_sel, ref_out, n_ctx, H, HKV, D, 1.f / std::sqrt((float) D), nullptr);
        std::vector<float> want_o((size_t) T * H * D), got((size_t) T * H * D);
        std::vector<half> got_h(got.size());
        TRUSS_CUDA(cudaMemcpy(want_o.data(), ref_out + (size_t) pos0 * H * D, want_o.size() * 4, cudaMemcpyDeviceToHost));
        TRUSS_CUDA(cudaMemcpy(got_h.data(), out, got_h.size() * 2, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < got.size(); ++i) {
            got[i] = __half2float(got_h[i]);
            want_o[i] /= 1.f + std::exp(-gate.h[(size_t) pos0 * H * D + i]);
        }
        double worst = 0;
        for (int t = 0; t < T; ++t)
            worst = std::max(worst, rel(&got[(size_t) t * H * D], &want_o[(size_t) t * H * D], (size_t) H * D));
        const double all = rel(got.data(), want_o.data(), got.size());
        // the same attention over the int8 cache (Strata's KV format), against the same fp32 reference
        Q8Cache kq(k.h), vq(v.h);
        dsa::KvCache kc;
        kc.kq = kq.q, kc.ks = kq.s, kc.vq = vq.q, kc.vs = vq.s;
        dsa::attention<Shape>(cq, cg, kc, blocks, n_blocks, pos0, T, out, aws, aws_bytes, nullptr);
        TRUSS_CUDA(cudaMemcpy(got_h.data(), out, got_h.size() * 2, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < got.size(); ++i) got[i] = __half2float(got_h[i]);
        const double all8 = rel(got.data(), want_o.data(), got.size());
        // int8 rounding of K and V (step = max/127 per 64 values): ~1% relative on N(0, 1) data; gate 2e-2
        ok = bad_count == 0 && worst_gap <= 1e-5 && all <= 5e-4 && worst <= 2e-3 && all8 <= 2e-2;
        std::printf(" | select: bad %ld, swaps %ld (worst gap %.1e) | attention rel %.1e, worst query %.1e, int8 KV rel %.1e",
                    bad_count, swaps, worst_gap, all, worst, all8);
        cudaFree(d_sel);
        cudaFree(ref_out);
    }
    std::printf("  %s\n", check ? (ok ? "PASS" : "FAIL") : "(timed)");
    for (auto & x : e) cudaEventDestroy(x);
    cudaFree(blocks), cudaFree(n_blocks), cudaFree(out), cudaFree(ws), cudaFree(aws);
    return ok ? 0 : 1;
}

}  // namespace

// select's decode form (<= SELECT_FEW_ROWS queries, 1024 threads) vs its prefill form (rowwise): the same blocks in
// the same order, bit for bit. coarse: indexer keys rounded to 1/4 so many scores tie (the tie rule decides).
int select_exact(int pos0, int T, bool coarse, std::mt19937 & rng)
{
    const int n_ctx = pos0 + T, nb = n_ctx / R;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<half> hq((size_t) T * IH * ID), hk((size_t) nb * ID);
    for (auto & x : hq) x = __float2half(coarse ? std::round(nd(rng)) : nd(rng));
    for (auto & x : hk) x = __float2half(coarse ? std::round(4 * nd(rng)) / 4 : nd(rng));
    half * iq = dalloc<half>(hq.size()), * ik = dalloc<half>(hk.size());
    TRUSS_CUDA(cudaMemcpy(iq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice));
    TRUSS_CUDA(cudaMemcpy(ik, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice));
    const size_t ws_bytes = dsa::select_workspace_bytes<Shape>(T, n_ctx);
    void * ws = dalloc<unsigned char>(ws_bytes);
    int * b0 = dalloc<int>((size_t) T * TOP), * b1 = dalloc<int>((size_t) T * TOP), * n0 = dalloc<int>(T), * n1 = dalloc<int>(T);
    cudaEvent_t e[4];
    for (auto & x : e) cudaEventCreate(&x);
    dsa::select<Shape>(iq, ik, pos0, T, b0, n0, ws, ws_bytes, nullptr, true);   // warm-up
    dsa::select<Shape>(iq, ik, pos0, T, b1, n1, ws, ws_bytes, nullptr);
    cudaEventRecord(e[0]);
    dsa::select<Shape>(iq, ik, pos0, T, b0, n0, ws, ws_bytes, nullptr, true);
    cudaEventRecord(e[1]);
    dsa::select<Shape>(iq, ik, pos0, T, b1, n1, ws, ws_bytes, nullptr);
    cudaEventRecord(e[2]);
    TRUSS_CUDA(cudaEventSynchronize(e[2]));
    float ms_row, ms_few;
    cudaEventElapsedTime(&ms_row, e[0], e[1]);
    cudaEventElapsedTime(&ms_few, e[1], e[2]);
    std::vector<int> h0((size_t) T * TOP), h1(h0.size()), c0(T), c1(T);
    TRUSS_CUDA(cudaMemcpy(h0.data(), b0, h0.size() * 4, cudaMemcpyDeviceToHost));
    TRUSS_CUDA(cudaMemcpy(h1.data(), b1, h1.size() * 4, cudaMemcpyDeviceToHost));
    TRUSS_CUDA(cudaMemcpy(c0.data(), n0, T * 4, cudaMemcpyDeviceToHost));
    TRUSS_CUDA(cudaMemcpy(c1.data(), n1, T * 4, cudaMemcpyDeviceToHost));
    long bad = 0;
    for (int t = 0; t < T; ++t) {
        bad += c0[t] != c1[t];
        for (int i = 0; i < c0[t]; ++i) bad += h0[(size_t) t * TOP + i] != h1[(size_t) t * TOP + i];
    }
    std::printf("select exact: pos0=%-6d T=%d %s rowwise %.3f ms, few %.3f ms: %s (%ld differ)\n", pos0, T,
                coarse ? "ties  " : "random", ms_row, ms_few, bad ? "FAIL" : "ok", bad);
    for (void * p : { (void *) iq, (void *) ik, ws, (void *) b0, (void *) b1, (void *) n0, (void *) n1 }) cudaFree(p);
    return bad ? 1 : 0;
}


// X3.2 S7: TensorFold Row8 kv8 (group 32) over Q4Lite: fused8 pipe/rows2/pairs8 (or the legacy reader under
// TRUSS_TF_KV8_FUSE=0) vs the fp32 masked-attention reference on the host-dequantized cache (fp16-rounded
// q * s, as both readers produce), plus the rel vs the fp16-cache attention (the kv8 rounding cost).
struct Row8Cache {
    uint8_t * b = nullptr;
    std::vector<float> dq;   // dequantized fp16-values, [cells][HKV][D]
    Row8Cache(const std::vector<float> & x, int cells, int hkv, int d)
    {
        const int HD = d, HKV = hkv;
        const int RB = dsa::KvCache::kv8_row_bytes(HKV, HD);
        std::vector<uint8_t> bytes((size_t) cells * RB, 0);
        dq.resize(x.size());
        for (int c = 0; c < cells; ++c)
            for (int h = 0; h < HKV; ++h) {
                uint8_t * codes = bytes.data() + (size_t) c * RB + h * D;
                half * scales = reinterpret_cast<half *>(bytes.data() + (size_t) c * RB + HKV * D) + h * (D / 32);
                for (int g = 0; g < D / 32; ++g) {
                    float m = 0.f;
                    for (int i = 0; i < 32; ++i) m = std::max(m, std::fabs(x[((size_t) c * HKV + h) * D + g * 32 + i]));
                    const half sh = __float2half(m / 127.f);
                    const float sc = __half2float(sh);
                    scales[g] = sh;
                    for (int i = 0; i < 32; ++i) {
                        const float xv = x[((size_t) c * HKV + h) * D + g * 32 + i];
                        const int q = sc > 0.f ? (int) std::max(-127.f, std::min(127.f, std::rint(xv / sc))) : 0;
                        codes[g * 32 + i] = static_cast<uint8_t>(static_cast<int8_t>(q));
                        dq[((size_t) c * HKV + h) * D + g * 32 + i] = __half2float(__float2half(q * sc));
                    }
                }
            }
        b = dalloc<uint8_t>(bytes.size());
        TRUSS_CUDA(cudaMemcpy(b, bytes.data(), bytes.size(), cudaMemcpyHostToDevice));
    }
    ~Row8Cache() { cudaFree(b); }
};

template <class Shape2>
int run_kv8(int n_ctx, int pos0, int T, bool check, std::mt19937 & rng)
{
    using S2 = Shape2;
    constexpr int H2 = S2::H, HKV2 = S2::HKV, D2 = S2::D, TOP2 = S2::TOP_BLOCKS;
    Buf q((size_t) n_ctx * H2 * D2, rng, 1.f), k((size_t) n_ctx * HKV2 * D2, rng, 1.f), v(k.h.size(), rng, 1.f);
    Buf gate((size_t) n_ctx * H2 * D2, rng, 1.f), iq((size_t) n_ctx * S2::IH * S2::ID, rng, 1.f), ik((size_t) (n_ctx / S2::RATIO) * S2::ID, rng, 1.f);
    int * blocks = dalloc<int>((size_t) T * TOP2), * n_blocks = dalloc<int>(T);
    half * out16 = dalloc<half>((size_t) T * H2 * D2), * out8 = dalloc<half>((size_t) T * H2 * D2);
    const size_t ws_bytes = dsa::select_workspace_bytes<S2>(T, n_ctx);
    void * ws = dalloc<unsigned char>(ws_bytes);
    const size_t aws_bytes = dsa::attention_workspace_bytes<S2>(T);
    void * aws = aws_bytes ? dalloc<unsigned char>(aws_bytes) : nullptr;
    const half * cq = q.x + (size_t) pos0 * H2 * D2, * ciq = iq.x + (size_t) pos0 * S2::IH * S2::ID;
    const float * cg = gate.f + (size_t) pos0 * H2 * D2;
    Row8Cache k8(k.h, n_ctx, HKV2, D2), v8(v.h, n_ctx, HKV2, D2);
    dsa::KvCache kc;
    kc.k8 = k8.b, kc.v8 = v8.b;
    cudaEvent_t e[3];
    for (auto & x : e) cudaEventCreate(&x);
    dsa::select<S2>(ciq, ik.x, pos0, T, blocks, n_blocks, ws, ws_bytes, nullptr);   // warm-up
    dsa::attention<S2>(cq, cg, k.x, v.x, blocks, n_blocks, pos0, T, out16, aws, aws_bytes, nullptr);
    dsa::attention<S2>(cq, cg, kc, blocks, n_blocks, pos0, T, out8, aws, aws_bytes, nullptr);
    cudaEventRecord(e[0]);
    dsa::attention<S2>(cq, cg, k.x, v.x, blocks, n_blocks, pos0, T, out16, aws, aws_bytes, nullptr);
    cudaEventRecord(e[1]);
    dsa::attention<S2>(cq, cg, kc, blocks, n_blocks, pos0, T, out8, aws, aws_bytes, nullptr);
    cudaEventRecord(e[2]);
    TRUSS_CUDA(cudaEventSynchronize(e[2]));
    float ms16, ms8;
    cudaEventElapsedTime(&ms16, e[0], e[1]);
    cudaEventElapsedTime(&ms8, e[1], e[2]);
    std::printf("kv8 Q4Lite n_ctx=%-6d pos0=%-6d T=%-5d fp16 attn %.2f ms, kv8 attn %.2f ms (x%.2f)",
                n_ctx, pos0, T, ms16, ms8, ms16 / std::max(ms8, 1e-3f));
    bool ok = true;
    if (check) {
        std::vector<int> hb((size_t) T * TOP2), hn(T);
        TRUSS_CUDA(cudaMemcpy(hb.data(), blocks, hb.size() * 4, cudaMemcpyDeviceToHost));
        TRUSS_CUDA(cudaMemcpy(hn.data(), n_blocks, hn.size() * 4, cudaMemcpyDeviceToHost));
        std::vector<uint8_t> mask((size_t) n_ctx * n_ctx, 0);
        for (int t = 0; t < T; ++t) {
            const int pp = pos0 + t, seen = (pp + 1) / S2::RATIO;
            uint8_t * rowm = &mask[(size_t) pp * n_ctx];
            for (int i = 0; i < hn[t]; ++i)
                for (int e2 = 0; e2 < S2::RATIO; ++e2) rowm[S2::RATIO * hb[(size_t) t * TOP2 + i] + e2] = 1;
            for (int j = S2::RATIO * seen; j <= pp; ++j) rowm[j] = 1;
        }
        uint8_t * d_sel = dalloc<uint8_t>(mask.size());
        TRUSS_CUDA(cudaMemcpy(d_sel, mask.data(), mask.size(), cudaMemcpyHostToDevice));
        float * dkf = dalloc<float>(k8.dq.size()), * dvf = dalloc<float>(v8.dq.size());
        TRUSS_CUDA(cudaMemcpy(dkf, k8.dq.data(), k8.dq.size() * 4, cudaMemcpyHostToDevice));
        TRUSS_CUDA(cudaMemcpy(dvf, v8.dq.data(), v8.dq.size() * 4, cudaMemcpyHostToDevice));
        float * ref_out = dalloc<float>((size_t) n_ctx * H2 * D2);
        ref::masked_attention(q.f, dkf, dvf, d_sel, ref_out, n_ctx, H2, HKV2, D2, 1.f / std::sqrt((float) D2), nullptr);
        std::vector<float> want_o((size_t) T * H2 * D2), got((size_t) T * H2 * D2), got16(got.size());
        std::vector<half> got_h(got.size());
        TRUSS_CUDA(cudaMemcpy(want_o.data(), ref_out + (size_t) pos0 * H2 * D2, want_o.size() * 4, cudaMemcpyDeviceToHost));
        TRUSS_CUDA(cudaMemcpy(got_h.data(), out8, got_h.size() * 2, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < got.size(); ++i) {
            got[i] = __half2float(got_h[i]);
            want_o[i] /= 1.f + std::exp(-gate.h[(size_t) pos0 * H2 * D2 + i]);
        }
        TRUSS_CUDA(cudaMemcpy(got_h.data(), out16, got_h.size() * 2, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < got16.size(); ++i) got16[i] = __half2float(got_h[i]);
        double worst = 0;
        for (int t = 0; t < T; ++t)
            worst = std::max(worst, rel(&got[(size_t) t * H2 * D2], &want_o[(size_t) t * H2 * D2], (size_t) H2 * D2));
        const double all = rel(got.data(), want_o.data(), got.size());
        const double vs16 = rel(got.data(), got16.data(), got.size());
        ok = all <= 1e-3 && worst <= 3e-3;
        std::printf(" | kv8 vs dequant ref rel %.1e, worst query %.1e, kv8 vs fp16-cache rel %.1e", all, worst, vs16);
        cudaFree(d_sel), cudaFree(dkf), cudaFree(dvf), cudaFree(ref_out);
        // writer exercise (S7): prepare_qkv from fp32 projections into a fresh Row8 cache, then attention over
        // it; faults and non-finite outputs fail here (the host-cache path above never calls the writer).
        {
            std::normal_distribution<float> nd(0.f, 1.f);
            std::vector<float> hqf((size_t) T * H2 * 2 * D2), hkf((size_t) T * HKV2 * D2), hvf(hkf.size());
            for (auto & x : hqf) x = nd(rng);
            for (auto & x : hkf) x = nd(rng);
            for (auto & x : hvf) x = nd(rng);
            std::vector<float> hnorm(D2, 1.f);
            float * dqf = dalloc<float>(hqf.size()), * dkf2 = dalloc<float>(hkf.size()), * dvf2 = dalloc<float>(hvf.size());
            float * dn = dalloc<float>(D2);
            TRUSS_CUDA(cudaMemcpy(dqf, hqf.data(), hqf.size() * 4, cudaMemcpyHostToDevice));
            TRUSS_CUDA(cudaMemcpy(dkf2, hkf.data(), hkf.size() * 4, cudaMemcpyHostToDevice));
            TRUSS_CUDA(cudaMemcpy(dvf2, hvf.data(), hvf.size() * 4, cudaMemcpyHostToDevice));
            TRUSS_CUDA(cudaMemcpy(dn, hnorm.data(), D2 * 4, cudaMemcpyHostToDevice));
            uint8_t * bk8 = dalloc<uint8_t>((size_t) n_ctx * dsa::KvCache::kv8_row_bytes(HKV2, D2));
            uint8_t * bv8 = dalloc<uint8_t>((size_t) n_ctx * dsa::KvCache::kv8_row_bytes(HKV2, D2));
            TRUSS_CUDA(cudaMemset(bk8, 0, (size_t) n_ctx * dsa::KvCache::kv8_row_bytes(HKV2, D2)));
            TRUSS_CUDA(cudaMemset(bv8, 0, (size_t) n_ctx * dsa::KvCache::kv8_row_bytes(HKV2, D2)));
            half * wq = dalloc<half>((size_t) T * H2 * D2), * wout = dalloc<half>((size_t) T * H2 * D2);
            float * wgate = dalloc<float>((size_t) T * H2 * D2);
            float2 * cs = dalloc<float2>((size_t) T * S2::ROPE_DIMS / 2);
            dsa::KvCache hw;
            hw.k8 = bk8, hw.v8 = bv8;
            dsa::rope_table<S2>(pos0, T, 1000000.f, cs, dsa::RopePos{}, nullptr);
            dsa::prepare_qkv<S2>(dqf, dkf2, dvf2, dn, dn, cs, pos0, T, 1e-6f, wq, wgate, hw, nullptr);
            dsa::attention<S2>(wq, wgate, hw, blocks, n_blocks, pos0, T, wout, aws, aws_bytes, nullptr);
            TRUSS_CUDA(cudaDeviceSynchronize());
            std::vector<half> hw_h((size_t) T * H2 * D2);
            TRUSS_CUDA(cudaMemcpy(hw_h.data(), wout, hw_h.size() * 2, cudaMemcpyDeviceToHost));
            long bad = 0;
            for (half v : hw_h) bad += !std::isfinite(__half2float(v));
            std::printf(" | writer+attn finite %ld bad", bad);
            ok = ok && bad == 0;
            cudaFree(dqf), cudaFree(dkf2), cudaFree(dvf2), cudaFree(dn), cudaFree(bk8), cudaFree(bv8), cudaFree(wq),
                cudaFree(wout), cudaFree(wgate), cudaFree(cs);
        }
    }
    std::printf("  %s\n", check ? (ok ? "PASS" : "FAIL") : "(timed)");
    for (auto & x : e) cudaEventDestroy(x);
    cudaFree(blocks), cudaFree(n_blocks), cudaFree(out16), cudaFree(out8), cudaFree(ws), cudaFree(aws);
    return ok ? 0 : 1;
}

// X3.2 S11: rope-once sharing invariant -- the T=1 table depends only on (pos0, base, rp), so one
// launch's bytes serve every DSA layer; also times rope_table for the gate arithmetic (x10 layers/token).
int run_rope_once()
{
    using S2 = dsa::Q4Lite;
    constexpr int NP = S2::ROPE_DIMS / 2;
    float2 * a = dalloc<float2>(NP), * b = dalloc<float2>(NP), * c2 = dalloc<float2>(2 * NP);
    dsa::rope_table<S2>(2999, 1, 1000000.f, a, dsa::RopePos{}, nullptr);
    dsa::rope_table<S2>(2999, 1, 1000000.f, b, dsa::RopePos{}, nullptr);
    dsa::rope_table<S2>(2999, 2, 1000000.f, c2, dsa::RopePos{}, nullptr);
    TRUSS_CUDA(cudaDeviceSynchronize());
    std::vector<float2> ha(NP), hb(NP), hc(2 * NP);
    TRUSS_CUDA(cudaMemcpy(ha.data(), a, NP * sizeof(float2), cudaMemcpyDeviceToHost));
    TRUSS_CUDA(cudaMemcpy(hb.data(), b, NP * sizeof(float2), cudaMemcpyDeviceToHost));
    TRUSS_CUDA(cudaMemcpy(hc.data(), c2, 2 * NP * sizeof(float2), cudaMemcpyDeviceToHost));
    const bool ok1 = std::memcmp(ha.data(), hb.data(), NP * sizeof(float2)) == 0;
    const bool ok2 = std::memcmp(ha.data(), hc.data(), NP * sizeof(float2)) == 0;   // row0 of T=2 == T=1 table
    std::printf("rope_once identical-launch %s, T1-vs-T2row0 %s\n", ok1 ? "PASS" : "FAIL", ok2 ? "PASS" : "FAIL");
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0), cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int i = 0; i < 200; ++i) dsa::rope_table<S2>(2999, 1, 1000000.f, a, dsa::RopePos{}, nullptr);
    cudaEventRecord(e1);
    TRUSS_CUDA(cudaEventSynchronize(e1));
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    std::printf("rope_once rope_table T=1 %.2f us/launch (10 layers/token: %.1f -> %.1f us/tok)\n", ms * 5.f,
                ms * 5.f * 10, ms * 5.f);
    cudaFree(a), cudaFree(b), cudaFree(c2);
    cudaEventDestroy(e0), cudaEventDestroy(e1);
    return (ok1 && ok2) ? 0 : 1;
}

int main()
{
    try {
        std::mt19937 rng(11);
        int fails = 0;
        fails += run_rope_once();   // X3.2 S11
        if (std::getenv("DSA_KV8_ONLY")) {
            fails += run_kv8<dsa::Q4Lite>(28, 0, 28, true, rng);          // S = 1 splits (served short prompt)
            fails += run_kv8<dsa::Q4Lite>(3001, 0, 3001, true, rng);
            fails += run_kv8<dsa::Q4Lite>(600, 587, 13, true, rng);
            fails += run_kv8<dsa::Q4Lite>(4100, 4068, 32, true, rng);
            fails += run_kv8<dsa::Q4Lite>(3001, 2999, 1, true, rng);
            std::printf("%s\n", fails ? "FAIL" : "PASS");
            return fails ? 1 : 0;
        }
        fails += run(12, 0, 12, true, rng);
        fails += run(3001, 0, 3001, true, rng);      // dense and sparse queries, a tail on most
        fails += run(4096, 3072, 1024, true, rng);   // a later chunk
        fails += run(3001, 2999, 1, true, rng);      // split path: a decode step past the top-k (sparse)
        fails += run(600, 587, 13, true, rng);       // split path: a window, dense (every block kept)
        fails += run(4100, 4068, 32, true, rng);     // split path: the largest split chunk
        fails += run(4096, 0, 4096, false, rng);
        fails += run(8192, 0, 8192, false, rng);
        fails += run(32768, 24576, 8192, false, rng);
        fails += run(32768, 32767, 1, false, rng);    // decode step at 32K
        fails += run(32768, 32764, 4, false, rng);    // 4-token verify window at 32K
        for (bool coarse : { false, true })
            for (int pos0 : { 1000, 3001, 40000, 149180, 262140 - 8 })
                for (int T : { 1, 3, 4, 8 }) fails += select_exact(pos0, T, coarse, rng);
        fails += run_kv8<dsa::Q4Lite>(3001, 0, 3001, true, rng);       // kv8 pipe + rows2 dense prefix, sparse rows
        fails += run_kv8<dsa::Q4Lite>(600, 587, 13, true, rng);        // kv8 pairs8, dense window
        fails += run_kv8<dsa::Q4Lite>(4100, 4068, 32, true, rng);      // kv8 pairs8, sparse window
        fails += run_kv8<dsa::Q4Lite>(3001, 2999, 1, true, rng);       // T = 1: legacy split kernel, staged Row8 reader
        fails += run_kv8<dsa::Q4Lite>(4096, 0, 4096, false, rng);
        fails += run_kv8<dsa::Q4Lite>(32768, 24576, 8192, false, rng);
        fails += run_kv8<dsa::Q4Lite>(32768, 32767, 1, false, rng);    // decode step at 32K
        std::printf("%s\n", fails ? "FAIL" : "PASS");
        return fails ? 1 : 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}

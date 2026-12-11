// X3.2 S6.4: expert ceiling microbench (no engine code). Real shapes: 4054 rows x top-8 (route_counts_4054
// capture, layer arg), K4fit-fix rates (176 experts K=4 + 80 experts K=3 per projection, as the pack).
// Arms on gate_up and down (verbatim kernel copies in cb::, modes):
//   a (MODE 0): today (mul1 decode + f32 accumulate)
//   b (MODE 1): decode removed (pre-decoded fp16 fragments, same tile order/staging)
//   c (MODE 2): f16 accumulate per 64-k block, promoted to f32 after each block; decode on
//   d (MODE 3): c with decode removed
// Reports us/layer, ms/40 layers, TFLOPS; arm c accuracy vs fp64 host reference (one expert, full gate_up
// and down epilogues) and vs arm a, with inf/NaN + max-abs overflow checks and the max 64-block partial.
// usage: expert_ceiling_bench [counts.txt] [layer] [reps]
#include "core/cuda_check.h"
#include "formats/trellis_k.h"
#include "kernels/moe/moe_prefill.cuh"
#include "kernels/trellis/hadamard.cuh"
#include "kernels/trellis/codec_mul1.cuh"
#include "kernels/trellis/mma.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace truss;
using Shape = moe::Q4Lite;

namespace {

template <class T> T * upload(const std::vector<T> & v)
{
    T * d;
    TRUSS_CUDA(cudaMalloc(&d, v.size() * sizeof(T)));
    TRUSS_CUDA(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

// RandomLayer with the pack's rate mix (K4fit-fix: 176 experts at K=4, 80 at K=3, per projection) and host
// scale vectors kept for the fp64 reference.
struct RandomLayer2 {
    moe::Weights W;
    std::vector<void *> bufs;
    std::vector<half> hsuh[3], hsvh[3];
    bool rate3[256] = {};   // per-expert K==3 (pack layer-20 assignment above)
    explicit RandomLayer2(std::mt19937 & rng, int n_expert)
    {
        W.n_expert = n_expert;
        std::uniform_real_distribution<float> mag(0.25f, 1.0f);
        for (int p = 0; p < 3; ++p) {
            const int in = p == 2 ? Shape::D_FF : Shape::D_MODEL, out = p == 2 ? Shape::D_MODEL : Shape::D_FF;
            const int64_t ntiles = (in / 16) * (out / 16);
            std::vector<int32_t> meta(2 * n_expert);
            int64_t words = 0;
            static const bool kIsK3[256] = {
                0,0,0,0,0,0,0,0,0,1,0,0,0,0,1,1,0,1,0,0,0,0,0,1,0,0,0,0,1,1,0,0,
                1,0,1,1,1,0,0,0,1,1,0,0,0,0,0,1,0,0,1,0,0,0,1,0,1,1,0,0,0,0,0,0,
                0,0,0,1,0,1,1,0,0,0,0,0,1,0,0,0,0,1,1,1,0,1,0,0,0,1,0,0,0,0,1,0,
                1,0,1,0,0,0,1,0,0,0,0,0,0,1,1,1,1,0,1,1,1,0,1,0,0,0,1,0,1,0,1,0,
                1,0,0,0,1,0,0,0,1,0,1,1,1,0,0,0,0,0,0,0,0,1,1,0,1,1,1,0,0,0,0,0,
                1,0,1,1,0,1,0,0,0,1,1,0,0,1,0,0,0,0,1,0,0,1,0,0,0,0,0,0,1,1,0,1,
                0,0,0,0,1,0,1,0,0,0,0,1,1,0,1,1,1,0,0,0,0,0,0,0,0,0,0,1,0,1,0,0,
                1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,1,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0
            };
            for (int e = 0; e < n_expert; ++e) {
                const int K = kIsK3[e] ? 3 : 4;
                rate3[e] = K == 3;
                meta[2 * e] = K;
                meta[2 * e + 1] = (int32_t) words;
                words += formats::k_tile_u16(K) * ntiles;
            }
            std::vector<uint16_t> tw((size_t) words);
            for (auto & w : tw) w = (uint16_t) (rng() & 0xffff);
            hsuh[p].assign((size_t) n_expert * in, __float2half(0.f));
            hsvh[p].assign((size_t) n_expert * out, __float2half(0.f));
            for (auto & h : hsuh[p]) h = __float2half(((rng() & 1) ? 0.05f : -0.05f) * mag(rng));
            for (auto & h : hsvh[p]) h = __float2half(((rng() & 1) ? 0.05f : -0.05f) * mag(rng));
            auto * a = upload(tw);
            auto * b = upload(meta);
            auto * c = upload(hsuh[p]);
            auto * d = upload(hsvh[p]);
            bufs.insert(bufs.end(), { a, b, c, d });
            W.proj[p] = { a, b, c, d };
        }
    }
    ~RandomLayer2() { for (void * b : bufs) cudaFree(b); }
};

std::vector<int32_t> ids_from_counts(const std::vector<int> & cnt, int T, std::mt19937 & rng)
{
    constexpr int K = 8;
    std::vector<int32_t> items;
    items.reserve((size_t) T * K);
    for (int e = 0; e < (int) cnt.size(); ++e)
        for (int i = 0; i < cnt[e]; ++i) items.push_back(e);
    std::shuffle(items.begin(), items.end(), rng);
    std::vector<int32_t> ids((size_t) T * K);
    for (size_t i = 0; i < items.size(); ++i) ids[i] = items[i];
    for (int t = 0; t < T; ++t) {
        for (int s = 0; s < K; ++s) {
            bool dup = false;
            for (int s2 = 0; s2 < s; ++s2) dup |= ids[t * K + s2] == ids[t * K + s];
            if (!dup) continue;
            for (size_t j = (size_t) t * K + K; j < items.size(); ++j) {
                bool bad = false;
                for (int s2 = 0; s2 < K; ++s2) bad |= ids[t * K + s2] == ids[j];
                const int tt = (int) (j / K);
                bool badup = false;
                for (int s2 = 0; s2 < K; ++s2)
                    if (tt != t && ids[t * K + s] == ids[tt * K + s2]) badup = true;
                if (!bad && !badup) {
                    std::swap(ids[t * K + s], ids[j]);
                    break;
                }
            }
        }
    }
    return ids;
}

// ---- verbatim copies from kernels/moe/moe_prefill.cu / moe_subbatch_bench gb:: (bench-local, cb::) ----
namespace cb {
using moe::Weights;
using moe::ProjView;
using moe::swiglu;
constexpr int THREADS = 128, WARPS = 4;
constexpr int BM = 64;
constexpr int KC = 64;
constexpr int AS = KC + 8;
constexpr int WNT = 4;
constexpr int RG = 8;

__device__ __forceinline__ float4 h4_to_f4(uint2 v)
{
    const half2 a = *(const half2 *) &v.x, b = *(const half2 *) &v.y;
    return make_float4(__low2float(a), __high2float(a), __low2float(b), __high2float(b));
}

__device__ __forceinline__ void stage_async(half * dst, const half * src, int ld, int n_rows)
{
    constexpr int V = KC / 8;   // 16-byte vectors per row
    for (int i = threadIdx.x; i < BM * V; i += THREADS) {
        const int r = i / V, v = i % V;
        const half * g = src + (size_t) (r < n_rows ? r : 0) * ld + v * 8;
        const unsigned d = (unsigned) __cvta_generic_to_shared(dst + r * AS + v * 8);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(g), "r"(r < n_rows ? 16 : 0));
    }
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N> __device__ __forceinline__ void stage_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

struct ItemRows {
    int e, row0, rows, pair0;
};

__device__ __forceinline__ bool item_rows(int rb, int n_expert, const int * __restrict__ e_off,
                                          const int * __restrict__ rb_off, ItemRows & it)
{
    if (rb >= rb_off[n_expert]) return false;
    int lo = 0, hi = n_expert - 1;   // last e with rb_off[e] <= rb
    while (lo < hi) {
        const int mid = (lo + hi + 1) / 2;
        if (rb_off[mid] <= rb) lo = mid; else hi = mid - 1;
    }
    it.e = lo;
    it.row0 = (rb - rb_off[lo]) * BM;
    it.rows = min(BM, e_off[lo + 1] - e_off[lo] - it.row0);
    it.pair0 = e_off[lo] + it.row0;
    return true;
}


__device__ __forceinline__ void store_acc(const float (&acc)[WNT][RG][4], int h, float * C, int cs, int col0)
{
    const int lane = threadIdx.x % 32, g8 = lane >> 2, q2 = 2 * (lane & 3);
#pragma unroll
    for (int t = 0; t < WNT; ++t)
#pragma unroll
        for (int g = 0; g < RG; ++g) {
            if (g / 4 != h) continue;
#pragma unroll
            for (int i = 0; i < 4; ++i)
                C[((g % 4) * 8 + q2 + (i & 1)) * cs + col0 + t * 16 + g8 + (i >> 1) * 8] = acc[t][g][i];
        }
}
template <class Shape>
__global__ __launch_bounds__(THREADS) void prep_kernel(Weights W, const float * __restrict__ x,
                                                       const int * __restrict__ ids, const int * __restrict__ pair_pos,
                                                       int n_tokens, half * __restrict__ A_gu, size_t proj_stride)
{
    constexpr int D = Shape::D_MODEL, TOPK = Shape::TOPK, HB = D / 128;
    const int lane = threadIdx.x % 32;
    const int task = blockIdx.x * WARPS + threadIdx.x / 32;
    if (task >= n_tokens * HB * TOPK) return;
    const int t = task / (HB * TOPK), hb = (task / TOPK) % HB, s = task % TOPK;
    const int c0 = hb * 128 + lane * 4, e = ids[t * TOPK + s], dst = pair_pos[t * TOPK + s];
    if (e < 0) return;
    const float4 v = *(const float4 *) (x + (size_t) t * D + c0);
    const half2 x01 = __floats2half2_rn(v.x, v.y), x23 = __floats2half2_rn(v.z, v.w);
    for (int p = 0; p < 2; ++p) {
        // fp16 pre-scale by suh, fp32 Hadamard, fp16 (as moe_window's H step and the reference)
        const uint2 sc = *(const uint2 *) (W.proj[p].suh + (size_t) e * D + c0);
        const half2 p01 = __hmul2(x01, *(const half2 *) &sc.x), p23 = __hmul2(x23, *(const half2 *) &sc.y);
        float h0 = __low2float(p01), h1 = __high2float(p01), h2 = __low2float(p23), h3 = __high2float(p23);
        had4x32(h0, h1, h2, h3, lane);
        half2 * o = (half2 *) (A_gu + p * proj_stride + (size_t) dst * D + c0);
        o[0] = __floats2half2_rn(h0, h1);
        o[1] = __floats2half2_rn(h2, h3);
    }
}


// S6.4 mma_chunk modes. MODE 0 = a (words-first decode, f32 acc, as today), MODE 2 = c (same loads/decode,
// f16 accumulate over the KS=4 slices of the 64-k chunk, promoted into the f32 accumulator after the chunk).
template <class Codec, int MODE>
__device__ __forceinline__ void mma_chunk_cb(const half * __restrict__ As, int n_rg, const uint32_t * __restrict__ B32,
                                             const FragB * __restrict__ Dec, int kc, int nt0, int ntiles,
                                             float (&acc)[WNT][RG][4])
{
    (void) Dec;
    constexpr int LOADS = WNT / Codec::TILES_PER_VEC;
    constexpr int KS = KC / 16;
    static_assert(WNT % Codec::TILES_PER_VEC == 0, "tiles per warp must fill whole loads");
    const int lane = threadIdx.x % 32;
    const Codec codec(lane);
    const bool lane_loads = codec.loads(lane);
    using Word = typename Codec::Word;
    Word w[KS][LOADS];
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
        for (int l = 0; l < LOADS; ++l) {
            Word word{};
            if (lane_loads) {
                const uint32_t * b = B32 + ((size_t) (kc * KS + ks) * ntiles + nt0) * Codec::TILE_WORDS +
                                     lane * Codec::LANE_WORDS;
                word = codec_ldg<Codec>(b + l * Codec::VEC_WORDS);
            }
            w[ks][l] = word;
        }
    }
    const int r = lane >> 2, q2 = 2 * (lane & 3);
    if constexpr (MODE == 2) {
        FragCh a16[WNT][RG];
#pragma unroll
        for (int t = 0; t < WNT; ++t)
#pragma unroll
            for (int g = 0; g < RG; ++g) a16[t][g].v[0] = a16[t][g].v[1] = __floats2half2_rn(0.f, 0.f);
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
            FragB f0[WNT], f1[WNT];
#pragma unroll
            for (int t = 0; t < WNT; ++t) codec.tile(w[ks][t / Codec::TILES_PER_VEC], t % Codec::TILES_PER_VEC, f0[t], f1[t]);
#pragma unroll
            for (int g = 0; g < RG; ++g) {
                if (g >= n_rg) break;
                const half * a = As + (g * 8 + r) * AS + ks * 16 + q2;
                const half2 lo = *(const half2 *) a, hi = *(const half2 *) (a + 8);
#pragma unroll
                for (int t = 0; t < WNT; ++t) mma_w(f0[t], f1[t], lo, hi, a16[t][g]);
            }
        }
#pragma unroll
        for (int t = 0; t < WNT; ++t)
#pragma unroll
            for (int g = 0; g < RG; ++g) {
                acc[t][g][0] += __half2float(__low2half(a16[t][g].v[0]));
                acc[t][g][1] += __half2float(__high2half(a16[t][g].v[0]));
                acc[t][g][2] += __half2float(__low2half(a16[t][g].v[1]));
                acc[t][g][3] += __half2float(__high2half(a16[t][g].v[1]));
            }
    } else {
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
            FragB f0[WNT], f1[WNT];
#pragma unroll
            for (int t = 0; t < WNT; ++t) codec.tile(w[ks][t / Codec::TILES_PER_VEC], t % Codec::TILES_PER_VEC, f0[t], f1[t]);
#pragma unroll
            for (int g = 0; g < RG; ++g) {
                if (g >= n_rg) break;
                const half * a = As + (g * 8 + r) * AS + ks * 16 + q2;
                const half2 lo = *(const half2 *) a, hi = *(const half2 *) (a + 8);
#pragma unroll
                for (int t = 0; t < WNT; ++t) mma_w_f32(f0[t], f1[t], lo, hi, acc[t][g]);
            }
        }
    }
}

// S6.4 modes b/d: pre-decoded fragments ([tile][2][lane] FragB), same tile order; MODE 1 = f32 acc, MODE 3 = f16 acc.
template <int MODE>
__device__ __forceinline__ void mma_chunk_dec(const half * __restrict__ As, int n_rg, const FragB * __restrict__ Dec,
                                              int kc, int nt0, int ntiles, float (&acc)[WNT][RG][4])
{
    constexpr int KS = KC / 16;
    const int lane = threadIdx.x % 32;
    const int r = lane >> 2, q2 = 2 * (lane & 3);
    if constexpr (MODE == 3) {
        FragCh a16[WNT][RG];
#pragma unroll
        for (int t = 0; t < WNT; ++t)
#pragma unroll
            for (int g = 0; g < RG; ++g) a16[t][g].v[0] = a16[t][g].v[1] = __floats2half2_rn(0.f, 0.f);
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
            FragB f0[WNT], f1[WNT];
#pragma unroll
            for (int t = 0; t < WNT; ++t) {
                const int tile = (kc * KS + ks) * ntiles + nt0 + t;
                f0[t] = Dec[(size_t) tile * 64 + lane];
                f1[t] = Dec[(size_t) tile * 64 + 32 + lane];
            }
#pragma unroll
            for (int g = 0; g < RG; ++g) {
                if (g >= n_rg) break;
                const half * a = As + (g * 8 + r) * AS + ks * 16 + q2;
                const half2 lo = *(const half2 *) a, hi = *(const half2 *) (a + 8);
#pragma unroll
                for (int t = 0; t < WNT; ++t) mma_w(f0[t], f1[t], lo, hi, a16[t][g]);
            }
        }
#pragma unroll
        for (int t = 0; t < WNT; ++t)
#pragma unroll
            for (int g = 0; g < RG; ++g) {
                acc[t][g][0] += __half2float(__low2half(a16[t][g].v[0]));
                acc[t][g][1] += __half2float(__high2half(a16[t][g].v[0]));
                acc[t][g][2] += __half2float(__low2half(a16[t][g].v[1]));
                acc[t][g][3] += __half2float(__high2half(a16[t][g].v[1]));
            }
    } else {
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
            FragB f0[WNT], f1[WNT];
#pragma unroll
            for (int t = 0; t < WNT; ++t) {
                const int tile = (kc * KS + ks) * ntiles + nt0 + t;
                f0[t] = Dec[(size_t) tile * 64 + lane];
                f1[t] = Dec[(size_t) tile * 64 + 32 + lane];
            }
#pragma unroll
            for (int g = 0; g < RG; ++g) {
                if (g >= n_rg) break;
                const half * a = As + (g * 8 + r) * AS + ks * 16 + q2;
                const half2 lo = *(const half2 *) a, hi = *(const half2 *) (a + 8);
#pragma unroll
                for (int t = 0; t < WNT; ++t) mma_w_f32(f0[t], f1[t], lo, hi, acc[t][g]);
            }
        }
    }
}

template <int MODE>
__device__ __forceinline__ void mma_chunk_k_cb(int K, const half * As, int n_rg, const uint32_t * B32,
                                               const FragB * Dec, int kc, int nt0, int ntiles,
                                               float (&acc)[WNT][RG][4])
{
    if constexpr (MODE == 1 || MODE == 3) {
        mma_chunk_dec<MODE>(As, n_rg, Dec, kc, nt0, ntiles, acc);
    } else {
        switch (K) {
            case 1: mma_chunk_cb<Mul1<1>, MODE>(As, n_rg, B32, Dec, kc, nt0, ntiles, acc); break;
            case 2: mma_chunk_cb<Mul1<2>, MODE>(As, n_rg, B32, Dec, kc, nt0, ntiles, acc); break;
            case 3: mma_chunk_cb<Mul1<3>, MODE>(As, n_rg, B32, Dec, kc, nt0, ntiles, acc); break;
            case 4: mma_chunk_cb<Mul1<4>, MODE>(As, n_rg, B32, Dec, kc, nt0, ntiles, acc); break;
            case 5: mma_chunk_cb<Mul1Wide<5>, MODE>(As, n_rg, B32, Dec, kc, nt0, ntiles, acc); break;
            case 6: mma_chunk_cb<Mul1Wide<6>, MODE>(As, n_rg, B32, Dec, kc, nt0, ntiles, acc); break;
            case 7: mma_chunk_cb<Mul1Wide<7>, MODE>(As, n_rg, B32, Dec, kc, nt0, ntiles, acc); break;
            case 8: mma_chunk_cb<Mul1Wide<8>, MODE>(As, n_rg, B32, Dec, kc, nt0, ntiles, acc); break;
            case 25: mma_chunk_cb<Mul1Frac<2>, MODE>(As, n_rg, B32, Dec, kc, nt0, ntiles, acc); break;
            case 35: mma_chunk_cb<Mul1Frac<3>, MODE>(As, n_rg, B32, Dec, kc, nt0, ntiles, acc); break;
            default: break;
        }
    }
}

// decode-once: warp per tile, same loads + codec.tile as mma_chunk; Dec[tile][2][lane] FragB.
// (single launch: per-expert rate from meta, K3/K4 both in one kernel)
template <class Codec>
__device__ __forceinline__ void decode_one_tile(const uint32_t * __restrict__ B32, int tt, FragB * __restrict__ DecTile)
{
    const int lane = threadIdx.x;
    const Codec codec(lane);
    typename Codec::Word word{};
    if (codec.loads(lane)) word = codec_ldg<Codec>(B32 + (size_t) tt * Codec::TILE_WORDS + lane * Codec::LANE_WORDS);
    FragB f0, f1;
    codec.tile(word, 0, f0, f1);
    DecTile[lane] = f0;
    DecTile[32 + lane] = f1;
}
__global__ void decode_tiles_kernel(const uint16_t * __restrict__ trellis, const int32_t * __restrict__ meta, int ntiles,
                                    FragB * __restrict__ Dec)
{
    const int tile = blockIdx.x;
    const int e = tile / ntiles;
    const uint32_t * B32 = (const uint32_t *) (trellis + meta[2 * e + 1]);
    FragB * DecTile = Dec + (size_t) tile * 64;
    if (meta[2 * e] == 4) decode_one_tile<Mul1<4>>(B32, tile - e * ntiles, DecTile);
    else decode_one_tile<Mul1<3>>(B32, tile - e * ntiles, DecTile);
}

// decode one expert to dense fp16 [out][in] (A-fragment layout, mma.cuh comment: f0 = {m g, m g+8} at k 2t,
// f1 at k 2t+8, g = lane/4, t = lane%4, each half2 = (k, k+1)).
template <class Codec>
__global__ void decode_dense_kernel(const uint16_t * __restrict__ trellis, const int32_t * __restrict__ meta, int e,
                                    int in, int out, half * __restrict__ dense)
{
    static_assert(Codec::TILES_PER_VEC == 1, "decode-once bench: one tile per word load");
    const int tile = blockIdx.x;
    const int nt_out = tile % (out / 16), nk = tile / (out / 16);
    const uint32_t * B32 = (const uint32_t *) (trellis + meta[2 * e + 1]);
    const int lane = threadIdx.x;
    const Codec codec(lane);
    typename Codec::Word word{};
    if (codec.loads(lane)) word = codec_ldg<Codec>(B32 + (size_t) tile * Codec::TILE_WORDS + lane * Codec::LANE_WORDS);
    FragB f0, f1;
    codec.tile(word, 0, f0, f1);
    const int g = lane >> 2, t = lane & 3;
    auto put = [&](int m, int k, half2 v) {
        dense[(size_t) (nt_out * 16 + m) * in + nk * 16 + k] = __low2half(v);
        dense[(size_t) (nt_out * 16 + m) * in + nk * 16 + k + 1] = __high2half(v);
    };
    // S6.4 one-hot probe (CHECK_MAP, 0/512 mismatches): codec frags through mma_w_f32 map variant-1:
    // f0.v0=(g,2t), f0.v1=(g,2t+8), f1.v0=(g+8,2t), f1.v1=(g+8,2t+8) (not the ldmatrix register order).
    put(g, 2 * t, f0[0]);
    put(g, 2 * t + 8, f0[1]);
    put(g + 8, 2 * t, f1[0]);
    put(g + 8, 2 * t + 8, f1[1]);
}

template <class Shape, int MODE>
__global__ __launch_bounds__(THREADS) void gate_up_cb(Weights W, const half * __restrict__ A_gu,
                                                          size_t proj_stride, const int * __restrict__ e_off,
                                                          const int * __restrict__ rb_off, half * __restrict__ A_d,
                                                          const FragB * __restrict__ Dec0, const FragB * __restrict__ Dec1)
{
    constexpr int D = Shape::D_MODEL, F = Shape::D_FF, CB = F / 128, CS = 128 + 4;
    static_assert(D % KC == 0 && F % 128 == 0, "k chunks; Hadamard blocks");
    static_assert(WARPS == 4 && 2 * WNT * 16 == 128, "4 warps = 2 proj x 2 column halves (of 128)");
    constexpr int STAGE = 2 * BM * AS;   // halfs: [proj][64 rows][AS]
    constexpr int SMEM_A = 2 * STAGE * 2, SMEM_C = 2 * 32 * CS * 4;
    __shared__ __align__(16) char smem[SMEM_A > SMEM_C ? SMEM_A : SMEM_C];
    half * As = (half *) smem;     // [buffer][proj][64 rows][AS]
    float * Cs = (float *) smem;   // epilogue: [proj][32 rows][CS]

    ItemRows it;
    const int cb = blockIdx.x % CB;
    if (!item_rows(blockIdx.x / CB, W.n_expert, e_off, rb_off, it)) return;
    const int wid = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int proj = wid >> 1, colh = wid & 1;
    const ProjView & P = proj ? W.proj[1] : W.proj[0];   // not W.proj[proj]: a runtime index puts W in local memory
    const int K = P.meta[2 * it.e];
    const uint32_t * B32 = (const uint32_t *) (P.trellis + ((int64_t) P.meta[2 * it.e + 1] << P.shift));
    const FragB * DecB = (proj ? Dec1 : Dec0) + (size_t) it.e * (D / 16) * (F / 16) * 64;   // S6.4 modes b/d (stride = ntiles*64)
    const int n_rg = (it.rows + 7) / 8;

    const half * src = A_gu + (size_t) it.pair0 * D;
    auto issue = [&](int kc) {
        half * b = As + (kc & 1) * STAGE;
        stage_async(b, src + kc * KC, D, it.rows);
        stage_async(b + BM * AS, src + proj_stride + kc * KC, D, it.rows);
    };
    float acc[WNT][RG][4] = {};
    constexpr int NK = D / KC;
    issue(0);
    for (int kc = 0; kc < NK; ++kc) {
        if (kc + 1 < NK) {
            issue(kc + 1);
            stage_wait<2>();   // this chunk's two groups done, the next chunk's two in flight
        } else {
            stage_wait<0>();
        }
        __syncthreads();
        mma_chunk_k_cb<MODE>(K, As + (kc & 1) * STAGE + proj * BM * AS, n_rg, B32, DecB, kc, cb * 8 + colh * 4, F / 16, acc);
        __syncthreads();
    }

    // mid epilogue, one row half at a time through shared memory
    for (int rh = 0; rh < 2; ++rh) {
        store_acc(acc, rh, Cs + proj * 32 * CS, CS, colh * 64);
        __syncthreads();
        for (int r = wid; r < 32; r += WARPS) {
            const int row = rh * 32 + r;
            if (row >= it.rows) break;
            const int c0 = lane * 4, fc = cb * 128 + c0;
            float4 g = *(const float4 *) (Cs + r * CS + c0);
            float4 u = *(const float4 *) (Cs + (32 + r) * CS + c0);
            const float4 fg = h4_to_f4(*(const uint2 *) (W.proj[0].svh + (size_t) it.e * F + fc));
            const float4 fu = h4_to_f4(*(const uint2 *) (W.proj[1].svh + (size_t) it.e * F + fc));
            const uint2 sd = *(const uint2 *) (W.proj[2].suh + (size_t) it.e * F + fc);
            had4x32(g.x, g.y, g.z, g.w, lane);
            had4x32(u.x, u.y, u.z, u.w, lane);
            const half2 p01 = __hmul2(__floats2half2_rn(swiglu<Shape>(g.x * fg.x, u.x * fu.x),
                                                        swiglu<Shape>(g.y * fg.y, u.y * fu.y)), *(const half2 *) &sd.x);
            const half2 p23 = __hmul2(__floats2half2_rn(swiglu<Shape>(g.z * fg.z, u.z * fu.z),
                                                        swiglu<Shape>(g.w * fg.w, u.w * fu.w)), *(const half2 *) &sd.y);
            float h0 = __low2float(p01), h1 = __high2float(p01), h2 = __low2float(p23), h3 = __high2float(p23);
            had4x32(h0, h1, h2, h3, lane);
            half2 * o = (half2 *) (A_d + (size_t) (it.pair0 + row) * F + fc);
            o[0] = __floats2half2_rn(h0, h1);
            o[1] = __floats2half2_rn(h2, h3);
        }
        __syncthreads();
    }
}

template <class Shape, int MODE>
__global__ __launch_bounds__(THREADS) void down_cb(Weights W, const half * __restrict__ A_d,
                                                       const int * __restrict__ e_off, const int * __restrict__ rb_off,
                                                       const float * __restrict__ pair_w, half * __restrict__ C_d,
                                                       const FragB * __restrict__ Dec2)
{
    constexpr int D = Shape::D_MODEL, F = Shape::D_FF, BN = 4 * WNT * 16, CB = D / BN, CS = BN + 4;
    static_assert(F % KC == 0 && D % BN == 0 && BN % 128 == 0, "k chunks; Hadamard blocks");
    constexpr int STAGE = BM * AS;
    constexpr int SMEM_A = 2 * STAGE * 2, SMEM_C = 32 * CS * 4;
    __shared__ __align__(16) char smem[SMEM_A > SMEM_C ? SMEM_A : SMEM_C];
    half * As = (half *) smem;     // [buffer][64 rows][AS]
    float * Cs = (float *) smem;   // epilogue: [32 rows][CS]

    ItemRows it;
    const int cb = blockIdx.x % CB;
    if (!item_rows(blockIdx.x / CB, W.n_expert, e_off, rb_off, it)) return;
    const int wid = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int colq = wid;
    const ProjView & P = W.proj[2];
    const int K = P.meta[2 * it.e];
    const uint32_t * B32 = (const uint32_t *) (P.trellis + ((int64_t) P.meta[2 * it.e + 1] << P.shift));
    const FragB * DecB = Dec2 + (size_t) it.e * (F / 16) * (D / 16) * 64;   // S6.4 modes b/d
    const int n_rg = (it.rows + 7) / 8;

    const half * src = A_d + (size_t) it.pair0 * F;
    float acc[WNT][RG][4] = {};
    constexpr int NK = F / KC;
    stage_async(As, src, F, it.rows);
    for (int kc = 0; kc < NK; ++kc) {
        if (kc + 1 < NK) {
            stage_async(As + ((kc + 1) & 1) * STAGE, src + (kc + 1) * KC, F, it.rows);
            stage_wait<1>();
        } else {
            stage_wait<0>();
        }
        __syncthreads();
        mma_chunk_k_cb<MODE>(K, As + (kc & 1) * STAGE, n_rg, B32, DecB, kc, cb * (BN / 16) + colq * WNT, D / 16, acc);
        __syncthreads();
    }

    for (int rh = 0; rh < 2; ++rh) {
        store_acc(acc, rh, Cs, CS, colq * WNT * 16);
        __syncthreads();
        for (int task = wid; task < 32 * (BN / 128); task += WARPS) {
            const int r = task / (BN / 128), hb = task % (BN / 128), row = rh * 32 + r;
            if (row >= it.rows) continue;
            const int c = hb * 128 + lane * 4, col = cb * BN + c;
            float4 v = *(const float4 *) (Cs + r * CS + c);
            had4x32(v.x, v.y, v.z, v.w, lane);
            const float4 f = h4_to_f4(*(const uint2 *) (P.svh + (size_t) it.e * D + col));
            const float w = pair_w[it.pair0 + row];
            half2 * o = (half2 *) (C_d + (size_t) (it.pair0 + row) * D + col);
            o[0] = __floats2half2_rn(w * v.x * f.x, w * v.y * f.y);
            o[1] = __floats2half2_rn(w * v.z * f.z, w * v.w * f.w);
        }
        __syncthreads();
    }
}



// one-hot probe (S6.4 debug, CHECK_MAP=1): ground-truth W column k0 from a decoded tile via hardware mma
// (delta activations at token 0), lanes t=0 give C[g][0] and C[g+8][0] in acc[0]/acc[2].
template <class Codec>
__global__ void probe_tile_kernel(const uint16_t * __restrict__ trellis, const int32_t * __restrict__ meta, int e,
                                  half * __restrict__ Wp)
{
    const uint32_t * B32 = (const uint32_t *) (trellis + meta[2 * e + 1]);
    const int lane = threadIdx.x;
    const Codec codec(lane);
    typename Codec::Word word{};
    if (codec.loads(lane)) word = codec_ldg<Codec>(B32 + lane * Codec::LANE_WORDS);
    FragB f0, f1;
    codec.tile(word, 0, f0, f1);
    const int t = lane & 3;
    for (int k0 = 0; k0 < 16; ++k0) {
        // B fragment: token n = lane/4; delta at n=0, k=k0 (b0: k=2t,2t+1; b1: k=2t+8,2t+9)
        half2 lo = __floats2half2_rn(0.f, 0.f), hi = __floats2half2_rn(0.f, 0.f);
        if ((lane >> 2) == 0) {
            lo = __floats2half2_rn(2 * t == k0 ? 1.f : 0.f, 2 * t + 1 == k0 ? 1.f : 0.f);
            hi = __floats2half2_rn(2 * t + 8 == k0 ? 1.f : 0.f, 2 * t + 9 == k0 ? 1.f : 0.f);
        }
        float acc[4] = {};
        mma_w_f32(f0, f1, lo, hi, acc);
        if (t == 0) {
            Wp[(lane >> 2) * 16 + k0] = __float2half(acc[0]);
            Wp[((lane >> 2) + 8) * 16 + k0] = __float2half(acc[2]);
        }
    }
}


// ldmatrix probe: M[m][k] = m*16+k (exact fp16), load A fragment as attn kernels do, dump registers per lane.
__global__ void probe_ldm_kernel(half * __restrict__ out)
{
    __shared__ __align__(16) half M[16][16];
    const int lane = threadIdx.x;
    for (int i = lane; i < 256; i += 32) M[i / 16][i % 16] = __float2half((float) i);
    __syncthreads();
    uint32_t a[4];
    ldsm_x4(a, &M[lane % 8 + 8 * ((lane / 8) % 2)][8 * (lane / 16)]);
    half2 * h = reinterpret_cast<half2 *>(a);
    for (int r = 0; r < 4; ++r) {
        out[lane * 8 + 2 * r] = __low2half(h[r]);
        out[lane * 8 + 2 * r + 1] = __high2half(h[r]);
    }
}


__global__ void probe_had_kernel(const float * __restrict__ in, float * __restrict__ out)
{
    const int lane = threadIdx.x;
    float h0 = in[4 * lane], h1 = in[4 * lane + 1], h2 = in[4 * lane + 2], h3 = in[4 * lane + 3];
    had4x32(h0, h1, h2, h3, lane);
    out[4 * lane] = h0; out[4 * lane + 1] = h1; out[4 * lane + 2] = h2; out[4 * lane + 3] = h3;
}


// isolated epilogue probe: device had4x32 + swiglu*svh/suh + had4x32 on one 128-col block (row r0)
__global__ void probe_epi_kernel(const float * __restrict__ Cg, const float * __restrict__ Cu,
                                 const half * __restrict__ svhg, const half * __restrict__ svhu,
                                 const half * __restrict__ suhd, half * __restrict__ out)
{
    const int lane = threadIdx.x;
    float g[4], u[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) { g[j] = Cg[4 * lane + j]; u[j] = Cu[4 * lane + j]; }
    had4x32(g[0], g[1], g[2], g[3], lane);
    had4x32(u[0], u[1], u[2], u[3], lane);
    const int c0 = 4 * lane;
    float4 fg = h4_to_f4(*(const uint2 *) (svhg + c0));
    float4 fu = h4_to_f4(*(const uint2 *) (svhu + c0));
    const uint2 sd = *(const uint2 *) (suhd + c0);
    float hv[4];
    {
        const half2 p01 = __hmul2(__floats2half2_rn(swiglu<Shape>(g[0] * fg.x, u[0] * fu.x),
                                                    swiglu<Shape>(g[1] * fg.y, u[1] * fu.y)), *(const half2 *) &sd.x);
        const half2 p23 = __hmul2(__floats2half2_rn(swiglu<Shape>(g[2] * fg.z, u[2] * fu.z),
                                                    swiglu<Shape>(g[3] * fg.w, u[3] * fu.w)), *(const half2 *) &sd.y);
        hv[0] = __low2float(p01); hv[1] = __high2float(p01); hv[2] = __low2float(p23); hv[3] = __high2float(p23);
    }
    had4x32(hv[0], hv[1], hv[2], hv[3], lane);
    half2 * o = (half2 *) (out + c0);
    o[0] = __floats2half2_rn(hv[0], hv[1]);
    o[1] = __floats2half2_rn(hv[2], hv[3]);
}

template <class Shape>
__global__ __launch_bounds__(THREADS) void gate_cg_probe(Weights W, const half * __restrict__ A_gu,
                                                          size_t proj_stride, const int * __restrict__ e_off,
                                                          const int * __restrict__ rb_off, float * __restrict__ Cgbuf, float * __restrict__ Cubuf)
{
    constexpr int D = Shape::D_MODEL, F = Shape::D_FF, CB = F / 128, CS = 128 + 4;
    static_assert(D % KC == 0 && F % 128 == 0, "k chunks; Hadamard blocks");
    static_assert(WARPS == 4 && 2 * WNT * 16 == 128, "4 warps = 2 proj x 2 column halves (of 128)");
    constexpr int STAGE = 2 * BM * AS;   // halfs: [proj][64 rows][AS]
    constexpr int SMEM_A = 2 * STAGE * 2, SMEM_C = 2 * 32 * CS * 4;
    __shared__ __align__(16) char smem[SMEM_A > SMEM_C ? SMEM_A : SMEM_C];
    half * As = (half *) smem;     // [buffer][proj][64 rows][AS]
    float * Cs = (float *) smem;   // epilogue: [proj][32 rows][CS]

    ItemRows it;
    const int cb = blockIdx.x % CB;
    if (!item_rows(blockIdx.x / CB, W.n_expert, e_off, rb_off, it)) return;
    const int wid = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int proj = wid >> 1, colh = wid & 1;
    const ProjView & P = proj ? W.proj[1] : W.proj[0];   // not W.proj[proj]: a runtime index puts W in local memory
    const int K = P.meta[2 * it.e];
    const uint32_t * B32 = (const uint32_t *) (P.trellis + ((int64_t) P.meta[2 * it.e + 1] << P.shift));
    const FragB * DecB = nullptr; (void) DecB;
    const int n_rg = (it.rows + 7) / 8;

    const half * src = A_gu + (size_t) it.pair0 * D;
    auto issue = [&](int kc) {
        half * b = As + (kc & 1) * STAGE;
        stage_async(b, src + kc * KC, D, it.rows);
        stage_async(b + BM * AS, src + proj_stride + kc * KC, D, it.rows);
    };
    float acc[WNT][RG][4] = {};
    constexpr int NK = D / KC;
    issue(0);
    for (int kc = 0; kc < NK; ++kc) {
        if (kc + 1 < NK) {
            issue(kc + 1);
            stage_wait<2>();   // this chunk's two groups done, the next chunk's two in flight
        } else {
            stage_wait<0>();
        }
        __syncthreads();
        mma_chunk_k_cb<0>(K, As + (kc & 1) * STAGE + proj * BM * AS, n_rg, B32, DecB, kc, cb * 8 + colh * 4, F / 16, acc);
        __syncthreads();
    }

    // probe: dump Cs (both proj halves) to global Cg/Cu buffers [pairs][F]
    for (int rh = 0; rh < 2; ++rh) {
        store_acc(acc, rh, Cs + proj * 32 * CS, CS, colh * 64);
        __syncthreads();
        for (int r = wid; r < 32; r += WARPS) {
            const int row = rh * 32 + r;
            if (row >= it.rows) break;
            float * dstg = Cgbuf + (size_t) (it.pair0 + row) * F + cb * 128;
            float * dstu = Cubuf + (size_t) (it.pair0 + row) * F + cb * 128;
            for (int c = lane; c < 128; c += 32) {
                dstg[c] = Cs[r * CS + c];
                dstu[c] = Cs[(32 + r) * CS + c];
            }
        }
        __syncthreads();
    }
}


// ---- S6.6 arm e: TF expert-item structure (fitq_gpre.cuh gpre_item_seg :339-466) with mul1 ----
// Adaptations vs TF (listed per spec):
//  A1 fp16 m16n8k16 (mul1 values are fp16; weights = B operand as in arm a) instead of u8 IMMA int32 accum.
//  A2 tokens/item 128 (not 256): fp16 activations/weights are 2B/elem, sm86 caps dynamic smem at 99 KiB;
//     both projs fused in one CTA (TF item is single-segment; our gate+up share the activation staging).
//  A3 CK=32 chunk (TF CK=256 u8): decoded-frag smem per stage = 128w x 32k x 2B x 2proj = 16 KiB.
//  A4 weights enter via cp.async of ENCODED words into smem (2 stages), then ONE cooperative mul1 decode
//     per chunk into a shared fp16 frag tile (sDec, 2 stages), reused by all 8 warps; TF loads encoded to
//     registers (pre_load) - smem-staged encoded words are our w3 (P-B/AR20) staging reused here.
//  A5 our A_gu/A_d layouts (row-major [proj][pair][K], act smem stride CK+8 halfs), our mid/svh epilogues.
//  A6 item = (expert, 128 weight cols, <=128 tokens), 256 thr = 2proj x 2colh x 2rowh warps, acc[4][8][4]
//     per warp (same warp tile + same k order as arm a -> bit-identical expectation).
//  A7 bench-only: host-uploaded rb128_off (128-row block offsets); engine port would add a scan kernel.
namespace e {
constexpr int THR = 256, WARPS = 8;
constexpr int TT = 128;            // tokens per item
constexpr int CK = 32;             // k cols per chunk
constexpr int EKS = CK / 16;       // 16-deep slices per chunk
constexpr int SAS = CK + 8;        // act smem row stride (halfs)

__device__ __forceinline__ void cp16(void * sd, const void * sg, int bytes)
{
    const unsigned d = (unsigned) __cvta_generic_to_shared(sd);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(sg), "r"(bytes));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ int tile_words_of_e(int K)
{
    switch (K) { case 3: return 24; case 4: return 32; default: return 0; }
}

struct Item128 { int e, row0, rows, pair0; };
__device__ __forceinline__ bool item128_rows(int rb, int n_expert, const int * __restrict__ e_off,
                                             const int * __restrict__ rb128_off, Item128 & it)
{
    if (rb >= rb128_off[n_expert]) return false;
    int lo = 0, hi = n_expert - 1;
    while (lo < hi) { const int mid = (lo + hi + 1) / 2; if (rb128_off[mid] <= rb) lo = mid; else hi = mid - 1; }
    it.e = lo;
    it.row0 = (rb - rb128_off[lo]) * TT;
    it.rows = min(TT, e_off[lo + 1] - e_off[lo] - it.row0);
    it.pair0 = e_off[lo] + it.row0;
    return true;
}

template <class Codec>
__device__ __forceinline__ void decode_slice_e(const uint32_t * __restrict__ enc, FragB * __restrict__ dec)
{
    const int lane = threadIdx.x & 31;
    const Codec codec(lane);
    uint32_t w = 0;
    if (codec.loads(lane)) w = enc[lane];
    FragB f0, f1;
    codec.tile(w, 0, f0, f1);
    dec[lane] = f0;
    dec[32 + lane] = f1;
}

// ---------------- gate_up arm e ----------------
constexpr int G_WT = 8;                                  // 128 cols / 16
constexpr int G_ENC_STAGE = 2 * G_WT * EKS * 32;         // words (max K4 tile_words)
constexpr int G_DEC_STAGE = 2 * G_WT * EKS * 64;         // FragB
constexpr int G_ACT_STAGE = 2 * TT * SAS;                // halfs
constexpr int G_ENC_OFF = 0;
constexpr int G_DEC_OFF = 2 * G_ENC_STAGE * 4;
constexpr int G_ACT_OFF = G_DEC_OFF + 2 * G_DEC_STAGE * (int) sizeof(FragB);
constexpr int G_SMEM = G_ACT_OFF + 2 * G_ACT_STAGE * 2;
static_assert(G_SMEM <= 99 * 1024, "arm e gate smem must fit sm86 opt-in cap");

template <class Shape>
__global__ __launch_bounds__(THR) void gate_up_e(Weights W, const half * __restrict__ A_gu, size_t proj_stride,
                                                 const int * __restrict__ e_off, const int * __restrict__ rb128_off,
                                                 half * __restrict__ A_d)
{
    constexpr int D = Shape::D_MODEL, F = Shape::D_FF, CB = F / 128, CS = 128 + 4;
    constexpr int NK = D / CK;
    extern __shared__ __align__(16) char smem[];
    const int wb = blockIdx.x % CB;
    Item128 it;
    if (!item128_rows(blockIdx.x / CB, W.n_expert, e_off, rb128_off, it)) return;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int proj = wid >> 2, colh = (wid >> 1) & 1, rowh = wid & 1;
    const int Kp[2] = { W.proj[0].meta[2 * it.e], W.proj[1].meta[2 * it.e] };
    const int twp[2] = { tile_words_of_e(Kp[0]), tile_words_of_e(Kp[1]) };
    const uint32_t * B32_[2] = {
        (const uint32_t *) (W.proj[0].trellis + ((int64_t) W.proj[0].meta[2 * it.e + 1] << W.proj[0].shift)),
        (const uint32_t *) (W.proj[1].trellis + ((int64_t) W.proj[1].meta[2 * it.e + 1] << W.proj[1].shift)) };
    uint32_t * sEnc = (uint32_t *) (smem + G_ENC_OFF);
    FragB * sDec = (FragB *) (smem + G_DEC_OFF);
    half * sAct = (half *) (smem + G_ACT_OFF);

    auto issue_act = [&](int c) {
        const int st = c & 1;
        half * dst = sAct + st * G_ACT_STAGE;
        for (int u = tid; u < 2 * TT * 4; u += THR) {
            const int p = u >> 9, row = (u >> 2) & (TT - 1), vec = u & 3;
            const half * g = A_gu + (size_t) p * proj_stride + (size_t) (it.pair0 + (row < it.rows ? row : 0)) * D +
                             c * CK + vec * 8;
            cp16(dst + p * TT * SAS + row * SAS + vec * 8, g, row < it.rows ? 16 : 0);
        }
        cp_commit();
    };
    auto issue_enc = [&](int c) {
        const int st = c & 1;
        uint32_t * dst = sEnc + st * G_ENC_STAGE;
        const int upj0 = G_WT * EKS * (twp[0] / 4), tot = upj0 + G_WT * EKS * (twp[1] / 4);
        if (tid < tot) {
            const int p = tid < upj0 ? 0 : 1;
            const int uu = p ? tid - upj0 : tid, vp = twp[p] / 4;
            const int slice = uu / vp, vec = uu % vp, wt = slice / EKS, ks = slice % EKS;
            const uint32_t * g = B32_[p] + (((size_t) (c * EKS + ks) * (F / 16) + wb * G_WT + wt) * twp[p]) + vec * 4;
            cp16(dst + p * (G_WT * EKS * 32) + slice * 32 + vec * 4, g, 16);
        }
        cp_commit();
    };
    auto decode_chunk = [&](int c) {
        const int st = c & 1;
        const uint32_t * enc = sEnc + st * G_ENC_STAGE;
        FragB * dec = sDec + st * G_DEC_STAGE;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int slice = wid * 4 + j;              // 32 slices/CTA-chunk, 4 per warp
            const int p = slice >> 4, wt = (slice >> 1) & (G_WT - 1), ks = slice & 1;
            const uint32_t * e1 = enc + p * (G_WT * EKS * 32) + (slice & (G_WT * EKS - 1)) * 32;
            FragB * d1 = dec + ((p * G_WT + wt) * EKS + ks) * 64;
            if (Kp[p] == 4) decode_slice_e<Mul1<4>>(e1, d1);
            else decode_slice_e<Mul1<3>>(e1, d1);
        }
    };

    const int warp_rows = min(64, max(0, it.rows - rowh * 64));
    const int n_rg = (warp_rows + 7) / 8;
    float acc[WNT][RG][4] = {};

    issue_enc(0); issue_act(0);
    cp_wait<1>(); __syncthreads();
    decode_chunk(0); __syncthreads();
    const int r = lane >> 2, q2 = 2 * (lane & 3);
    for (int c = 0; c < NK; ++c) {
        if (c + 1 < NK) { issue_enc(c + 1); issue_act(c + 1); cp_wait<2>(); }
        else cp_wait<0>();
        __syncthreads();
        {   // MMA chunk c from sDec/sAct stage c&1 (same k order as arm a)
            const FragB * dec = sDec + (c & 1) * G_DEC_STAGE + ((proj * G_WT + colh * 4) * EKS) * 64;
            const half * act = sAct + (c & 1) * G_ACT_STAGE + proj * TT * SAS + rowh * 64 * SAS;
            #pragma unroll
            for (int ks = 0; ks < EKS; ++ks) {
                FragB f0[WNT], f1[WNT];
                #pragma unroll
                for (int t = 0; t < WNT; ++t) {
                    f0[t] = dec[((t * EKS) + ks) * 64 + lane];
                    f1[t] = dec[((t * EKS) + ks) * 64 + 32 + lane];
                }
                #pragma unroll
                for (int g = 0; g < RG; ++g) {
                    if (g >= n_rg) break;
                    const half * a = act + (g * 8 + r) * SAS + ks * 16 + q2;
                    const half2 lo = *(const half2 *) a, hi = *(const half2 *) (a + 8);
                    #pragma unroll
                    for (int t = 0; t < WNT; ++t) mma_w_f32(f0[t], f1[t], lo, hi, acc[t][g]);
                }
            }
        }
        if (c + 1 < NK) { cp_wait<1>(); __syncthreads(); decode_chunk(c + 1); __syncthreads(); }
    }
    __syncthreads();
    // mid epilogue, 32-row quarters through smem C (overlay at offset 0)
    float * Cs = (float *) smem;
    for (int q = 0; q < TT / 32; ++q) {
        if ((q >> 1) == rowh) store_acc(acc, q & 1, Cs + proj * 32 * CS, CS, colh * 64);
        __syncthreads();
        for (int rr = wid; rr < 32; rr += WARPS) {
            const int row = q * 32 + rr;
            if (row >= it.rows) continue;
            const int c0 = lane * 4, fc = wb * 128 + c0;
            float4 g = *(const float4 *) (Cs + rr * CS + c0);
            float4 u = *(const float4 *) (Cs + (32 + rr) * CS + c0);
            const float4 fg = h4_to_f4(*(const uint2 *) (W.proj[0].svh + (size_t) it.e * F + fc));
            const float4 fu = h4_to_f4(*(const uint2 *) (W.proj[1].svh + (size_t) it.e * F + fc));
            const uint2 sd = *(const uint2 *) (W.proj[2].suh + (size_t) it.e * F + fc);
            had4x32(g.x, g.y, g.z, g.w, lane);
            had4x32(u.x, u.y, u.z, u.w, lane);
            const half2 p01 = __hmul2(__floats2half2_rn(swiglu<Shape>(g.x * fg.x, u.x * fu.x),
                                                        swiglu<Shape>(g.y * fg.y, u.y * fu.y)), *(const half2 *) &sd.x);
            const half2 p23 = __hmul2(__floats2half2_rn(swiglu<Shape>(g.z * fg.z, u.z * fu.z),
                                                        swiglu<Shape>(g.w * fg.w, u.w * fu.w)), *(const half2 *) &sd.y);
            float h0 = __low2float(p01), h1 = __high2float(p01), h2 = __low2float(p23), h3 = __high2float(p23);
            had4x32(h0, h1, h2, h3, lane);
            half2 * o = (half2 *) (A_d + (size_t) (it.pair0 + row) * F + fc);
            o[0] = __floats2half2_rn(h0, h1);
            o[1] = __floats2half2_rn(h2, h3);
        }
        __syncthreads();
    }
}

// ---------------- down arm e ----------------
constexpr int D_WT = 16;                                 // 256 cols / 16
constexpr int D_ENC_STAGE = D_WT * EKS * 32;             // words
constexpr int D_DEC_STAGE = D_WT * EKS * 64;             // FragB
constexpr int D_ACT_STAGE = TT * SAS;                    // halfs
constexpr int D_ENC_OFF = 0;
constexpr int D_DEC_OFF = 2 * D_ENC_STAGE * 4;
constexpr int D_ACT_OFF = D_DEC_OFF + 2 * D_DEC_STAGE * (int) sizeof(FragB);
constexpr int D_SMEM = D_ACT_OFF + 2 * D_ACT_STAGE * 2;
static_assert(D_SMEM <= 99 * 1024, "arm e down smem must fit sm86 opt-in cap");

template <class Shape>
__global__ __launch_bounds__(THR) void down_e(Weights W, const half * __restrict__ A_d,
                                              const int * __restrict__ e_off, const int * __restrict__ rb128_off,
                                              const float * __restrict__ pair_w, half * __restrict__ C_d)
{
    constexpr int D = Shape::D_MODEL, F = Shape::D_FF, BN = 256, CB = D / BN, CSB = BN + 4;
    constexpr int NK = F / CK;
    extern __shared__ __align__(16) char smem[];
    const int wb = blockIdx.x % CB;
    Item128 it;
    if (!item128_rows(blockIdx.x / CB, W.n_expert, e_off, rb128_off, it)) return;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int colq = wid >> 1, rowh = wid & 1;
    const ProjView & P = W.proj[2];
    const int Kp = P.meta[2 * it.e];
    const int twp = tile_words_of_e(Kp);
    const uint32_t * B32p = (const uint32_t *) (P.trellis + ((int64_t) P.meta[2 * it.e + 1] << P.shift));
    uint32_t * sEnc = (uint32_t *) (smem + D_ENC_OFF);
    FragB * sDec = (FragB *) (smem + D_DEC_OFF);
    half * sAct = (half *) (smem + D_ACT_OFF);

    auto issue_act = [&](int c) {
        const int st = c & 1;
        half * dst = sAct + st * D_ACT_STAGE;
        for (int u = tid; u < TT * 4; u += THR) {
            const int row = u >> 2, vec = u & 3;
            const half * g = A_d + (size_t) (it.pair0 + (row < it.rows ? row : 0)) * F + c * CK + vec * 8;
            cp16(dst + row * SAS + vec * 8, g, row < it.rows ? 16 : 0);
        }
        cp_commit();
    };
    auto issue_enc = [&](int c) {
        const int st = c & 1;
        uint32_t * dst = sEnc + st * D_ENC_STAGE;
        const int tot = D_WT * EKS * (twp / 4);
        if (tid < tot) {
            const int vp = twp / 4, slice = tid / vp, vec = tid % vp, wt = slice / EKS, ks = slice % EKS;
            const uint32_t * g = B32p + (((size_t) (c * EKS + ks) * (D / 16) + wb * D_WT + wt) * twp) + vec * 4;
            cp16(dst + slice * 32 + vec * 4, g, 16);
        }
        cp_commit();
    };
    auto decode_chunk = [&](int c) {
        const int st = c & 1;
        const uint32_t * enc = sEnc + st * D_ENC_STAGE;
        FragB * dec = sDec + st * D_DEC_STAGE;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int slice = wid * 4 + j;              // 32 slices/CTA-chunk, 4 per warp
            const int wt = slice / EKS, ks = slice % EKS;
            const uint32_t * e1 = enc + slice * 32;
            FragB * d1 = dec + (wt * EKS + ks) * 64;
            if (Kp == 4) decode_slice_e<Mul1<4>>(e1, d1);
            else decode_slice_e<Mul1<3>>(e1, d1);
        }
    };

    const int warp_rows = min(64, max(0, it.rows - rowh * 64));
    const int n_rg = (warp_rows + 7) / 8;
    float acc[WNT][RG][4] = {};

    issue_enc(0); issue_act(0);
    cp_wait<1>(); __syncthreads();
    decode_chunk(0); __syncthreads();
    const int r = lane >> 2, q2 = 2 * (lane & 3);
    for (int c = 0; c < NK; ++c) {
        if (c + 1 < NK) { issue_enc(c + 1); issue_act(c + 1); cp_wait<2>(); }
        else cp_wait<0>();
        __syncthreads();
        {
            const FragB * dec = sDec + (c & 1) * D_DEC_STAGE + ((colq * 4) * EKS) * 64;
            const half * act = sAct + (c & 1) * D_ACT_STAGE + rowh * 64 * SAS;
            #pragma unroll
            for (int ks = 0; ks < EKS; ++ks) {
                FragB f0[WNT], f1[WNT];
                #pragma unroll
                for (int t = 0; t < WNT; ++t) {
                    f0[t] = dec[((t * EKS) + ks) * 64 + lane];
                    f1[t] = dec[((t * EKS) + ks) * 64 + 32 + lane];
                }
                #pragma unroll
                for (int g = 0; g < RG; ++g) {
                    if (g >= n_rg) break;
                    const half * a = act + (g * 8 + r) * SAS + ks * 16 + q2;
                    const half2 lo = *(const half2 *) a, hi = *(const half2 *) (a + 8);
                    #pragma unroll
                    for (int t = 0; t < WNT; ++t) mma_w_f32(f0[t], f1[t], lo, hi, acc[t][g]);
                }
            }
        }
        if (c + 1 < NK) { cp_wait<1>(); __syncthreads(); decode_chunk(c + 1); __syncthreads(); }
    }
    __syncthreads();
    float * Cs = (float *) smem;
    for (int q = 0; q < TT / 32; ++q) {
        if ((q >> 1) == rowh) store_acc(acc, q & 1, Cs, CSB, colq * WNT * 16);
        __syncthreads();
        for (int task = wid; task < 32 * (BN / 128); task += WARPS) {
            const int rr = task / (BN / 128), hb = task % (BN / 128), row = q * 32 + rr;
            if (row >= it.rows) continue;
            const int c0 = hb * 128 + lane * 4, col = wb * BN + c0;
            float4 v = *(const float4 *) (Cs + rr * CSB + c0);
            had4x32(v.x, v.y, v.z, v.w, lane);
            const float4 f = h4_to_f4(*(const uint2 *) (P.svh + (size_t) it.e * D + col));
            const float w = pair_w[it.pair0 + row];
            half2 * o = (half2 *) (C_d + (size_t) (it.pair0 + row) * D + col);
            o[0] = __floats2half2_rn(w * v.x * f.x, w * v.y * f.y);
            o[1] = __floats2half2_rn(w * v.z * f.z, w * v.w * f.w);
        }
        __syncthreads();
    }
}
}  // namespace e


// ---- S6.7 prep2: CTA per token, x staged once in smem, warp per choice, span-merged H128 ----
// Same per-element arithmetic as prep_kernel (fp16 prescale, had4x32 groups at cols 4*lane within
// each 128 block) -> bit-identical A_gu. Stores stay 8 B/lane (had4x32 lane groups are 128 cols
// apart across the span; a lane-contiguous 16 B store would need an smem transpose).
template <class Shape>
__global__ __launch_bounds__(256) void prep2_kernel(Weights W, const float * __restrict__ x,
                                                    const int * __restrict__ ids, const int * __restrict__ pair_pos,
                                                    int n_tokens, half * __restrict__ A_gu, size_t proj_stride)
{
    constexpr int D = Shape::D_MODEL, TOPK = Shape::TOPK;
    static_assert(TOPK <= 8 && D % 256 == 0, "prep2 bench: 8 warps cover TOPK<=8 choices, D%256==0");
    __shared__ float xs[D];
    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    for (int i = tid; i < D / 4; i += 256)
        *reinterpret_cast<float4 *>(&xs[i * 4]) = __ldg(reinterpret_cast<const float4 *>(x + (size_t) t * D) + i);
    __syncthreads();
    for (int s = warp; s < TOPK; s += 8) {
        const int e = ids[(size_t) t * TOPK + s], dst = pair_pos[(size_t) t * TOPK + s];
        if (e < 0) continue;
        for (int hb2 = 0; hb2 < D / 256; ++hb2) {
            const int cA = hb2 * 256 + lane * 4, cB = cA + 128;
            const float4 xa = *reinterpret_cast<const float4 *>(&xs[cA]);
            const float4 xb = *reinterpret_cast<const float4 *>(&xs[cB]);
            const half2 xA01 = __floats2half2_rn(xa.x, xa.y), xA23 = __floats2half2_rn(xa.z, xa.w);
            const half2 xB01 = __floats2half2_rn(xb.x, xb.y), xB23 = __floats2half2_rn(xb.z, xb.w);
            for (int p = 0; p < 2; ++p) {
                const uint2 sa = *(const uint2 *) (W.proj[p].suh + (size_t) e * D + cA);
                const uint2 sb = *(const uint2 *) (W.proj[p].suh + (size_t) e * D + cB);
                const half2 pA01 = __hmul2(xA01, *(const half2 *) &sa.x), pA23 = __hmul2(xA23, *(const half2 *) &sa.y);
                float h0 = __low2float(pA01), h1 = __high2float(pA01), h2 = __low2float(pA23), h3 = __high2float(pA23);
                had4x32(h0, h1, h2, h3, lane);
                const half2 pB01 = __hmul2(xB01, *(const half2 *) &sb.x), pB23 = __hmul2(xB23, *(const half2 *) &sb.y);
                float g0 = __low2float(pB01), g1 = __high2float(pB01), g2 = __low2float(pB23), g3 = __high2float(pB23);
                had4x32(g0, g1, g2, g3, lane);
                const half2 oA01 = __floats2half2_rn(h0, h1), oA23 = __floats2half2_rn(h2, h3);
                const half2 oB01 = __floats2half2_rn(g0, g1), oB23 = __floats2half2_rn(g2, g3);
                __stcs(reinterpret_cast<uint2 *>(A_gu + (size_t) p * proj_stride + (size_t) dst * D + cA),
                       make_uint2(*reinterpret_cast<const uint32_t *>(&oA01), *reinterpret_cast<const uint32_t *>(&oA23)));
                __stcs(reinterpret_cast<uint2 *>(A_gu + (size_t) p * proj_stride + (size_t) dst * D + cB),
                       make_uint2(*reinterpret_cast<const uint32_t *>(&oB01), *reinterpret_cast<const uint32_t *>(&oB23)));
            }
        }
    }
}

__global__ void byte_diff_kernel(const uint32_t * __restrict__ a, const uint32_t * __restrict__ b, size_t n,
                                 unsigned long long * __restrict__ cnt)
{
    size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x;
    if (i < n && a[i] != b[i]) atomicAdd(cnt, 1ULL);
}

}  // namespace cb

// host had128 (FWHT natural order, scale 1/sqrt(128) as had4x32)
void had128_host(double * v)
{
    for (int len = 1; len < 128; len *= 2)
        for (int i = 0; i < 128; i += 2 * len)
            for (int j = 0; j < len; ++j) {
                const double a = v[i + j], b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
    for (int i = 0; i < 128; ++i) v[i] *= 0.088388347648;
}
inline double r16(double x) { return (double) __half2float(__float2half((float) x)); }   // fp16 rounding point

struct RelStat {
    double rel = 0, maxabs = 0, maxref = 0;
    long nonfinite = 0;
};
RelStat relstat(const std::vector<float> & got, const std::vector<double> & ref)
{
    RelStat s;
    double num = 0, den = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) { ++s.nonfinite; continue; }
        const double d = (double) got[i] - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
        s.maxabs = std::max(s.maxabs, std::fabs(d));
        s.maxref = std::max(s.maxref, std::fabs(ref[i]));
    }
    s.rel = den > 0 ? std::sqrt(num / den) : 0;
    return s;
}
RelStat relstat_f(const std::vector<float> & got, const std::vector<float> & ref)
{
    std::vector<double> rd(ref.begin(), ref.end());
    return relstat(got, rd);
}

}  // namespace

int main(int argc, char ** argv);

int main(int argc, char ** argv)
{
    const char * counts_path = argc > 1 ? argv[1] : "route_counts_4054.f32";
    const int layer = argc > 2 ? std::atoi(argv[2]) : 20;
    const int reps = argc > 3 ? std::atoi(argv[3]) : 15;
    constexpr int D = Shape::D_MODEL, F = Shape::D_FF, E = 256;
    try {
        std::mt19937 rng(999);
        RandomLayer2 L(rng, E);
        if (const char * dump_path = std::getenv("ALL_LAYERS_DUMP")) {
            // S6.5: replay all 40 layers (dumped counts+rates) in arm a; per-layer prep/gate_up/down times.
            std::vector<int> raw;
            {
                FILE * f = std::fopen(dump_path, "rb");
                if (!f) throw std::runtime_error("cannot open dump");
                std::fseek(f, 0, SEEK_END);
                const long sz = std::ftell(f);
                std::fseek(f, 0, SEEK_SET);
                raw.resize(sz / 4);
                if (std::fread(raw.data(), 4, raw.size(), f) != raw.size()) throw std::runtime_error("short dump");
                std::fclose(f);
            }
            const int rec = 1 + (E + 1) + 3 * E;
            const int nrec = (int) raw.size() / rec;
            if (nrec < 40) throw std::runtime_error("dump has <40 records");
            const int Tall = raw[0];
            std::vector<float> xa((size_t) Tall * D), wtsa((size_t) Tall * 8);
            std::normal_distribution<float> nd2(0.f, 1.f);
            std::uniform_real_distribution<float> mag2(0.25f, 1.0f);
            for (auto & v : xa) v = nd2(rng);
            for (int t = 0; t < Tall; ++t) {
                float sum = 0;
                for (int s2 = 0; s2 < 8; ++s2) wtsa[t * 8 + s2] = mag2(rng), sum += wtsa[t * 8 + s2];
                for (int s2 = 0; s2 < 8; ++s2) wtsa[t * 8 + s2] /= sum;
            }
            float * d_xa = upload(xa), * d_wtsa = upload(wtsa);
            const int pairs = Tall * 8;
            const int chunks = (pairs + 1023) / 1024;
            int *d_chunk_cnt, *d_rank, *d_eoff, *d_rboff, *d_ptok, *d_pw, *d_ppos;
            float *d_pw2;
            TRUSS_CUDA(cudaMalloc(&d_chunk_cnt, (size_t) chunks * E * 4));
            TRUSS_CUDA(cudaMalloc(&d_rank, (size_t) pairs * 4));
            TRUSS_CUDA(cudaMalloc(&d_eoff, (size_t) (E + 1) * 4));
            TRUSS_CUDA(cudaMalloc(&d_rboff, (size_t) (E + 1) * 4));
            TRUSS_CUDA(cudaMalloc(&d_ptok, (size_t) pairs * 4));
            TRUSS_CUDA(cudaMalloc(&d_pw2, (size_t) pairs * 4));
            TRUSS_CUDA(cudaMalloc(&d_ppos, (size_t) pairs * 4));
            half *d_Agu, *d_Ad, *d_Cd;
            TRUSS_CUDA(cudaMalloc(&d_Agu, (size_t) 2 * pairs * D * 2));
            TRUSS_CUDA(cudaMalloc(&d_Ad, (size_t) pairs * F * 2));
            TRUSS_CUDA(cudaMalloc(&d_Cd, (size_t) pairs * D * 2));
            const size_t proj_stride = (size_t) pairs * D;
            const int prep_tasks = Tall * (D / 128) * 8;
            char * flushbuf;
            TRUSS_CUDA(cudaMalloc(&flushbuf, (size_t) 256 * 1024 * 1024));
            auto timeit2 = [&](auto && fn) {
                fn();
                fn();
                TRUSS_CUDA(cudaDeviceSynchronize());
                cudaEvent_t ea, eb;
                cudaEventCreate(&ea);
                cudaEventCreate(&eb);
                std::vector<float> samples;
                for (int i = 0; i < reps; ++i) {
                    TRUSS_CUDA(cudaMemsetAsync(flushbuf, 0x5a, (size_t) 256 * 1024 * 1024));
                    TRUSS_CUDA(cudaDeviceSynchronize());
                    TRUSS_CUDA(cudaEventRecord(ea));
                    fn();
                    TRUSS_CUDA(cudaEventRecord(eb));
                    TRUSS_CUDA(cudaEventSynchronize(eb));
                    float ms = 0;
                    cudaEventElapsedTime(&ms, ea, eb);
                    samples.push_back(ms * 1e3);
                }
                cudaEventDestroy(ea);
                cudaEventDestroy(eb);
                std::sort(samples.begin(), samples.end());
                return samples[samples.size() / 2];
            };
            double sum_prep = 0, sum_gate = 0, sum_down = 0, sum_ge = 0, sum_de = 0, sum_prep2 = 0;
            half * d_Agu2;
            TRUSS_CUDA(cudaMalloc(&d_Agu2, (size_t) 2 * pairs * D * 2));
            unsigned long long * d_diffcnt;
            TRUSS_CUDA(cudaMalloc(&d_diffcnt, 8));
            int * d_rb128;
            TRUSS_CUDA(cudaMalloc(&d_rb128, (size_t) (E + 1) * 4));
            half *d_Ad_e, *d_Cd_e;
            TRUSS_CUDA(cudaMalloc(&d_Ad_e, (size_t) pairs * F * 2));
            TRUSS_CUDA(cudaMalloc(&d_Cd_e, (size_t) pairs * D * 2));
            static const bool init_e = [] {
                cudaFuncSetAttribute((const void *) cb::e::gate_up_e<Shape>, cudaFuncAttributeMaxDynamicSharedMemorySize, cb::e::G_SMEM);
                cudaFuncSetAttribute((const void *) cb::e::down_e<Shape>, cudaFuncAttributeMaxDynamicSharedMemorySize, cb::e::D_SMEM);
                return true;
            }();
            (void) init_e;
            {
                cudaFuncAttributes fa;
                int nb = 0;
                cudaFuncGetAttributes(&fa, (const void *) cb::e::gate_up_e<Shape>);
                cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, (const void *) cb::e::gate_up_e<Shape>, cb::e::THR, cb::e::G_SMEM);
                std::printf("arm e gate_up_e: regs %d smem_dyn %d B smem_static %zu B blocks/SM %d (256 thr)\n", fa.numRegs, cb::e::G_SMEM, fa.sharedSizeBytes, nb);
                cudaFuncGetAttributes(&fa, (const void *) cb::e::down_e<Shape>);
                cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, (const void *) cb::e::down_e<Shape>, cb::e::THR, cb::e::D_SMEM);
                std::printf("arm e down_e:    regs %d smem_dyn %d B smem_static %zu B blocks/SM %d (256 thr)\n", fa.numRegs, cb::e::D_SMEM, fa.sharedSizeBytes, nb);
                cudaFuncGetAttributes(&fa, (const void *) cb::gate_up_cb<Shape, 0>);
                std::printf("arm a gate_up_cb: regs %d smem_static %zu B (128 thr)\n", fa.numRegs, fa.sharedSizeBytes);
            }
            std::printf("ALL_LAYERS dump=%s records=%d T=%d (reps=%d)\n", dump_path, nrec, Tall, reps);
            std::printf("layer  prep_us  gate_us  down_us   gate_e_us down_e_us  rowblocks\n");
            for (int layer = 0; layer < 40; ++layer) {
                const int * rp = &raw[(size_t) layer * rec];
                const int * eo = rp + 1;
                std::vector<int> cnt(E);
                for (int e = 0; e < E; ++e) cnt[e] = eo[e + 1] - eo[e];
                // per-layer meta overwrite (rates from dump; offsets cumulative in u16 units)
                for (int pj = 0; pj < 3; ++pj) {
                    const int in = pj == 2 ? F : D, out = pj == 2 ? D : F;
                    const int64_t ntiles = (int64_t) (in / 16) * (out / 16);
                    std::vector<int32_t> meta(2 * E);
                    int64_t words = 0;
                    const int * Kr = rp + 1 + (E + 1) + pj * E;
                    for (int e = 0; e < E; ++e) {
                        meta[2 * e] = Kr[e];
                        meta[2 * e + 1] = (int32_t) words;
                        words += formats::k_tile_u16(Kr[e]) * ntiles;
                    }
                    TRUSS_CUDA(cudaMemcpy((void *) L.W.proj[pj].meta, meta.data(), sizeof(int32_t) * 2 * E, cudaMemcpyHostToDevice));
                }
                std::vector<int> rb128(E + 1, 0);
                for (int e2 = 0; e2 < E; ++e2) rb128[e2 + 1] = rb128[e2] + (cnt[e2] + 127) / 128;
                TRUSS_CUDA(cudaMemcpy(d_rb128, rb128.data(), sizeof(int) * (E + 1), cudaMemcpyHostToDevice));
                const int n128 = rb128[E];
                auto ids_l = ids_from_counts(cnt, Tall, rng);
                int * d_ids_l = upload(ids_l);
                moe::route_plan_tf(d_ids_l, d_wtsa, pairs, E, 8, d_chunk_cnt, d_rank, d_eoff, d_rboff, d_ptok, d_pw2, d_ppos, nullptr);
                long rb = 0;
                for (int c : cnt) rb += (c + 63) / 64;
                const int max_rb = (pairs + 63) / 64 + E;
                const double us_p = timeit2([&] { cb::prep_kernel<Shape><<<(prep_tasks + cb::WARPS - 1) / cb::WARPS, cb::THREADS>>>(L.W, d_xa, d_ids_l, d_ppos, Tall, d_Agu, proj_stride); });
                const double us_p2 = timeit2([&] { cb::prep2_kernel<Shape><<<Tall, 256>>>(L.W, d_xa, d_ids_l, d_ppos, Tall, d_Agu2, proj_stride); });
                {
                    TRUSS_CUDA(cudaMemset(d_diffcnt, 0, 8));
                    const size_t n32 = (size_t) 2 * pairs * D / 2;
                    cb::byte_diff_kernel<<<(unsigned) ((n32 + 255) / 256), 256>>>((const uint32_t *) d_Agu, (const uint32_t *) d_Agu2, n32, d_diffcnt);
                    unsigned long long dc = 0;
                    TRUSS_CUDA(cudaMemcpy(&dc, d_diffcnt, 8, cudaMemcpyDeviceToHost));
                    if (dc) std::printf("WARNING layer %d prep2 vs prep A_gu diff words %llu\n", layer, dc);
                    sum_prep2 += us_p2;
                    (void) dc;
                }
                const double us_g = timeit2([&] { cb::gate_up_cb<Shape, 0><<<max_rb * (F / 128), cb::THREADS>>>(L.W, d_Agu, proj_stride, d_eoff, d_rboff, d_Ad, nullptr, nullptr); });
                const double us_d = timeit2([&] { cb::down_cb<Shape, 0><<<max_rb * (D / (4 * cb::WNT * 16)), cb::THREADS>>>(L.W, d_Ad, d_eoff, d_rboff, d_pw2, d_Cd, nullptr); });
                const double us_ge = timeit2([&] { cb::e::gate_up_e<Shape><<<n128 * (F / 128), cb::e::THR, cb::e::G_SMEM>>>(L.W, d_Agu, proj_stride, d_eoff, d_rb128, d_Ad_e); });
                const double us_de = timeit2([&] { cb::e::down_e<Shape><<<n128 * (D / 256), cb::e::THR, cb::e::D_SMEM>>>(L.W, d_Ad_e, d_eoff, d_rb128, d_pw2, d_Cd_e); });
                sum_prep += us_p;
                (void) us_p2;
                sum_gate += us_g;
                sum_down += us_d;
                sum_ge += us_ge;
                sum_de += us_de;
                std::printf("%3d  %8.1f %8.1f %8.1f  %8.1f %8.1f  %ld\n", layer, us_p, us_g, us_d, us_ge, us_de, rb);
                if (layer == 0) {
                    cb::gate_up_cb<Shape, 0><<<max_rb * (F / 128), cb::THREADS>>>(L.W, d_Agu, proj_stride, d_eoff, d_rboff, d_Ad, nullptr, nullptr);
                    cb::e::gate_up_e<Shape><<<n128 * (F / 128), cb::e::THR, cb::e::G_SMEM>>>(L.W, d_Agu, proj_stride, d_eoff, d_rb128, d_Ad_e);
                    cb::down_cb<Shape, 0><<<max_rb * (D / (4 * cb::WNT * 16)), cb::THREADS>>>(L.W, d_Ad, d_eoff, d_rboff, d_pw2, d_Cd, nullptr);
                    cb::e::down_e<Shape><<<n128 * (D / 256), cb::e::THR, cb::e::D_SMEM>>>(L.W, d_Ad_e, d_eoff, d_rb128, d_pw2, d_Cd_e);
                    TRUSS_CUDA(cudaDeviceSynchronize());
                    auto bytecmp = [&](const char * nm_, const half * x1, const half * x2, size_t bytes) {
                        std::vector<unsigned char> ha(bytes), hb(bytes);
                        TRUSS_CUDA(cudaMemcpy(ha.data(), x1, bytes, cudaMemcpyDeviceToHost));
                        TRUSS_CUDA(cudaMemcpy(hb.data(), x2, bytes, cudaMemcpyDeviceToHost));
                        size_t diff = 0;
                        for (size_t i = 0; i < bytes; ++i) diff += ha[i] != hb[i];
                        std::printf("L0 bitwise %s: %zu/%zu bytes differ (%s)\n", nm_, diff, bytes, diff == 0 ? "BIT-IDENTICAL" : "DIFFER");
                    };
                    bytecmp("gate_up Ad e vs a", d_Ad_e, d_Ad, (size_t) pairs * F * 2);
                    bytecmp("down Cd e vs a", d_Cd_e, d_Cd, (size_t) pairs * D * 2);
                }
                cudaFree(d_ids_l);
            }
            std::printf("SUM40 prep %.2f ms gate %.2f ms down %.2f ms (trace: prep 18.4 gate 101.4 down 54.5)\n",
                        sum_prep / 1e3, sum_gate / 1e3, sum_down / 1e3);
            std::printf("SUM40 prep2 %.2f ms (gate <=10 ms; A_gu byte-diff vs prep printed above per layer, silence = 0)\n", sum_prep2 / 1e3);
            std::printf("SUM40 arm e: gate %.2f ms down %.2f ms sum %.2f ms (arm a sum %.2f; GATE <=120)\n",
                        sum_ge / 1e3, sum_de / 1e3, (sum_ge + sum_de) / 1e3, (sum_gate + sum_down) / 1e3);
            std::printf("(columns above: prep gate down gate_e down_e rowblocks)\n");
            cudaFree(d_xa); cudaFree(d_wtsa); cudaFree(flushbuf);
            return 0;
        }

        std::vector<std::vector<int>> all(40, std::vector<int>(E));
        {
            FILE * f = std::fopen(counts_path, "rb");
            if (!f) throw std::runtime_error(std::string("cannot open ") + counts_path);
            std::vector<float> flat(40 * E);
            if (std::fread(flat.data(), 4, flat.size(), f) != flat.size()) throw std::runtime_error("short counts");
            std::fclose(f);
            for (int l = 0; l < 40; ++l)
                for (int e = 0; e < E; ++e) all[l][e] = (int) flat[l * E + e];
        }
        const std::vector<int> & cnt = all[layer];
        int T = 0;
        for (int c : cnt) T += c;
        T /= Shape::TOPK;
        const int pairs = T * 8;
        std::vector<float> x((size_t) T * D), wts((size_t) T * 8);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::uniform_real_distribution<float> mag(0.25f, 1.0f);
        for (auto & v : x) v = nd(rng);
        for (int t = 0; t < T; ++t) {
            float sum = 0;
            for (int s = 0; s < 8; ++s) wts[t * 8 + s] = mag(rng), sum += wts[t * 8 + s];
            for (int s = 0; s < 8; ++s) wts[t * 8 + s] /= sum;
        }
        auto ids_real = ids_from_counts(cnt, T, rng);

        float * d_x = upload(x), * d_wts = upload(wts);
        int * d_ids = upload(ids_real);
        const int chunks = (pairs + 1023) / 1024;
        int *d_chunk_cnt, *d_rank, *d_eoff, *d_rboff, *d_ptok, *d_ppos;
        float *d_pw;
        TRUSS_CUDA(cudaMalloc(&d_chunk_cnt, (size_t) chunks * E * 4));
        TRUSS_CUDA(cudaMalloc(&d_rank, (size_t) pairs * 4));
        TRUSS_CUDA(cudaMalloc(&d_eoff, (size_t) (E + 1) * 4));
        TRUSS_CUDA(cudaMalloc(&d_rboff, (size_t) (E + 1) * 4));
        TRUSS_CUDA(cudaMalloc(&d_ptok, (size_t) pairs * 4));
        TRUSS_CUDA(cudaMalloc(&d_pw, (size_t) pairs * 4));
        TRUSS_CUDA(cudaMalloc(&d_ppos, (size_t) pairs * 4));
        moe::route_plan_tf(d_ids, d_wts, pairs, E, 8, d_chunk_cnt, d_rank, d_eoff, d_rboff, d_ptok, d_pw, d_ppos, nullptr);
        half *d_Agu, *d_Ad[4], *d_Cd[4];
        TRUSS_CUDA(cudaMalloc(&d_Agu, (size_t) 2 * pairs * D * 2));
        for (int m = 0; m < 4; ++m) {
            TRUSS_CUDA(cudaMalloc(&d_Ad[m], (size_t) pairs * F * 2));
            TRUSS_CUDA(cudaMalloc(&d_Cd[m], (size_t) pairs * D * 2));
        }
        const size_t proj_stride = (size_t) pairs * D;
        const int max_rb = (pairs + 63) / 64 + E;
        int * d_rb128s;
        TRUSS_CUDA(cudaMalloc(&d_rb128s, (size_t) (E + 1) * 4));
        {
            std::vector<int> rb128(E + 1, 0);
            for (int e2 = 0; e2 < E; ++e2) rb128[e2 + 1] = rb128[e2] + (cnt[e2] + 127) / 128;
            TRUSS_CUDA(cudaMemcpy(d_rb128s, rb128.data(), sizeof(int) * (E + 1), cudaMemcpyHostToDevice));
        }
        const int n128s = [&] { int t2 = 0; for (int c2 : cnt) t2 += (c2 + 127) / 128; return t2; }();
        half *d_Ad_e, *d_Cd_e;
        TRUSS_CUDA(cudaMalloc(&d_Ad_e, (size_t) pairs * F * 2));
        TRUSS_CUDA(cudaMalloc(&d_Cd_e, (size_t) pairs * D * 2));
        { static const bool ie = [] {
            cudaFuncSetAttribute((const void *) cb::e::gate_up_e<Shape>, cudaFuncAttributeMaxDynamicSharedMemorySize, cb::e::G_SMEM);
            cudaFuncSetAttribute((const void *) cb::e::down_e<Shape>, cudaFuncAttributeMaxDynamicSharedMemorySize, cb::e::D_SMEM);
            return true; }(); (void) ie; }
        const int prep_tasks = T * (D / 128) * 8;
        // single-launch timing with a 256 MiB L2 flush before each rep (served launches are cold; back-to-back
        // reps measured arm a 17-20% under the trace). Median of reps (after 2 warmup launches).
        char * flushbuf;
        TRUSS_CUDA(cudaMalloc(&flushbuf, (size_t) 256 * 1024 * 1024));
        auto timeit = [&](auto && fn) {
            fn();
            fn();
            TRUSS_CUDA(cudaDeviceSynchronize());
            cudaEvent_t ea, eb;
            cudaEventCreate(&ea);
            cudaEventCreate(&eb);
            std::vector<float> samples;
            for (int i = 0; i < reps; ++i) {
                TRUSS_CUDA(cudaMemsetAsync(flushbuf, 0x5a, (size_t) 256 * 1024 * 1024));
                TRUSS_CUDA(cudaDeviceSynchronize());
                TRUSS_CUDA(cudaEventRecord(ea));
                fn();
                TRUSS_CUDA(cudaEventRecord(eb));
                TRUSS_CUDA(cudaEventSynchronize(eb));
                float ms = 0;
                cudaEventElapsedTime(&ms, ea, eb);
                samples.push_back(ms * 1e3);
            }
            cudaEventDestroy(ea);
            cudaEventDestroy(eb);
            std::sort(samples.begin(), samples.end());
            return samples[samples.size() / 2];   // us per launch (per layer), median
        };
        // prep (recorded for later vs TF moe_act; no port)
        const double us_prep = timeit([&] {
            cb::prep_kernel<Shape><<<(prep_tasks + cb::WARPS - 1) / cb::WARPS, cb::THREADS>>>(L.W, d_x, d_ids, d_ppos, T, d_Agu, proj_stride);
        });
        std::printf("T=%d pairs=%d layer=%d | prep %.1f us/layer = %.2f ms/40 (trace 18.4, TF moe_act ~10.1)\n", T, pairs, layer, us_prep,
                    us_prep * 40 / 1e3);
        // decode-once buffers (modes b/d): [proj][E][ntiles][64] FragB
        FragB * Dec[3];
        int ntiles_p[3];
        for (int p = 0; p < 3; ++p) {
            const int in = p == 2 ? F : D, out = p == 2 ? D : F;
            ntiles_p[p] = (in / 16) * (out / 16);
            TRUSS_CUDA(cudaMalloc(&Dec[p], (size_t) E * ntiles_p[p] * 64 * sizeof(FragB)));
            cb::decode_tiles_kernel<<<E * ntiles_p[p], 32>>>(L.W.proj[p].trellis, L.W.proj[p].meta, ntiles_p[p], Dec[p]);
        }
        TRUSS_CUDA(cudaDeviceSynchronize());
        std::printf("decode-once done (3 projs x %d tiles)\n", ntiles_p[0]);
        if (std::getenv("CHECK_HAD")) {
            float hin[128], hout[128];
            for (int i = 0; i < 128; ++i) hin[i] = (float) ((i * 37 % 13) - 6) * 0.25f;
            float *din, *dout;
            TRUSS_CUDA(cudaMalloc(&din, 512));
            TRUSS_CUDA(cudaMalloc(&dout, 512));
            TRUSS_CUDA(cudaMemcpy(din, hin, 512, cudaMemcpyHostToDevice));
            cb::probe_had_kernel<<<1, 32>>>(din, dout);
            TRUSS_CUDA(cudaMemcpy(hout, dout, 512, cudaMemcpyDeviceToHost));
            double hv[128];
            for (int i = 0; i < 128; ++i) hv[i] = hin[i];
            had128_host(hv);
            double mx = 0;
            for (int i = 0; i < 128; ++i) mx = std::max(mx, std::fabs(hv[i] - hout[i]));
            std::printf("CHECK_HAD maxabs diff %.3e\n", mx);
            cudaFree(din);
            cudaFree(dout);
        }
        if (std::getenv("CHECK_MAP2")) {
            half *dO;
            TRUSS_CUDA(cudaMalloc(&dO, 32 * 8 * 2));
            cb::probe_ldm_kernel<<<1, 32>>>(dO);
            std::vector<half> O(256);
            TRUSS_CUDA(cudaMemcpy(O.data(), dO, 512, cudaMemcpyDeviceToHost));
            cudaFree(dO);
            for (int lane = 0; lane < 32; ++lane) {
                std::printf("lane %2d:", lane);
                for (int r = 0; r < 8; ++r) {
                    const int v = (int) __half2float(O[lane * 8 + r]);
                    std::printf(" (%d,%d)", v / 16, v % 16);
                }
                std::printf("\n");
            }
        }
        if (std::getenv("CHECK_MAP")) {
            // empirical codec-frag -> (out,k) mapping: intersect candidate positions over 16 one-hot probes
            static bool cand[32][8][256];
            for (int l = 0; l < 32; ++l) for (int r = 0; r < 8; ++r) for (int q = 0; q < 256; ++q) cand[l][r][q] = true;
            half *dWp;
            TRUSS_CUDA(cudaMalloc(&dWp, 512));
            for (int e = 0; e < 16; ++e) {
                cb::probe_tile_kernel<Mul1<4>><<<1, 32>>>(L.W.proj[0].trellis, L.W.proj[0].meta, e, dWp);
                std::vector<half> Wp(256), frh(64 * 2);
                TRUSS_CUDA(cudaMemcpy(Wp.data(), dWp, 512, cudaMemcpyDeviceToHost));
                TRUSS_CUDA(cudaMemcpy(frh.data(), Dec[0] + (size_t) e * ntiles_p[0] * 64, 64 * sizeof(FragB), cudaMemcpyDeviceToHost));
                const half2 * fr2 = reinterpret_cast<const half2 *>(frh.data());
                // element order in Dec frags: [f0 lane][f1 lane] each FragB = 2 half2; register image = {f0.v0,f0.v1,f1.v0,f1.v1}
                for (int lane = 0; lane < 32; ++lane) {
                    const FragB f0 = reinterpret_cast<const FragB *>(frh.data())[lane];
                    const FragB f1 = reinterpret_cast<const FragB *>(frh.data())[32 + lane];
                    const half2 regs[4] = { f0.v[0], f0.v[1], f1.v[0], f1.v[1] };
                    for (int r = 0; r < 4; ++r)
                        for (int h = 0; h < 2; ++h) {
                            const half v = h ? __high2half(regs[r]) : __low2half(regs[r]);
                            for (int q = 0; q < 256; ++q)
                                if (cand[lane][r * 2 + h][q] && __half_as_ushort(Wp[q]) != __half_as_ushort(v)) cand[lane][r * 2 + h][q] = false;
                        }
                }
                (void) fr2;
            }
            cudaFree(dWp);
            std::printf("CHECK_MAP empirical mapping (lane: reg0lo reg0hi reg1lo reg1hi ... as (out,k)):\n");
            for (int lane = 0; lane < 32; ++lane) {
                std::printf("lane %2d:", lane);
                for (int r = 0; r < 8; ++r) {
                    int found = -1, cnt = 0;
                    for (int q = 0; q < 256; ++q) if (cand[lane][r][q]) { found = q; ++cnt; }
                    std::printf(" e%d=", r);
                    if (cnt == 1) std::printf("(%d,%d)", found / 16, found % 16);
                    else std::printf("(%d?)", cnt);
                }
                std::printf("\n");
            }
        }
        if (std::getenv("CHECK_MAP2")) {
            half *dO;
            TRUSS_CUDA(cudaMalloc(&dO, 32 * 8 * 2));
            cb::probe_ldm_kernel<<<1, 32>>>(dO);
            std::vector<half> O(256);
            TRUSS_CUDA(cudaMemcpy(O.data(), dO, 512, cudaMemcpyDeviceToHost));
            cudaFree(dO);
            for (int lane = 0; lane < 32; ++lane) {
                std::printf("lane %2d:", lane);
                for (int r = 0; r < 8; ++r) {
                    const int v = (int) __half2float(O[lane * 8 + r]);
                    std::printf(" (%d,%d)", v / 16, v % 16);
                }
                std::printf("\n");
            }
        }
        if (std::getenv("CHECK_MAP")) {
            // compare probe W (hardware) against dense layouts built under both candidate A mappings
            half *dWp;
            TRUSS_CUDA(cudaMalloc(&dWp, 256 * 2));
            cb::probe_tile_kernel<Mul1<4>><<<1, 32>>>(L.W.proj[0].trellis, L.W.proj[0].meta, 0, dWp);
            std::vector<half> Wp(256);
            TRUSS_CUDA(cudaMemcpy(Wp.data(), dWp, 512, cudaMemcpyDeviceToHost));
            cudaFree(dWp);
            std::vector<FragB> fr(64);
            TRUSS_CUDA(cudaMemcpy(fr.data(), Dec[0], 64 * sizeof(FragB), cudaMemcpyDeviceToHost));
            for (int variant = 0; variant < 2; ++variant) {
                int mism = 0;
                for (int lane = 0; lane < 32; ++lane) {
                    const int g = lane >> 2, t = lane & 3;
                    auto chk = [&](int m, int k, half2 v) {
                        mism += __half_as_ushort(Wp[m * 16 + k]) != __half_as_ushort(__low2half(v));
                        mism += __half_as_ushort(Wp[m * 16 + k + 1]) != __half_as_ushort(__high2half(v));
                        (void) 0;
                    };
                    if (variant == 0) {   // f0[1]=(g+8,2t), f1[0]=(g,2t+8)
                        chk(g, 2 * t, fr[lane].v[0]); chk(g + 8, 2 * t, fr[lane].v[1]);
                        chk(g, 2 * t + 8, fr[32 + lane].v[0]); chk(g + 8, 2 * t + 8, fr[32 + lane].v[1]);
                    } else {              // f0[1]=(g,2t+8), f1[0]=(g+8,2t)
                        chk(g, 2 * t, fr[lane].v[0]); chk(g + 8, 2 * t, fr[32 + lane].v[0]);
                        chk(g, 2 * t + 8, fr[lane].v[1]); chk(g + 8, 2 * t + 8, fr[32 + lane].v[1]);
                    }
                }
                std::printf("CHECK_MAP variant %d: %d/512 mismatches\n", variant, mism);
            }
        }
        // dense decode for the fp64 reference expert (max count)
        int e_star = 0;
        for (int e = 0; e < E; ++e) e_star = cnt[e] > cnt[e_star] ? e : e_star;
        const int R = cnt[e_star];
        int eoff_star = 0;
        for (int e = 0; e < e_star; ++e) eoff_star += cnt[e];
        std::vector<half> Wd[3];
        for (int p = 0; p < 3; ++p) {
            const int in = p == 2 ? F : D, out = p == 2 ? D : F;
            half * dd;
            TRUSS_CUDA(cudaMalloc(&dd, (size_t) out * in * 2));
            if (!L.rate3[e_star]) cb::decode_dense_kernel<Mul1<4>><<<ntiles_p[p], 32>>>(L.W.proj[p].trellis, L.W.proj[p].meta, e_star, in, out, dd);
            else cb::decode_dense_kernel<Mul1<3>><<<ntiles_p[p], 32>>>(L.W.proj[p].trellis, L.W.proj[p].meta, e_star, in, out, dd);
            Wd[p].assign((size_t) out * in, __float2half(0.f));
            TRUSS_CUDA(cudaMemcpy(Wd[p].data(), dd, (size_t) out * in * 2, cudaMemcpyDeviceToHost));
            cudaFree(dd);
        }
        TRUSS_CUDA(cudaDeviceSynchronize());
        const double flop_gu = 2.0 * 2 * pairs * D * F, flop_dn = 2.0 * pairs * F * D;
        double us_gu[4], us_dn[4];
        auto run_gate = [&](int mode) {
            switch (mode) {
                case 0: cb::gate_up_cb<Shape, 0><<<max_rb * (F / 128), cb::THREADS>>>(L.W, d_Agu, proj_stride, d_eoff, d_rboff, d_Ad[0], Dec[0], Dec[1]); break;
                case 1: cb::gate_up_cb<Shape, 1><<<max_rb * (F / 128), cb::THREADS>>>(L.W, d_Agu, proj_stride, d_eoff, d_rboff, d_Ad[1], Dec[0], Dec[1]); break;
                case 2: cb::gate_up_cb<Shape, 2><<<max_rb * (F / 128), cb::THREADS>>>(L.W, d_Agu, proj_stride, d_eoff, d_rboff, d_Ad[2], Dec[0], Dec[1]); break;
                case 3: cb::gate_up_cb<Shape, 3><<<max_rb * (F / 128), cb::THREADS>>>(L.W, d_Agu, proj_stride, d_eoff, d_rboff, d_Ad[3], Dec[0], Dec[1]); break;
            }
        };
        auto run_down = [&](int mode, const half * Ad, half * Cd) {
            switch (mode) {
                case 0: cb::down_cb<Shape, 0><<<max_rb * (D / (4 * cb::WNT * 16)), cb::THREADS>>>(L.W, Ad, d_eoff, d_rboff, d_pw, Cd, Dec[2]); break;
                case 1: cb::down_cb<Shape, 1><<<max_rb * (D / (4 * cb::WNT * 16)), cb::THREADS>>>(L.W, Ad, d_eoff, d_rboff, d_pw, Cd, Dec[2]); break;
                case 2: cb::down_cb<Shape, 2><<<max_rb * (D / (4 * cb::WNT * 16)), cb::THREADS>>>(L.W, Ad, d_eoff, d_rboff, d_pw, Cd, Dec[2]); break;
                case 3: cb::down_cb<Shape, 3><<<max_rb * (D / (4 * cb::WNT * 16)), cb::THREADS>>>(L.W, Ad, d_eoff, d_rboff, d_pw, Cd, Dec[2]); break;
            }
        };
        const char * names[4] = { "a today (decode+f32)", "b no-decode f32", "c decode+f16acc", "d no-decode f16acc" };
        for (int m = 0; m < 4; ++m) {
            us_gu[m] = timeit([&] { run_gate(m); });
            us_dn[m] = timeit([&] { run_down(m, d_Ad[0], d_Cd[m]); });
        }
        for (int m = 0; m < 4; ++m)
            std::printf("%-22s gate_up %7.1f us/layer %6.2f ms/40 %5.1f TFLOPS | down %7.1f us/layer %6.2f ms/40 %5.1f TFLOPS | sum %.2f ms/40\n",
                        names[m], us_gu[m], us_gu[m] * 40 / 1e3, flop_gu / (us_gu[m] * 1e-6) / 1e12, us_dn[m], us_dn[m] * 40 / 1e3,
                        flop_dn / (us_dn[m] * 1e-6) / 1e12, (us_gu[m] + us_dn[m]) * 40 / 1e3);
        const double us_gu_e = timeit([&] { cb::e::gate_up_e<Shape><<<n128s * (F / 128), cb::e::THR, cb::e::G_SMEM>>>(L.W, d_Agu, proj_stride, d_eoff, d_rb128s, d_Ad_e); });
        const double us_dn_e = timeit([&] { cb::e::down_e<Shape><<<n128s * (D / 256), cb::e::THR, cb::e::D_SMEM>>>(L.W, d_Ad_e, d_eoff, d_rb128s, d_pw, d_Cd_e); });
        std::printf("%-22s gate_up %7.1f us/layer %6.2f ms/40 %5.1f TFLOPS | down %7.1f us/layer %6.2f ms/40 %5.1f TFLOPS | sum %.2f ms/40 (single-layer, indicative)\n",
                    "e item-smem (S6.6)", us_gu_e, us_gu_e * 40 / 1e3, flop_gu / (us_gu_e * 1e-6) / 1e12, us_dn_e, us_dn_e * 40 / 1e3,
                    flop_dn / (us_dn_e * 1e-6) / 1e12, (us_gu_e + us_dn_e) * 40 / 1e3);
        std::printf("arm a vs trace: gate_up %.2f ms/40 (trace 101.4, %+.1f%%), down %.2f (trace 54.5, %+.1f%%)\n",
                    us_gu[0] * 40 / 1e3, 100.0 * (us_gu[0] * 40 / 1e3 / 101.4 - 1), us_dn[0] * 40 / 1e3,
                    100.0 * (us_dn[0] * 40 / 1e3 / 54.5 - 1));
        std::printf("wire-c gate: gate_up+down <= 125 ms/40 -> c is %.2f ms/40\n", (us_gu[2] + us_dn[2]) * 40 / 1e3);
        // ---- bitwise checks b==a, d==c (same frag values, same order) ----
        for (int m : { 1, 3 }) {
            const int ref = m - 1;
            std::vector<unsigned char> ha((size_t) pairs * F * 2), hb(ha.size());
            TRUSS_CUDA(cudaMemcpy(ha.data(), d_Ad[ref], ha.size(), cudaMemcpyDeviceToHost));
            TRUSS_CUDA(cudaMemcpy(hb.data(), d_Ad[m], hb.size(), cudaMemcpyDeviceToHost));
            size_t diff = 0;
            for (size_t i = 0; i < ha.size(); ++i) diff += ha[i] != hb[i];
            std::printf("gate_up mode %d vs %d: %zu/%zu bytes differ (%s)\n", m, ref, diff, ha.size(), diff == 0 ? "BIT-IDENTICAL" : "DIFFER");
        }
        // ---- fp64 reference for expert e_star: gate_up then down ----
        std::vector<half> AgH[2];
        for (int p = 0; p < 2; ++p) {
            AgH[p].assign((size_t) R * D, __float2half(0.f));
            TRUSS_CUDA(cudaMemcpy(AgH[p].data(), d_Agu + (size_t) p * proj_stride + (size_t) eoff_star * D, (size_t) R * D * 2, cudaMemcpyDeviceToHost));
        }
        std::vector<float> pw_rows(R);
        TRUSS_CUDA(cudaMemcpy(pw_rows.data(), d_pw + eoff_star, (size_t) R * 4, cudaMemcpyDeviceToHost));
        double blockmax_gu = 0, blockmax_dn = 0;
        std::vector<double> Cg((size_t) R * F), Cu((size_t) R * F);
        for (int r = 0; r < R; ++r)
            for (int o = 0; o < F; ++o) {
                double sg = 0, su = 0;
                for (int kb = 0; kb < D; kb += 64) {
                    double bg = 0, bu = 0;
                    for (int k = kb; k < kb + 64; ++k) {
                        bg += (double) __half2float(AgH[0][(size_t) r * D + k]) * (double) __half2float(Wd[0][(size_t) o * D + k]);
                        bu += (double) __half2float(AgH[1][(size_t) r * D + k]) * (double) __half2float(Wd[1][(size_t) o * D + k]);
                    }
                    blockmax_gu = std::max(blockmax_gu, std::max(std::fabs(bg), std::fabs(bu)));
                    sg += bg;
                    su += bu;
                }
                Cg[(size_t) r * F + o] = sg;
                Cu[(size_t) r * F + o] = su;
            }
        std::vector<float> refAd((size_t) R * F);
        for (int r = 0; r < R; ++r) {
            for (int cb0 = 0; cb0 < F; cb0 += 128) {
                double hg[128], hu[128], v[128];
                for (int j = 0; j < 128; ++j) {
                    hg[j] = Cg[(size_t) r * F + cb0 + j];
                    hu[j] = Cu[(size_t) r * F + cb0 + j];
                }
                had128_host(hg);
                had128_host(hu);
                for (int j = 0; j < 128; ++j) {
                    const int o = cb0 + j;
                    const double g = hg[j] * (double) __half2float(L.hsvh[0][(size_t) e_star * F + o]);
                    const double u = hu[j] * (double) __half2float(L.hsvh[1][(size_t) e_star * F + o]);
                    const double s = g / (1.0 + std::exp(-g)) * u;
                    v[j] = r16(r16(s) * (double) __half2float(L.hsuh[2][(size_t) e_star * F + o]));
                }
                had128_host(v);
                for (int j = 0; j < 128; ++j) refAd[(size_t) r * F + cb0 + j] = (float) r16(v[j]);
            }
        }
        auto rows_of = [&](const half * dev, int ld) {
            std::vector<float> out((size_t) R * ld);
            std::vector<half> tmp((size_t) R * ld);
            TRUSS_CUDA(cudaMemcpy(tmp.data(), dev + (size_t) eoff_star * ld, (size_t) R * ld * 2, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < tmp.size(); ++i) out[i] = __half2float(tmp[i]);
            return out;
        };
        {
            auto sa = relstat(rows_of(d_Ad[0], F), std::vector<double>(refAd.begin(), refAd.end()));
            auto sc = relstat(rows_of(d_Ad[2], F), std::vector<double>(refAd.begin(), refAd.end()));
            auto sca = relstat_f(rows_of(d_Ad[2], F), rows_of(d_Ad[0], F));
            if (std::getenv("CHECK_REF")) {
                auto a0 = rows_of(d_Ad[0], F);
                std::printf("CHECK_REF r0 Cg[0..3]=%.6g %.6g %.6g %.6g Cu[0..3]=%.6g %.6g %.6g %.6g\n",
                            Cg[0], Cg[1], Cg[2], Cg[3], Cu[0], Cu[1], Cu[2], Cu[3]);
                std::printf("CHECK_REF r0 refAd[0..7]=");
                for (int j = 0; j < 8; ++j) std::printf(" %.6g", refAd[j]);
                std::printf("\nCHECK_REF r0 armA [0..7]=");
                for (int j = 0; j < 8; ++j) std::printf(" %.6g", a0[j]);
            {   // isolated epilogue: device epi on fp64 Cg/Cu row0 block0 vs host refAd row0
                float *dCg, *dCu;
                half *dsg, *dsu, *dsd, *dout;
                TRUSS_CUDA(cudaMalloc(&dCg, 128 * 4));
                TRUSS_CUDA(cudaMalloc(&dCu, 128 * 4));
                TRUSS_CUDA(cudaMalloc(&dsg, 128 * 2));
                TRUSS_CUDA(cudaMalloc(&dsu, 128 * 2));
                TRUSS_CUDA(cudaMalloc(&dsd, 128 * 2));
                TRUSS_CUDA(cudaMalloc(&dout, 128 * 2));
                std::vector<float> f0(128), f1(128);
                for (int j = 0; j < 128; ++j) { f0[j] = (float) Cg[j]; f1[j] = (float) Cu[j]; }
                TRUSS_CUDA(cudaMemcpy(dCg, f0.data(), 512, cudaMemcpyHostToDevice));
                TRUSS_CUDA(cudaMemcpy(dCu, f1.data(), 512, cudaMemcpyHostToDevice));
                TRUSS_CUDA(cudaMemcpy(dsg, &L.hsvh[0][(size_t) e_star * F], 256, cudaMemcpyHostToDevice));
                TRUSS_CUDA(cudaMemcpy(dsu, &L.hsvh[1][(size_t) e_star * F], 256, cudaMemcpyHostToDevice));
                TRUSS_CUDA(cudaMemcpy(dsd, &L.hsuh[2][(size_t) e_star * F], 256, cudaMemcpyHostToDevice));
                cb::probe_epi_kernel<<<1, 32>>>(dCg, dCu, dsg, dsu, dsd, dout);
                std::vector<half> ep(128);
                TRUSS_CUDA(cudaMemcpy(ep.data(), dout, 256, cudaMemcpyDeviceToHost));
                int mism = 0;
                for (int j = 0; j < 128; ++j) mism += __half_as_ushort(ep[j]) != __half_as_ushort(__float2half(refAd[j]));
                std::printf("CHECK_EPI device-epi vs host-ref row0 block0: %d/128 mismatches\n", mism);
                cudaFree(dCg); cudaFree(dCu); cudaFree(dsg); cudaFree(dsu); cudaFree(dsd); cudaFree(dout);
            }
            {   // device Cg/Cu vs fp64 Cg/Cu for e* rows
                float *dCgB, *dCuB;
                TRUSS_CUDA(cudaMalloc(&dCgB, (size_t) pairs * F * 4));
                TRUSS_CUDA(cudaMalloc(&dCuB, (size_t) pairs * F * 4));
                cb::gate_cg_probe<Shape><<<max_rb * (F / 128), cb::THREADS>>>(L.W, d_Agu, proj_stride, d_eoff, d_rboff, dCgB, dCuB);
                TRUSS_CUDA(cudaDeviceSynchronize());
                std::vector<float> dcg((size_t) R * F), dcu((size_t) R * F);
                TRUSS_CUDA(cudaMemcpy(dcg.data(), dCgB + (size_t) eoff_star * F, (size_t) R * F * 4, cudaMemcpyDeviceToHost));
                TRUSS_CUDA(cudaMemcpy(dcu.data(), dCuB + (size_t) eoff_star * F, (size_t) R * F * 4, cudaMemcpyDeviceToHost));
                double ng = 0, dg = 0, nu = 0, du = 0;
                for (size_t t = 0; t < dcg.size(); ++t) {
                    const double a = dcg[t] - Cg[t]; ng += a * a; dg += Cg[t] * Cg[t];
                    const double b = dcu[t] - Cu[t]; nu += b * b; du += Cu[t] * Cu[t];
                }
                {
                    int deoff = -1;
                    TRUSS_CUDA(cudaMemcpy(&deoff, d_eoff + e_star, 4, cudaMemcpyDeviceToHost));
                    int deoff1 = -1;
                    TRUSS_CUDA(cudaMemcpy(&deoff1, d_eoff + e_star + 1, 4, cudaMemcpyDeviceToHost));
                    std::printf("CHECK_EOFF host %d..%d device %d..%d (R=%d)\n", eoff_star, eoff_star + R, deoff, deoff1, R);
                }
                {   // host prep recompute for e* rows vs AgH copy
                    std::vector<int32_t> ptok(R);
                    TRUSS_CUDA(cudaMemcpy(ptok.data(), d_ptok + eoff_star, (size_t) R * 4, cudaMemcpyDeviceToHost));
                    int mism = 0, tot = 0;
                    for (int r = 0; r < R && mism < 5; ++r) {
                        const int tok = ptok[r];
                        for (int pp = 0; pp < 2; ++pp)
                            for (int hb = 0; hb < D / 128; ++hb) {
                                double v[128];
                                for (int c = 0; c < 128; ++c) {
                                    const double xv = (double) x[(size_t) tok * D + hb * 128 + c];
                                    const double sv = (double) __half2float(L.hsuh[pp][(size_t) e_star * D + hb * 128 + c]);
                                    v[c] = r16(r16(xv) * sv);
                                }
                                had128_host(v);
                                for (int c = 0; c < 128; ++c) {
                                    ++tot;
                                    mism += __half_as_ushort(AgH[pp][(size_t) r * D + hb * 128 + c]) !=
                                            __half_as_ushort(__float2half((float) r16(v[c])));
                                }
                            }
                    }
                    std::printf("CHECK_AGU host-prep vs AgH: %d/%d mismatches\n", mism, tot);
                }
                {   // permutation check within first 16-col block, row 0: sorted values + best matches
                    std::vector<float> sd(dcg.begin(), dcg.begin() + 16), sf(Cg.begin(), Cg.begin() + 16);
                    std::sort(sd.begin(), sd.end());
                    std::sort(sf.begin(), sf.end());
                    std::printf("CHECK_PERM sorted dev[0..3]=%.4g %.4g %.4g %.4g fp64[0..3]=%.4g %.4g %.4g %.4g\n",
                                sd[0], sd[1], sd[2], sd[3], sf[0], sf[1], sf[2], sf[3]);
                }
                {   // probe sanity: device epilogue on probe-Cg row0 vs arm-a row0
                    float *dCg2, *dCu2;
                    half *dsg2, *dsu2, *dsd2, *dout2;
                    TRUSS_CUDA(cudaMalloc(&dCg2, 128 * 4));
                    TRUSS_CUDA(cudaMalloc(&dCu2, 128 * 4));
                    TRUSS_CUDA(cudaMalloc(&dsg2, 128 * 2));
                    TRUSS_CUDA(cudaMalloc(&dsu2, 128 * 2));
                    TRUSS_CUDA(cudaMalloc(&dsd2, 128 * 2));
                    TRUSS_CUDA(cudaMalloc(&dout2, 128 * 2));
                    TRUSS_CUDA(cudaMemcpy(dCg2, dcg.data(), 512, cudaMemcpyHostToDevice));
                    TRUSS_CUDA(cudaMemcpy(dCu2, dcu.data(), 512, cudaMemcpyHostToDevice));
                    TRUSS_CUDA(cudaMemcpy(dsg2, &L.hsvh[0][(size_t) e_star * F], 256, cudaMemcpyHostToDevice));
                    TRUSS_CUDA(cudaMemcpy(dsu2, &L.hsvh[1][(size_t) e_star * F], 256, cudaMemcpyHostToDevice));
                    TRUSS_CUDA(cudaMemcpy(dsd2, &L.hsuh[2][(size_t) e_star * F], 256, cudaMemcpyHostToDevice));
                    cb::probe_epi_kernel<<<1, 32>>>(dCg2, dCu2, dsg2, dsu2, dsd2, dout2);
                    std::vector<half> ep2(128);
                    TRUSS_CUDA(cudaMemcpy(ep2.data(), dout2, 256, cudaMemcpyDeviceToHost));
                    auto a0b = rows_of(d_Ad[0], F);
                    int mism2 = 0;
                    for (int j = 0; j < 128; ++j) mism2 += __half_as_ushort(ep2[j]) != __half_as_ushort(__float2half(a0b[j]));
                    std::printf("CHECK_CGPROBE epi(devCg) vs armA row0: %d/128 mismatches\n", mism2);
                    cudaFree(dCg2); cudaFree(dCu2); cudaFree(dsg2); cudaFree(dsu2); cudaFree(dsd2); cudaFree(dout2);
                }
                std::printf("CHECK_CG device vs fp64: gate rel %.3e up rel %.3e | devCg[0..3]=%.6g %.6g %.6g %.6g\n",
                            std::sqrt(ng / dg), std::sqrt(nu / du), dcg[0], dcg[1], dcg[2], dcg[3]);
                cudaFree(dCgB); cudaFree(dCuB);
            }
                std::printf("\nCHECK_REF AgH0[0..3]=%.6g %.6g %.6g %.6g Wd0[0..3]=%.6g %.6g %.6g %.6g svh0=%.6g suh=%.6g\n",
                            (double) __half2float(AgH[0][0]), (double) __half2float(AgH[0][1]), (double) __half2float(AgH[0][2]), (double) __half2float(AgH[0][3]),
                            (double) __half2float(Wd[0][0]), (double) __half2float(Wd[0][1]), (double) __half2float(Wd[0][2]), (double) __half2float(Wd[0][3]),
                            (double) __half2float(L.hsvh[0][(size_t) e_star * F]), (double) __half2float(L.hsuh[2][(size_t) e_star * F]));
            }
            std::printf("gate_up e*=%d R=%d: a vs fp64 rel %.3e maxabs %.3e | c vs fp64 rel %.3e maxabs %.3e nonfinite %ld | c vs a rel %.3e\n",
                        e_star, R, sa.rel, sa.maxabs, sc.rel, sc.maxabs, sc.nonfinite, sca.rel);
            {
                auto se = relstat(rows_of(d_Ad_e, F), std::vector<double>(refAd.begin(), refAd.end()));
                auto sea = relstat_f(rows_of(d_Ad_e, F), rows_of(d_Ad[0], F));
                std::vector<unsigned char> ha((size_t) pairs * F * 2), hb(ha.size());
                TRUSS_CUDA(cudaMemcpy(ha.data(), d_Ad[0], ha.size(), cudaMemcpyDeviceToHost));
                TRUSS_CUDA(cudaMemcpy(hb.data(), d_Ad_e, hb.size(), cudaMemcpyDeviceToHost));
                size_t diff = 0;
                for (size_t i = 0; i < ha.size(); ++i) diff += ha[i] != hb[i];
                std::printf("gate_up arm e: vs fp64 rel %.3e maxabs %.3e nonfinite %ld | vs a rel %.3e | bitwise %zu/%zu bytes differ (%s)\n",
                            se.rel, se.maxabs, se.nonfinite, sea.rel, diff, ha.size(), diff == 0 ? "BIT-IDENTICAL" : "DIFFER");
            }
        }
        // down fp64 (input: refAd rounded values)
        std::vector<double> Cdref((size_t) R * D);
        for (int r = 0; r < R; ++r)
            for (int o = 0; o < D; ++o) {
                double s = 0;
                for (int kb = 0; kb < F; kb += 64) {
                    double b = 0;
                    for (int k = kb; k < kb + 64; ++k)
                        b += (double) refAd[(size_t) r * F + k] * (double) __half2float(Wd[2][(size_t) o * F + k]);
                    blockmax_dn = std::max(blockmax_dn, std::fabs(b));
                    s += b;
                }
                Cdref[(size_t) r * D + o] = s;
            }
        std::vector<float> refCd((size_t) R * D);
        for (int r = 0; r < R; ++r) {
            for (int cb0 = 0; cb0 < D; cb0 += 128) {
                double v[128];
                for (int j = 0; j < 128; ++j) v[j] = Cdref[(size_t) r * D + cb0 + j];
                had128_host(v);
                for (int j = 0; j < 128; ++j) {
                    const int o = cb0 + j;
                    refCd[(size_t) r * D + o] = (float) r16((double) pw_rows[r] * v[j] * (double) __half2float(L.hsvh[2][(size_t) e_star * D + o]));
                }
            }
        }
        std::printf("fp64 block-partial maxabs: gate_up %.1f, down %.1f (f16 max 65504)\n", blockmax_gu, blockmax_dn);
        {   // frag<->dense consistency for e* (validates dense addressing against Dec frags under the mapping)
            int mism = 0, tot = 0;
            for (int p = 0; p < 3; ++p) {
                const int in = p == 2 ? F : D;
                std::vector<FragB> fr((size_t) ntiles_p[p] * 64);
                TRUSS_CUDA(cudaMemcpy(fr.data(), Dec[p] + (size_t) e_star * ntiles_p[p] * 64, fr.size() * sizeof(FragB), cudaMemcpyDeviceToHost));
                for (int tt = 0; tt < ntiles_p[p]; ++tt) {
                    const int nt_out = tt % ((p == 2 ? D : F) / 16), nk = tt / ((p == 2 ? D : F) / 16);
                    for (int lane = 0; lane < 32; ++lane) {
                        const int g = lane >> 2, t = lane & 3;
                        auto chk = [&](int m, int k, half2 v) {
                            ++tot;
                            const half dv = Wd[p][(size_t) (nt_out * 16 + m) * in + nk * 16 + k];
                            const half dv2 = Wd[p][(size_t) (nt_out * 16 + m) * in + nk * 16 + k + 1];
                            mism += (__half_as_ushort(dv) != __half_as_ushort(__low2half(v))) ||
                                    (__half_as_ushort(dv2) != __half_as_ushort(__high2half(v)));
                        };
                        chk(g, 2 * t, fr[(size_t) tt * 64 + lane].v[0]);
                        chk(g, 2 * t + 8, fr[(size_t) tt * 64 + lane].v[1]);
                        chk(g + 8, 2 * t, fr[(size_t) tt * 64 + 32 + lane].v[0]);
                        chk(g + 8, 2 * t + 8, fr[(size_t) tt * 64 + 32 + lane].v[1]);
                    }
                }
            }
            std::printf("frag<->dense consistency e*=%d: %d/%d mismatches\n", e_star, mism, tot);
        }
        {
            double mx = 0, ss = 0;
            for (float v : refAd) { mx = std::max(mx, (double) std::fabs(v)); ss += (double) v * v; }
            double mxw = 0;
            for (auto & w : Wd[0]) mxw = std::max(mxw, (double) std::fabs(__half2float(w)));
            std::printf("refAd maxabs %.3e rms %.3e | Wd[gate] maxabs %.3f\n", mx, std::sqrt(ss / refAd.size()), mxw);
        }
        // down c accuracy on the ref input: embed refAd rows into a copy of d_Ad[0], run mode 2 (and 0 sanity)
        {
            half *d_Adref;
            TRUSS_CUDA(cudaMalloc(&d_Adref, (size_t) pairs * F * 2));
            TRUSS_CUDA(cudaMemcpy(d_Adref, d_Ad[0], (size_t) pairs * F * 2, cudaMemcpyDeviceToDevice));
            std::vector<half> bref(refAd.size());
            for (size_t i = 0; i < refAd.size(); ++i) bref[i] = __float2half(refAd[i]);
            TRUSS_CUDA(cudaMemcpy(d_Adref + (size_t) eoff_star * F, bref.data(), bref.size() * 2, cudaMemcpyHostToDevice));
            half *d_Cdref;
            TRUSS_CUDA(cudaMalloc(&d_Cdref, (size_t) pairs * D * 2));
            run_down(2, d_Adref, d_Cdref);
            run_down(0, d_Adref, d_Cd[0]);   // overwrite mode-0 Cd buffer with ref-input run for the sanity compare
            TRUSS_CUDA(cudaDeviceSynchronize());
            auto refd = std::vector<double>(refCd.begin(), refCd.end());
            auto sa = relstat(rows_of(d_Cd[0], D), refd);
            auto sc = relstat(rows_of(d_Cdref, D), refd);
            auto sca = relstat_f(rows_of(d_Cd[2], D), rows_of(d_Cd[0], D));
            std::printf("down e*=%d: a(ref-in) vs fp64 rel %.3e maxabs %.3e | c(ref-in) vs fp64 rel %.3e maxabs %.3e nonfinite %ld | c vs a (bench-in) rel %.3e\n",
                        e_star, sa.rel, sa.maxabs, sc.rel, sc.maxabs, sc.nonfinite, sca.rel);
            {
                cb::e::down_e<Shape><<<n128s * (D / 256), cb::e::THR, cb::e::D_SMEM>>>(L.W, d_Adref, d_eoff, d_rb128s, d_pw, d_Cd_e);
                TRUSS_CUDA(cudaDeviceSynchronize());
                auto see = relstat(rows_of(d_Cd_e, D), refd);
                auto sea2 = relstat_f(rows_of(d_Cd_e, D), rows_of(d_Cd[0], D));
                std::printf("down arm e (ref-in): vs fp64 rel %.3e maxabs %.3e nonfinite %ld | vs a(ref-in) rel %.3e\n",
                            see.rel, see.maxabs, see.nonfinite, sea2.rel);
            }
            cudaFree(d_Adref);
            cudaFree(d_Cdref);
        }
        // A_gu stats for context
        {
            double mx = 0, ss = 0;
            long n = 0;
            for (int p = 0; p < 2; ++p)
                for (half h : AgH[p]) {
                    const double v = __half2float(h);
                    mx = std::max(mx, std::fabs(v));
                    ss += v * v;
                    ++n;
                }
            std::printf("A_gu (e* rows) maxabs %.3f rms %.3f\n", mx, std::sqrt(ss / n));
        }
        for (void * q : { (void *) d_x, (void *) d_wts, (void *) d_ids, (void *) d_chunk_cnt, (void *) d_rank, (void *) d_eoff,
                         (void *) d_rboff, (void *) d_ptok, (void *) d_pw, (void *) d_ppos, (void *) d_Agu })
            cudaFree(q);
        for (int m = 0; m < 4; ++m) cudaFree(d_Ad[m]), cudaFree(d_Cd[m]);
        cudaFree(d_rb128s); cudaFree(d_Ad_e); cudaFree(d_Cd_e);
        for (int p = 0; p < 3; ++p) cudaFree(Dec[p]);
        cudaFree(flushbuf);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}

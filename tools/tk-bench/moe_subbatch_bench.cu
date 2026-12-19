// X3.2 S6-diag (b): our moe::prefill (prep+gate_up+down+combine) at REAL routing counts (captured
// with tk-profile from a 4054-token prompt, data/kl_fast/route_counts_4054.f32) — 1 launch vs
// engine-style sub-batches of 1024 tokens (moe_rows = PREFILL_PIECE cap, stage.cu:114).
// usage: moe_subbatch_bench [counts.txt] [layer] [reps]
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

struct RandomLayer {
    moe::Weights W;
    std::vector<void *> bufs;
    explicit RandomLayer(std::mt19937 & rng, int n_expert)
    {
        W.n_expert = n_expert;
        std::uniform_real_distribution<float> mag(0.25f, 1.0f);
        for (int p = 0; p < 3; ++p) {
            const int in = p == 2 ? Shape::D_FF : Shape::D_MODEL, out = p == 2 ? Shape::D_MODEL : Shape::D_FF;
            const int64_t ntiles = (in / 16) * (out / 16);
            std::vector<int32_t> meta(2 * n_expert);
            int64_t words = 0;
            for (int e = 0; e < n_expert; ++e) {
                meta[2 * e] = 4;
                meta[2 * e + 1] = (int32_t) words;
                words += formats::k_tile_u16(4) * ntiles;
            }
            std::vector<uint16_t> tw((size_t) words);
            for (auto & w : tw) w = (uint16_t) (rng() & 0xffff);
            std::vector<half> suh((size_t) n_expert * in), svh((size_t) n_expert * out);
            for (auto & h : suh) h = __float2half(((rng() & 1) ? 0.05f : -0.05f) * mag(rng));
            for (auto & h : svh) h = __float2half(((rng() & 1) ? 0.05f : -0.05f) * mag(rng));
            auto * a = upload(tw);
            auto * b = upload(meta);
            auto * c = upload(suh);
            auto * d = upload(svh);
            bufs.insert(bufs.end(), { a, b, c, d });
            W.proj[p] = { a, b, c, d };
        }
    }
    ~RandomLayer() { for (void * b : bufs) cudaFree(b); }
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
    // repair tokens with a repeated expert by swapping with a later item (counts preserved)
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

long row_blocks(const std::vector<int32_t> & ids, int T, int E, int piece)
{
    long rb = 0;
    for (int r0 = 0; r0 < T; r0 += piece) {
        const int r1 = std::min(T, r0 + piece);
        std::vector<int> c(E, 0);
        for (int t = r0; t < r1; ++t)
            for (int s = 0; s < 8; ++s) c[ids[t * 8 + s]]++;
        for (int e = 0; e < E; ++e) rb += (c[e] + 63) / 64;
    }
    return rb;
}

// ---- verbatim copies from kernels/moe/moe_prefill.cu (bench-local, gb::) ----
namespace gb {
using moe::Weights;
using moe::ProjView;
using moe::swiglu;
constexpr int THREADS = 128, WARPS = 4;
constexpr int BM = 64;
constexpr int KC = 64;
constexpr int AS = KC + 8;
constexpr int WNT = 4;
constexpr int RG = 8;
constexpr int ROUTE_CHUNK = 2048;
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

template <class Codec, int KCV = 64, bool SMEM = false>
__device__ __forceinline__ void mma_chunk(const half * __restrict__ As, int n_rg, const uint32_t * __restrict__ B32,
                                          const uint32_t * __restrict__ sWptr, int kc, int nt0, int ntiles,
                                          float (&acc)[WNT][RG][4])
{
    constexpr int LOADS = WNT / Codec::TILES_PER_VEC;
    constexpr int KS = KCV / 16;
    constexpr int AS_ = KCV + 8;   // staging stride (AS for KCV=64)
    static_assert(WNT % Codec::TILES_PER_VEC == 0, "tiles per warp must fill whole loads");
    const int lane = threadIdx.x % 32;
    const Codec codec(lane);
    const bool lane_loads = codec.loads(lane);
    // all words of the chunk first: KS slices x LOADS in flight
    using Word = typename Codec::Word;
    Word w[KS][LOADS];
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
        for (int l = 0; l < LOADS; ++l) {
            Word word{};
            if (lane_loads) {
                if constexpr (SMEM) {
                    const uint32_t * b = sWptr + ((size_t) (ks * WNT + l * Codec::TILES_PER_VEC)) * Codec::TILE_WORDS +
                                         lane * Codec::LANE_WORDS;
                    word = *reinterpret_cast<const Word *>(b);
                } else {
                    const uint32_t * b = B32 + ((size_t) (kc * KS + ks) * ntiles + nt0) * Codec::TILE_WORDS +
                                         lane * Codec::LANE_WORDS;
                    word = codec_ldg<Codec>(b + l * Codec::VEC_WORDS);
                }
            }
            w[ks][l] = word;
        }
    }
    const int r = lane >> 2, q2 = 2 * (lane & 3);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
        FragB f0[WNT], f1[WNT];
#pragma unroll
        for (int t = 0; t < WNT; ++t) codec.tile(w[ks][t / Codec::TILES_PER_VEC], t % Codec::TILES_PER_VEC, f0[t], f1[t]);
#pragma unroll
        for (int g = 0; g < RG; ++g) {
            if (g >= n_rg) break;
            const half * a = As + (g * 8 + r) * AS_ + ks * 16 + q2;
            const half2 lo = *(const half2 *) a, hi = *(const half2 *) (a + 8);
#pragma unroll
            for (int t = 0; t < WNT; ++t) mma_w_f32(f0[t], f1[t], lo, hi, acc[t][g]);
        }
    }
}

__device__ __forceinline__ void mma_chunk_k(int K, const half * As, int n_rg, const uint32_t * B32, int kc, int nt0,
                                            int ntiles, float (&acc)[WNT][RG][4])
{
    switch (K) {
        case 1: mma_chunk<Mul1<1>>(As, n_rg, B32, nullptr, kc, nt0, ntiles, acc); break;
        case 2: mma_chunk<Mul1<2>>(As, n_rg, B32, nullptr, kc, nt0, ntiles, acc); break;
        case 3: mma_chunk<Mul1<3>>(As, n_rg, B32, nullptr, kc, nt0, ntiles, acc); break;
        case 4: mma_chunk<Mul1<4>>(As, n_rg, B32, nullptr, kc, nt0, ntiles, acc); break;
        case 5: mma_chunk<Mul1Wide<5>>(As, n_rg, B32, nullptr, kc, nt0, ntiles, acc); break;
        case 6: mma_chunk<Mul1Wide<6>>(As, n_rg, B32, nullptr, kc, nt0, ntiles, acc); break;
        case 7: mma_chunk<Mul1Wide<7>>(As, n_rg, B32, nullptr, kc, nt0, ntiles, acc); break;
        case 8: mma_chunk<Mul1Wide<8>>(As, n_rg, B32, nullptr, kc, nt0, ntiles, acc); break;
        case 25: mma_chunk<Mul1Frac<2>>(As, n_rg, B32, nullptr, kc, nt0, ntiles, acc); break;
        case 35: mma_chunk<Mul1Frac<3>>(As, n_rg, B32, nullptr, kc, nt0, ntiles, acc); break;
        default: break;   // unsupported rate: the pack loader rejects it before a kernel runs
    }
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

template <class Shape>
__global__ __launch_bounds__(THREADS) void gate_up_kernel(Weights W, const half * __restrict__ A_gu,
                                                          size_t proj_stride, const int * __restrict__ e_off,
                                                          const int * __restrict__ rb_off, half * __restrict__ A_d)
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
        mma_chunk_k(K, As + (kc & 1) * STAGE + proj * BM * AS, n_rg, B32, kc, cb * 8 + colh * 4, F / 16, acc);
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

template <class Shape>
__global__ __launch_bounds__(THREADS) void down_kernel(Weights W, const half * __restrict__ A_d,
                                                       const int * __restrict__ e_off, const int * __restrict__ rb_off,
                                                       const float * __restrict__ pair_w, half * __restrict__ C_d)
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
        mma_chunk_k(K, As + (kc & 1) * STAGE, n_rg, B32, kc, cb * (BN / 16) + colq * WNT, D / 16, acc);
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

template <class Shape>
__global__ void combine_kernel(const half * __restrict__ C_d, const int * __restrict__ pair_pos, int n_tokens,
                               float * __restrict__ out)
{
    constexpr int D = Shape::D_MODEL, TOPK = Shape::TOPK;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_tokens * (D / 4)) return;
    const int t = i / (D / 4), c = (i % (D / 4)) * 4;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int s = 0; s < TOPK; ++s) {
        const int q = pair_pos[t * TOPK + s];
        if (q < 0) continue;   // skipped pair
        const float4 v = h4_to_f4(*(const uint2 *) (C_d + (size_t) q * D + c));
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    *(float4 *) (out + (size_t) t * D + c) = acc;
}


// gate_up with prep fused into staging: gathers x[pair_tok] rows, applies suh + had4x32 in registers,
// stores fp16 into the same As layout as prep+gate_up (bit-identical), KC=128 staging chunks.
template <class Shape>
__global__ void __launch_bounds__(THREADS) gate_up_gather_kernel(Weights W, const float * __restrict__ x,
                                                                 const int * __restrict__ pair_tok,
                                                                 const int * __restrict__ e_off,
                                                                 const int * __restrict__ rb_off, half * __restrict__ A_d)
{
    constexpr int D = Shape::D_MODEL, F = Shape::D_FF, CB = F / 128, CS = 128 + 4;
    constexpr int KC2 = 128, AS2 = KC2 + 8;
    constexpr int STAGE2 = 2 * BM * AS2;   // halfs: [proj][64 rows][AS2]
    extern __shared__ __align__(16) char smem[];
    half * As = (half *) smem;     // [buffer][proj][64 rows][AS2]
    float * Cs = (float *) smem;   // epilogue: [proj][32 rows][CS]

    ItemRows it;
    const int cb = blockIdx.x % CB;
    if (!item_rows(blockIdx.x / CB, W.n_expert, e_off, rb_off, it)) return;
    const int wid = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int proj = wid >> 1, colh = wid & 1;
    const int K = W.proj[0].meta[2 * it.e];
    (void) K;
    const ProjView & Pg = W.proj[0];
    const ProjView & Pu = W.proj[1];
    const uint32_t * B32g = (const uint32_t *) (Pg.trellis + ((int64_t) Pg.meta[2 * it.e + 1] << Pg.shift));
    const uint32_t * B32u = (const uint32_t *) (Pu.trellis + ((int64_t) Pu.meta[2 * it.e + 1] << Pu.shift));
    const int n_rg = (it.rows + 7) / 8;

    auto issue_gather = [&](int kc) {
        half * b = As + (kc & 1) * STAGE2;
        // software-pipelined: issue next iteration's loads before this iteration's shuffle/store
        float4 v{};
        uint2 sc{};
        auto load_it = [&](int idx, float4 & vv, uint2 & ss) {
            const int p = idx / (BM * 32), row = (idx / 32) % BM, col4 = lane;   // idx%32 == lane (step = THREADS)
            const int tok = row < it.rows ? pair_tok[it.pair0 + row] : 0;
            vv = row < it.rows ? *(const float4 *) (x + (size_t) tok * D + kc * KC2 + col4 * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
            ss = *(const uint2 *) (W.proj[p].suh + (size_t) it.e * D + kc * KC2 + col4 * 4);
        };
        if (threadIdx.x < 2 * BM * 32) load_it(threadIdx.x, v, sc);
        for (int idx = threadIdx.x; idx < 2 * BM * 32; idx += THREADS) {
            float4 nv{};
            uint2 ns{};
            if (idx + THREADS < 2 * BM * 32) load_it(idx + THREADS, nv, ns);
            const int p = idx / (BM * 32), row = (idx / 32) % BM, col4 = lane;
            const half2 p01 = __hmul2(__floats2half2_rn(v.x, v.y), *(const half2 *) &sc.x);
            const half2 p23 = __hmul2(__floats2half2_rn(v.z, v.w), *(const half2 *) &sc.y);
            float h0 = __low2float(p01), h1 = __high2float(p01), h2 = __low2float(p23), h3 = __high2float(p23);
            had4x32(h0, h1, h2, h3, lane);
            half2 * o = (half2 *) (b + p * BM * AS2 + row * AS2 + col4 * 4);
            o[0] = __floats2half2_rn(h0, h1);
            o[1] = __floats2half2_rn(h2, h3);
            v = nv;
            sc = ns;
        }
    };
    float acc[WNT][RG][4] = {};
    constexpr int NK2 = D / KC2;
    issue_gather(0);
    for (int kc = 0; kc < NK2; ++kc) {
        __syncthreads();
        if (kc + 1 < NK2) issue_gather(kc + 1);
        const uint32_t * B32 = proj ? B32u : B32g;
        mma_chunk<Mul1<4>, KC2>(As + (kc & 1) * STAGE2 + proj * BM * AS2, n_rg, B32, nullptr, kc, cb * 8 + colh * 4, F / 16, acc);
    }

    // mid epilogue, one row half at a time through shared memory (verbatim from gate_up_kernel)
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


__device__ __forceinline__ bool item_rows_g(int rb, int e_lo, int e_hi, const int * __restrict__ e_off,
                                            const int * __restrict__ rb_off, ItemRows & it)
{
    if (rb >= rb_off[e_hi] - rb_off[e_lo]) return false;
    const int target = rb_off[e_lo] + rb;
    int lo = e_lo, hi = e_hi - 1;
    while (lo < hi) { const int mid = (lo + hi + 1) / 2; if (rb_off[mid] <= target) lo = mid; else hi = mid - 1; }
    it.e = lo;
    it.row0 = (target - rb_off[lo]) * BM;
    it.rows = min(BM, e_off[lo + 1] - e_off[lo] - it.row0);
    it.pair0 = e_off[lo] + it.row0;
    return true;
}


// prep over a group's pairs only (task = (pair, 128-block)); expert found by e_off search.
template <class Shape>
__global__ void __launch_bounds__(THREADS) prep_g2_kernel(Weights W, const float * __restrict__ x,
                                                          const int * __restrict__ pair_tok,
                                                          const int * __restrict__ e_off, int pair0, int pairs_g,
                                                          half * __restrict__ A_gu, size_t proj_stride)
{
    constexpr int D = Shape::D_MODEL, HB = D / 128;
    const int lane = threadIdx.x % 32;
    const int task = blockIdx.x * WARPS + threadIdx.x / 32;
    if (task >= pairs_g * HB) return;
    const int pair = task / HB, hb = task % HB;
    const int gp = pair0 + pair;
    const int t = pair_tok[gp];
    int e = 0;
    {
        int lo = 0, hi = W.n_expert - 1;
        while (lo < hi) { const int mid = (lo + hi + 1) / 2; if (e_off[mid] <= gp) lo = mid; else hi = mid - 1; }
        e = lo;
    }
    const int c0 = hb * 128 + lane * 4;
    const float4 v = *(const float4 *) (x + (size_t) t * D + c0);
    for (int p = 0; p < 2; ++p) {
        const uint2 sc = *(const uint2 *) (W.proj[p].suh + (size_t) e * D + c0);
        const half2 p01 = __hmul2(__floats2half2_rn(v.x, v.y), *(const half2 *) &sc.x);
        const half2 p23 = __hmul2(__floats2half2_rn(v.z, v.w), *(const half2 *) &sc.y);
        float h0 = __low2float(p01), h1 = __high2float(p01), h2 = __low2float(p23), h3 = __high2float(p23);
        had4x32(h0, h1, h2, h3, lane);
        half2 * o = (half2 *) (A_gu + p * proj_stride + (size_t) pair * D + c0);
        o[0] = __floats2half2_rn(h0, h1);
        o[1] = __floats2half2_rn(h2, h3);
    }
}

template <class Shape>
__global__ __launch_bounds__(THREADS) void prep_g_kernel(Weights W, const float * __restrict__ x,
                                                       const int * __restrict__ ids, const int * __restrict__ pair_pos,
                                                       int n_tokens, half * __restrict__ A_gu, size_t proj_stride, int e_lo, int e_hi, int pair_base)
{
    constexpr int D = Shape::D_MODEL, TOPK = Shape::TOPK, HB = D / 128;
    const int lane = threadIdx.x % 32;
    const int task = blockIdx.x * WARPS + threadIdx.x / 32;
    if (task >= n_tokens * HB * TOPK) return;
    const int t = task / (HB * TOPK), hb = (task / TOPK) % HB, s = task % TOPK;
    const int c0 = hb * 128 + lane * 4, e = ids[t * TOPK + s], dst = pair_pos[t * TOPK + s];
    if (e < 0 || e < e_lo || e >= e_hi) return;
    const float4 v = *(const float4 *) (x + (size_t) t * D + c0);
    const half2 x01 = __floats2half2_rn(v.x, v.y), x23 = __floats2half2_rn(v.z, v.w);
    for (int p = 0; p < 2; ++p) {
        // fp16 pre-scale by suh, fp32 Hadamard, fp16 (as moe_window's H step and the reference)
        const uint2 sc = *(const uint2 *) (W.proj[p].suh + (size_t) e * D + c0);
        const half2 p01 = __hmul2(x01, *(const half2 *) &sc.x), p23 = __hmul2(x23, *(const half2 *) &sc.y);
        float h0 = __low2float(p01), h1 = __high2float(p01), h2 = __low2float(p23), h3 = __high2float(p23);
        had4x32(h0, h1, h2, h3, lane);
        half2 * o = (half2 *) (A_gu + p * proj_stride + (size_t) (dst - pair_base) * D + c0);
        o[0] = __floats2half2_rn(h0, h1);
        o[1] = __floats2half2_rn(h2, h3);
    }
}
template <class Shape>
__global__ __launch_bounds__(THREADS) void gate_up_g_kernel(Weights W, const half * __restrict__ A_gu,
                                                          size_t proj_stride, const int * __restrict__ e_off,
                                                          const int * __restrict__ rb_off, half * __restrict__ A_d, int e_lo, int e_hi, int pair_base)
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
    if (!item_rows_g(blockIdx.x / CB, e_lo, e_hi, e_off, rb_off, it)) return;
    const int wid = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int proj = wid >> 1, colh = wid & 1;
    const ProjView & P = proj ? W.proj[1] : W.proj[0];   // not W.proj[proj]: a runtime index puts W in local memory
    const int K = P.meta[2 * it.e];
    const uint32_t * B32 = (const uint32_t *) (P.trellis + ((int64_t) P.meta[2 * it.e + 1] << P.shift));
    const int n_rg = (it.rows + 7) / 8;

    const half * src = A_gu + (size_t) (it.pair0 - pair_base) * D;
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
        mma_chunk_k(K, As + (kc & 1) * STAGE + proj * BM * AS, n_rg, B32, kc, cb * 8 + colh * 4, F / 16, acc);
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
            half2 * o = (half2 *) (A_d + (size_t) (it.pair0 - pair_base + row) * F + fc);
            o[0] = __floats2half2_rn(h0, h1);
            o[1] = __floats2half2_rn(h2, h3);
        }
        __syncthreads();
    }
}
template <class Shape>
__global__ __launch_bounds__(THREADS) void down_g_kernel(Weights W, const half * __restrict__ A_d,
                                                       const int * __restrict__ e_off, const int * __restrict__ rb_off,
                                                       const float * __restrict__ pair_w, half * __restrict__ C_d, int e_lo, int e_hi, int pair_base)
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
    if (!item_rows_g(blockIdx.x / CB, e_lo, e_hi, e_off, rb_off, it)) return;
    const int wid = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int colq = wid;
    const ProjView & P = W.proj[2];
    const int K = P.meta[2 * it.e];
    const uint32_t * B32 = (const uint32_t *) (P.trellis + ((int64_t) P.meta[2 * it.e + 1] << P.shift));
    const int n_rg = (it.rows + 7) / 8;

    const half * src = A_d + (size_t) (it.pair0 - pair_base) * F;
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
        mma_chunk_k(K, As + (kc & 1) * STAGE, n_rg, B32, kc, cb * (BN / 16) + colq * WNT, D / 16, acc);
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
            half2 * o = (half2 *) (C_d + (size_t) (it.pair0 - pair_base + row) * D + col);
            o[0] = __floats2half2_rn(w * v.x * f.x, w * v.y * f.y);
            o[1] = __floats2half2_rn(w * v.z * f.z, w * v.w * f.w);
        }
        __syncthreads();
    }
}

template <class Shape>
__global__ void combine_g_kernel(const half * __restrict__ C_d, const int * __restrict__ pair_pos,
                                 const int * __restrict__ ids, int n_tokens, float * __restrict__ out,
                                 int e_lo, int e_hi, int pair_base, int accumulate)
{
    constexpr int D = Shape::D_MODEL, TOPK = Shape::TOPK;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_tokens * (D / 4)) return;
    const int t = i / (D / 4), c = (i % (D / 4)) * 4;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int s = 0; s < TOPK; ++s) {
        const int e = ids[t * TOPK + s];
        if (e < e_lo || e >= e_hi) continue;
        const int q = pair_pos[t * TOPK + s];
        if (q < 0) continue;
        const float4 v = h4_to_f4(*(const uint2 *) (C_d + (size_t) (q - pair_base) * D + c));
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    float4 * o = reinterpret_cast<float4 *>(out + (size_t) t * D + c);
    if (accumulate) {
        const float4 cur = *o;
        *o = make_float4(cur.x + acc.x, cur.y + acc.y, cur.z + acc.z, cur.w + acc.w);
    } else {
        *o = acc;
    }
}

template <class Shape>
__global__ __launch_bounds__(THREADS) void gate_up_g_kernel_p(Weights W, const half * __restrict__ A_gu,
                                                          size_t proj_stride, const int * __restrict__ e_off,
                                                          const int * __restrict__ rb_off, half * __restrict__ A_d, int e_lo, int e_hi, int pair_base, int total_tasks)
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
    for (int bid = blockIdx.x; bid < total_tasks; bid += gridDim.x) {
    const int cb = bid % CB;
    if (!item_rows_g(bid / CB, e_lo, e_hi, e_off, rb_off, it)) continue;
    const int wid = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int proj = wid >> 1, colh = wid & 1;
    const ProjView & P = proj ? W.proj[1] : W.proj[0];   // not W.proj[proj]: a runtime index puts W in local memory
    const int K = P.meta[2 * it.e];
    const uint32_t * B32 = (const uint32_t *) (P.trellis + ((int64_t) P.meta[2 * it.e + 1] << P.shift));
    const int n_rg = (it.rows + 7) / 8;

    const half * src = A_gu + (size_t) (it.pair0 - pair_base) * D;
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
        mma_chunk_k(K, As + (kc & 1) * STAGE + proj * BM * AS, n_rg, B32, kc, cb * 8 + colh * 4, F / 16, acc);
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
            half2 * o = (half2 *) (A_d + (size_t) (it.pair0 - pair_base + row) * F + fc);
            o[0] = __floats2half2_rn(h0, h1);
            o[1] = __floats2half2_rn(h2, h3);
        }
        __syncthreads();
    }
    }  // persistent bid loop
}

template <class Shape>
__global__ __launch_bounds__(THREADS) void down_g_kernel_p(Weights W, const half * __restrict__ A_d,
                                                       const int * __restrict__ e_off, const int * __restrict__ rb_off,
                                                       const float * __restrict__ pair_w, half * __restrict__ C_d, int e_lo, int e_hi, int pair_base, int total_tasks)
{
    constexpr int D = Shape::D_MODEL, F = Shape::D_FF, BN = 4 * WNT * 16, CB = D / BN, CS = BN + 4;
    static_assert(F % KC == 0 && D % BN == 0 && BN % 128 == 0, "k chunks; Hadamard blocks");
    constexpr int STAGE = BM * AS;
    constexpr int SMEM_A = 2 * STAGE * 2, SMEM_C = 32 * CS * 4;
    __shared__ __align__(16) char smem[SMEM_A > SMEM_C ? SMEM_A : SMEM_C];
    half * As = (half *) smem;     // [buffer][64 rows][AS]
    float * Cs = (float *) smem;   // epilogue: [32 rows][CS]

    ItemRows it;
    for (int bid = blockIdx.x; bid < total_tasks; bid += gridDim.x) {
    const int cb = bid % CB;
    if (!item_rows_g(bid / CB, e_lo, e_hi, e_off, rb_off, it)) continue;
    const int wid = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int colq = wid;
    const ProjView & P = W.proj[2];
    const int K = P.meta[2 * it.e];
    const uint32_t * B32 = (const uint32_t *) (P.trellis + ((int64_t) P.meta[2 * it.e + 1] << P.shift));
    const int n_rg = (it.rows + 7) / 8;

    const half * src = A_d + (size_t) (it.pair0 - pair_base) * F;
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
        mma_chunk_k(K, As + (kc & 1) * STAGE, n_rg, B32, kc, cb * (BN / 16) + colq * WNT, D / 16, acc);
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
            half2 * o = (half2 *) (C_d + (size_t) (it.pair0 - pair_base + row) * D + col);
            o[0] = __floats2half2_rn(w * v.x * f.x, w * v.y * f.y);
            o[1] = __floats2half2_rn(w * v.z * f.z, w * v.w * f.w);
        }
        __syncthreads();
    }
    }  // persistent bid loop
}

}  // namespace gb

double bench_arm(const moe::Weights & W, const float * d_x, const int * d_ids, const float * d_wts, int T, int piece,
                 int max_tokens, int reps)
{
    float * d_out;
    TRUSS_CUDA(cudaMalloc(&d_out, (size_t) T * Shape::D_MODEL * 4));
    void * ws;
    const size_t wb = moe::prefill_workspace_bytes<Shape>(max_tokens);
    TRUSS_CUDA(cudaMalloc(&ws, wb));
    auto run = [&] {
        for (int r0 = 0; r0 < T; r0 += piece) {
            const int rb = std::min(piece, T - r0);
            moe::prefill<Shape>(W, d_x + (size_t) r0 * Shape::D_MODEL, d_ids + (size_t) r0 * 8, d_wts + (size_t) r0 * 8, rb,
                                d_out + (size_t) r0 * Shape::D_MODEL, ws, max_tokens, nullptr);
        }
    };
    run();
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    TRUSS_CUDA(cudaDeviceSynchronize());
    TRUSS_CUDA(cudaEventRecord(a));
    for (int i = 0; i < reps; ++i) run();
    TRUSS_CUDA(cudaEventRecord(b));
    TRUSS_CUDA(cudaEventSynchronize(b));
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    cudaFree(d_out);
    cudaFree(ws);
    return ms * 1e3 / reps;
}

}  // namespace

int main(int argc, char ** argv)
{
    const char * counts_path = argc > 1 ? argv[1] : "route_counts_4054.f32";
    const int layer = argc > 2 ? std::atoi(argv[2]) : 20;
    const int reps = argc > 3 ? std::atoi(argv[3]) : 10;
    constexpr int D = Shape::D_MODEL, F = Shape::D_FF, E = 256;
    try {
        std::mt19937 rng(999);
        const RandomLayer L(rng, E);
        // load counts (40 layers x 256)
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
        std::vector<float> x((size_t) T * D), wts((size_t) T * 8);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::uniform_real_distribution<float> mag(0.25f, 1.0f);
        for (auto & v : x) v = nd(rng);
        for (int t = 0; t < T; ++t) {
            float sum = 0;
            for (int s = 0; s < 8; ++s) wts[t * 8 + s] = mag(rng), sum += wts[t * 8 + s];
            for (int s = 0; s < 8; ++s) wts[t * 8 + s] /= sum;
        }
        float * d_x = upload(x), * d_wts = upload(wts);
        const double flop = 2.0 * T * 8 * 3.0 * D * F;
        auto report = [&](const char * tag, const std::vector<int32_t> & ids, int piece, int max_tokens) {
            int * d_ids = upload(ids);
            const double us = bench_arm(L.W, d_x, d_ids, d_wts, T, piece, max_tokens, reps);
            const long rb = row_blocks(ids, T, E, piece);
            std::printf("%-28s %.1f us/layer  %.1f TFLOPS  rowblocks %ld\n", tag, us, flop / (us * 1e-6) / 1e12, rb);
            cudaFree(d_ids);
            return us;
        };
        std::printf("T=%d layer=%d counts: min %d max %d zeros %d\n", T, layer, *std::min_element(cnt.begin(), cnt.end()),
                    *std::max_element(cnt.begin(), cnt.end()), (int) std::count(cnt.begin(), cnt.end(), 0));
        auto ids_real = ids_from_counts(cnt, T, rng);
        const double us_1launch = report("real 1-launch (ws4096)", ids_real, T, 4096);
        report("real pieces of 1024", ids_real, 1024, 1024);
        // uniform control over 256 experts
        {
            std::vector<int32_t> ids_u((size_t) T * 8);
            for (int t = 0; t < T; ++t) {
                std::vector<int32_t> pick;
                while ((int) pick.size() < 8) {
                    const int32_t e = (int32_t) (rng() % E);
                    if (std::find(pick.begin(), pick.end(), e) == pick.end()) pick.push_back(e);
                }
                for (int s = 0; s < 8; ++s) ids_u[t * 8 + s] = pick[s];
            }
            report("uniform256 1-launch", ids_u, T, 4096);
            report("uniform256 pieces1024", ids_u, 1024, 1024);
        }

        // ---- S6.2b step 1: prep+gate_up (copies) vs gate_up_gather, bit-identical + timing ----
        {
            const int pairs = T * 8;
            const int chunks = (pairs + 1023) / 1024;   // route_plan_tf hist: ceil(pairs/1024) chunks
            int *d_chunk_cnt, *d_rank, *d_eoff, *d_rboff, *d_ptok, *d_ppos;
            float *d_pw;
            TRUSS_CUDA(cudaMalloc(&d_chunk_cnt, (size_t) chunks * E * 4));
            TRUSS_CUDA(cudaMalloc(&d_rank, (size_t) pairs * 4));
            TRUSS_CUDA(cudaMalloc(&d_eoff, (size_t) (E + 1) * 4));
            TRUSS_CUDA(cudaMalloc(&d_rboff, (size_t) (E + 1) * 4));
            TRUSS_CUDA(cudaMalloc(&d_ptok, (size_t) pairs * 4));
            TRUSS_CUDA(cudaMalloc(&d_pw, (size_t) pairs * 4));
            TRUSS_CUDA(cudaMalloc(&d_ppos, (size_t) pairs * 4));
            int *d_ids_r = upload(ids_real);
            moe::route_plan_tf(d_ids_r, d_wts, pairs, E, 8, d_chunk_cnt, d_rank, d_eoff, d_rboff, d_ptok, d_pw, d_ppos, nullptr);
            half *d_Agu, *d_Ad_b, *d_Ad_g, *d_Cd_b, *d_Cd_g;
            float *d_out_b, *d_out_g, *d_out_ref;
            TRUSS_CUDA(cudaMalloc(&d_Agu, (size_t) 2 * pairs * D * 2));
            TRUSS_CUDA(cudaMalloc(&d_Ad_b, (size_t) pairs * F * 2));
            TRUSS_CUDA(cudaMalloc(&d_Ad_g, (size_t) pairs * F * 2));
            TRUSS_CUDA(cudaMalloc(&d_Cd_b, (size_t) pairs * D * 2));
            TRUSS_CUDA(cudaMalloc(&d_Cd_g, (size_t) pairs * D * 2));
            TRUSS_CUDA(cudaMalloc(&d_out_b, (size_t) T * D * 4));
            TRUSS_CUDA(cudaMalloc(&d_out_g, (size_t) T * D * 4));
            TRUSS_CUDA(cudaMalloc(&d_out_ref, (size_t) T * D * 4));
            const size_t proj_stride = (size_t) pairs * D;
            const int max_rb = (pairs + 63) / 64 + E;
            const int prep_tasks = T * (D / 128) * 8;
            auto run_prep_gu = [&] {
                gb::prep_kernel<Shape><<<(prep_tasks + gb::WARPS - 1) / gb::WARPS, gb::THREADS>>>(L.W, d_x, d_ids_r, d_ppos, T, d_Agu, proj_stride);
                gb::gate_up_kernel<Shape><<<max_rb * (F / 128), gb::THREADS>>>(L.W, d_Agu, proj_stride, d_eoff, d_rboff, d_Ad_b);
            };
            const int GATHER_SMEM = 2 * (2 * 64 * 136) * 2;
            static const bool gattr = [] {
                TRUSS_CUDA(cudaFuncSetAttribute(gb::gate_up_gather_kernel<Shape>, cudaFuncAttributeMaxDynamicSharedMemorySize, 69632));
                return true;
            }();
            (void) gattr;
            auto run_gather = [&] {
                gb::gate_up_gather_kernel<Shape><<<max_rb * (F / 128), gb::THREADS, GATHER_SMEM>>>(L.W, d_x, d_ptok, d_eoff, d_rboff, d_Ad_g);
            };
            auto run_down_b = [&] {
                gb::down_kernel<Shape><<<max_rb * (D / (4 * gb::WNT * 16)), gb::THREADS>>>(L.W, d_Ad_b, d_eoff, d_rboff, d_pw, d_Cd_b);
                gb::combine_kernel<Shape><<<((T * (D / 4)) + 255) / 256, 256>>>(d_Cd_b, d_ppos, T, d_out_b);
            };
            auto run_down_g = [&] {
                gb::down_kernel<Shape><<<max_rb * (D / (4 * gb::WNT * 16)), gb::THREADS>>>(L.W, d_Ad_g, d_eoff, d_rboff, d_pw, d_Cd_g);
                gb::combine_kernel<Shape><<<((T * (D / 4)) + 255) / 256, 256>>>(d_Cd_g, d_ppos, T, d_out_g);
            };
            run_prep_gu();
            run_gather();
            run_down_b();
            run_down_g();
            void * ws_ref;
            TRUSS_CUDA(cudaMalloc(&ws_ref, moe::prefill_workspace_bytes<Shape>(T)));
            moe::prefill<Shape>(L.W, d_x, d_ids_r, d_wts, T, d_out_ref, ws_ref, T, nullptr);
            TRUSS_CUDA(cudaDeviceSynchronize());
            auto memcmp_dev = [&](const void * a, const void * b, size_t bytes, const char * tag) {
                std::vector<unsigned char> ha(bytes), hb(bytes);
                TRUSS_CUDA(cudaMemcpy(ha.data(), a, bytes, cudaMemcpyDeviceToHost));
                TRUSS_CUDA(cudaMemcpy(hb.data(), b, bytes, cudaMemcpyDeviceToHost));
                size_t diff = 0;
                for (size_t i = 0; i < bytes; ++i) diff += ha[i] != hb[i];
                std::printf("%s: %s (%zu/%zu bytes differ)\n", tag, diff == 0 ? "BIT-IDENTICAL" : "DIFFER", diff, bytes);
                return diff == 0;
            };
            const bool ad_ok = memcmp_dev(d_Ad_b, d_Ad_g, (size_t) pairs * F * 2, "A_d prep+gate_up vs gather");
            const bool out_ok = memcmp_dev(d_out_ref, d_out_g, (size_t) T * D * 4, "prefill vs gather chain out");
            const bool outb_ok = memcmp_dev(d_out_ref, d_out_b, (size_t) T * D * 4, "prefill vs prep-copy chain out");
            auto bench_us = [&](auto && fn, int iters) {
                fn();
                cudaEvent_t ea, eb;
                cudaEventCreate(&ea);
                cudaEventCreate(&eb);
                TRUSS_CUDA(cudaDeviceSynchronize());
                TRUSS_CUDA(cudaEventRecord(ea));
                for (int i = 0; i < iters; ++i) fn();
                TRUSS_CUDA(cudaEventRecord(eb));
                TRUSS_CUDA(cudaEventSynchronize(eb));
                float ms = 0;
                cudaEventElapsedTime(&ms, ea, eb);
                cudaEventDestroy(ea);
                cudaEventDestroy(eb);
                return ms * 1e3 / iters;
            };
            const double us_pg = bench_us(run_prep_gu, reps);
            const double us_g = bench_us(run_gather, reps);
            std::printf("prep+gate_up %.1f us/layer vs gate_up_gather %.1f us/layer (%.2fx) | A_d %s out %s\n", us_pg, us_g,
                        us_pg / us_g, ad_ok ? "identical" : "DIFFER", (out_ok && outb_ok) ? "identical" : "DIFFER");
            cudaFree(ws_ref);
            for (void * q : { (void *) d_chunk_cnt, (void *) d_rank, (void *) d_eoff, (void *) d_rboff, (void *) d_ptok,
                             (void *) d_pw, (void *) d_ppos, (void *) d_ids_r, (void *) d_Agu, (void *) d_Ad_b,
                             (void *) d_Ad_g, (void *) d_Cd_b, (void *) d_Cd_g, (void *) d_out_b, (void *) d_out_g,
                             (void *) d_out_ref })
                cudaFree(q);
        }

        // ---- S6.2c step 1: expert-group pieces vs 1 launch vs row pieces (real counts) ----
        {
            const int pairs = T * 8;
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
            int *d_ids_r = upload(ids_real);
            moe::route_plan_tf(d_ids_r, d_wts, pairs, E, 8, d_chunk_cnt, d_rank, d_eoff, d_rboff, d_ptok, d_pw, d_ppos, nullptr);
            // group cuts balanced by pair count (contiguous expert ranges)
            int cuts[5] = { 0, 0, 0, 0, E };
            {
                const int total = pairs;
                int acc = 0, gi = 1;
                for (int e = 0; e < E && gi < 4; ++e) {
                    acc += cnt[e];
                    if (acc >= total * gi / 4) cuts[gi++] = e + 1;
                }
                for (int g = gi; g < 4; ++g) cuts[g] = E;
            }
            int grp_pairs[4], grp_rb[4];
            for (int g = 0; g < 4; ++g) {
                grp_pairs[g] = 0;
                for (int e = cuts[g]; e < cuts[g + 1]; ++e) grp_pairs[g] += cnt[e];
                grp_rb[g] = 0;
                for (int e = cuts[g]; e < cuts[g + 1]; ++e) grp_rb[g] += (cnt[e] + 63) / 64;
            }
            const int max_grp_pairs = *std::max_element(grp_pairs, grp_pairs + 4);
            half *d_Agu_full, *d_Ad_ref, *d_Agu_g, *d_Ad_g2, *d_Cd_g;
            float *d_out_grp;
            TRUSS_CUDA(cudaMalloc(&d_Agu_full, (size_t) 2 * pairs * D * 2));
            TRUSS_CUDA(cudaMalloc(&d_Ad_ref, (size_t) pairs * F * 2));
            TRUSS_CUDA(cudaMalloc(&d_Agu_g, (size_t) 2 * max_grp_pairs * D * 2));
            TRUSS_CUDA(cudaMalloc(&d_Ad_g2, (size_t) max_grp_pairs * F * 2));
            TRUSS_CUDA(cudaMalloc(&d_Cd_g, (size_t) max_grp_pairs * D * 2));
            TRUSS_CUDA(cudaMalloc(&d_out_grp, (size_t) T * D * 4));
            const size_t proj_stride_full = (size_t) pairs * D;
            const int max_rb_full = (pairs + 63) / 64 + E;
            const int prep_tasks = T * (D / 128) * 8;
            // reference A_d via prep+gate_up copies (full)
            gb::prep_kernel<Shape><<<(prep_tasks + gb::WARPS - 1) / gb::WARPS, gb::THREADS>>>(L.W, d_x, d_ids_r, d_ppos, T, d_Agu_full, proj_stride_full);
            gb::gate_up_kernel<Shape><<<max_rb_full * (F / 128), gb::THREADS>>>(L.W, d_Agu_full, proj_stride_full, d_eoff, d_rboff, d_Ad_ref);
            TRUSS_CUDA(cudaDeviceSynchronize());
            // group chain (prep_g + gate_up_g + down_g + combine_g per group, in order)
            auto run_groups = [&] {
                for (int g = 0; g < 4; ++g) {
                    const int e_lo = cuts[g], e_hi = cuts[g + 1];
                    int pair_base = 0;
                    for (int e = 0; e < e_lo; ++e) pair_base += cnt[e];
                    const size_t proj_stride_g = (size_t) grp_pairs[g] * D;
                    gb::prep_g2_kernel<Shape><<<((grp_pairs[g] * (D / 128)) + gb::WARPS - 1) / gb::WARPS, gb::THREADS>>>(
                        L.W, d_x, d_ptok, d_eoff, pair_base, grp_pairs[g], d_Agu_g, proj_stride_g);
                    gb::gate_up_g_kernel<Shape><<<grp_rb[g] * (F / 128), gb::THREADS>>>(
                        L.W, d_Agu_g, proj_stride_g, d_eoff, d_rboff, d_Ad_g2, e_lo, e_hi, pair_base);
                    gb::down_g_kernel<Shape><<<grp_rb[g] * (D / (4 * gb::WNT * 16)), gb::THREADS>>>(
                        L.W, d_Ad_g2, d_eoff, d_rboff, d_pw, d_Cd_g, e_lo, e_hi, pair_base);
                    gb::combine_g_kernel<Shape><<<((T * (D / 4)) + 255) / 256, 256>>>(
                        d_Cd_g, d_ppos, d_ids_r, T, d_out_grp, e_lo, e_hi, pair_base, g > 0 ? 1 : 0);
                }
            };
            const double us_grp = [&] {
                run_groups();
                cudaEvent_t ea, eb;
                cudaEventCreate(&ea);
                cudaEventCreate(&eb);
                TRUSS_CUDA(cudaDeviceSynchronize());
                TRUSS_CUDA(cudaEventRecord(ea));
                for (int i = 0; i < reps; ++i) run_groups();
                TRUSS_CUDA(cudaEventRecord(eb));
                TRUSS_CUDA(cudaEventSynchronize(eb));
                float ms = 0;
                cudaEventElapsedTime(&ms, ea, eb);
                cudaEventDestroy(ea);
                cudaEventDestroy(eb);
                return ms * 1e3 / reps;
            }();
            run_groups();
            TRUSS_CUDA(cudaDeviceSynchronize());
            // A_d per-group bitwise vs reference slices
            bool ad_ok = true;
            {
                std::vector<half> ref_ad((size_t) pairs * F), grp_ad((size_t) max_grp_pairs * F);
                TRUSS_CUDA(cudaMemcpy(ref_ad.data(), d_Ad_ref, ref_ad.size() * 2, cudaMemcpyDeviceToHost));
                // NOTE: d_Ad_g2 holds only the LAST group's output; rerun per group into it for the compare
                for (int g = 0; g < 4; ++g) {
                    const int e_lo = cuts[g], e_hi = cuts[g + 1];
                    int pair_base = 0;
                    for (int e = 0; e < e_lo; ++e) pair_base += cnt[e];
                    const size_t proj_stride_g = (size_t) grp_pairs[g] * D;
                    gb::prep_g2_kernel<Shape><<<((grp_pairs[g] * (D / 128)) + gb::WARPS - 1) / gb::WARPS, gb::THREADS>>>(
                        L.W, d_x, d_ptok, d_eoff, pair_base, grp_pairs[g], d_Agu_g, proj_stride_g);
                    gb::gate_up_g_kernel<Shape><<<grp_rb[g] * (F / 128), gb::THREADS>>>(
                        L.W, d_Agu_g, proj_stride_g, d_eoff, d_rboff, d_Ad_g2, e_lo, e_hi, pair_base);
                    TRUSS_CUDA(cudaDeviceSynchronize());
                    TRUSS_CUDA(cudaMemcpy(grp_ad.data(), d_Ad_g2, (size_t) grp_pairs[g] * F * 2, cudaMemcpyDeviceToHost));
                    ad_ok &= std::memcmp(ref_ad.data() + (size_t) pair_base * F, grp_ad.data(), (size_t) grp_pairs[g] * F * 2) == 0;
                }
            }
            // final out rel vs 1-launch prefill (d_out_ref from gather arm is freed; recompute)
            float *d_out_ref2;
            TRUSS_CUDA(cudaMalloc(&d_out_ref2, (size_t) T * D * 4));
            void * ws2;
            TRUSS_CUDA(cudaMalloc(&ws2, moe::prefill_workspace_bytes<Shape>(T)));
            moe::prefill<Shape>(L.W, d_x, d_ids_r, d_wts, T, d_out_ref2, ws2, T, nullptr);
            cudaFree(ws2);
            std::vector<float> og((size_t) T * D), orr((size_t) T * D);
            TRUSS_CUDA(cudaMemcpy(og.data(), d_out_grp, og.size() * 4, cudaMemcpyDeviceToHost));
            TRUSS_CUDA(cudaMemcpy(orr.data(), d_out_ref2, orr.size() * 4, cudaMemcpyDeviceToHost));
            double num = 0, den = 0;
            for (size_t i = 0; i < og.size(); ++i) {
                const double d = (double) og[i] - orr[i];
                num += d * d;
                den += (double) orr[i] * orr[i];
            }
            std::printf("groups %d..%d..%d..%d pairs %d/%d/%d/%d | A_d %s | out rel-vs-prefill %.3e | groups %.1f us/layer (1-launch was %.1f)\n",
                        cuts[1], cuts[2], cuts[3], E, grp_pairs[0], grp_pairs[1], grp_pairs[2], grp_pairs[3],
                        ad_ok ? "BIT-IDENTICAL" : "DIFFER", std::sqrt(num / den), us_grp, us_1launch);
            cudaFree(d_out_ref2);
            for (void * q : { (void *) d_chunk_cnt, (void *) d_rank, (void *) d_eoff, (void *) d_rboff, (void *) d_ptok,
                             (void *) d_pw, (void *) d_ppos, (void *) d_Agu_full, (void *) d_Ad_ref, (void *) d_Agu_g,
                             (void *) d_Ad_g2, (void *) d_Cd_g, (void *) d_out_grp })
                cudaFree(q);
        }
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}

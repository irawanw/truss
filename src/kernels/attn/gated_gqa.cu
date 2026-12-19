#include "kernels/attn/gated_gqa.cuh"

#include "core/cuda_check.h"
#include "kernels/trellis/mma.cuh"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace truss::attn {

namespace {

constexpr int D = 128;           // head dim: 4 values per lane of a warp
constexpr int ROWS_W = 16;       // rows (query, head) of one warp: the m of one mma
constexpr int WARPS = 8;         // warps of a chunk CTA
constexpr int R = WARPS * ROWS_W;   // rows per chunk CTA
constexpr int BC = 64;           // cells per K / V tile of the chunk kernel
constexpr int THREADS = WARPS * 32;
constexpr int LD = D + 8;        // row stride of a staged K / V tile: ldmatrix rows on distinct banks
constexpr int EXACT_ROWS = 16;   // a row's bits do not depend on T up to here: a verify window equals plain decoding
constexpr int EXACT_SPLITS = 128;   // pieces of the longest view at those T
constexpr int MAX_PART_ROWS = 1024;   // splits x T bound above EXACT_ROWS
constexpr int SPLIT_ROWS = 32;   // chunks up to this many rows split their cells across CTAs
constexpr int PART = D + 2;      // a partial: max, sum, D outputs

// NEOX rope: pair i turns by pos * turn[i] half-turns, turn[i] = base^(-2i/D) / pi. The product and its reduction are
// fp64 (exact enough at any position), the sine and cosine fp32.
struct Rope { double turn[D / 2]; };

// ---- prepare: one warp per (row, head slot); slots [0, H) q, [H, H + HKV) k, [H + HKV, H + 2 HKV) v
__global__ void prepare_kernel(GatedGqaShape s, Rope rope, const float * __restrict__ q, const float * __restrict__ k,
                               const float * __restrict__ v, int pos0, int T, int cap, half * __restrict__ q16,
                               half * __restrict__ kc, half * __restrict__ vc)
{
    const int slots = s.H + 2 * s.HKV;
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x & 31;
    if (w >= T * slots) return;
    const int t = w / slots, j = w % slots, pos = pos0 + t;
    const size_t row = (size_t) (pos % cap) * s.HKV;
    const float * src;
    half * dst;
    const bool is_v = j >= s.H + s.HKV;
    if (j < s.H) src = q + ((size_t) t * s.H + j) * D, dst = q16 + ((size_t) t * s.H + j) * D;
    else if (!is_v) src = k + ((size_t) t * s.HKV + j - s.H) * D, dst = kc + (row + j - s.H) * D;
    else src = v + ((size_t) t * s.HKV + j - s.H - s.HKV) * D, dst = vc + (row + j - s.H - s.HKV) * D;
    float x[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = src[lane + 32 * i];
    if (!is_v) {
        float ss = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
        for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float r = rsqrtf(ss / D + s.eps);
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] *= r;
        if (s.rope_base > 0.f) {   // NEOX: pair (i, i + D/2), frequency base^(-2i/D)
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const double turns = (double) pos * rope.turn[lane + 32 * i];
                float c, sn;
                sincospif((float) (turns - 2.0 * floor(0.5 * turns)), &sn, &c);
                const float a = x[i], b = x[i + 2];
                x[i] = a * c - b * sn, x[i + 2] = b * c + a * sn;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) dst[lane + 32 * i] = __float2half(x[i]);
}

__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + __expf(-x)); }

// The chunk's visible cells in pieces of `per` from c0, one CTA each. Up to EXACT_ROWS rows the pieces, and the tiles in
// them, start at absolute multiples whatever pos0 and T are, so every row is reduced in one order at every T.
struct Plan { int c0, per, splits; bool exact; };
struct Range { int lo, hi; };
// the cells of piece `split` that any of the rows t0 .. t1 - 1 may see
__device__ __forceinline__ Range split_range(const GatedGqaShape & s, const Plan & p, int pos0, int T, int split, int t0,
                                             int t1)
{
    int first = s.window ? max(0, pos0 + t0 - s.window + 1) : 0;
    if (p.exact) first = first / BC * BC;
    return { max(p.c0 + split * p.per, first), min(p.c0 + (split + 1) * p.per, pos0 + (s.block ? T : min(t1, T))) };
}

// ---- one warp's 16 rows against one tile of BN cells on the tensor cores, online softmax
// The lane holds rows g = lane / 4 and g + 8, output dims 8 i + 2 (lane % 4) and the next one.
struct Rows {
    uint32_t q[D / 16][4];   // the q rows as mma A fragments
    int pos[2], lo[2];       // the last and the first visible cell of rows g, g + 8
    bool valid[2];
    float m[2], l[2];        // running max and sum of the softmax
    float o[D / 8][4];       // [i][0, 1] row g, [2, 3] row g + 8
};

// rows `at` + 0 .. 15 are (query, head of the group) = (r / G, r % G) of KV head hk, for r < T * G
__device__ __forceinline__ void load_rows(Rows & w, const GatedGqaShape & s, const half * q16, int hk, int at, int pos0,
                                          int T)
{
    const int G = s.H / s.HKV, g = (threadIdx.x & 31) >> 2, q2 = threadIdx.x & 3;
#pragma unroll
    for (int f = 0; f < 2; ++f) {
        const int r = at + g + 8 * f, t = r / G;
        w.valid[f] = t < T;
        w.pos[f] = pos0 + (s.block ? T - 1 : t), w.lo[f] = s.window ? pos0 + t - s.window + 1 : 0;
        w.m[f] = -INFINITY, w.l[f] = 0.f;
        const uint32_t * src = reinterpret_cast<const uint32_t *>(q16 + ((size_t) t * s.H + hk * G + r % G) * D);
#pragma unroll
        for (int k = 0; k < D / 8; ++k) w.q[k / 2][(k & 1) * 2 + f] = w.valid[f] ? src[k * 4 + q2] : 0u;
    }
#pragma unroll
    for (int i = 0; i < D / 8; ++i) w.o[i][0] = w.o[i][1] = w.o[i][2] = w.o[i][3] = 0.f;
}

__device__ __forceinline__ uint32_t pack(float a, float b)
{
    const half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t *>(&h);
}

// cells c0 .. c0 + BN - 1 staged at k / v [BN][LD]; cells >= end do not exist
template <int BN>
__device__ __forceinline__ void tile_pass(Rows & w, const half * k, const half * v, int c0, int end, float scale)
{
    const int lane = threadIdx.x & 31, q2 = lane & 3, mat = lane >> 3, row = lane & 7;
    float sc[BN / 8][4];
#pragma unroll
    for (int n = 0; n < BN / 8; ++n) sc[n][0] = sc[n][1] = sc[n][2] = sc[n][3] = 0.f;
#pragma unroll
    for (int kk = 0; kk < D / 16; ++kk)
#pragma unroll
        for (int n = 0; n < BN / 8; n += 2) {
            uint32_t b[4];
            ldsm_x4(b, k + ((n + (mat >> 1)) * 8 + row) * LD + kk * 16 + (mat & 1) * 8);
            mma_f32(w.q[kk], b[0], b[1], sc[n]);
            mma_f32(w.q[kk], b[2], b[3], sc[n + 1]);
        }
    float mx[2] = { -INFINITY, -INFINITY };
#pragma unroll
    for (int n = 0; n < BN / 8; ++n)
#pragma unroll
        for (int f = 0; f < 2; ++f)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int cell = c0 + n * 8 + 2 * q2 + j;
                const bool in = w.valid[f] && cell < end && cell <= w.pos[f] && cell >= w.lo[f];
                float & x = sc[n][2 * f + j];
                x = in ? x * scale : -INFINITY;
                mx[f] = fmaxf(mx[f], x);
            }
    float corr[2];
#pragma unroll
    for (int f = 0; f < 2; ++f) {
        mx[f] = fmaxf(mx[f], __shfl_xor_sync(0xffffffffu, mx[f], 1));
        mx[f] = fmaxf(mx[f], __shfl_xor_sync(0xffffffffu, mx[f], 2));
        mx[f] = fmaxf(mx[f], w.m[f]);
        corr[f] = mx[f] == -INFINITY ? 1.f : __expf(w.m[f] - mx[f]);
        w.m[f] = mx[f];
        float sum = 0.f;
#pragma unroll
        for (int n = 0; n < BN / 8; ++n)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                float & x = sc[n][2 * f + j];
                x = mx[f] == -INFINITY ? 0.f : __expf(x - mx[f]);
                sum += x;
            }
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        w.l[f] = w.l[f] * corr[f] + sum;
    }
    uint32_t p[BN / 16][4];
#pragma unroll
    for (int kk = 0; kk < BN / 16; ++kk)
#pragma unroll
        for (int e = 0; e < 4; ++e) p[kk][e] = pack(sc[2 * kk + e / 2][2 * (e & 1)], sc[2 * kk + e / 2][2 * (e & 1) + 1]);
#pragma unroll
    for (int i = 0; i < D / 8; i += 2) {
#pragma unroll
        for (int x = 0; x < 2; ++x) w.o[i + x][0] *= corr[0], w.o[i + x][1] *= corr[0], w.o[i + x][2] *= corr[1], w.o[i + x][3] *= corr[1];
#pragma unroll
        for (int kk = 0; kk < BN / 16; ++kk) {
            uint32_t b[4];
            ldsm_x4_t(b, v + (kk * 16 + (mat & 1) * 8 + row) * LD + (i + (mat >> 1)) * 8);
            mma_f32(p[kk], b[0], b[1], w.o[i]);
            mma_f32(p[kk], b[2], b[3], w.o[i + 1]);
        }
    }
}

// ---- chunk kernel: CTA = (R rows of one KV head, split); every warp runs its 16 rows over the CTA's shared tile,
// the next tile is already in registers
struct Smem { half k[BC][LD], v[BC][LD]; };

__global__ void __launch_bounds__(THREADS) attn_kernel(GatedGqaShape s, const half * __restrict__ q16,
                                                       const float * __restrict__ gate, const half * __restrict__ kc,
                                                       const half * __restrict__ vc, int pos0, int T, int cap, Plan plan,
                                                       half * __restrict__ out16, float * __restrict__ part)
{
    __shared__ __align__(16) Smem sm;
    const int G = s.H / s.HKV, hk = blockIdx.y, split = blockIdx.z, splits = plan.splits, t0 = blockIdx.x * (R / G);
    const int tid = threadIdx.x, lane = tid & 31, at = blockIdx.x * R + tid / 32 * ROWS_W;
    const float scale = s.q_scale * rsqrtf((float) D);
    Rows w;
    load_rows(w, s, q16, hk, at, pos0, T);
    const Range c = split_range(s, plan, pos0, T, split, t0, t0 + R / G);
    constexpr int VECS = BC * D / 8 / THREADS;   // 8 halves per load
    uint4 nk[VECS], nv[VECS];
    const auto fetch = [&](int c0) {
#pragma unroll
        for (int i = 0; i < VECS; ++i) {
            const int e = tid + i * THREADS, cell = c0 + e / (D / 8);
            nk[i] = nv[i] = make_uint4(0, 0, 0, 0);
            if (cell < c.hi) {
                const size_t a = ((size_t) (cell % cap) * s.HKV + hk) * D + (e % (D / 8)) * 8;
                nk[i] = *reinterpret_cast<const uint4 *>(kc + a), nv[i] = *reinterpret_cast<const uint4 *>(vc + a);
            }
        }
    };
    fetch(c.lo);
    for (int c0 = c.lo; c0 < c.hi; c0 += BC) {
        __syncthreads();   // the previous tile is consumed
#pragma unroll
        for (int i = 0; i < VECS; ++i) {
            const int e = tid + i * THREADS, cc = e / (D / 8), d8 = (e % (D / 8)) * 8;
            *reinterpret_cast<uint4 *>(&sm.k[cc][d8]) = nk[i];
            *reinterpret_cast<uint4 *>(&sm.v[cc][d8]) = nv[i];
        }
        __syncthreads();
        if (c0 + BC < c.hi) fetch(c0 + BC);
        tile_pass<BC>(w, &sm.k[0][0], &sm.v[0][0], c0, c.hi, scale);
    }
    const int g = lane >> 2, q2 = lane & 3;
#pragma unroll
    for (int f = 0; f < 2; ++f) {
        if (!w.valid[f]) continue;
        const int r = at + g + 8 * f, t = r / G;
        const size_t row = (size_t) t * s.H + hk * G + r % G;
        float * pr = part + ((size_t) split * T * s.H + row) * PART;
        if (splits > 1 && q2 == 0) pr[0] = w.m[f], pr[1] = w.l[f];
        const float inv = w.l[f] > 0.f ? 1.f / w.l[f] : 0.f;
#pragma unroll
        for (int i = 0; i < D / 8; ++i) {
            const int d = i * 8 + 2 * q2;
            const float a = w.o[i][2 * f], b = w.o[i][2 * f + 1];
            if (splits > 1) {
                *reinterpret_cast<float2 *>(pr + 2 + d) = make_float2(a, b);
                continue;
            }
            const float2 gt = gate ? *reinterpret_cast<const float2 *>(gate + row * D + d) : make_float2(0.f, 0.f);
            *reinterpret_cast<half2 *>(out16 + row * D + d) =
                __floats2half2_rn(a * inv * (gate ? sigmoid(gt.x) : 1.f), b * inv * (gate ? sigmoid(gt.y) : 1.f));
        }
    }
}

// merge the splits of each (row, head) in split order, then the gate
__global__ void combine_kernel(GatedGqaShape s, int T, int splits, const float * __restrict__ part,
                               const float * __restrict__ gate, half * __restrict__ out16)
{
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x & 31;
    if (w >= T * s.H) return;
    float m = -INFINITY;
    for (int k = lane; k < splits; k += 32) m = fmaxf(m, part[((size_t) k * T * s.H + w) * PART]);
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float l = 0.f, a[4] = { 0.f, 0.f, 0.f, 0.f };
    for (int k = 0; k < splits; ++k) {
        const float * pr = part + ((size_t) k * T * s.H + w) * PART;
        const float f = pr[0] == -INFINITY ? 0.f : __expf(pr[0] - m);
        l += pr[1] * f;
#pragma unroll
        for (int i = 0; i < 4; ++i) a[i] += pr[2 + lane + 32 * i] * f;
    }
    const float inv = l > 0.f ? 1.f / l : 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const size_t at = (size_t) w * D + lane + 32 * i;
        out16[at] = __float2half(a[i] * inv * (gate ? sigmoid(gate[at]) : 1.f));
    }
}

void check(const GatedGqaShape & s, int pos0, int T, int cap)
{
    if (s.D != D) throw std::invalid_argument("attn::gated_gqa: head dim " + std::to_string(s.D) + " (only 128)");
    if (s.HKV <= 0 || s.H % s.HKV || R % (s.H / s.HKV))
        throw std::invalid_argument("attn::gated_gqa: H / HKV must divide 128");
    if (pos0 + T > cap && (!s.window || cap < s.window + T - 1))   // a cache that has not wrapped overwrites nothing
        throw std::invalid_argument("attn::gated_gqa: a cache of " + std::to_string(cap) + " rows is too short for a " +
                                    std::to_string(T) + "-row chunk at " + std::to_string(pos0));
}

int exact_per(const GatedGqaShape & s, int cap)   // cells of a piece at T <= EXACT_ROWS: from the longest view alone
{
    const int cells = s.window ? s.window + EXACT_ROWS : cap;
    return (cells + BC * EXACT_SPLITS - 1) / (BC * EXACT_SPLITS) * BC;
}

Plan plan_of(const GatedGqaShape & s, int pos0, int T, int cap)
{
    const int c0 = s.window ? std::max(0, pos0 - s.window + 1) : 0, end = pos0 + T;
    if (T <= EXACT_ROWS) {
        const int per = exact_per(s, cap), a0 = c0 / per * per;
        return { a0, per, (end - a0 + per - 1) / per, true };
    }
    const int n = end - c0, splits = T > SPLIT_ROWS ? 1 : std::max(1, std::min(MAX_PART_ROWS / T, (n + BC - 1) / BC));
    return { c0, (n + splits - 1) / splits, splits, false };
}

}  // namespace

void gated_gqa_prepare(const GatedGqaShape & s, const float * q, const float * k, const float * v, int pos0, int T,
                       int cap, half * q16, half * k_cache, half * v_cache, cudaStream_t stream)
{
    if (T <= 0) return;
    check(s, pos0, T, cap);
    const int warps = T * (s.H + 2 * s.HKV);
    Rope rope{};
    if (s.rope_base > 0.f)
        for (int i = 0; i < D / 2; ++i) rope.turn[i] = std::pow((double) s.rope_base, -2.0 * i / D) / M_PI;
    prepare_kernel<<<(warps * 32 + 255) / 256, 256, 0, stream>>>(s, rope, q, k, v, pos0, T, cap, q16, k_cache, v_cache);
    TRUSS_CUDA(cudaGetLastError());
}

size_t gated_gqa_workspace_bytes(const GatedGqaShape & s, int max_T, int n_ctx)
{
    const int per = exact_per(s, n_ctx), cells = s.window ? s.window + EXACT_ROWS : n_ctx;
    const size_t exact = (size_t) (cells / per + 2) * std::min(max_T, EXACT_ROWS);   // + 2: both ends may be cut
    return std::max(exact, max_T > EXACT_ROWS ? (size_t) MAX_PART_ROWS : 0) * s.H * PART * sizeof(float);
}

void gated_gqa_attention(const GatedGqaShape & s, const half * q16, const float * gate, const half * k_cache,
                         const half * v_cache, int pos0, int T, int cap, half * out16, void * ws, size_t ws_bytes,
                         cudaStream_t stream)
{
    if (T <= 0) return;
    check(s, pos0, T, cap);
    const int BQ = R / (s.H / s.HKV);
    const Plan plan = plan_of(s, pos0, T, cap);
    const int splits = plan.splits;
    if (splits > 1 && (size_t) splits * T * s.H * PART * sizeof(float) > ws_bytes)
        throw std::invalid_argument("attn::gated_gqa: workspace too small");
    float * part = static_cast<float *>(ws);
    attn_kernel<<<dim3((T + BQ - 1) / BQ, s.HKV, splits), THREADS, 0, stream>>>(s, q16, gate, k_cache, v_cache, pos0, T, cap,
                                                                              plan, out16, part);
    TRUSS_CUDA(cudaGetLastError());
    if (splits > 1) {
        combine_kernel<<<(T * s.H * 32 + 255) / 256, 256, 0, stream>>>(s, T, splits, part, gate, out16);
        TRUSS_CUDA(cudaGetLastError());
    }
}

}  // namespace truss::attn

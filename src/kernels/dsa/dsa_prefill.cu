// DSA sparse attention (see dsa_prefill.cuh) over the blocks dsa_select.cu chose.
//   attn_kernel       one CTA per (query, KV head), 2 warps. The H / HKV query heads of a KV head share the
//                     selection and fill one m16 tile. Cells are gathered TILE at a time into shared memory (K and V
//                     rows are 512 B contiguous); each warp owns half of a tile's cells and its own softmax state,
//                     and the two states merge at the end.
//                     Split form (T <= SPLIT_ROWS: decode steps, verify windows): a third grid dimension cuts each
//                     query's cells into contiguous ranges; each CTA writes its unnormalized state (o, m, l) and
//                     combine_kernel merges the ranges in order and applies the gate. One query has only HKV = 2
//                     CTAs otherwise: 227 us per decode layer at 3.4K context (TRACKER #57).
//   attn_mq_kernel    prefill: MQ consecutive queries share one gather (TRUSS_DSA_MQ, default on).
#include <atomic>
#include "dsa_prefill.cuh"

#include "core/cuda_check.h"
#include "kernels/dense/plain8_gemm.cuh"   // X3.2 S4d: fused attn combine + producer
#include "kernels/trellis/mma.cuh"

#include <cub/block/block_scan.cuh>

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace truss::dsa {
namespace {

// ---- sparse attention

constexpr int ATTN_WARPS = 2, TILE = 16 * ATTN_WARPS;   // cells per gathered tile, 16 per warp
constexpr int MAX_SPLITS = 32;                          // splits per query: ranges of >= 2 tiles, at most this

template <class Shape, bool STAGED> struct AttnSmem {
    static constexpr int STRIDE = Shape::D + 8;         // halfs per row: 528 B, ldmatrix rows hit distinct banks
    half q[16][STRIDE];
    half k[TILE][STRIDE];
    half v[TILE][STRIDE];
    // int8 decode path (SPLIT): raw codes + per-group scales arrive here by cp.async, then dequantize into k/v.
    // Prefill keeps the direct path: the extra 16.5 KB halves occupancy (2 vs 3 CTAs/SM) and costs more than saves.
    int8_t kq8[STAGED ? TILE : 1][STAGED ? Shape::D : 1], vq8[STAGED ? TILE : 1][STAGED ? Shape::D : 1];
    half ks8[STAGED ? TILE : 1][STAGED ? Shape::D / KV8_GROUP : 1], vs8[STAGED ? TILE : 1][STAGED ? Shape::D / KV8_GROUP : 1];
};

__device__ __forceinline__ void cp16(void * dst, const void * src)
{
    const unsigned d = (unsigned) __cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(src));
}

__device__ __forceinline__ void cp8(void * dst, const void * src)
{
    const unsigned d = (unsigned) __cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(d), "l"(src));
}

template <class Shape> struct Partial {             // one split's state per (query, KV head, split)
    static constexpr int G = Shape::H / Shape::HKV;
    static constexpr size_t FLOATS = (size_t) G * Shape::D + 2 * G;   // o [G][D], m [G], l [G]
};

// SPLIT: cells [blockIdx.z * cells_per_split, ...) of each query, unnormalized state to `part`; else all cells, final
// gated output to `out`.
// staged int8 codes x their group's scale -> 8 fp16 (offset-binary trick: XOR 0x80 turns two's
// complement into u8, 0x6400|u8 is fp16 1024+u8 exactly, minus 1152 gives the exact s8; HMUL2
// rounds the exact product once = same bits as the fp32 multiply + pack it replaces, proven
// exhaustively: all 256 codes x all finite half scales, 0 mismatches).
__device__ __forceinline__ uint4 dequant8(const int8_t * code, half sc)
{
    const uint2 b0 = *reinterpret_cast<const uint2 *>(code);
    const half2 s2 = __half2half2(sc);
    uint2 b = b0;
    b.x ^= 0x80808080u; b.y ^= 0x80808080u;
    union U { uint32_t u; half2 h; };
    const half2 bias = __floats2half2_rn(1152.f, 1152.f);
    const U t0{ __byte_perm(b.x, 0x64006400u, 0x5150) }, t1{ __byte_perm(b.x, 0x64006400u, 0x5352) };
    const U t2{ __byte_perm(b.y, 0x64006400u, 0x5150) }, t3{ __byte_perm(b.y, 0x64006400u, 0x5352) };
    uint4 r;
    half2 * h = reinterpret_cast<half2 *>(&r);
    h[0] = __hmul2(__hsub2(t0.h, bias), s2);
    h[1] = __hmul2(__hsub2(t1.h, bias), s2);
    h[2] = __hmul2(__hsub2(t2.h, bias), s2);
    h[3] = __hmul2(__hsub2(t3.h, bias), s2);
    return r;
}

template <class Shape, bool SPLIT>
__global__ void __launch_bounds__(32 * ATTN_WARPS) attn_kernel(const half * q, const float * gate, KvCache kc_all,
                                                               const int * blocks,
                                                               const int * n_blocks, int pos0, half * out,
                                                               int cells_per_split, float * part, const int * pos_arr,
                                                               const KvCache * kvs, bool direct)
{
    constexpr int H = Shape::H, HKV = Shape::HKV, D = Shape::D, R = Shape::RATIO, G = H / HKV;
    constexpr int NT = D / 8;   // output n8 tiles
    static_assert(G <= 16, "the query heads of one KV head fill one m16 tile");
    static_assert(D % 64 == 0, "row staging in 16 B chunks by 64 threads");
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto & sm = *reinterpret_cast<AttnSmem<Shape, SPLIT> *>(smem_raw);
    const int t = blockIdx.x, kv = blockIdx.y, tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const KvCache kc = kvs ? kvs[t] : kc_all;   // I5: a cross-slot row reads its own slot's cache
    const half * k = kc.k16, * v = kc.v16;
    const int g = lane / 4, qd = lane % 4;
    // I5 (pos_arr): row t is one step of its own slot at its own position, and splits ITS cells the way a one-row
    // call for it would (same per, so the merge order - and the result - is identical); splits past its own count
    // store the neutral state, which combine_kernel skips.
    const int pos = pos_arr ? pos_arr[t] : pos0 + t, seen = (pos + 1) / R, nsel = n_blocks[t];
    int cps = cells_per_split;
    if (SPLIT && pos_arr) {
        const int mc = min(pos + 1, R * Shape::TOP_BLOCKS + R - 1);
        const int s = max(1, min(MAX_SPLITS, (mc + 2 * TILE - 1) / (2 * TILE)));
        cps = ((mc + s - 1) / s + TILE - 1) / TILE * TILE;
    }
    const int all_cells = R * nsel + (pos + 1 - R * seen);
    const int begin = SPLIT ? blockIdx.z * cps : 0;
    const int n_cells = SPLIT ? min(all_cells, begin + cps) : all_cells;   // end of this CTA's range
    const int * sel = blocks + (size_t) t * Shape::TOP_BLOCKS;
    const float scale_log2 = 1.44269504f / sqrtf((float) D);

    // q rows G..15 are zero
    for (int i = tid; i < 16 * D / 8; i += 32 * ATTN_WARPS) {
        const int r = i / (D / 8), c = 8 * (i % (D / 8));
        uint4 val = make_uint4(0, 0, 0, 0);
        if (r < G) val = *reinterpret_cast<const uint4 *>(q + ((size_t) t * H + kv * G + r) * D + c);
        *reinterpret_cast<uint4 *>(&sm.q[r][c]) = val;
    }

    float o[NT][4] = {};
    float m[2] = { -INFINITY, -INFINITY }, l[2] = { 0.f, 0.f };   // rows g, g + 8
    for (int c0 = begin; c0 < n_cells; c0 += TILE) {
        __syncthreads();   // previous tile consumed (and q stored, first time)
        if ((kc.kq || kc.kv8()) && SPLIT && !direct) {   // decode path: async gather; direct (S11) skips to the dequant branch below
            constexpr int RB8 = HKV * D + HKV * (D / KV8_GROUP) * 2;
            for (int i = tid; i < TILE * D / 8; i += 32 * ATTN_WARPS) {
                const int r = i / (D / 8), c = 8 * (i % (D / 8)), cell = c0 + r;
                if (cell < n_cells) {
                    const int p = cell < R * nsel ? R * sel[cell / R] + cell % R : R * seen + (cell - R * nsel);
                    if (kc.kv8()) {   // X3.2 S7: Row8 codes staged (the T=1 decode reader; pairs8 grid is too small there)
                        const size_t off = (size_t) p * RB8 + kv * D + c;
                        cp8(&sm.kq8[r][c], kc.k8 + off);
                        cp8(&sm.vq8[r][c], kc.v8 + off);
                    } else {
                        const size_t off = ((size_t) p * HKV + kv) * D + c;
                        cp8(&sm.kq8[r][c], kc.kq + off);
                        cp8(&sm.vq8[r][c], kc.vq + off);
                    }
                } else {
                    *reinterpret_cast<uint2 *>(&sm.kq8[r][c]) = make_uint2(0, 0);
                    *reinterpret_cast<uint2 *>(&sm.vq8[r][c]) = make_uint2(0, 0);
                }
            }
            for (int i = tid; i < TILE * 2; i += 32 * ATTN_WARPS) {   // one scale row per cell (8 B group-64, 16 B Row8)
                const int r = i / 2, cell = c0 + r;
                half * dst = (i & 1 ? sm.vs8 : sm.ks8)[r];
                if (cell < n_cells) {
                    const int p = cell < R * nsel ? R * sel[cell / R] + cell % R : R * seen + (cell - R * nsel);
                    if (kc.kv8()) cp16(dst, reinterpret_cast<const half *>((i & 1 ? kc.v8 : kc.k8) + (size_t) p * RB8 + HKV * D) + kv * (D / KV8_GROUP));
                    else cp8(dst, (i & 1 ? kc.vs : kc.ks) + (size_t) (p * HKV + kv) * (D / KV_GROUP));
                } else *reinterpret_cast<uint4 *>(dst) = make_uint4(0, 0, 0, 0);   // full 16 B row: 0 x stale-scale must stay 0, not NaN
            }
        } else {
            for (int i = tid; i < TILE * D / 8; i += 32 * ATTN_WARPS) {
                const int r = i / (D / 8), c = 8 * (i % (D / 8)), cell = c0 + r;
                if (cell < n_cells) {
                    const int p = cell < R * nsel ? R * sel[cell / R] + cell % R : R * seen + (cell - R * nsel);
                    const size_t off = ((size_t) p * HKV + kv) * D + c;
                    if (kc.kq) {   // prefill int8: direct fast dequant (staging halves occupancy: net loss here)
                        *reinterpret_cast<uint4 *>(&sm.k[r][c]) = dequant8(kc.kq + off, kc.ks[off / KV_GROUP]);
                        *reinterpret_cast<uint4 *>(&sm.v[r][c]) = dequant8(kc.vq + off, kc.vs[off / KV_GROUP]);
                    } else if (kc.kv8()) {   // X3.2 S7 Row8 reader (legacy fallback): codes + per-32 scale from the row
                        constexpr int RB = HKV * D + HKV * (D / KV8_GROUP) * 2;
                        const size_t r8 = (size_t) p * RB + kv * D + c;
                        const half * ksc = reinterpret_cast<const half *>(kc.k8 + (size_t) p * RB + HKV * D) + kv * (D / KV8_GROUP) + c / KV8_GROUP;
                        const half * vsc = reinterpret_cast<const half *>(kc.v8 + (size_t) p * RB + HKV * D) + kv * (D / KV8_GROUP) + c / KV8_GROUP;
                        *reinterpret_cast<uint4 *>(&sm.k[r][c]) = dequant8(reinterpret_cast<const int8_t *>(kc.k8 + r8), *ksc);
                        *reinterpret_cast<uint4 *>(&sm.v[r][c]) = dequant8(reinterpret_cast<const int8_t *>(kc.v8 + r8), *vsc);
                    } else {
                        cp16(&sm.k[r][c], k + off);
                        cp16(&sm.v[r][c], v + off);
                    }
                } else {
                    *reinterpret_cast<uint4 *>(&sm.k[r][c]) = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4 *>(&sm.v[r][c]) = make_uint4(0, 0, 0, 0);
                }
            }
        }
        asm volatile("cp.async.wait_all;\n" ::);
        __syncthreads();
        if ((kc.kq || kc.kv8()) && SPLIT && !direct) {   // staged codes x scale -> fp16 tiles: same values, same order (bit-safe)
            for (int i = tid; i < TILE * D / 8; i += 32 * ATTN_WARPS) {
                const int r = i / (D / 8), c = 8 * (i % (D / 8));
                *reinterpret_cast<uint4 *>(&sm.k[r][c]) = dequant8(&sm.kq8[r][c], sm.ks8[r][c / (kc.kv8() ? KV8_GROUP : KV_GROUP)]);
                *reinterpret_cast<uint4 *>(&sm.v[r][c]) = dequant8(&sm.vq8[r][c], sm.vs8[r][c / (kc.kv8() ? KV8_GROUP : KV_GROUP)]);
            }
            __syncthreads();
        }

        // s = q k^T over this warp's 16 cells: two n8 tiles
        float s[2][4] = {};
        const int r0 = 16 * warp;
#pragma unroll
        for (int kk = 0; kk < D / 16; ++kk) {
            uint32_t a[4], b[4];
            ldsm_x4(a, &sm.q[lane % 8 + 8 * ((lane / 8) % 2)][16 * kk + 8 * (lane / 16)]);
            ldsm_x4(b, &sm.k[r0 + lane % 8 + 8 * (lane / 16)][16 * kk + 8 * ((lane / 8) % 2)]);
            mma_f32(a, b[0], b[1], s[0]);
            mma_f32(a, b[2], b[3], s[1]);
        }
        // online softmax (base 2), rows g and g + 8
        float mx[2] = { -INFINITY, -INFINITY };
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const bool ok = c0 + r0 + 8 * j + 2 * qd + (e & 1) < n_cells;
                s[j][e] = ok ? s[j][e] * scale_log2 : -INFINITY;
                mx[e / 2] = fmaxf(mx[e / 2], s[j][e]);
            }
        float corr[2], base[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 1));
            mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 2));
            const float mn = fmaxf(m[i], mx[i]);
            base[i] = mn == -INFINITY ? 0.f : mn;   // a row with no cell yet
            corr[i] = exp2f(m[i] - base[i]);
            m[i] = mn;
            l[i] *= corr[i];
        }
        uint32_t pa[4];   // P as the A fragment (k = cells): {row g k 0-7, row g+8 k 0-7, row g k 8-15, row g+8 k 8-15}
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const half2 p = __floats2half2_rn(exp2f(s[j][2 * i] - base[i]), exp2f(s[j][2 * i + 1] - base[i]));
                const float2 pf = __half22float2(p);   // the rowsum uses the rounded weights P.V sees
                l[i] += pf.x + pf.y;
                pa[2 * j + i] = *reinterpret_cast<const uint32_t *>(&p);
            }
#pragma unroll
        for (int n = 0; n < NT; ++n) o[n][0] *= corr[0], o[n][1] *= corr[0], o[n][2] *= corr[1], o[n][3] *= corr[1];
#pragma unroll
        for (int n2 = 0; n2 < NT / 2; ++n2) {
            uint32_t b[4];
            ldsm_x4_t(b, &sm.v[r0 + lane % 8 + 8 * ((lane / 8) % 2)][16 * n2 + 8 * (lane / 16)]);
            mma_f32(pa, b[0], b[1], o[2 * n2]);
            mma_f32(pa, b[2], b[3], o[2 * n2 + 1]);
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
    }

    // merge warp 1 into warp 0 through the (consumed) K/V tiles
    static_assert(sizeof(float) * (16 * D + 32) <= sizeof(AttnSmem<Shape, SPLIT>::k) + sizeof(AttnSmem<Shape, SPLIT>::v),
                  "merge buffer fits in the K/V tiles");
    static_assert(ATTN_WARPS == 2, "two-way merge");
    __syncthreads();
    float * mo = reinterpret_cast<float *>(&sm.k[0][0]);   // [16][D]
    float * ml = mo + 16 * D;                               // m [16], l [16]
    if (warp == 1) {
#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
            for (int e = 0; e < 4; ++e) mo[(g + 8 * (e / 2)) * D + 8 * n + 2 * qd + (e & 1)] = o[n][e];
        if (qd == 0)
            for (int i = 0; i < 2; ++i) ml[g + 8 * i] = m[i], ml[16 + g + 8 * i] = l[i];
    }
    __syncthreads();
    if (warp == 1) return;
    if constexpr (SPLIT) {
        float * P = part + (((size_t) t * HKV + kv) * gridDim.z + blockIdx.z) * Partial<Shape>::FLOATS;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = g + 8 * i;
            if (r >= G) continue;
            const float m1 = ml[r], l1 = ml[16 + r], mm = fmaxf(m[i], m1);
            const float a = m[i] == -INFINITY ? 0.f : exp2f(m[i] - mm), b = m1 == -INFINITY ? 0.f : exp2f(m1 - mm);
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int d = 8 * n + 2 * qd;
                *reinterpret_cast<float2 *>(P + r * D + d) =
                    make_float2(o[n][2 * i] * a + mo[r * D + d] * b, o[n][2 * i + 1] * a + mo[r * D + d + 1] * b);
            }
            if (qd == 0) P[G * D + r] = mm, P[G * D + G + r] = l[i] * a + l1 * b;
        }
        return;
    }
    float f0[2], f1[2], inv[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float m1 = ml[g + 8 * i], l1 = ml[16 + g + 8 * i], mm = fmaxf(m[i], m1);
        f0[i] = m[i] == -INFINITY ? 0.f : exp2f(m[i] - mm);
        f1[i] = m1 == -INFINITY ? 0.f : exp2f(m1 - mm);
        inv[i] = 1.f / (l[i] * f0[i] + l1 * f1[i]);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int r = g + 8 * i;
        if (r >= G) continue;
        const size_t row = (size_t) t * H + kv * G + r;
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            const int d = 8 * n + 2 * qd;
            const float2 gt = *reinterpret_cast<const float2 *>(gate + row * D + d);
            const float a0 = (o[n][2 * i] * f0[i] + mo[r * D + d] * f1[i]) * inv[i];
            const float a1 = (o[n][2 * i + 1] * f0[i] + mo[r * D + d + 1] * f1[i]) * inv[i];
            *reinterpret_cast<half2 *>(out + row * D + d) =
                __floats2half2_rn(a0 / (1.f + __expf(-gt.x)), a1 / (1.f + __expf(-gt.y)));
        }
    }
}

// ---- multi-query prefill attention (lead 10-07, TRUSS_DSA_MQ=1): MQ consecutive queries share one gather.
// Neighbouring queries select mostly the same blocks (real 150K selections: the union of 4 queries' 512 blocks is
// ~1.95x one query's), so each KV tile is gathered and dequantized once for 4 queries (48 query-head rows = 3 m16
// tiles, all rows used) instead of 4 times. Each row masks the union's cells to its own query's set: its selected
// blocks plus its tail (cells after its last complete block, up to its position). Cells stay in ascending position
// order per query; tile boundaries differ from attn_kernel's, so results match to fp32 reassociation only.
constexpr int MQ = 4;
// Warps per MQ block: two cell halves per 16-row tile, ROWS = MQ * H / HKV (48 rows -> 6 warps for Flash-Next,
// 32 rows -> 4 warps for Qwen4's 16 heads). Every loop below walks MQ_WARPS, so the geometry follows the shape.
template <class Shape> constexpr int MQ_WARPS_V = MQ * (Shape::H / Shape::HKV) / 8;
template <class Shape> constexpr int MQ_THREADS_V = 32 * MQ_WARPS_V<Shape>;
constexpr int MQ_BM_WORDS = 2048;                       // bitmap words per query: n_ctx / RATIO <= 65536 blocks

// attn_mq_kernel lays MQ queries' heads out as (MQ * H / HKV) / 16 m16 row tiles, two warps per tile: only shapes with
// MQ * H / HKV == 16 * (MQ_WARPS / 2) fit it (the static_assert below). Others - dense_hybrid's dsa::PawDense, four
// KV heads - take the per-query kernel; `if constexpr` there keeps this one uninstantiated for them.
template <class Shape> constexpr bool mq_eligible()
{
    return MQ * (Shape::H / Shape::HKV) % 16 == 0 && MQ * (Shape::H / Shape::HKV) / 16 == MQ_WARPS_V<Shape> / 2;
}

template <class Shape> struct MqSmem {
    static constexpr int STRIDE = Shape::D + 8, G = Shape::H / Shape::HKV, ROWS = MQ * G;
    static constexpr int MQ_WARPS = MQ_WARPS_V<Shape>;
    static constexpr int MAXU = MQ * Shape::TOP_BLOCKS + 4;
    half q[ROWS][STRIDE];
    union U {
        struct { half k[TILE][STRIDE]; half v[TILE][STRIDE]; } kv;
        uint32_t bm[MQ][MQ_BM_WORDS];                    // union build
        float merge[16 * Shape::D + 32];                 // warp-pair merge of one row tile
    } u;
    int ublk[MAXU];
    uint8_t umask[MAXU];
    int scan[MQ_WARPS + 1];
    // int8 cache: the NEXT tile's codes and scales arrive here by cp.async while this tile computes
    __align__(16) int8_t kq8[TILE][Shape::D];
    __align__(16) int8_t vq8[TILE][Shape::D];
    __align__(16) half ks8[TILE][Shape::D / KV_GROUP];
    __align__(16) half vs8[TILE][Shape::D / KV_GROUP];
};

template <class Shape>
__global__ void __launch_bounds__(MQ_THREADS_V<Shape>) attn_mq_kernel(const half * q, const float * gate, KvCache kc,
                                                             const int * blocks, const int * n_blocks, int pos0,
                                                             int T, half * out)
{
    const half * k16 = kc.k16, * v16 = kc.v16;
    constexpr int H = Shape::H, HKV = Shape::HKV, D = Shape::D, R = Shape::RATIO, G = H / HKV, NT = D / 8;
    constexpr int ROWS = MqSmem<Shape>::ROWS, MQ_WARPS = MQ_WARPS_V<Shape>, MQ_THREADS = MQ_THREADS_V<Shape>;
    static_assert(ROWS % 16 == 0 && ROWS / 16 == MQ_WARPS / 2, "row tiles x 2 cell halves = warps");
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto & sm = *reinterpret_cast<MqSmem<Shape> *>(smem_raw);
    const int t0 = blockIdx.x * MQ, kv = blockIdx.y, tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int nq = min(MQ, T - t0);
    const int g = lane / 4, qd = lane % 4;
    const float scale_log2 = 1.44269504f / sqrtf((float) D);
    const int pos_max = pos0 + t0 + nq - 1, seen_min = (pos0 + t0 + 1) / R, last_blk = pos_max / R;
    const int nw = last_blk / 32 + 1;

    // union of the queries' blocks: per-query bitmaps, then compaction in ascending block order
    for (int i = tid; i < MQ * nw; i += MQ_THREADS) sm.u.bm[i / nw][i % nw] = 0u;
    __syncthreads();
    for (int j = 0; j < nq; ++j) {
        const int * sel = blocks + (size_t) (t0 + j) * Shape::TOP_BLOCKS;
        for (int i = tid; i < n_blocks[t0 + j]; i += MQ_THREADS) atomicOr(&sm.u.bm[j][sel[i] >> 5], 1u << (sel[i] & 31));
    }
    __syncthreads();
    auto comb = [&](int w) {
        uint32_t x = sm.u.bm[0][w] | sm.u.bm[1][w] | sm.u.bm[2][w] | sm.u.bm[3][w];
        const int lo = max(seen_min, 32 * w), hi = min(last_blk, 32 * w + 31);   // tail blocks
        for (int b = lo; b <= hi; ++b) x |= 1u << (b & 31);
        return x;
    };
    const int per = (nw + MQ_THREADS - 1) / MQ_THREADS, w0 = min(nw, tid * per), w1 = min(nw, w0 + per);
    int cnt = 0;
    for (int w = w0; w < w1; ++w) cnt += __popc(comb(w));
    int inc = cnt;
    for (int o = 1; o < 32; o *= 2) {
        const int y = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += y;
    }
    if (lane == 31) sm.scan[warp] = inc;
    __syncthreads();
    if (tid == 0) {
        int a = 0;
        for (int w = 0; w < MQ_WARPS; ++w) { const int c = sm.scan[w]; sm.scan[w] = a; a += c; }
        sm.scan[MQ_WARPS] = a;
    }
    __syncthreads();
    int idx = sm.scan[warp] + inc - cnt;
    for (int w = w0; w < w1; ++w) {
        uint32_t x = comb(w);
        while (x) {
            const int bit = __ffs(x) - 1;
            x &= x - 1;
            sm.ublk[idx] = 32 * w + bit;
            sm.umask[idx] = (uint8_t) (((sm.u.bm[0][w] >> bit) & 1) | (((sm.u.bm[1][w] >> bit) & 1) << 1) |
                                       (((sm.u.bm[2][w] >> bit) & 1) << 2) | (((sm.u.bm[3][w] >> bit) & 1) << 3));
            ++idx;
        }
    }
    const int n_cells = R * sm.scan[MQ_WARPS];

    // q rows: row r = query r / G, head kv G + r % G (rows of missing queries are zero)
    for (int i = tid; i < ROWS * D / 8; i += MQ_THREADS) {
        const int r = i / (D / 8), c = 8 * (i % (D / 8)), j = r / G;
        uint4 val = make_uint4(0, 0, 0, 0);
        if (j < nq) val = *reinterpret_cast<const uint4 *>(q + ((size_t) (t0 + j) * H + kv * G + r % G) * D + c);
        *reinterpret_cast<uint4 *>(&sm.q[r][c]) = val;
    }

    const int mt = warp / 2, hf = warp % 2;   // row tile, cell half
    int jr[2], posr[2], seenr[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        jr[i] = (16 * mt + g + 8 * i) / G;
        posr[i] = pos0 + t0 + jr[i];
        seenr[i] = (posr[i] + 1) / R;
    }
    float o[NT][4] = {};
    float m[2] = { -INFINITY, -INFINITY }, l[2] = { 0.f, 0.f };
    const bool staged = kc.kq != nullptr;
    // int8: async copy of a tile's codes (16 B pieces) and scale rows (8 B) into the stage
    auto issue = [&](int c0) {
        for (int i = tid; i < TILE * D / 16; i += MQ_THREADS) {
            const int r = i / (D / 16), c = 16 * (i % (D / 16)), cell = c0 + r;
            const int p = cell < n_cells ? R * sm.ublk[cell / R] + cell % R : pos_max + 1;
            if (p <= pos_max) {
                const size_t off = ((size_t) p * HKV + kv) * D + c;
                cp16(&sm.kq8[r][c], kc.kq + off);
                cp16(&sm.vq8[r][c], kc.vq + off);
            } else {
                *reinterpret_cast<uint4 *>(&sm.kq8[r][c]) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4 *>(&sm.vq8[r][c]) = make_uint4(0, 0, 0, 0);
            }
        }
        for (int i = tid; i < TILE * 2; i += MQ_THREADS) {
            const int r = i / 2, cell = c0 + r;
            half * dst = (i & 1 ? sm.vs8 : sm.ks8)[r];
            const int p = cell < n_cells ? R * sm.ublk[cell / R] + cell % R : pos_max + 1;
            if (p <= pos_max) cp8(dst, (i & 1 ? kc.vs : kc.ks) + (size_t) (p * HKV + kv) * (D / KV_GROUP));
            else *reinterpret_cast<uint2 *>(dst) = make_uint2(0, 0);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    if (staged) {
        __syncthreads();   // ublk / umask complete
        issue(0);
    }
    for (int c0 = 0; c0 < n_cells; c0 += TILE) {
        __syncthreads();   // previous tile consumed; bitmaps, ublk/umask and q ready (first time)
        if (staged) {   // stage -> fp16 tiles, then the next tile's copies fly while this one computes
            asm volatile("cp.async.wait_all;\n" ::);
            __syncthreads();
            for (int i = tid; i < TILE * D / 8; i += MQ_THREADS) {
                const int r = i / (D / 8), c = 8 * (i % (D / 8));
                *reinterpret_cast<uint4 *>(&sm.u.kv.k[r][c]) = dequant8(&sm.kq8[r][c], sm.ks8[r][c / KV_GROUP]);
                *reinterpret_cast<uint4 *>(&sm.u.kv.v[r][c]) = dequant8(&sm.vq8[r][c], sm.vs8[r][c / KV_GROUP]);
            }
            __syncthreads();
            if (c0 + TILE < n_cells) issue(c0 + TILE);
        } else for (int i = tid; i < TILE * D / 8; i += MQ_THREADS) {
            const int r = i / (D / 8), c = 8 * (i % (D / 8)), cell = c0 + r;
            const int p = cell < n_cells ? R * sm.ublk[cell / R] + cell % R : pos_max + 1;
            if (p <= pos_max) {
                const size_t off = ((size_t) p * HKV + kv) * D + c;
                if (kc.kv8()) {   // X3.2 S7 Row8 reader (legacy fallback; the fused8 pipe is the fast path)
                    constexpr int RB = HKV * D + HKV * (D / KV8_GROUP) * 2;
                    const size_t r8 = (size_t) p * RB + kv * D + c;
                    const half * ksc = reinterpret_cast<const half *>(kc.k8 + (size_t) p * RB + HKV * D) + kv * (D / KV8_GROUP) + c / KV8_GROUP;
                    const half * vsc = reinterpret_cast<const half *>(kc.v8 + (size_t) p * RB + HKV * D) + kv * (D / KV8_GROUP) + c / KV8_GROUP;
                    *reinterpret_cast<uint4 *>(&sm.u.kv.k[r][c]) = dequant8(reinterpret_cast<const int8_t *>(kc.k8 + r8), *ksc);
                    *reinterpret_cast<uint4 *>(&sm.u.kv.v[r][c]) = dequant8(reinterpret_cast<const int8_t *>(kc.v8 + r8), *vsc);
                } else {
                    cp16(&sm.u.kv.k[r][c], k16 + off);
                    cp16(&sm.u.kv.v[r][c], v16 + off);
                }
            } else {
                *reinterpret_cast<uint4 *>(&sm.u.kv.k[r][c]) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4 *>(&sm.u.kv.v[r][c]) = make_uint4(0, 0, 0, 0);
            }
        }
        if (!staged) {
            asm volatile("cp.async.wait_all;\n" ::);
            __syncthreads();
        }

        float s[2][4] = {};
        const int r0 = 16 * hf;
#pragma unroll
        for (int kk = 0; kk < D / 16; ++kk) {
            uint32_t a[4], b[4];
            ldsm_x4(a, &sm.q[16 * mt + lane % 8 + 8 * ((lane / 8) % 2)][16 * kk + 8 * (lane / 16)]);
            ldsm_x4(b, &sm.u.kv.k[r0 + lane % 8 + 8 * (lane / 16)][16 * kk + 8 * ((lane / 8) % 2)]);
            mma_f32(a, b[0], b[1], s[0]);
            mma_f32(a, b[2], b[3], s[1]);
        }
        float mx[2] = { -INFINITY, -INFINITY };
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int cell = c0 + r0 + 8 * j + 2 * qd + (e & 1), i = e / 2, jq = jr[i];
                bool ok = cell < n_cells && jq < nq;
                if (ok) {
                    const int u = cell / R, blk = sm.ublk[u], p = R * blk + cell % R;
                    ok = p <= posr[i] && (((sm.umask[u] >> jq) & 1) || blk >= seenr[i]);
                }
                s[j][e] = ok ? s[j][e] * scale_log2 : -INFINITY;
                mx[i] = fmaxf(mx[i], s[j][e]);
            }
        float corr[2], base[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 1));
            mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 2));
            const float mn = fmaxf(m[i], mx[i]);
            base[i] = mn == -INFINITY ? 0.f : mn;
            corr[i] = exp2f(m[i] - base[i]);
            m[i] = mn;
            l[i] *= corr[i];
        }
        uint32_t pa[4];
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const half2 pp = __floats2half2_rn(exp2f(s[j][2 * i] - base[i]), exp2f(s[j][2 * i + 1] - base[i]));
                const float2 pf = __half22float2(pp);
                l[i] += pf.x + pf.y;
                pa[2 * j + i] = *reinterpret_cast<const uint32_t *>(&pp);
            }
#pragma unroll
        for (int n = 0; n < NT; ++n) o[n][0] *= corr[0], o[n][1] *= corr[0], o[n][2] *= corr[1], o[n][3] *= corr[1];
#pragma unroll
        for (int n2 = 0; n2 < NT / 2; ++n2) {
            uint32_t b[4];
            ldsm_x4_t(b, &sm.u.kv.v[r0 + lane % 8 + 8 * ((lane / 8) % 2)][16 * n2 + 8 * (lane / 16)]);
            mma_f32(pa, b[0], b[1], o[2 * n2]);
            mma_f32(pa, b[2], b[3], o[2 * n2 + 1]);
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
    }
    // merge the two cell halves of each row tile, one tile at a time through shared memory
    float * mo = sm.u.merge, * ml = mo + 16 * D;
    for (int t = 0; t < MQ_WARPS / 2; ++t) {
        __syncthreads();
        if (warp == 2 * t + 1) {
#pragma unroll
            for (int n = 0; n < NT; ++n)
#pragma unroll
                for (int e = 0; e < 4; ++e) mo[(g + 8 * (e / 2)) * D + 8 * n + 2 * qd + (e & 1)] = o[n][e];
            if (qd == 0)
                for (int i = 0; i < 2; ++i) ml[g + 8 * i] = m[i], ml[16 + g + 8 * i] = l[i];
        }
        __syncthreads();
        if (warp != 2 * t) continue;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = 16 * mt + g + 8 * i, j = r / G;
            if (j >= nq) continue;
            const float m1 = ml[g + 8 * i], l1 = ml[16 + g + 8 * i], mm = fmaxf(m[i], m1);
            const float f0 = m[i] == -INFINITY ? 0.f : exp2f(m[i] - mm), f1 = m1 == -INFINITY ? 0.f : exp2f(m1 - mm);
            const float inv = 1.f / (l[i] * f0 + l1 * f1);
            const size_t row = (size_t) (t0 + j) * H + kv * G + r % G;
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int d = 8 * n + 2 * qd;
                const float2 gt = *reinterpret_cast<const float2 *>(gate + row * D + d);
                const float a0 = (o[n][2 * i] * f0 + mo[(g + 8 * i) * D + d] * f1) * inv;
                const float a1 = (o[n][2 * i + 1] * f0 + mo[(g + 8 * i) * D + d + 1] * f1) * inv;
                *reinterpret_cast<half2 *>(out + row * D + d) =
                    __floats2half2_rn(a0 / (1.f + __expf(-gt.x)), a1 / (1.f + __expf(-gt.y)));
            }
        }
    }
}

// out [t][kv G + r][d] = gated merge of the splits' states, in split order. One CTA per (query, KV head, head of
// the group): a decode window had only T x HKV CTAs (34 us per call, TRACKER #111)
template <class Shape>
__global__ void __launch_bounds__(256) combine_kernel(const float * part, int splits, const float * gate, half * out)
{
    constexpr int H = Shape::H, HKV = Shape::HKV, D = Shape::D;
    const int t = blockIdx.x, kv = blockIdx.y, r = blockIdx.z;
    const float * P0 = part + ((size_t) t * HKV + kv) * splits * Partial<Shape>::FLOATS;
    constexpr int G = H / HKV;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float mm = -INFINITY;
        for (int z = 0; z < splits; ++z) mm = fmaxf(mm, P0[z * Partial<Shape>::FLOATS + G * D + r]);
        float num = 0.f, den = 0.f;
        for (int z = 0; z < splits; ++z) {
            const float * P = P0 + z * Partial<Shape>::FLOATS;
            const float m = P[G * D + r];
            if (m == -INFINITY) continue;
            const float w = exp2f(m - mm);
            num += P[r * D + d] * w;
            den += P[G * D + G + r] * w;
        }
        const size_t row = (size_t) t * H + kv * G + r;
        const float gt = gate[row * D + d];
        out[row * D + d] = __float2half(num / den / (1.f + __expf(-gt)));
    }
}

// splits per query: ranges of >= 2 tiles, at most MAX_SPLITS (declared with TILE above)

// ---------------------------------------------------------------------------------------------------------
// X3.2 S7: TensorFold kv8 fused attention (TRUSS_TF_KV8, fused readers on by default; TRUSS_TF_KV8_FUSE=0
// keeps the legacy kernels above as the Row8 reader). Ports, line by line from TensorFold (Apache-2.0;
// zig/kernels/cuda/flashnext_attn_fused8.cuh, flashnext_attn_kv8.cuh, flashnext_attn_pairs.cuh and the
// common/qmm_frag.cuh + common/cp_async.cuh + common/glue_math.cuh helpers they use):
//   fn_attn_fused8_g8_pipe     -> kv8_pipe_kernel    (prefill sparse rows, G <= 8)
//   fn_attn_fused8_g8_rows2    -> kv8_rows2_kernel   (prefill dense rows, two rows a CTA)
//   fn_attn_chunks_pairs8      -> kv8_pairs_kernel   (decode / short rows: 512-cell chunk partials)
//   fn_attn_merge_body<true>   -> kv8_merge_kernel   (pairs8 chunk merge + gate)
//   kv8::store                 -> dsa_prepare.cu qkv_kernel kv8 branch (writer)
// Adaptations (everything else is verbatim): TF runs bf16 end to end on Blackwell; this engine is fp16, so
//   - Q/K/V/P widen to fp16: kv8::two (bf16x2 via two exact fmas) becomes two16sel (the dequant8 offset-binary
//     trick per byte pair: __byte_perm to fp16 1024+u, -1152, one HMUL2 by the fp16 scale: the same single
//     rounding as dequant8, proven there), P is __floats2half2_rn, mma is f32.f16.f16.f32;
//   - the gate is fused into the epilogues (TF: fn_attn_gate afterwards), sigmoid as the existing kernels do
//     (__expf), because our out [T][H*D] fp16 already carries the gate;
//   - cell ids come from our block selection (blocks/n_blocks: cells = R*sel[ki/R]+ki%R, then the tail after
//     the last complete block) instead of TF's flat IDS list + SPR/NKR; n per row is that cell count;
//   - the pairs8 early return (chunk past the row) writes a zero partial (PL = 0) instead of leaving the
//     merge to never read it (TF's launcher sizes chunks so this is unreachable there);
//   - launch_bounds occupancy floors (128,4)/(128,3)/(256,2) are TF's Blackwell tuning, kept as-is.

namespace kv8f {

constexpr int TK8 = 32;                    // keys a tile stages (TF TK)
constexpr int RB8 = 272;                   // staged head row: 256 codes + 8 fp16 scales (TF Row8)
typedef uint8_t Row8[RB8];
typedef half QRow[264];                    // HD + 8 halfs (TF Row)

__device__ __forceinline__ void cp16z(void * dst, const void * src, bool read)
{
    const unsigned d = (unsigned) __cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(read ? 16 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ void ldsm_x2(uint32_t (&r)[2], const void * row)
{
    const unsigned a = (unsigned) __cvta_generic_to_shared(row);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(a));
}

// TF fn_fused8::mma_g8 with f16 operands: A rows 8..15 identically zero (G <= 8).
__device__ __forceinline__ void mma_g8(float (&d)[2], const uint32_t (&a)[2], uint32_t b0, uint32_t b1)
{
    float z2, z3;
    const float zero = 0.0f;
    const uint32_t uz = 0u;
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %10, %10};\n"
        : "+f"(d[0]), "+f"(d[1]), "=f"(z2), "=f"(z3)
        : "r"(a[0]), "r"(uz), "r"(a[1]), "r"(uz), "r"(b0), "r"(b1), "f"(zero));
}

// fp16 kv8::two with precomputed PRMT selectors (TF two_sel): bytes i, j of the xor-0x80 word, widened to
// fp16 1024+u, exact -1152, one HMUL2 by each byte's fp16 scale; packed code_i * si (low), code_j * sj (high).
__device__ __forceinline__ uint32_t two16sel(uint32_t x, uint32_t sel_lo, uint32_t sel_hi, half si, half sj)
{
    union U { uint32_t u; half2 h; };
    const half2 bias = __floats2half2_rn(1152.f, 1152.f);
    const U t0{ __byte_perm(x, 0x64006400u, sel_lo) }, t1{ __byte_perm(x, 0x64006400u, sel_hi) };
    const half lo = __low2half(__hmul2(__hsub2(t0.h, bias), __half2half2(si)));
    const half hi = __low2half(__hmul2(__hsub2(t1.h, bias), __half2half2(sj)));
    const half2 r = make_half2(lo, hi);
    return *reinterpret_cast<const uint32_t *>(&r);
}
__device__ __forceinline__ uint32_t sel_byte(int k) { return 0x5000u | ((uint32_t) k << 8) | 0x50u | (uint32_t) k; }
__device__ __forceinline__ uint32_t two16(uint32_t x, int i, int j, half si, half sj)
{
    return two16sel(x, sel_byte(i), sel_byte(j), si, sj);
}

// TF tf_exp (common/glue_math.cuh): e^x within one ulp, degree-7 Taylor in f after j*ln2 split.
__device__ __forceinline__ float kv8_exp(float x)
{
    if (x != x) return x;
    if (x > 104.0f) return __int_as_float(0x7f800000);
    if (x < -104.0f) return 0.0f;
    const float j = __fsub_rn(__fmaf_rn(x, 0x1.715476p+0f, 0x1.8p+23f), 0x1.8p+23f);
    float f = __fmaf_rn(j, -0x1.62e4p-1f, x);
    f = __fmaf_rn(j, -0x1.7f7d1cp-20f, f);
    float p = 0x1.a01a02p-13f;
    p = __fmaf_rn(p, f, 0x1.6c16c2p-10f);
    p = __fmaf_rn(p, f, 0x1.111112p-7f);
    p = __fmaf_rn(p, f, 0x1.555556p-5f);
    p = __fmaf_rn(p, f, 0x1.555556p-3f);
    p = __fmaf_rn(p, f, 0.5f);
    p = __fmaf_rn(p, f, 1.0f);
    p = __fmaf_rn(p, f, 1.0f);
    const int i = static_cast<int>(j);
    const float a = __int_as_float(i > 0 ? 0x7f000000 : 0x02000000);
    const float b = __int_as_float(i > 0 ? i << 23 : (i + 250) << 23);
    return __fmul_rn(__fmul_rn(p, a), b);
}

// tf_exp on log2-scaled scores is the same math; the kernels below call kv8_exp(s * SCALE) with
// SCALE = 1/sqrt(D) (TF: 0.0625 at D = 256), as TF does.

// kv8::value_at (flashnext_attn_kv8.cuh:91): feature of o[q]'s column n under the widened values.
__device__ __forceinline__ int value_at(int warp, int q, int n) { return warp * 64 + 16 * (q / 2) + 2 * n + (q & 1); }

// kvar8::keys (fp16): the B fragments ldmatrix4 takes from a widened key row for scores steps ks, ks + 1.
__device__ __forceinline__ void keys16(uint32_t (&b)[4], const uint8_t * __restrict__ row, int ks, int t)
{
    const half s = reinterpret_cast<const half *>(row + 256)[ks / 2];
    const int i = 2 * (t & 1);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const uint32_t * w = reinterpret_cast<const uint32_t *>(row + 16 * (ks + h));
        b[2 * h] = two16(w[t >> 1] ^ 0x80808080u, i, i + 1, s, s);
        b[2 * h + 1] = two16(w[2 + (t >> 1)] ^ 0x80808080u, i, i + 1, s, s);
    }
}

// fn_pairs_values (fp16): p V's B fragments for step ks from staged value rows (stride RB8).
__device__ __forceinline__ void pairs_values16(uint32_t (&b)[2][4], const uint8_t * rows, int ks, int band, int half_, int lane)
{
    const int t = lane & 3, k = ks * 16 + 2 * t;
    half s[4];   // keys k, k + 1, k + 8, k + 9: the scale of the group the two pieces share
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const half2 h = reinterpret_cast<const half2 *>(rows + (k + (i & 1) + 8 * (i >> 1)) * RB8 + 256)[band];
        s[i] = half_ ? __high2half(h) : __low2half(h);
    }
    uint32_t r[4];
    ldsm_x4_t(r, rows + (ks * 16 + (lane & 7) + 8 * ((lane >> 3) & 1)) * RB8 + 16 * (4 * band + 2 * half_ + (lane >> 4)));
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const uint32_t lo = r[2 * j] ^ 0x80808080u, hi = r[2 * j + 1] ^ 0x80808080u;
        b[j][0] = two16(lo, 0, 2, s[0], s[1]);
        b[j][1] = two16(hi, 0, 2, s[2], s[3]);
        b[j][2] = two16(lo, 1, 3, s[0], s[1]);
        b[j][3] = two16(hi, 1, 3, s[2], s[3]);
    }
}

// fn_fused8::load_kv8_128: division-free 128-thread cp.async load of a 32-key kv8 tile into Row8[TK8].
__device__ __forceinline__ void load_kv8_128(Row8 * dst, const uint8_t * __restrict__ src_codes_base,
                                             const uint8_t * __restrict__ src_scales_base, const long long * key_off,
                                             int tid)
{
    const int k0 = tid >> 4, v = tid & 15;
    uint8_t * dptr = dst[k0] + 16 * v;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const long long off = key_off[k0 + 8 * i];
        cp16z(dptr + i * (8 * RB8), src_codes_base + (off >= 0 ? off : 0LL), off >= 0);
    }
    if (tid < TK8) {
        const long long off = key_off[tid];
        cp16z(dst[tid] + 256, src_scales_base + (off >= 0 ? off : 0LL), off >= 0);
    }
    cp_commit();
}

// fn_fused8::qk_g8_smem (fp16 two16sel): software-pipelined Q @ K^T for G <= 8 (one LDS.128 of scales).
__device__ __forceinline__ void qk_g8(float (&s)[2], const QRow * qs, const Row8 * kt, int warp,
                                      int lane, int g, int t, uint32_t sel_lo, uint32_t sel_hi)
{
    const uint8_t * krow = kt[warp * 8 + g];
    const uint8_t * kbase = krow + 4 * (t >> 1);
    const uint4 sc_all = *reinterpret_cast<const uint4 *>(krow + 256);
    const uint32_t sh_raw[4] = {sc_all.x, sc_all.y, sc_all.z, sc_all.w};
    const half * qbase = &qs[lane & 7][((lane >> 3) & 1) * 8];
#pragma unroll
    for (int g2 = 0; g2 < 4; ++g2) {
        const half2 sh2 = *reinterpret_cast<const half2 *>(&sh_raw[g2]);
        const half sc[2] = { __low2half(sh2), __high2half(sh2) };
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int ks = 4 * g2 + 2 * sub;
            uint32_t a0[2], a1[2];
            ldsm_x2(a0, qbase + ks * 16);
            ldsm_x2(a1, qbase + (ks + 1) * 16);
            const uint32_t w0 = *reinterpret_cast<const uint32_t *>(kbase + ks * 16) ^ 0x80808080u;
            const uint32_t w1 = *reinterpret_cast<const uint32_t *>(kbase + ks * 16 + 8) ^ 0x80808080u;
            const uint32_t w2 = *reinterpret_cast<const uint32_t *>(kbase + (ks + 1) * 16) ^ 0x80808080u;
            const uint32_t w3 = *reinterpret_cast<const uint32_t *>(kbase + (ks + 1) * 16 + 8) ^ 0x80808080u;
            mma_g8(s, a0, two16sel(w0, sel_lo, sel_hi, sc[sub], sc[sub]), two16sel(w1, sel_lo, sel_hi, sc[sub], sc[sub]));
            mma_g8(s, a1, two16sel(w2, sel_lo, sel_hi, sc[sub], sc[sub]), two16sel(w3, sel_lo, sel_hi, sc[sub], sc[sub]));
        }
    }
}

// fn_fused8::pv_g8 (fp16): streamed P @ V for G <= 8.
__device__ __forceinline__ void pv_g8(float (&o)[8][2], const half (*ps)[TK8 + 8], const Row8 * vt, int warp,
                                      int lane, int t)
{
    const half * pbase = &ps[lane & 7][((lane >> 3) & 1) * 8];
#pragma unroll
    for (int ks = 0; ks < TK8 / 16; ++ks) {
        uint32_t a[2];
        ldsm_x2(a, pbase + ks * 16);
        const int kbase = ks * 16 + 2 * t;
        const int vrow = ks * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
        half2 sh[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            sh[i] = reinterpret_cast<const half2 *>(vt[kbase + (i & 1) + 8 * (i >> 1)] + 256)[warp];
        }
#pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
            uint32_t r[4];
            ldsm_x4_t(r, vt[vrow] + 16 * (4 * warp + 2 * grp + (lane >> 4)));
            half sc[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                sc[i] = grp == 0 ? __low2half(sh[i]) : __high2half(sh[i]);
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t lo = r[2 * j] ^ 0x80808080u;
                const uint32_t hi = r[2 * j + 1] ^ 0x80808080u;
                const uint32_t b0 = two16(lo, 0, 2, sc[0], sc[1]);
                const uint32_t b1 = two16(hi, 0, 2, sc[2], sc[3]);
                mma_g8(o[4 * grp + 2 * j], a, b0, b1);
                const uint32_t b2 = two16(lo, 1, 3, sc[0], sc[1]);
                const uint32_t b3 = two16(hi, 1, 3, sc[2], sc[3]);
                mma_g8(o[4 * grp + 2 * j + 1], a, b2, b3);
            }
        }
    }
}

// fn_fused8::qk_m16 (fp16): Q @ K^T for the full M=16 (rows2's two packed rows).
__device__ __forceinline__ void qk_m16(float (&s)[4], const QRow * qs, const Row8 * kt, int warp,
                                       int lane, int g, int t, uint32_t sel_lo, uint32_t sel_hi)
{
    const uint8_t * krow = kt[warp * 8 + g];
    const uint8_t * kbase = krow + 4 * (t >> 1);
    const uint4 sc_all = *reinterpret_cast<const uint4 *>(krow + 256);
    const uint32_t sh_raw[4] = {sc_all.x, sc_all.y, sc_all.z, sc_all.w};
    const half * qbase = &qs[lane & 15][(lane >> 4) * 8];
#pragma unroll
    for (int g2 = 0; g2 < 4; ++g2) {
        const half2 sh2 = *reinterpret_cast<const half2 *>(&sh_raw[g2]);
        const half sc[2] = { __low2half(sh2), __high2half(sh2) };
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int ks = 4 * g2 + 2 * sub;
            uint32_t a0[4], a1[4];
            ldsm_x4(a0, qbase + ks * 16);
            ldsm_x4(a1, qbase + (ks + 1) * 16);
            const uint32_t w0 = *reinterpret_cast<const uint32_t *>(kbase + ks * 16) ^ 0x80808080u;
            const uint32_t w1 = *reinterpret_cast<const uint32_t *>(kbase + ks * 16 + 8) ^ 0x80808080u;
            const uint32_t w2 = *reinterpret_cast<const uint32_t *>(kbase + (ks + 1) * 16) ^ 0x80808080u;
            const uint32_t w3 = *reinterpret_cast<const uint32_t *>(kbase + (ks + 1) * 16 + 8) ^ 0x80808080u;
            mma_f32(a0, two16sel(w0, sel_lo, sel_hi, sc[sub], sc[sub]),
                    two16sel(w1, sel_lo, sel_hi, sc[sub], sc[sub]), s);
            mma_f32(a1, two16sel(w2, sel_lo, sel_hi, sc[sub], sc[sub]),
                    two16sel(w3, sel_lo, sel_hi, sc[sub], sc[sub]), s);
        }
    }
}

// fn_fused8::pv_m16 (fp16): P @ V for the full M=16.
__device__ __forceinline__ void pv_m16(float (&o)[8][4], const half (*ps)[TK8 + 8], const Row8 * vt, int warp,
                                       int lane, int t)
{
    const half * pbase = &ps[lane & 15][(lane >> 4) * 8];
#pragma unroll
    for (int ks = 0; ks < TK8 / 16; ++ks) {
        uint32_t a[4];
        ldsm_x4(a, pbase + ks * 16);
        const int kbase = ks * 16 + 2 * t;
        const int vrow = ks * 16 + (lane & 7) + 8 * ((lane >> 3) & 1);
        half2 sh[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            sh[i] = reinterpret_cast<const half2 *>(vt[kbase + (i & 1) + 8 * (i >> 1)] + 256)[warp];
        }
#pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
            uint32_t r[4];
            ldsm_x4_t(r, vt[vrow] + 16 * (4 * warp + 2 * grp + (lane >> 4)));
            half sc[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                sc[i] = grp == 0 ? __low2half(sh[i]) : __high2half(sh[i]);
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t lo = r[2 * j] ^ 0x80808080u;
                const uint32_t hi = r[2 * j + 1] ^ 0x80808080u;
                const uint32_t b0 = two16(lo, 0, 2, sc[0], sc[1]);
                const uint32_t b1 = two16(hi, 0, 2, sc[2], sc[3]);
                mma_f32(a, b0, b1, o[4 * grp + 2 * j]);
                const uint32_t b2 = two16(lo, 1, 3, sc[0], sc[1]);
                const uint32_t b3 = two16(hi, 1, 3, sc[2], sc[3]);
                mma_f32(a, b2, b3, o[4 * grp + 2 * j + 1]);
            }
        }
    }
}

}  // namespace kv8f

// fn_attn_fused8_g8_pipe: G <= 8 exact kv8 fused prompt attention over a row range (sparse selection from
// blocks/n_blocks; adaptions in the section header). One CTA per (row, KV head); out = gated fp16.
template <class Shape>
__global__ void __launch_bounds__(128, 4)
kv8_pipe_kernel(const half * __restrict__ q, const float * __restrict__ gate, KvCache kc,
                const int * __restrict__ blocks, const int * __restrict__ n_blocks, int pos0,
                half * __restrict__ out)
{
    using namespace kv8f;
    static_assert(Shape::D == 256 && Shape::H / Shape::HKV <= 8, "S7 pipe port: D = 256, G <= 8");
    constexpr int HD = Shape::D, H = Shape::H, HKV = Shape::HKV, G = H / HKV, R = Shape::RATIO, CH = 512;
    constexpr float SCALE = 0.0625f;   // 1 / sqrt(HD), as TF's launcher passes for HD = 256
    extern __shared__ __align__(16) unsigned char smem_raw[];
    QRow * qs = reinterpret_cast<QRow *>(smem_raw);
    Row8 * kt = reinterpret_cast<Row8 *>(qs + 8);
    Row8 * vt = kt + TK8;
    half (*ps)[TK8 + 8] = reinterpret_cast<half (*)[TK8 + 8]>(vt + TK8);
    __shared__ float red_m[4][8], red_l[4][8];
    __shared__ int key_ids[2][TK8];
    __shared__ long long key_off[2][TK8];

    const int r = blockIdx.x, hk = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int pos = pos0 + r, seen = (pos + 1) / R, nsel = n_blocks[r];
    const int * sel = blocks + (size_t) r * Shape::TOP_BLOCKS;
    const int n = R * nsel + (pos + 1 - R * seen);   // cells this row attends (selected blocks, then its tail)
    auto cell_id = [&](int ki) { return ki < R * nsel ? R * sel[ki / R] + ki % R : R * seen + (ki - R * nsel); };
    if (n <= 0) return;

    for (int e = tid; e < 8 * (HD / 8); e += 128) {
        const int i = e >> 5, v = e & 31;
        cp16z(&qs[i][8 * v], q + (static_cast<long long>(r) * H + hk * G + min(i, G - 1)) * HD + 8 * v, i < G);
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();

    const long long rb = (long long) HKV * HD + HKV * (HD / 32) * 2;
    const int v_col = tid & 15;
    const uint8_t * kc_codes = kc.k8 + hk * HD + 16 * v_col;
    const uint8_t * kc_scales = kc.k8 + HKV * HD + hk * (HD / 32) * 2;
    const uint8_t * vc_codes = kc.v8 + hk * HD + 16 * v_col;
    const uint8_t * vc_scales = kc.v8 + HKV * HD + hk * (HD / 32) * 2;
    const int idx_i = 2 * (t & 1);
    const uint32_t sel_lo = sel_byte(idx_i);
    const uint32_t sel_hi = sel_byte(idx_i + 1);

    float mm = -INFINITY, ll = 0.0f, oo[8][2] = {};
    const int c_end = (n + CH - 1) / CH;

    for (int cc = 0; cc < c_end; ++cc) {
        const int start = cc * CH;
        const int tiles = min(n - start, CH);
        float m = -INFINITY, l = 0.0f;
        float o[8][2] = {};

        if (tid < TK8) {
            const int ki = start + tid;
            const int key = ki < n ? cell_id(ki) : -1;
            key_ids[0][tid] = key;
            key_off[0][tid] = key >= 0 ? static_cast<long long>(key) * rb : -1LL;
        }
        __syncthreads();
        load_kv8_128(kt, kc_codes, kc_scales, key_off[0], tid);

        for (int t0 = 0, it = 0; t0 < tiles; t0 += TK8, ++it) {
            const int cur = it & 1, nxt = cur ^ 1;
            const bool ahead = t0 + TK8 < tiles;

            if (ahead && tid < TK8) {
                const int ki = start + t0 + TK8 + tid;
                const int key = ki < n ? cell_id(ki) : -1;
                key_ids[nxt][tid] = key;
                key_off[nxt][tid] = key >= 0 ? static_cast<long long>(key) * rb : -1LL;
            }
            load_kv8_128(vt, vc_codes, vc_scales, key_off[cur], tid);
            cp_wait<1>();
            __syncthreads();

            float s[2] = {0.0f, 0.0f};
            qk_g8(s, qs, kt, warp, lane, g, t, sel_lo, sel_hi);

            const int * keys = key_ids[cur];
            const int k0 = warp * 8 + 2 * t;
            s[0] = keys[k0] >= 0 ? __fmul_rn(s[0], SCALE) : -INFINITY;
            s[1] = keys[k0 + 1] >= 0 ? __fmul_rn(s[1], SCALE) : -INFINITY;
            float tile_m = fmaxf(s[0], s[1]);
            tile_m = fmaxf(tile_m, __shfl_xor_sync(0xffffffffu, tile_m, 1));
            tile_m = fmaxf(tile_m, __shfl_xor_sync(0xffffffffu, tile_m, 2));
            if (t == 0) red_m[warp][g] = tile_m;
            __syncthreads();

            if (ahead) load_kv8_128(kt, kc_codes, kc_scales, key_off[nxt], tid);

            const float tm = fmaxf(fmaxf(red_m[0][g], red_m[1][g]), fmaxf(red_m[2][g], red_m[3][g]));
            const bool active = tm != -INFINITY;
            const float next_m = active ? fmaxf(m, tm) : m;
            const float alpha = active ? (m == -INFINITY ? 0.0f : kv8_exp(__fsub_rn(m, next_m))) : 1.0f;
            const float p0 = s[0] == -INFINITY ? 0.0f : kv8_exp(__fsub_rn(s[0], next_m));
            const float p1 = s[1] == -INFINITY ? 0.0f : kv8_exp(__fsub_rn(s[1], next_m));
            const half2 pb = __floats2half2_rn(p0, p1);
            *reinterpret_cast<uint32_t *>(&ps[g][k0]) = *reinterpret_cast<const uint32_t *>(&pb);
            float rows = __fadd_rn(p0, p1);
            rows = __fadd_rn(rows, __shfl_xor_sync(0xffffffffu, rows, 1));
            rows = __fadd_rn(rows, __shfl_xor_sync(0xffffffffu, rows, 2));
            if (t == 0) red_l[warp][g] = rows;

#pragma unroll
            for (int qq = 0; qq < 8; ++qq) {
                o[qq][0] = __fmul_rn(o[qq][0], alpha);
                o[qq][1] = __fmul_rn(o[qq][1], alpha);
            }

            if (ahead) cp_wait<1>();
            else cp_wait<0>();
            __syncthreads();

            const float sum = __fadd_rn(__fadd_rn(__fadd_rn(red_l[0][g], red_l[1][g]), red_l[2][g]), red_l[3][g]);
            l = __fmaf_rn(l, alpha, sum);
            m = next_m;

            pv_g8(o, ps, vt, warp, lane, t);
            __syncthreads();
        }

        const bool active = l > 0.0f;
        const float next = active ? fmaxf(mm, m) : mm;
        const float a = active ? (mm == -INFINITY ? 0.0f : kv8_exp(__fsub_rn(mm, next))) : 1.0f;
        const float bb = active ? kv8_exp(__fsub_rn(m, next)) : 0.0f;
#pragma unroll
        for (int qq = 0; qq < 8; ++qq) {
            oo[qq][0] = __fmaf_rn(o[qq][0], bb, __fmul_rn(oo[qq][0], a));
            oo[qq][1] = __fmaf_rn(o[qq][1], bb, __fmul_rn(oo[qq][1], a));
        }
        ll = __fmaf_rn(l, bb, __fmul_rn(ll, a));
        mm = next;
    }

    // store_out_g8, gated (adaptation): oo / ll, then / (1 + __expf(-gate)) as the legacy kernels do.
    if (g >= G) return;
    const long long row = (static_cast<long long>(r) * H + hk * G + g) * HD;
#pragma unroll
    for (int qq = 0; qq < 8; qq += 2) {
        const int f0 = value_at(warp, qq, 2 * t);
        const float4 gv = *reinterpret_cast<const float4 *>(gate + row + f0);
        const half2 p0 = __floats2half2_rn((oo[qq][0] / ll) / (1.f + __expf(-gv.x)), (oo[qq + 1][0] / ll) / (1.f + __expf(-gv.y)));
        const half2 p1 = __floats2half2_rn((oo[qq][1] / ll) / (1.f + __expf(-gv.z)), (oo[qq + 1][1] / ll) / (1.f + __expf(-gv.w)));
        uint2 v;
        v.x = *reinterpret_cast<const uint32_t *>(&p0);
        v.y = *reinterpret_cast<const uint32_t *>(&p1);
        *reinterpret_cast<uint2 *>(out + row + f0) = v;
    }
}

// fn_attn_fused8_g8_rows2: dense 2-row packed kv8 prompt attention (keys 0 .. pos), G <= 8, reverse CTA order.
// M rows at pos0 ..; out gated fp16 (adaptations as the pipe).
template <class Shape>
__global__ void __launch_bounds__(128, 3)
kv8_rows2_kernel(const half * __restrict__ q, const float * __restrict__ gate, KvCache kc, int pos0, int M,
                 half * __restrict__ out)
{
    using namespace kv8f;
    static_assert(Shape::D == 256 && Shape::H / Shape::HKV <= 8, "S7 rows2 port: D = 256, G <= 8");
    constexpr int HD = Shape::D, H = Shape::H, HKV = Shape::HKV, G = H / HKV, CH = 512;
    constexpr float SCALE = 0.0625f;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    QRow * qs = reinterpret_cast<QRow *>(smem_raw);
    Row8 * kt = reinterpret_cast<Row8 *>(qs + 16);
    Row8 * vt = kt + TK8;
    half (*ps)[TK8 + 8] = reinterpret_cast<half (*)[TK8 + 8]>(vt + TK8);
    __shared__ float red_m[4][16], red_l[4][16];
    __shared__ long long key_off[2][TK8];

    const int r0 = (gridDim.x - 1 - blockIdx.x) * 2, r1 = r0 + 1, hk = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int p0 = pos0;
    const int n2[2] = {r0 < M ? p0 + r0 + 1 : 0, r1 < M ? p0 + r1 + 1 : 0};
    const int nhi = max(n2[0], n2[1]);
    if (nhi <= 0) return;

    for (int e = tid; e < 16 * (HD / 8); e += 128) {
        const int row_i = e >> 5, v = e & 31;
        const int h = row_i >> 3, qi = row_i & 7;
        const int rr = r0 + h;
        const bool live = rr < M && qi < G;
        cp16z(&qs[row_i][8 * v], q + (static_cast<long long>(min(rr, M - 1)) * H + hk * G + min(qi, G - 1)) * HD + 8 * v, live);
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();

    const long long rb = (long long) HKV * HD + HKV * (HD / 32) * 2;
    const int v_col = tid & 15;
    const uint8_t * kc_codes = kc.k8 + hk * HD + 16 * v_col;
    const uint8_t * kc_scales = kc.k8 + HKV * HD + hk * (HD / 32) * 2;
    const uint8_t * vc_codes = kc.v8 + hk * HD + 16 * v_col;
    const uint8_t * vc_scales = kc.v8 + HKV * HD + hk * (HD / 32) * 2;
    const int idx_i = 2 * (t & 1);
    const uint32_t sel_lo = sel_byte(idx_i);
    const uint32_t sel_hi = sel_byte(idx_i + 1);

    float mm[2] = {-INFINITY, -INFINITY}, ll[2] = {0.0f, 0.0f}, oo[8][4] = {};
    const int c_end = (nhi + CH - 1) / CH;

    for (int cc = 0; cc < c_end; ++cc) {
        const int start = cc * CH;
        const int tiles = min(nhi - start, CH);
        float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
        float o[8][4] = {};

        if (tid < TK8) {
            const int ki = start + tid;
            key_off[0][tid] = ki < nhi ? static_cast<long long>(ki) * rb : -1LL;
        }
        __syncthreads();
        load_kv8_128(kt, kc_codes, kc_scales, key_off[0], tid);

        for (int t0 = 0, it = 0; t0 < tiles; t0 += TK8, ++it) {
            const int cur = it & 1, nxt = cur ^ 1;
            const bool ahead = t0 + TK8 < tiles;

            if (ahead && tid < TK8) {
                const int ki = start + t0 + TK8 + tid;
                key_off[nxt][tid] = ki < nhi ? static_cast<long long>(ki) * rb : -1LL;
            }
            load_kv8_128(vt, vc_codes, vc_scales, key_off[cur], tid);
            cp_wait<1>();
            __syncthreads();

            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            qk_m16(s, qs, kt, warp, lane, g, t, sel_lo, sel_hi);

            const int k0 = warp * 8 + 2 * t;
            const int ki0 = start + t0 + k0;
            float tile_m[2] = {-INFINITY, -INFINITY};
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                s[2 * h] = ki0 < n2[h] ? __fmul_rn(s[2 * h], SCALE) : -INFINITY;
                s[2 * h + 1] = (ki0 + 1) < n2[h] ? __fmul_rn(s[2 * h + 1], SCALE) : -INFINITY;
                tile_m[h] = fmaxf(s[2 * h], s[2 * h + 1]);
                tile_m[h] = fmaxf(tile_m[h], __shfl_xor_sync(0xffffffffu, tile_m[h], 1));
                tile_m[h] = fmaxf(tile_m[h], __shfl_xor_sync(0xffffffffu, tile_m[h], 2));
                if (t == 0) red_m[warp][g + 8 * h] = tile_m[h];
            }
            __syncthreads();

            if (ahead) load_kv8_128(kt, kc_codes, kc_scales, key_off[nxt], tid);

            float next_m[2], alpha[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = g + 8 * h;
                const float tm = fmaxf(fmaxf(red_m[0][row], red_m[1][row]), fmaxf(red_m[2][row], red_m[3][row]));
                const bool active = tm != -INFINITY;
                next_m[h] = active ? fmaxf(m[h], tm) : m[h];
                alpha[h] = active ? (m[h] == -INFINITY ? 0.0f : kv8_exp(__fsub_rn(m[h], next_m[h]))) : 1.0f;
                const float p0v = s[2 * h] == -INFINITY ? 0.0f : kv8_exp(__fsub_rn(s[2 * h], next_m[h]));
                const float p1v = s[2 * h + 1] == -INFINITY ? 0.0f : kv8_exp(__fsub_rn(s[2 * h + 1], next_m[h]));
                const half2 pb = __floats2half2_rn(p0v, p1v);
                *reinterpret_cast<uint32_t *>(&ps[row][k0]) = *reinterpret_cast<const uint32_t *>(&pb);
                float rows = __fadd_rn(p0v, p1v);
                rows = __fadd_rn(rows, __shfl_xor_sync(0xffffffffu, rows, 1));
                rows = __fadd_rn(rows, __shfl_xor_sync(0xffffffffu, rows, 2));
                if (t == 0) red_l[warp][row] = rows;
            }

#pragma unroll
            for (int qq = 0; qq < 8; ++qq) {
                o[qq][0] = __fmul_rn(o[qq][0], alpha[0]);
                o[qq][1] = __fmul_rn(o[qq][1], alpha[0]);
                o[qq][2] = __fmul_rn(o[qq][2], alpha[1]);
                o[qq][3] = __fmul_rn(o[qq][3], alpha[1]);
            }

            if (ahead) cp_wait<1>();
            else cp_wait<0>();
            __syncthreads();

#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = g + 8 * h;
                const float sum = __fadd_rn(__fadd_rn(__fadd_rn(red_l[0][row], red_l[1][row]), red_l[2][row]), red_l[3][row]);
                l[h] = __fmaf_rn(l[h], alpha[h], sum);
                m[h] = next_m[h];
            }

            pv_m16(o, ps, vt, warp, lane, t);
            __syncthreads();
        }

#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const bool active = l[h] > 0.0f;
            const float next = active ? fmaxf(mm[h], m[h]) : mm[h];
            const float a = active ? (mm[h] == -INFINITY ? 0.0f : kv8_exp(__fsub_rn(mm[h], next))) : 1.0f;
            const float bb = active ? kv8_exp(__fsub_rn(m[h], next)) : 0.0f;
#pragma unroll
            for (int qq = 0; qq < 8; ++qq) {
                oo[qq][2 * h] = __fmaf_rn(o[qq][2 * h], bb, __fmul_rn(oo[qq][2 * h], a));
                oo[qq][2 * h + 1] = __fmaf_rn(o[qq][2 * h + 1], bb, __fmul_rn(oo[qq][2 * h + 1], a));
            }
            ll[h] = __fmaf_rn(l[h], bb, __fmul_rn(ll[h], a));
            mm[h] = next;
        }
    }

    // gated epilogue (adaptation of TF's rows2 store)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int rr = r0 + h;
        if (rr >= M || g >= G) continue;
        const long long row = (static_cast<long long>(rr) * H + hk * G + g) * HD;
#pragma unroll
        for (int qq = 0; qq < 8; qq += 2) {
            const int f0 = value_at(warp, qq, 2 * t);
            const float4 gv = *reinterpret_cast<const float4 *>(gate + row + f0);
            const half2 p0 = __floats2half2_rn((oo[qq][2 * h] / ll[h]) / (1.f + __expf(-gv.x)),
                                               (oo[qq + 1][2 * h] / ll[h]) / (1.f + __expf(-gv.y)));
            const half2 p1 = __floats2half2_rn((oo[qq][2 * h + 1] / ll[h]) / (1.f + __expf(-gv.z)),
                                               (oo[qq + 1][2 * h + 1] / ll[h]) / (1.f + __expf(-gv.w)));
            uint2 v;
            v.x = *reinterpret_cast<const uint32_t *>(&p0);
            v.y = *reinterpret_cast<const uint32_t *>(&p1);
            *reinterpret_cast<uint2 *>(out + row + f0) = v;
        }
    }
}

// fn_attn_chunks_pairs8 (fn_attn_chunks8_pairs): a row, KV head and 512-cell chunk over kv8 caches, on eight
// warps (two score tiles, then P @ V tile by tile in order). Writes fp32 partials PO/PM/PL (merged by
// kv8_merge_kernel). Adaptions in the section header; the chunk past a row writes a zero partial.
template <class Shape>
__global__ void __launch_bounds__(256, 2)
kv8_pairs_kernel(const half * __restrict__ q, const float * __restrict__ gate, KvCache kc,
                 const int * __restrict__ blocks, const int * __restrict__ n_blocks, int pos0,
                 float * __restrict__ PO, float * __restrict__ PM, float * __restrict__ PL, int NCH)
{
    using namespace kv8f;
    static_assert(Shape::D == 256 && Shape::H / Shape::HKV <= 8, "S7 pairs8 port: D = 256, G <= 8");
    constexpr int HD = Shape::D, H = Shape::H, HKV = Shape::HKV, G = H / HKV, R = Shape::RATIO, QR = 16, CH = 512;
    constexpr float SCALE = 0.0625f;
    (void) gate;   // the gate rides kv8_merge_kernel (TF: fn_attn_gate after the merge)
    extern __shared__ __align__(16) unsigned char smem_raw[];
    QRow * qs = reinterpret_cast<QRow *>(smem_raw);   // [G + 1] the query heads, a zero row
    Row8 * kv = reinterpret_cast<Row8 *>(smem_raw + (G + 1) * sizeof(QRow));   // [2 bufs][2 tiles][keys, values][TK8]
    half (*ps)[QR][TK8 + 8] = reinterpret_cast<half (*)[QR][TK8 + 8]>(kv + 2 * 2 * 2 * TK8);
    int * ids = reinterpret_cast<int *>(ps + 2);   // [CHMAX] the chunk's cell ids
    __shared__ float red_m[2][4][QR], red_l[2][4][QR];
    const int r = blockIdx.x, hk = blockIdx.y, c = blockIdx.z;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int tl = warp >> 2, gw = warp & 3;       // scores: the pair's tile and the four-warp CTA's warp
    const int band = warp >> 1, half_ = warp & 1;   // p V: the four-warp CTA's warp and which half of its features
    const int pos = pos0 + r, seen = (pos + 1) / R, nsel = n_blocks[r];
    const int * sel = blocks + (size_t) r * Shape::TOP_BLOCKS;
    const int n = R * nsel + (pos + 1 - R * seen);
    const int start = c * CH;
    if (start >= n) {   // adaptation: a zero partial (TF's launcher never launches this chunk)
        float * dst = PO + ((static_cast<long long>(r) * NCH + c) * H + hk * G) * HD;
        for (int i = threadIdx.x; i < G * HD; i += blockDim.x) dst[i] = 0.0f;
        if (threadIdx.x < G) {
            PM[(static_cast<long long>(r) * NCH + c) * H + hk * G + threadIdx.x] = -INFINITY;
            PL[(static_cast<long long>(r) * NCH + c) * H + hk * G + threadIdx.x] = 0.0f;
        }
        return;
    }
    const int tiles = (min(n - start, CH) + TK8 - 1) / TK8;
    for (int e = threadIdx.x; e < (G + 1) * HD / 8; e += blockDim.x) {
        const int i = e / (HD / 8), v = e % (HD / 8);
        cp16z(&qs[i][8 * v], q + (static_cast<long long>(r) * H + hk * G + min(i, G - 1)) * HD + 8 * v, i < G);
    }
    const int qrow = min(lane % 16, G);   // rows G..15 of the A fragments: zeros, as attn_chunks stages them
    for (int k = threadIdx.x; k < tiles * TK8; k += blockDim.x) {
        const int ki = start + k;
        ids[k] = ki < n ? (ki < R * nsel ? R * sel[ki / R] + ki % R : R * seen + (ki - R * nsel)) : -1;
    }
    __syncthreads();
    const long long rb = (long long) HKV * HD + HKV * (HD / 32) * 2;
    // pair p0 / 2's two tiles of keys and values into buffer buf: a row's 16 code pieces, then its scales
    auto load = [&](int p0, int buf) {
        for (int e = threadIdx.x; e < 2 * 2 * TK8 * (HD / 16 + 1); e += blockDim.x) {
            const int piece = e % (HD / 16 + 1), row = e / (HD / 16 + 1);
            const int k = row % TK8, which = (row / TK8) & 1, ti = p0 + row / (2 * TK8);
            const int key = ti < tiles ? ids[ti * TK8 + k] : -1;
            const uint8_t * src = (which ? kc.v8 : kc.k8) + static_cast<long long>(max(key, 0)) * rb;
            uint8_t * dst = kv[buf * 4 * TK8 + row];
            if (piece < HD / 16) cp16z(dst + 16 * piece, src + hk * HD + 16 * piece, key >= 0);
            else cp16z(dst + HD, src + HKV * HD + hk * (HD / 32) * 2, key >= 0);
        }
        cp_commit();
    };
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
    float o[4][4] = {};   // the eight-warp CTA's o[4 half .. 4 half + 3] of warp `band`
    load(0, 0);
    for (int p0 = 0, it = 0; p0 < tiles; p0 += 2, ++it) {
        const int buf = it & 1;
        const bool ahead = p0 + 2 < tiles, two = p0 + 1 < tiles;
        if (ahead) load(p0 + 2, buf ^ 1);
        if (ahead) cp_wait<1>(); else cp_wait<0>();
        __syncthreads();
        const bool mine = tl == 0 || two;   // a lone last tile: the second group waits
        float s[4] = {};
        float tile_m[2] = {-INFINITY, -INFINITY};
        if (mine) {
            const Row8 * kt = kv + (buf * 2 + tl) * 2 * TK8;
#pragma unroll 4
            for (int ks = 0; ks < HD / 16; ks += 2) {
                uint32_t a0[4], a1[4], b[4];
                ldsm_x4(a0, &qs[qrow][ks * 16 + (lane / 16) * 8]);
                ldsm_x4(a1, &qs[qrow][(ks + 1) * 16 + (lane / 16) * 8]);
                keys16(b, kt[gw * 8 + g], ks, t);
                mma_f32(a0, b[0], b[1], s);
                mma_f32(a1, b[2], b[3], s);
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const bool valid = ids[(p0 + tl) * TK8 + gw * 8 + 2 * t + (e & 1)] >= 0;
                s[e] = valid ? __fmul_rn(s[e], SCALE) : -INFINITY;
                tile_m[e >> 1] = fmaxf(tile_m[e >> 1], s[e]);
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                tile_m[h] = fmaxf(tile_m[h], __shfl_xor_sync(0xffffffffu, tile_m[h], 1));
                tile_m[h] = fmaxf(tile_m[h], __shfl_xor_sync(0xffffffffu, tile_m[h], 2));
                if (t == 0) red_m[tl][gw][g + 8 * h] = tile_m[h];
            }
        }
        __syncthreads();
        // the running max through the pair's first tile, then its second (attn_chunks' step, in order)
        float next_m[2][2], alpha[2][2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = g + 8 * h;
            float mm = m[h];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                next_m[u][h] = mm;
                alpha[u][h] = 1.0f;
                if (u == 1 && !two) break;
                const float tm = fmaxf(fmaxf(red_m[u][0][row], red_m[u][1][row]), fmaxf(red_m[u][2][row], red_m[u][3][row]));
                const bool active = tm != -INFINITY;
                next_m[u][h] = active ? fmaxf(mm, tm) : mm;
                alpha[u][h] = active ? (mm == -INFINITY ? 0.0f : kv8_exp(__fsub_rn(mm, next_m[u][h]))) : 1.0f;
                mm = next_m[u][h];
            }
        }
        if (mine) {
            float rows[2] = {0.0f, 0.0f};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int h = e >> 1;
                const float p = s[e] == -INFINITY ? 0.0f : kv8_exp(__fsub_rn(s[e], next_m[tl][h]));
                rows[h] = __fadd_rn(rows[h], p);
                ps[tl][g + 8 * h][gw * 8 + 2 * t + (e & 1)] = __float2half(p);
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                rows[h] = __fadd_rn(rows[h], __shfl_xor_sync(0xffffffffu, rows[h], 1));
                rows[h] = __fadd_rn(rows[h], __shfl_xor_sync(0xffffffffu, rows[h], 2));
                if (t == 0) red_l[tl][gw][g + 8 * h] = rows[h];
            }
        }
        __syncthreads();
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            if (u == 1 && !two) break;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = g + 8 * h;
                const float sum = __fadd_rn(__fadd_rn(__fadd_rn(red_l[u][0][row], red_l[u][1][row]), red_l[u][2][row]), red_l[u][3][row]);
                l[h] = __fmaf_rn(l[h], alpha[u][h], sum);
                m[h] = next_m[u][h];
            }
#pragma unroll
            for (int qq = 0; qq < 4; ++qq)
#pragma unroll
                for (int e = 0; e < 4; ++e) o[qq][e] = __fmul_rn(o[qq][e], alpha[u][e >> 1]);
            const Row8 * vt = kv + ((buf * 2 + u) * 2 + 1) * TK8;
#pragma unroll
            for (int ks = 0; ks < TK8 / 16; ++ks) {
                uint32_t a[4], b[2][4];
                ldsm_x4(a, &ps[u][lane % 16][ks * 16 + (lane / 16) * 8]);
                pairs_values16(b, vt[0], ks, band, half_, lane);
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    mma_f32(a, b[j][0], b[j][1], o[2 * j]);
                    mma_f32(a, b[j][2], b[j][3], o[2 * j + 1]);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int i = g + 8 * h;
        if (i >= G) continue;
        const long long base = (static_cast<long long>(r) * NCH + c) * H + hk * G + i;
#pragma unroll
        for (int qq = 0; qq < 4; qq += 2) {   // the CTA's o[4 half + qq], o[4 half + qq + 1]
            const float4 v = make_float4(o[qq][2 * h], o[qq + 1][2 * h], o[qq][2 * h + 1], o[qq + 1][2 * h + 1]);
            *reinterpret_cast<float4 *>(PO + base * HD + kv8f::value_at(band, 4 * half_ + qq, 2 * t)) = v;
        }
        if (warp == 0 && t == 0) {
            PM[base] = m[h];
            PL[base] = l[h];
        }
    }
}

// fn_attn_merge_body<true> (gated): a row's chunk partials merged in chunk order, o / l, gate fused
// (adaptation: fp32 merged / (1 + __expf(-gate)) to fp16 out, as the legacy combine_kernel does).
template <class Shape>
__global__ void __launch_bounds__(256) kv8_merge_kernel(const float * __restrict__ PO, const float * __restrict__ PM,
                                                        const float * __restrict__ PL, const float * __restrict__ gate,
                                                        half * __restrict__ out, int NCH)
{
    constexpr int HD = Shape::D, H = Shape::H;
    const int r = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
    float m = -INFINITY, l = 0.0f, o = 0.0f;
    for (int c = 0; c < NCH; ++c) {
        const long long base = (static_cast<long long>(r) * NCH + c) * H + head;
        const float cm = PM[base], cl = PL[base], co = PO[base * HD + d];
        const bool active = cl > 0.0f;
        const float next = active ? fmaxf(m, cm) : m;
        const float a = active ? (m == -INFINITY ? 0.0f : kv8f::kv8_exp(__fsub_rn(m, next))) : 1.0f;
        const float b = active ? kv8f::kv8_exp(__fsub_rn(cm, next)) : 0.0f;
        o = __fmaf_rn(co, b, __fmul_rn(o, a));
        l = __fmaf_rn(cl, b, __fmul_rn(l, a));
        m = next;
    }
    const float merged = __fdiv_rn(o, l);
    const float gt = gate[(static_cast<long long>(r) * H + head) * HD + d];
    out[(static_cast<long long>(r) * H + head) * HD + d] = __float2half(__fdiv_rn(merged, 1.f + __expf(-gt)));
}

// Dynamic shared-memory sizes (bytes), TF's shapes at D = 256.
template <class Shape> constexpr int kv8_pipe_smem() { return 8 * (256 + 8) * 2 + 2 * kv8f::TK8 * kv8f::RB8 + 8 * (kv8f::TK8 + 8) * 2; }
template <class Shape> constexpr int kv8_rows2_smem() { return 16 * (256 + 8) * 2 + 2 * kv8f::TK8 * kv8f::RB8 + 16 * (kv8f::TK8 + 8) * 2; }
template <class Shape> constexpr int kv8_pairs_smem()
{
    constexpr int G = Shape::H / Shape::HKV;
    return (G + 1) * (256 + 8) * 2 + 2 * 2 * 2 * kv8f::TK8 * kv8f::RB8 + 2 * 16 * (kv8f::TK8 + 8) * 2 + 512 * 4;
}

bool kv8_fuse_on()   // TRUSS_TF_KV8_FUSE=0 keeps the legacy kernels as the Row8 reader (default: fused)
{
    static const bool v = [] { const char * e = std::getenv("TRUSS_TF_KV8_FUSE"); return !e || std::atoi(e); }();
    return v;
}

bool mq_on()   // the multi-query prefill kernel; TRUSS_DSA_MQ=0 restores attn_kernel (A/B switch, read once)
{
    static const bool v = [] { const char * e = std::getenv("TRUSS_DSA_MQ"); return !e || std::atoi(e); }();
    return v;
}

template <class Shape> int max_query_cells(int pos0, int T)   // the most cells any query of the chunk attends to
{
    return std::min(pos0 + T, Shape::RATIO * Shape::TOP_BLOCKS + Shape::RATIO - 1);
}

int split_count(int max_cells) { return std::max(1, std::min(MAX_SPLITS, (max_cells + 2 * TILE - 1) / (2 * TILE))); }

}  // namespace

template <class Shape> size_t attention_workspace_bytes(int max_queries)
{
    if (max_queries > SPLIT_ROWS) return 0;
    return (size_t) max_queries * Shape::HKV * MAX_SPLITS * Partial<Shape>::FLOATS * sizeof(float);
}


template <class Shape>
void attention(const half * q, const float * gate, const half * k, const half * v, const int * blocks,
               const int * n_blocks, int pos0, int T, half * out, void * ws, size_t ws_bytes, cudaStream_t stream)
{
    KvCache kc;
    kc.k16 = const_cast<half *>(k), kc.v16 = const_cast<half *>(v);
    attention<Shape>(q, gate, kc, blocks, n_blocks, pos0, T, out, ws, ws_bytes, stream);
}

template <class Shape>
void attention(const half * q, const float * gate, const KvCache & kc, const int * blocks, const int * n_blocks,
               int pos0, int T, half * out, void * ws, size_t ws_bytes, cudaStream_t stream,
               const uint32_t * prod_isign, int8_t * prod_xq, float * prod_amax, int * prod_xsum)
{
    if (T <= 0 || pos0 < 0) throw std::invalid_argument("dsa::attention: bad chunk");
    const size_t smem_split = sizeof(AttnSmem<Shape, true>), smem_full = sizeof(AttnSmem<Shape, false>);
    // the shared-memory attribute is per device: once on each (a layer split runs layers on two devices)
    int dev = 0;
    TRUSS_CUDA(cudaGetDevice(&dev));
    static std::atomic<uint64_t> attr_done{ 0 }, mq_done{ 0 }, kv8_done{ 0 };
    const uint64_t bit = 1ull << (dev & 63);
    if (!(attr_done.load() & bit)) {
        TRUSS_CUDA(cudaFuncSetAttribute(attn_kernel<Shape, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem_full));
        TRUSS_CUDA(cudaFuncSetAttribute(attn_kernel<Shape, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem_split));
        attr_done.fetch_or(bit);
    }
    // X3.2 S7: TensorFold fused8 readers over the Row8 cache (TRUSS_TF_KV8_FUSE=0 keeps the legacy kernels).
    if constexpr (Shape::D == 256 && Shape::H / Shape::HKV <= 8) {
        if (kc.kv8() && kv8_fuse_on() && T > 1) {   // T = 1 decode: the split kernel above (staged Row8 reader)
            if (!(kv8_done.load() & bit)) {
                TRUSS_CUDA(cudaFuncSetAttribute(kv8_pipe_kernel<Shape>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                kv8_pipe_smem<Shape>()));
                TRUSS_CUDA(cudaFuncSetAttribute(kv8_rows2_kernel<Shape>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                kv8_rows2_smem<Shape>()));
                TRUSS_CUDA(cudaFuncSetAttribute(kv8_pairs_kernel<Shape>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                kv8_pairs_smem<Shape>()));
                kv8_done.fetch_or(bit);
            }
            constexpr int H = Shape::H, D = Shape::D, R = Shape::RATIO;
            if (T <= SPLIT_ROWS) {   // decode / verify window: pairs8 chunk partials + merge (TF's ahead rows)
                const int ceil_pos = T == 1 ? decode_ceiling() : 0;
                const int max_cells = max_query_cells<Shape>(ceil_pos > pos0 ? ceil_pos : pos0, T);
                const int NCH = (max_cells + 511) / 512;
                const size_t need = ((size_t) T * NCH * H * D + 2 * (size_t) T * NCH * H) * sizeof(float);
                if (ws_bytes < need) throw std::invalid_argument("dsa::attention: kv8 pairs workspace too small");
                auto * PO = static_cast<float *>(ws);
                float * PM = PO + (size_t) T * NCH * H * D, * PL = PM + (size_t) T * NCH * H;
                kv8_pairs_kernel<Shape><<<dim3(T, Shape::HKV, NCH), 256, kv8_pairs_smem<Shape>(), stream>>>(
                    q, gate, kc, blocks, n_blocks, pos0, PO, PM, PL, NCH);
                kv8_merge_kernel<Shape><<<dim3(T, H), 256, 0, stream>>>(PO, PM, PL, gate, out, NCH);
            } else {   // prefill: dense prefix rows (selection = every block) on rows2, the rest on the pipe
                const int dense_end = std::max(0, std::min(T, R * (Shape::TOP_BLOCKS + 1) - 1 - pos0));
                if (dense_end > 0)
                    kv8_rows2_kernel<Shape><<<dim3((dense_end + 1) / 2, Shape::HKV), 128, kv8_rows2_smem<Shape>(), stream>>>(
                        q, gate, kc, pos0, dense_end, out);
                if (dense_end < T) {
                    const int rows = T - dense_end;
                    kv8_pipe_kernel<Shape><<<dim3(rows, Shape::HKV), 128, kv8_pipe_smem<Shape>(), stream>>>(
                        q + (size_t) dense_end * H * D, gate + (size_t) dense_end * H * D, kc,
                        blocks + (size_t) dense_end * Shape::TOP_BLOCKS, n_blocks + dense_end, pos0 + dense_end,
                        out + (size_t) dense_end * H * D);
                }
            }
            TRUSS_CUDA(cudaGetLastError());
            return;
        }
    }
    const bool use_mq = mq_eligible<Shape>() && mq_on();
    if (T <= SPLIT_ROWS) {
        if (ws_bytes < attention_workspace_bytes<Shape>(T))
            throw std::invalid_argument("dsa::attention: split workspace too small");
        const int ceil_pos = T == 1 ? decode_ceiling() : 0;   // graph decode: splits that cover the ceiling's cells
        const int max_cells = max_query_cells<Shape>(ceil_pos > pos0 ? ceil_pos : pos0, T), S = split_count(max_cells);
        const int per = ((max_cells + S - 1) / S + TILE - 1) / TILE * TILE;   // whole tiles per split
        auto * part = static_cast<float *>(ws);
        // X3.2 S11 (TRUSS_TF_KV8_DIRECT=1): at T==1 read Row8 codes+scales directly (dequant global ->
        // fp16 tile) instead of staging codes in smem first; same values, same split grid.
        static const bool kv8_direct = [] { const char * e = std::getenv("TRUSS_TF_KV8_DIRECT"); return e && std::atoi(e); }();
        const bool direct = kv8_direct && kc.kv8() && T == 1;
        attn_kernel<Shape, true><<<dim3(T, Shape::HKV, S), 32 * ATTN_WARPS, smem_split, stream>>>(
            q, gate, kc, blocks, n_blocks, pos0, out, per, part, nullptr, nullptr, direct);
        if (prod_isign && T == 1 && Shape::H * Shape::D == 4096 && Shape::D == 256)   // X3.2 S4d: combine + out-proj producer
            dense::plain8_attn_combine_produce(part, S, gate, out, Shape::H, Shape::HKV, Shape::D,
                                               (int) Partial<Shape>::FLOATS, prod_isign, prod_xq, prod_amax, prod_xsum,
                                               stream);
        else
            combine_kernel<Shape><<<dim3(T, Shape::HKV, Shape::H / Shape::HKV), 256, 0, stream>>>(part, S, gate, out);
    } else if (use_mq) {
        if constexpr (mq_eligible<Shape>()) {
        if (!(mq_done.load() & bit)) {
            TRUSS_CUDA(cudaFuncSetAttribute(attn_mq_kernel<Shape>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            (int) sizeof(MqSmem<Shape>)));
            mq_done.fetch_or(bit);
        }
        if ((pos0 + T) / Shape::RATIO > 32 * MQ_BM_WORDS) throw std::invalid_argument("dsa::attention: context over the MQ bitmap");
        attn_mq_kernel<Shape><<<dim3((T + MQ - 1) / MQ, Shape::HKV), MQ_THREADS_V<Shape>, sizeof(MqSmem<Shape>), stream>>>(
            q, gate, kc, blocks, n_blocks, pos0, T, out);
        }
    } else {   // also the shapes the MQ kernel does not fit
        attn_kernel<Shape, false><<<dim3(T, Shape::HKV), 32 * ATTN_WARPS, smem_full, stream>>>(
            q, gate, kc, blocks, n_blocks, pos0, out, 0, nullptr, nullptr, nullptr, false);
    }
    TRUSS_CUDA(cudaGetLastError());
}

// I5 (Options::xslot + xslot_mixer): T cross-slot decode rows, one launch per kernel. Row t reads its own slot's
// cache (kvs[t]) at its own position (pos[t]); the split count is the largest over the rows and a row's splits past
// its own count store the neutral state (see attn_kernel), so each row's merge order is what a one-row call gives.
// attn_mq_kernel is deliberately not used: it shares one cache base and one tail range across its MQ rows, which is
// wrong when rows sit in different slots at different lengths (its union bitmap is also fixed-size).
template <class Shape>
void attention_rows(const half * q, const float * gate, const KvCache * kvs, const int * pos, const int * pos_h,
                    const int * blocks, const int * n_blocks, int T, half * out, void * ws, size_t ws_bytes,
                    cudaStream_t stream)
{
    if (T <= 0 || T > SPLIT_ROWS) throw std::invalid_argument("dsa::attention_rows: T must be 1 .. SPLIT_ROWS");
    for (int t = 0; t < T; ++t)
        if (pos_h[t] < 0) throw std::invalid_argument("dsa::attention_rows: negative row position");
    const size_t smem_split = sizeof(AttnSmem<Shape, true>);
    int dev = 0;
    TRUSS_CUDA(cudaGetDevice(&dev));
    static std::atomic<uint64_t> attr_done{ 0 };
    const uint64_t bit = 1ull << (dev & 63);
    if (!(attr_done.load() & bit)) {
        TRUSS_CUDA(cudaFuncSetAttribute(attn_kernel<Shape, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        (int) smem_split));
        attr_done.fetch_or(bit);
    }
    if (ws_bytes < attention_workspace_bytes<Shape>(T))
        throw std::invalid_argument("dsa::attention_rows: split workspace too small");
    int S = 1;
    for (int t = 0; t < T; ++t) S = std::max(S, split_count(max_query_cells<Shape>(pos_h[t], 1)));
    auto * part = static_cast<float *>(ws);
    attn_kernel<Shape, true><<<dim3(T, Shape::HKV, S), 32 * ATTN_WARPS, smem_split, stream>>>(
        q, gate, KvCache{}, blocks, n_blocks, 0, out, 0, part, pos, kvs, false);
    combine_kernel<Shape><<<dim3(T, Shape::HKV, Shape::H / Shape::HKV), 256, 0, stream>>>(part, S, gate, out);
    TRUSS_CUDA(cudaGetLastError());
}


template <class Shape> void attention_pos_kernels(PosKernel * out, int & n)
{
    // S7: graph decode is T = 1, which keeps the split kernel (staged Row8 reader); pairs8 (T >= 2) runs
    // eager only, so the pos0 registration is attn_kernel's in both modes.
    out[n++] = { (void *) attn_kernel<Shape, true>, 5, 12 };   // pos0 is argument 5 of 12
}
template void attention_pos_kernels<FlashNext>(PosKernel *, int &);
template void attention_pos_kernels<Q4Lite>(PosKernel *, int &);

template size_t attention_workspace_bytes<FlashNext>(int);
template void attention<FlashNext>(const half *, const float *, const half *, const half *, const int *, const int *,
                                   int, int, half *, void *, size_t, cudaStream_t);
template void attention<FlashNext>(const half *, const float *, const KvCache &, const int *, const int *, int, int,
                                   half *, void *, size_t, cudaStream_t, const uint32_t *, int8_t *, float *, int *);
// dense_hybrid's attention shape (src/model/dense_hybrid/attn.cu): every causal cell selected through the block list,
// so the sparse path is the dense one and attention_rows (the batched cross-slot kernel) is never called for it.
template size_t attention_workspace_bytes<PawDense>(int);
template void attention<PawDense>(const half *, const float *, const KvCache &, const int *, const int *, int, int,
                                  half *, void *, size_t, cudaStream_t, const uint32_t *, int8_t *, float *, int *);
template void attention_rows<FlashNext>(const half *, const float *, const KvCache *, const int *, const int *,
                                        const int *, const int *, int, half *, void *, size_t, cudaStream_t);
template void attention_rows<Q4Lite>(const half *, const float *, const KvCache *, const int *, const int *,
                                        const int *, const int *, int, half *, void *, size_t, cudaStream_t);
template size_t attention_workspace_bytes<Q4Lite>(int);
template void attention<Q4Lite>(const half *, const float *, const half *, const half *, const int *, const int *,
                                int, int, half *, void *, size_t, cudaStream_t);
template void attention<Q4Lite>(const half *, const float *, const KvCache &, const int *, const int *, int, int,
                                half *, void *, size_t, cudaStream_t, const uint32_t *, int8_t *, float *, int *);

}  // namespace truss::dsa

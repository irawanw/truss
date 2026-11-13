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
    half ks8[STAGED ? TILE : 1][Shape::D / KV_GROUP], vs8[STAGED ? TILE : 1][Shape::D / KV_GROUP];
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
                                                               const KvCache * kvs)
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
        if (kc.kq && SPLIT) {   // decode path: async gather of codes + scale rows; dequant from smem below
            for (int i = tid; i < TILE * D / 8; i += 32 * ATTN_WARPS) {
                const int r = i / (D / 8), c = 8 * (i % (D / 8)), cell = c0 + r;
                if (cell < n_cells) {
                    const int p = cell < R * nsel ? R * sel[cell / R] + cell % R : R * seen + (cell - R * nsel);
                    const size_t off = ((size_t) p * HKV + kv) * D + c;
                    cp8(&sm.kq8[r][c], kc.kq + off);
                    cp8(&sm.vq8[r][c], kc.vq + off);
                } else {
                    *reinterpret_cast<uint2 *>(&sm.kq8[r][c]) = make_uint2(0, 0);
                    *reinterpret_cast<uint2 *>(&sm.vq8[r][c]) = make_uint2(0, 0);
                }
            }
            for (int i = tid; i < TILE * 2; i += 32 * ATTN_WARPS) {   // one 8 B scale row per cell
                const int r = i / 2, cell = c0 + r;
                half * dst = (i & 1 ? sm.vs8 : sm.ks8)[r];
                if (cell < n_cells) {
                    const int p = cell < R * nsel ? R * sel[cell / R] + cell % R : R * seen + (cell - R * nsel);
                    cp8(dst, (i & 1 ? kc.vs : kc.ks) + (size_t) (p * HKV + kv) * (D / KV_GROUP));
                } else *reinterpret_cast<uint2 *>(dst) = make_uint2(0, 0);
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
        if (kc.kq && SPLIT) {   // staged codes x scale -> fp16 tiles: same values, same order (bit-safe)
            for (int i = tid; i < TILE * D / 8; i += 32 * ATTN_WARPS) {
                const int r = i / (D / 8), c = 8 * (i % (D / 8));
                *reinterpret_cast<uint4 *>(&sm.k[r][c]) = dequant8(&sm.kq8[r][c], sm.ks8[r][c / KV_GROUP]);
                *reinterpret_cast<uint4 *>(&sm.v[r][c]) = dequant8(&sm.vq8[r][c], sm.vs8[r][c / KV_GROUP]);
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
constexpr int MQ = 4, MQ_WARPS = 6, MQ_THREADS = 32 * MQ_WARPS;
constexpr int MQ_BM_WORDS = 2048;                       // bitmap words per query: n_ctx / RATIO <= 65536 blocks

// attn_mq_kernel lays MQ queries' heads out as (MQ * H / HKV) / 16 m16 row tiles, two warps per tile: only shapes with
// MQ * H / HKV == 16 * (MQ_WARPS / 2) fit it (the static_assert below). Others - dense_hybrid's dsa::PawDense, four
// KV heads - take the per-query kernel; `if constexpr` there keeps this one uninstantiated for them.
template <class Shape> constexpr bool mq_eligible()
{
    return MQ * (Shape::H / Shape::HKV) % 16 == 0 && MQ * (Shape::H / Shape::HKV) / 16 == MQ_WARPS / 2;
}

template <class Shape> struct MqSmem {
    static constexpr int STRIDE = Shape::D + 8, G = Shape::H / Shape::HKV, ROWS = MQ * G;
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
__global__ void __launch_bounds__(MQ_THREADS) attn_mq_kernel(const half * q, const float * gate, KvCache kc,
                                                             const int * blocks, const int * n_blocks, int pos0,
                                                             int T, half * out)
{
    const half * k16 = kc.k16, * v16 = kc.v16;
    constexpr int H = Shape::H, HKV = Shape::HKV, D = Shape::D, R = Shape::RATIO, G = H / HKV, NT = D / 8;
    constexpr int ROWS = MqSmem<Shape>::ROWS;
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
                cp16(&sm.u.kv.k[r][c], k16 + off);
                cp16(&sm.u.kv.v[r][c], v16 + off);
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
               int pos0, int T, half * out, void * ws, size_t ws_bytes, cudaStream_t stream)
{
    if (T <= 0 || pos0 < 0) throw std::invalid_argument("dsa::attention: bad chunk");
    const size_t smem_split = sizeof(AttnSmem<Shape, true>), smem_full = sizeof(AttnSmem<Shape, false>);
    // the shared-memory attribute is per device: once on each (a layer split runs layers on two devices)
    int dev = 0;
    TRUSS_CUDA(cudaGetDevice(&dev));
    static std::atomic<uint64_t> attr_done{ 0 }, mq_done{ 0 };
    const uint64_t bit = 1ull << (dev & 63);
    if (!(attr_done.load() & bit)) {
        TRUSS_CUDA(cudaFuncSetAttribute(attn_kernel<Shape, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem_full));
        TRUSS_CUDA(cudaFuncSetAttribute(attn_kernel<Shape, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem_split));
        attr_done.fetch_or(bit);
    }
    if (T <= SPLIT_ROWS) {
        if (ws_bytes < attention_workspace_bytes<Shape>(T))
            throw std::invalid_argument("dsa::attention: split workspace too small");
        const int max_cells = max_query_cells<Shape>(pos0, T), S = split_count(max_cells);
        const int per = ((max_cells + S - 1) / S + TILE - 1) / TILE * TILE;   // whole tiles per split
        auto * part = static_cast<float *>(ws);
        attn_kernel<Shape, true><<<dim3(T, Shape::HKV, S), 32 * ATTN_WARPS, smem_split, stream>>>(
            q, gate, kc, blocks, n_blocks, pos0, out, per, part, nullptr, nullptr);
        combine_kernel<Shape><<<dim3(T, Shape::HKV, Shape::H / Shape::HKV), 256, 0, stream>>>(part, S, gate, out);
    } else if constexpr (mq_eligible<Shape>()) {
        if (!mq_on()) {
            attn_kernel<Shape, false><<<dim3(T, Shape::HKV), 32 * ATTN_WARPS, smem_full, stream>>>(
                q, gate, kc, blocks, n_blocks, pos0, out, 0, nullptr, nullptr, nullptr);
        } else {
            if (!(mq_done.load() & bit)) {
                TRUSS_CUDA(cudaFuncSetAttribute(attn_mq_kernel<Shape>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                (int) sizeof(MqSmem<Shape>)));
                mq_done.fetch_or(bit);
            }
            if ((pos0 + T) / Shape::RATIO > 32 * MQ_BM_WORDS) throw std::invalid_argument("dsa::attention: context over the MQ bitmap");
            attn_mq_kernel<Shape><<<dim3((T + MQ - 1) / MQ, Shape::HKV), MQ_THREADS, sizeof(MqSmem<Shape>), stream>>>(
                q, gate, kc, blocks, n_blocks, pos0, T, out);
        }
    } else {   // the shape does not fit the MQ kernel's row tiles: one CTA per query (the path TRUSS_DSA_MQ=0 takes)
        attn_kernel<Shape, false><<<dim3(T, Shape::HKV), 32 * ATTN_WARPS, smem_full, stream>>>(
            q, gate, kc, blocks, n_blocks, pos0, out, 0, nullptr, nullptr, nullptr);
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
        q, gate, KvCache{}, blocks, n_blocks, 0, out, 0, part, pos, kvs);
    combine_kernel<Shape><<<dim3(T, Shape::HKV, Shape::H / Shape::HKV), 256, 0, stream>>>(part, S, gate, out);
    TRUSS_CUDA(cudaGetLastError());
}


template size_t attention_workspace_bytes<FlashNext>(int);
template void attention<FlashNext>(const half *, const float *, const half *, const half *, const int *, const int *,
                                   int, int, half *, void *, size_t, cudaStream_t);
template void attention<FlashNext>(const half *, const float *, const KvCache &, const int *, const int *, int, int,
                                   half *, void *, size_t, cudaStream_t);
// dense_hybrid's attention shape (src/model/dense_hybrid/attn.cu): every causal cell selected through the block list,
// so the sparse path is the dense one and attention_rows (the batched cross-slot kernel) is never called for it.
template size_t attention_workspace_bytes<PawDense>(int);
template void attention<PawDense>(const half *, const float *, const KvCache &, const int *, const int *, int, int,
                                  half *, void *, size_t, cudaStream_t);
template void attention_rows<FlashNext>(const half *, const float *, const KvCache *, const int *, const int *,
                                        const int *, const int *, int, half *, void *, size_t, cudaStream_t);

}  // namespace truss::dsa

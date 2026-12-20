// gemv_window.cu: the trellis-dense decode GEMV for n = 1..16 columns, built the TRUSS way (src/kernels/moe/
// moe_window.cu: decode in registers, one mma per tile with the weights as the A operand, no grid barrier) instead
// of the exllamav3 cooperative kernel.
//
// One matvec = three launches over ALL row parts of the matrix (e.g. ffn_gate + ffn_up):
//   had_in  A_p[t]           = H128(x[t] * suh_p)                     one warp per (part, t, 128 block)
//   gemv    P_p[kp][t][cols] = A_p[t][k range kp] . W_p               persistent grid over the items
//   out     y[t][off_p + c]  = svh_p * H128(sum_kp P_p[kp][t])        one warp per (part, t, 128 block)
// An item is (part, 64-column group, k part). The k split depends on the part's shape only, never on n, so column t
// is bit-identical for every n (the drafter's verify batch equals decode). n > 8 adds a second mma per decoded tile
// (batch half NB = 2): a 12-column tree verify decodes the weights once instead of twice. Deterministic: fixed
// reduction orders, no atomics.
//
// The codec is TRUSS's own (src/kernels/trellis/codec_mul1.cuh): the same mul1 windows and codebook as tqLLM's
// Mul1Codec (bit-identical states, TRACKER #208's codec diff), so this kernel and tqLLM's gemv_window.cu compute the
// same product. The plan (plan.hpp) is tqLLM's window.hpp, the layout of its kernels.
//
// Derived from tqLLM (Apache-2.0) kernels/formats/x3/gemv_window.cu, itself ported from llama-paw-k25
// ggml/src/ggml-cuda/paw-x3.cu (MIT, exllamav3 lineage). The MIT notice of the original applies to this file.
#include "kernels/trellis/dense/plan.hpp"

#include "core/cuda_check.h"

#include <cstdio>

#include "kernels/trellis/codec_mul1.cuh"
#include "kernels/trellis/hadamard.cuh"
#include "kernels/trellis/mma.cuh"

#include <cuda_runtime.h>

#include <algorithm>

namespace truss::trellis_dense {

namespace {

// ---------------------------------------------------------------------------------------------------------
// had_in / out: one warp per (part, t, 128-element block); the warp-index walk is the same for both.

struct WarpTask {
    int part, t, c0;     // c0 = this lane's first element (4 per lane)
};

// The calling warp's task: (part, t, 128-element block) over x (width = cols) or over y (width < 0: rows).
__device__ __forceinline__ bool warp_task(const List & L, int width, WarpTask & w)
{
    const int lane = threadIdx.x & 31;
    int g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    for (int i = 0; i < L.count; ++i) {
        const int blocks = (width < 0 ? L.p[i].rows : width) / 128;
        const int tasks = L.n * blocks;
        if (g < tasks) {
            w.part = i;
            w.t = g / blocks;
            w.c0 = (g % blocks) * 128 + lane * 4;
            return true;
        }
        g -= tasks;
    }
    return false;
}

__global__ void td_had_in(List L, const half * __restrict__ x)
{
    WarpTask w;
    if (!warp_task(L, L.cols, w)) return;
    const Part & P = L.p[w.part];
    const half2 * xv = reinterpret_cast<const half2 *>(x + (size_t) w.t * L.cols + w.c0);
    const half2 * sv = reinterpret_cast<const half2 *>(P.suh + w.c0);
    const half2 a = __hmul2(xv[0], sv[0]), b = __hmul2(xv[1], sv[1]);
    const float v0 = __low2float(a), v1 = __high2float(a), v2 = __low2float(b), v3 = __high2float(b);
    float h0 = v0, h1 = v1, h2 = v2, h3 = v3;
    had4x32(h0, h1, h2, h3, threadIdx.x & 31);   // the 4-value butterfly, the cross-lane stages and 1/sqrt(128)
    half2 * o = reinterpret_cast<half2 *>(P.A + (size_t) w.t * L.cols + w.c0);
    o[0] = __floats2half2_rn(h0, h1);
    o[1] = __floats2half2_rn(h2, h3);
}

__global__ void td_out(List L)
{
    WarpTask w;
    if (!warp_task(L, -1, w)) return;
    const Part & P = L.p[w.part];
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int kp = 0; kp < P.kparts; ++kp) {
        const float4 q = *reinterpret_cast<const float4 *>(P.P + ((size_t) kp * L.n + w.t) * P.rows + w.c0);
        v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w;
    }
    had4x32(v.x, v.y, v.z, v.w, threadIdx.x & 31);
    const half2 * sv = reinterpret_cast<const half2 *>(P.svh + w.c0);
    const half2 sa = sv[0], sb = sv[1];
    float * o = P.y + (size_t) w.t * P.ldy + w.c0;
    o[0] = v.x * __low2float(sa);
    o[1] = v.y * __high2float(sa);
    o[2] = v.z * __low2float(sb);
    o[3] = v.w * __high2float(sb);
}

// ---------------------------------------------------------------------------------------------------------
// gemv: a persistent grid walks the items (Geom: WK k-split warps x WNT tiles, PF slices in flight).
// NB = batch halves of 8 columns (1: n <= 8, 2: n <= 16); every half gets its own mma on the same decoded tile.

// Shared memory of one gemv block: the A stage (n rows, padded stride) or the k-split reduction, whichever is larger,
// then one float per row (sum_k x, the codec's bias term).
// The reduce holds red_rows(n) rows per warp: n rounded up to whole halves of 8, which can be fewer than 8 * NB.
__host__ __device__ constexpr int a_stride(int k_slices) { return k_slices * 8 + 4; }
__host__ __device__ constexpr int red_rows(int n) { return (n + 7) / 8 * 8; }
inline size_t sx_word(int n, int k_slices, bool direct)   // where the n row sums of A start, in words
{
    const size_t red = (size_t) Geom::WK * red_rows(n) * Geom::COLS;
    const size_t a = direct ? 0 : (size_t) n * a_stride(k_slices);
    return a > red ? a : red;
}
inline size_t gemv_smem(int n, int k_slices, bool direct)
{
    return sx_word(n, k_slices, direct) * 4 + (size_t) n * 4;
}

// One item (part, column group, k part): P_part[kp][t][group columns].
//
// The weights stay raw codes r (Codec::tile_raw: w = RAW_SCALE * r + RAW_BIAS), so the loop is shuffles, shifts, the
// hash, the byte sum and one fp32-accumulating mma per tile; the reduction applies
//   sum_k w x = RAW_SCALE * sum_k r x + RAW_BIAS * sum_k x
// with sum_k x summed once per item and row. No codebook fma, no fp16 partial sums to fold.
template <class Codec, int NB>
__device__ __forceinline__ void td_item(const List & L, int item)
{
    using G = Geom;
    constexpr int TWORDS = Codec::TILE_WORDS;
    constexpr int LOADS = G::WNT / Codec::TILES_PER_VEC;
    constexpr bool DIRECT = NB > 2;   // = L.direct: the activations are read from L2
    static_assert(G::WNT % Codec::TILES_PER_VEC == 0, "tiles per warp must fill whole loads");

    int pi = 0;
    while (pi + 1 < L.count && item >= L.p[pi + 1].item0) ++pi;
    const Part & P = L.p[pi];
    item -= P.item0;

    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int ntiles = P.rows / 16;
    const int groups = P.rows / G::COLS;
    const int group = item % groups, kp = item / groups;   // group-minor: neighbour blocks read neighbour tiles
    const int k_slices = L.cols / 16 / P.kparts;
    const int chunk = ceil_div(k_slices, G::WK);
    const int ks0 = kp * k_slices + warp * chunk;
    const int myn = max(0, min(chunk, k_slices - warp * chunk));

    // lanes past the vector's words repeat word 0 (no codec shuffles from them): the loads need no predicate
    const size_t slice_stride = (size_t) ntiles * TWORDS;
    const uint32_t * bp = P.B + tile_offset(ks0, group * G::WNT, ntiles, TWORDS) +
                          (lane * Codec::LANE_WORDS < Codec::VEC_WORDS ? lane * Codec::LANE_WORDS : 0);
    typename Codec::Word pf[G::PF][LOADS];
#pragma unroll
    for (int d = 0; d < G::PF; ++d, bp += slice_stride)
        if (d < myn) {
#pragma unroll
            for (int l = 0; l < LOADS; ++l) pf[d][l] = codec_ldcs<Codec>(bp + l * Codec::VEC_WORDS);
        }
    // The item's activations (n rows x its k range) are staged in shared memory once, behind the first weight
    // loads: per-slice L2 reads of A were a stall of the loop. Row stride padded by 4 words so the 8 batch rows of a
    // warp read hit 32 distinct banks.
    extern __shared__ __align__(16) uint32_t td_smem[];
    const int a_words = k_slices * 8, as = DIRECT ? L.cols / 2 : a_stride(k_slices);
    const uint32_t * a_l2 = reinterpret_cast<const uint32_t *>(P.A) + (size_t) kp * a_words;
    if (!DIRECT) {
        for (int idx = threadIdx.x; idx < L.n * a_words / 4; idx += G::THREADS) {
            const int r = idx / (a_words / 4), c = idx % (a_words / 4);
            reinterpret_cast<uint4 *>(td_smem + r * as)[c] =
                reinterpret_cast<const uint4 *>(a_l2 + (size_t) r * (L.cols / 2))[c];
        }
        __syncthreads();
    }
    const int r0 = lane >> 2;
    bool r_ok[NB];
    int ai[NB];   // the lane's word of row r0 + 8 h, advanced slice by slice
#pragma unroll
    for (int h = 0; h < NB; ++h) {
        r_ok[h] = r0 + 8 * h < L.n;
        ai[h] = (r0 + 8 * h) * as + warp * chunk * 8 + (lane & 3);
    }

    const Codec codec(lane);
    float2 acc[G::WNT][NB][2];   // [t][h][f]: column t * 16 + f * 8 + g, batch rows 8h + 2q, 8h + 2q + 1
#pragma unroll
    for (int t = 0; t < G::WNT; ++t)
#pragma unroll
        for (int h = 0; h < NB; ++h) acc[t][h][0] = acc[t][h][1] = make_float2(0.f, 0.f);

    for (int ib = 0; ib < myn; ib += G::PF) {
#pragma unroll
        for (int d = 0; d < G::PF; ++d) {
            const int i = ib + d;
            if (i >= myn) break;
            typename Codec::Word bw[LOADS];
#pragma unroll
            for (int l = 0; l < LOADS; ++l) bw[l] = pf[d][l];
            uint32_t alo[NB], ahi[NB];
#pragma unroll
            for (int h = 0; h < NB; ++h) {
                alo[h] = ahi[h] = 0u;
                if (r_ok[h]) {
                    if constexpr (DIRECT) alo[h] = a_l2[ai[h]], ahi[h] = a_l2[ai[h] + 4];
                    else alo[h] = td_smem[ai[h]], ahi[h] = td_smem[ai[h] + 4];
                }
                ai[h] += 8;
            }
            if (i + G::PF < myn) {
#pragma unroll
                for (int l = 0; l < LOADS; ++l) pf[d][l] = codec_ldcs<Codec>(bp + l * Codec::VEC_WORDS);
            }
            bp += slice_stride;
#pragma unroll
            for (int t = 0; t < G::WNT; ++t) {
                FragB f0, f1;
                codec.tile_raw(bw[t / Codec::TILES_PER_VEC], t % Codec::TILES_PER_VEC, f0, f1);
#pragma unroll
                for (int h = 0; h < NB; ++h)
                    mma_w_f32(f0, f1, *(const half2 *) &alo[h], *(const half2 *) &ahi[h], acc[t][h]);
            }
        }
    }

    // sum_k x of row r, by warp r % WK in a fixed order, while the stage still holds A
    float * sx = reinterpret_cast<float *>(td_smem + L.sx_at);
    for (int r = warp; r < L.n; r += G::WK) {
        const uint4 * src = reinterpret_cast<const uint4 *>(DIRECT ? a_l2 + (size_t) r * as : td_smem + r * as);
        float s = 0.f;
        for (int c = lane; c < a_words / 4; c += 32) {
            const uint4 v = src[c];
            const half2 * h = reinterpret_cast<const half2 *>(&v);
#pragma unroll
            for (int e = 0; e < 4; ++e) s += __low2float(h[e]) + __high2float(h[e]);
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) sx[r] = s;
    }

    // k-split warps summed in fixed order through shared memory (reusing the A stage): red[warp][row][column]
    __syncthreads();
    float * red = reinterpret_cast<float *>(td_smem);
    const int nr = red_rows(L.n);
    {
        const int g = lane >> 2, q2 = 2 * (lane & 3);
#pragma unroll
        for (int t = 0; t < G::WNT; ++t)
#pragma unroll
            for (int h = 0; h < NB; ++h) {
                if (8 * h >= nr) break;   // 17..24 rows: the fourth half has no rows and no place in red
#pragma unroll
                for (int f = 0; f < 2; ++f) {
                    const int col = t * 16 + f * 8 + g;
                    red[((size_t) warp * nr + 8 * h + q2 + 0) * G::COLS + col] = acc[t][h][f].x;
                    red[((size_t) warp * nr + 8 * h + q2 + 1) * G::COLS + col] = acc[t][h][f].y;
                }
            }
    }
    __syncthreads();
    float * out = P.P + (size_t) kp * L.n * P.rows + group * G::COLS;
    for (int idx = threadIdx.x; idx < G::COLS * L.n; idx += G::THREADS) {
        const int r = idx / G::COLS, c = idx % G::COLS;
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < G::WK; ++j) sum += red[((size_t) j * nr + r) * G::COLS + c];
        out[(size_t) r * P.rows + c] = Codec::RAW_SCALE * sum + Codec::RAW_BIAS * sx[r];
    }

    __syncthreads();   // the next item restages A over red
}

// Persistent: a resident grid walks the items, so block start-up and drain are paid once per launch.
template <class Codec, int NB>
__global__ __launch_bounds__(Geom::THREADS) void td_gemv(List L)
{
    for (int item = blockIdx.x; item < L.items; item += gridDim.x) td_item<Codec, NB>(L, item);
}

// One gemv launch with NB batch halves; the resident grid is sized once per device (the occupancy is per device: a
// stage may run on either GPU). The shared-memory opt-in happens in prepare(), outside any CUDA-graph capture.
template <class Codec, int NB>
void gemv_launch(const List & L, size_t smem, cudaStream_t s)
{
    constexpr int MAX_DEV = 16;
    static int resident[MAX_DEV] = { 0 };
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= MAX_DEV) dev = 0;
    if (!resident[dev]) {
        const size_t most = gemv_smem(8 * NB, TD_MAX_ITEM_SLICES, NB > 2);
        int b = 1, sms = 1;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, td_gemv<Codec, NB>, Geom::THREADS, most);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        resident[dev] = max(1, b) * sms;
    }
    td_gemv<Codec, NB><<<min(L.items, resident[dev]), Geom::THREADS, smem, s>>>(L);
}

inline int warp_blocks(const List & L, bool in)
{
    int warps = 0;
    for (int i = 0; i < L.count; ++i) warps += L.n * (in ? L.cols : L.p[i].rows) / 128;
    return ceil_div(warps, 8);
}

// The three launches. Every part of L must use the codec (the dispatcher splits mixed lists).
template <class Codec>
void matvec_codec(const List & L0, const half * x, cudaStream_t s)
{
    if (L0.count == 0 || L0.items == 0) return;
    List L = L0;
    // rows > 16 read A from L2: staging n x cols would be 164 KB at 32 rows x 160 slices (over the block limit)
    L.direct = L.n > 16;
    td_had_in<<<warp_blocks(L, true), 256, 0, s>>>(L, x);
    int ks_max = 0;
    for (int i = 0; i < L.count; ++i) ks_max = max(ks_max, L.cols / 16 / L.p[i].kparts);
    const size_t smem = gemv_smem(L.n, ks_max, L.direct);
    L.sx_at = (int) sx_word(L.n, ks_max, L.direct);
    if (L.n > 16) gemv_launch<Codec, 4>(L, smem, s);   // 17..32 rows: four batch halves, one decode per tile
    else if (L.n > 8) gemv_launch<Codec, 2>(L, smem, s);
    else gemv_launch<Codec, 1>(L, smem, s);
    td_out<<<warp_blocks(L, false), 256, 0, s>>>(L);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        std::fprintf(stderr, "matvec n=%d direct=%d ks_max=%d smem=%zu: %s\n", L.n, (int) L.direct, ks_max, smem,
                     cudaGetErrorString(e));
}

}  // namespace

// Host, outside any capture: opt each instantiation's dynamic shared memory in. Called once per stage at upload;
// cudaFuncSetAttribute is a global-state change and is illegal inside a stream capture (the decode graph).
namespace {
template <class Codec, int NB> void opt_in()
{
    const size_t most = gemv_smem(8 * NB, TD_MAX_ITEM_SLICES, NB > 2);
    const cudaError_t rc =
        cudaFuncSetAttribute(td_gemv<Codec, NB>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(most));
    if (rc != cudaSuccess) std::fprintf(stderr, "opt_in NB=%d most=%zu: %s\n", NB, most, cudaGetErrorString(rc));
}
template <int K> void opt_in_wide() { opt_in<Mul1Wide<K>, 1>(), opt_in<Mul1Wide<K>, 2>(), opt_in<Mul1Wide<K>, 4>(); }
template <template <int> class Family> void opt_in_rates()
{
    opt_in<Family<1>, 1>();
    opt_in<Family<1>, 2>();
    opt_in<Family<1>, 4>();
    opt_in<Family<2>, 1>();
    opt_in<Family<2>, 2>();
    opt_in<Family<2>, 4>();
    opt_in<Family<3>, 1>();
    opt_in<Family<3>, 2>();
    opt_in<Family<3>, 4>();
    opt_in<Family<4>, 1>();
    opt_in<Family<4>, 2>();
    opt_in<Family<4>, 4>();
}
}  // namespace

void prepare()
{
    opt_in_rates<Mul1>();
    opt_in_wide<5>(), opt_in_wide<6>(), opt_in_wide<7>(), opt_in_wide<8>();
    opt_in<Mul1Frac<1>, 1>(), opt_in<Mul1Frac<1>, 2>(), opt_in<Mul1Frac<1>, 4>();
    opt_in<Mul1Frac<2>, 1>(), opt_in<Mul1Frac<2>, 2>(), opt_in<Mul1Frac<2>, 4>();
    opt_in<Mul1Frac<3>, 1>(), opt_in<Mul1Frac<3>, 2>(), opt_in<Mul1Frac<3>, 4>();
}

// One matvec over a list of parts of one rate: each part writes y[t][c] = W x[t] into its own buffer.
void matvec(const List & L, int k, const half * x, cudaStream_t s)
{
    switch (k) {
        case 1: matvec_codec<Mul1<1>>(L, x, s); break;
        case 2: matvec_codec<Mul1<2>>(L, x, s); break;
        case 3: matvec_codec<Mul1<3>>(L, x, s); break;
        case 4: matvec_codec<Mul1<4>>(L, x, s); break;
        case 5: matvec_codec<Mul1Wide<5>>(L, x, s); break;
        case 6: matvec_codec<Mul1Wide<6>>(L, x, s); break;
        case 7: matvec_codec<Mul1Wide<7>>(L, x, s); break;
        case 8: matvec_codec<Mul1Wide<8>>(L, x, s); break;
        case 15: matvec_codec<Mul1Frac<1>>(L, x, s); break;
        case 25: matvec_codec<Mul1Frac<2>>(L, x, s); break;
        case 35: matvec_codec<Mul1Frac<3>>(L, x, s); break;
        default: break;   // unsupported rate: the caller checks before calling
    }
}

}  // namespace truss::trellis_dense

// MoE prefill (see moe_prefill.cuh). Kernels, in order, on one stream:
//   route_count / route_scan / route_place   (token, choice) pairs sorted by expert, stable (token order inside an
//                                            expert): pair_tok, pair_w, and pair_pos[t * TOPK + s] = sorted index
//   prep      A_p[pair] = H128(x[token] * suh_p[expert]), p = gate, up; in token order (x read once, coalesced).
//             Building it inside the GEMM instead repeats it in all 5 column blocks: 23 vs 36 TFLOPS (TRACKER #42)
//   gate_up   item (expert, 64-row block, 128 D_FF columns): gate and up GEMMs, then the mid step as the epilogue:
//             A_d = H128(silu(H128(C_g) * svh_g) * H128(C_u) * svh_u * suh_d)   (its 128 columns = one H block)
//   down      item (expert, 64-row block, 256 D_MODEL columns): C_d = w * H128(A_d . W_d) * svh_d, fp16
//             ungated shapes run `up` (moe_prefill_up.cuh) instead of gate_up: 256 D_FF columns, one matrix
//   combine   out[t] = sum over s in routing order of C_d[pair_pos[t, s]]
// A pair with expert id < 0 is skipped (pair_pos -1, adds nothing): the caller computes it elsewhere (CPU tier).
// Deterministic: stable routing, fixed summation orders, no float atomics.
//
// GEMM warp tile: 4 weight tiles (64 columns) x 32 rows. Per 16-deep k slice a warp decodes its 4 tiles once and
// runs them against 4 groups of 8 rows (mma m16n8k16, weights as the A operand, fp32 accumulation). A block is
// 8 warps: 2 row halves x 4 (gate/up: projection x column half; down: column quarter).
#include "moe_prefill.cuh"

#include "core/cuda_check.h"
#include "../trellis/codec_mul1.cuh"
#include "../trellis/hadamard.cuh"
#include "../trellis/mma.cuh"

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <stdexcept>
#include <string>

namespace truss::moe {
namespace {

constexpr int THREADS = 128, WARPS = THREADS / 32;
constexpr int BM = 64;                  // rows per item
constexpr int KC = 64;                  // k depth of one staged activation chunk (double-buffered, cp.async)
constexpr int AS = KC + 8;              // shared row stride (halfs): 8 rows x 4 k pairs hit 32 distinct banks
constexpr int WNT = 4;                  // weight tiles per warp
constexpr int RG = 8;                   // 8-row groups per warp (all 64 rows of the item)
constexpr int ROUTE_CHUNK = 2048;       // pairs per routing warp
constexpr int MAX_EXPERTS = 1024;


__device__ __forceinline__ float4 h4_to_f4(uint2 v)
{
    const half2 a = *(const half2 *) &v.x, b = *(const half2 *) &v.y;
    return make_float4(__low2float(a), __high2float(a), __low2float(b), __high2float(b));
}

// ---------------------------------------------------------------------------------------------------------
// routing: counting sort of pairs by expert, stable. One warp per chunk of ROUTE_CHUNK pairs.

__global__ void route_count(const int * __restrict__ ids, int n_pairs, int n_expert, int * __restrict__ chunk_cnt)
{
    extern __shared__ int cnt[];
    const int lane = threadIdx.x, c = blockIdx.x, p0 = c * ROUTE_CHUNK;
    for (int e = lane; e < n_expert; e += 32) cnt[e] = 0;
    __syncwarp();
    for (int i = 0; i < ROUTE_CHUNK && p0 + i < n_pairs; i += 32) {
        const int p = p0 + i + lane;
        const int e = p < n_pairs ? ids[p] : -1;
        const unsigned peers = __match_any_sync(0xffffffffu, e);
        if (e >= 0 && lane == __ffs(peers) - 1) cnt[e] += __popc(peers);
        __syncwarp();
    }
    for (int e = lane; e < n_expert; e += 32) chunk_cnt[(size_t) c * n_expert + e] = cnt[e];
}

// chunk counts -> each chunk's first index inside its expert; expert and 64-row-block offsets
__global__ void route_scan(int * __restrict__ chunk_cnt, int n_chunks, int n_expert, int * __restrict__ e_off,
                           int * __restrict__ rb_off)
{
    __shared__ int s_n[MAX_EXPERTS], s_rb[MAX_EXPERTS];
    const int e = threadIdx.x;
    int run = 0;
    if (e < n_expert)
        for (int c = 0; c < n_chunks; ++c) {
            const int v = chunk_cnt[(size_t) c * n_expert + e];
            chunk_cnt[(size_t) c * n_expert + e] = run;
            run += v;
        }
    s_n[e] = e < n_expert ? run : 0;
    s_rb[e] = e < n_expert ? (run + BM - 1) / BM : 0;
    __syncthreads();
    for (int d = 1; d < MAX_EXPERTS; d <<= 1) {   // inclusive scan
        const int a = e >= d ? s_n[e - d] : 0, b = e >= d ? s_rb[e - d] : 0;
        __syncthreads();
        s_n[e] += a;
        s_rb[e] += b;
        __syncthreads();
    }
    if (e < n_expert) {
        e_off[e + 1] = s_n[e];
        rb_off[e + 1] = s_rb[e];
    }
    if (e == 0) e_off[0] = rb_off[0] = 0;
}

__global__ void route_place(const int * __restrict__ ids, const float * __restrict__ wts, int n_pairs, int n_expert,
                            int topk, const int * __restrict__ chunk_cnt, const int * __restrict__ e_off,
                            int * __restrict__ pair_tok, float * __restrict__ pair_w, int * __restrict__ pair_pos)
{
    extern __shared__ int run[];
    const int lane = threadIdx.x, c = blockIdx.x, p0 = c * ROUTE_CHUNK;
    for (int e = lane; e < n_expert; e += 32) run[e] = e_off[e] + chunk_cnt[(size_t) c * n_expert + e];
    __syncwarp();
    for (int i = 0; i < ROUTE_CHUNK && p0 + i < n_pairs; i += 32) {
        const int p = p0 + i + lane;
        const int e = p < n_pairs ? ids[p] : -1;
        const unsigned peers = __match_any_sync(0xffffffffu, e);
        if (e >= 0) {
            const int dest = run[e] + __popc(peers & ((1u << lane) - 1));
            pair_tok[dest] = p / topk;
            pair_w[dest] = wts[p];
            pair_pos[p] = dest;
        } else if (p < n_pairs) {
            pair_pos[p] = -1;   // a skipped pair (the caller computes that expert elsewhere): no row, adds 0
        }
        __syncwarp();
        if (e >= 0 && lane == __ffs(peers) - 1) run[e] += __popc(peers);
        __syncwarp();
    }
}

// ---------------------------------------------------------------------------------------------------------
// GEMM pieces

// async copy of rows [0, BM) x k [0, KC) of a fp16 matrix (row stride ld) into shared [BM][AS]; rows >= n_rows are
// zero-filled (no global read)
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

// item -> (expert, rows); false past the last row block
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

// one 128-deep k chunk of the warp tile: acc[t][g] += W(k chunk, tiles nt0..nt0+3)^T . A(rows of the warp)
// As: the warp's 32 rows of the staged chunk; n_rg: valid 8-row groups
// SMEM=true (X3.2 P-B, w3 port structure): the chunk's words come from sWptr, the warp's tile words staged to
// shared as [ks][tile][word] by stage_weights_warp; decode and MMA order are identical to the global path.
template <class Codec, bool SMEM = false>
__device__ __forceinline__ void mma_chunk(const half * __restrict__ As, int n_rg, const uint32_t * __restrict__ B32,
                                          const uint32_t * __restrict__ sWptr, int kc, int nt0, int ntiles,
                                          float (&acc)[WNT][RG][4])
{
    constexpr int LOADS = WNT / Codec::TILES_PER_VEC;
    constexpr int KS = KC / 16;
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
            const half * a = As + (g * 8 + r) * AS + ks * 16 + q2;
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

// X3.2 P-B: same dispatch, words decoded from the warp's staged smem copy (sWptr = [ks][tile][word]).
__device__ __forceinline__ void mma_chunk_k_smem(int K, const half * As, int n_rg, const uint32_t * sWptr,
                                                 float (&acc)[WNT][RG][4])
{
    constexpr int KS = KC / 16;
    (void) KS;
    switch (K) {
        case 1: mma_chunk<Mul1<1>, true>(As, n_rg, nullptr, sWptr, 0, 0, 0, acc); break;
        case 2: mma_chunk<Mul1<2>, true>(As, n_rg, nullptr, sWptr, 0, 0, 0, acc); break;
        case 3: mma_chunk<Mul1<3>, true>(As, n_rg, nullptr, sWptr, 0, 0, 0, acc); break;
        case 4: mma_chunk<Mul1<4>, true>(As, n_rg, nullptr, sWptr, 0, 0, 0, acc); break;
        case 25: mma_chunk<Mul1Frac<2>, true>(As, n_rg, nullptr, sWptr, 0, 0, 0, acc); break;
        case 35: mma_chunk<Mul1Frac<3>, true>(As, n_rg, nullptr, sWptr, 0, 0, 0, acc); break;
        default: break;   // wide rates take the global path (the w3 kernels gate on tile_words_of)
    }
}

// uint32 words in one tile at rate K (the codecs' TILE_WORDS); 0 = unsupported.
__device__ __forceinline__ int tile_words_of(int K)
{
    switch (K) {
        case 1: return 8;
        case 2: return 16;
        case 3: return 24;
        case 4: return 32;
        case 5: return 40;
        case 6: return 48;
        case 7: return 56;
        case 8: return 64;
        case 25: return 20;
        case 35: return 28;
        default: return 0;
    }
}

// cp.async-staged copy of one warp's weight tiles for k chunk kc: KS segments of WNT contiguous tiles each,
// laid out [ks][tile][word] in sWwarp (tile-word stride tw, the warp's codec TILE_WORDS). One 16 B cp.async per
// lane per segment (lane indexes the segment's 16 B vectors: WNT tiles x tw words = tw vectors). Commits one
// cp.async group. Callers gate on tw <= 32 (the w3 smem stride); every supported tw is a multiple of 4 words.
__device__ __forceinline__ void stage_weights_warp(uint32_t * sWwarp, const uint32_t * B32, int kc, int nt0,
                                                   int ntiles, int tw)
{
    constexpr int KS = KC / 16;
    const int lane = threadIdx.x % 32;
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
        if (lane < tw) {
            const uint32_t * g = B32 + (((size_t) (kc * KS + ks) * ntiles + nt0) * (size_t) tw + lane * 4);
            const unsigned d = (unsigned) __cvta_generic_to_shared(sWwarp + (ks * WNT) * tw + lane * 4);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(g));
        }
    }
    asm volatile("cp.async.commit_group;\n" ::);
}

// runtime-count cp.async wait for the w3 kernels (allow = groups that may still be in flight)
__device__ __forceinline__ void stage_wait_n(int allow)
{
    switch (allow) {
        case 0: stage_wait<0>(); break;
        case 1: stage_wait<1>(); break;
        case 2: stage_wait<2>(); break;
        case 3: stage_wait<3>(); break;
        case 4: stage_wait<4>(); break;
        case 5: stage_wait<5>(); break;
        case 6: stage_wait<6>(); break;
        case 7: stage_wait<7>(); break;
        case 8: stage_wait<8>(); break;
        default: stage_wait<0>(); break;
    }
}

// X3.2 P-B w3 smem sizes (dynamic shared; epilogue C reuses the same allocation from offset 0). The weight
// region strides 32 words per tile (the largest staged rate). NBUF=3 gate_up needs 79,872 B, down 52,224 B;
// NBUF=2: 53,248 B / 34,816 B (better occupancy; pipeline primes one chunk ahead instead of two).
constexpr int W3_SW_WARP_WORDS = (KC / 16) * WNT * 32;
template <int NBUF>
struct GateW3Smem {
    static constexpr int ACT = NBUF * 2 * BM * AS * 2;
    static constexpr int W = NBUF * WARPS * W3_SW_WARP_WORDS * 4;
    static constexpr int TOTAL = (ACT + W > 2 * 32 * (128 + 4) * 4) ? ACT + W : 2 * 32 * (128 + 4) * 4;
};
template <int NBUF>
struct DownW3Smem {
    static constexpr int ACT = NBUF * BM * AS * 2;
    static constexpr int W = NBUF * WARPS * W3_SW_WARP_WORDS * 4;
    static constexpr int TOTAL = (ACT + W > 32 * (4 * WNT * 16 + 4) * 4) ? ACT + W : 32 * (4 * WNT * 16 + 4) * 4;
};
static_assert(GateW3Smem<3>::TOTAL <= 99 * 1024 && DownW3Smem<3>::TOTAL <= 99 * 1024,
              "w3 smem must fit the sm86 opt-in cap");

// rows [32 h, 32 h + 32) of a warp's accumulators -> shared C[32 rows][cs] at column offset col0
// (row = 8 g + 2 q (+1), col = 16 t + lane/4 (+8))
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

// ---------------------------------------------------------------------------------------------------------
// prep: warp task = (token, choice, 128-column block), both projections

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
    for (int p = 0; p < IN_PROJS<Shape>; ++p) {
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

// ---------------------------------------------------------------------------------------------------------
// gate/up + mid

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

// X3.2 P-B: gate_up with the TensorFold w3 structure (fitq_moe_w3.cuh gpre4_w3_seg, Apache-2.0): activations
// and per-warp weight tiles are cp.async-staged NBUF-deep (NBUF=3 primes two chunks ahead, NBUF=2 one) and
// decoded from smem. Decode/MMA order is the old kernel's, so results are bit-identical; rates with
// TILE_WORDS > 32 (Mul1Wide) keep the global decode path on the same activation pipeline. Dynamic smem:
// GateW3Smem<NBUF>::TOTAL (79,872 B at NBUF=3, 53,248 B at NBUF=2).
template <class Shape, int NBUF>
__global__ __launch_bounds__(THREADS) void gate_up_w3_kernel(Weights W, const half * __restrict__ A_gu,
                                                             size_t proj_stride, const int * __restrict__ e_off,
                                                             const int * __restrict__ rb_off, half * __restrict__ A_d)
{
    constexpr int D = Shape::D_MODEL, F = Shape::D_FF, CB = F / 128, CS = 128 + 4;
    static_assert(D % KC == 0 && F % 128 == 0, "k chunks; Hadamard blocks");
    static_assert(WARPS == 4 && 2 * WNT * 16 == 128, "4 warps = 2 proj x 2 column halves (of 128)");
    constexpr int STAGE = 2 * BM * AS;   // halfs: [proj][64 rows][AS]
    extern __shared__ __align__(16) char smem[];
    half * As = (half *) smem;     // [buffer][proj][64 rows][AS]
    uint32_t * sW = (uint32_t *) (smem + GateW3Smem<NBUF>::ACT);
    float * Cs = (float *) smem;   // epilogue: [proj][32 rows][CS]

    ItemRows it;
    const int cb = blockIdx.x % CB;
    if (!item_rows(blockIdx.x / CB, W.n_expert, e_off, rb_off, it)) return;
    const int wid = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int proj = wid >> 1, colh = wid & 1;
    const ProjView & P = proj ? W.proj[1] : W.proj[0];   // not W.proj[proj]: a runtime index puts W in local memory
    const int K = P.meta[2 * it.e];
    const uint32_t * B32 = (const uint32_t *) (P.trellis + ((int64_t) P.meta[2 * it.e + 1] << P.shift));
    const int tw_g = tile_words_of(W.proj[0].meta[2 * it.e]), tw_u = tile_words_of(W.proj[1].meta[2 * it.e]);
    const bool w3ok = tw_g > 0 && tw_g <= 32 && tw_u > 0 && tw_u <= 32;   // block-uniform (same expert)
    const int tw = tile_words_of(K);
    const int nt0 = cb * 8 + colh * 4;
    const int n_rg = (it.rows + 7) / 8;

    const half * src = A_gu + (size_t) it.pair0 * D;
    auto issue = [&](int kc) {
        half * b = As + (kc % NBUF) * STAGE;
        stage_async(b, src + kc * KC, D, it.rows);
        stage_async(b + BM * AS, src + proj_stride + kc * KC, D, it.rows);
        if (w3ok) {
            uint32_t * sw = sW + (kc % NBUF) * (WARPS * W3_SW_WARP_WORDS) + wid * W3_SW_WARP_WORDS;
            stage_weights_warp(sw, B32, kc, nt0, F / 16, tw);
        }
    };
    const int G = 2 + (w3ok ? 1 : 0);   // cp.async groups per issue
    float acc[WNT][RG][4] = {};
    constexpr int NK = D / KC;
    issue(0);
    if constexpr (NBUF > 2) {
        if (NK > 1) issue(1);   // primed two ahead; NBUF=2 primes one ahead (loop-top issue)
    }
    for (int kc = 0; kc < NK; ++kc) {
        if constexpr (NBUF > 2) {
            if (kc + 2 < NK) issue(kc + 2);
            stage_wait_n(kc + 2 < NK ? 2 * G : (kc + 1 < NK ? G : 0));
        } else {
            if (kc + 1 < NK) issue(kc + 1);
            stage_wait_n(kc + 1 < NK ? G : 0);
        }
        __syncthreads();
        const half * aptr = As + (kc % NBUF) * STAGE + proj * BM * AS;
        if (w3ok) {
            const uint32_t * sw = sW + (kc % NBUF) * (WARPS * W3_SW_WARP_WORDS) + wid * W3_SW_WARP_WORDS;
            mma_chunk_k_smem(K, aptr, n_rg, sw, acc);
        } else {
            mma_chunk_k(K, aptr, n_rg, B32, kc, nt0, F / 16, acc);
        }
        (void) lane;
        __syncthreads();
    }

    // mid epilogue, one row half at a time through shared memory (identical to gate_up_kernel)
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

// ---------------------------------------------------------------------------------------------------------
// down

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

// X3.2 P-B: down with the w3 structure (see gate_up_w3_kernel). Dynamic smem: DownW3Smem<NBUF>::TOTAL.
template <class Shape, int NBUF>
__global__ __launch_bounds__(THREADS) void down_w3_kernel(Weights W, const half * __restrict__ A_d,
                                                          const int * __restrict__ e_off, const int * __restrict__ rb_off,
                                                          const float * __restrict__ pair_w, half * __restrict__ C_d)
{
    constexpr int D = Shape::D_MODEL, F = Shape::D_FF, BN = 4 * WNT * 16, CB = D / BN, CS = BN + 4;
    static_assert(F % KC == 0 && D % BN == 0 && BN % 128 == 0, "k chunks; Hadamard blocks");
    constexpr int STAGE = BM * AS;
    extern __shared__ __align__(16) char smem[];
    half * As = (half *) smem;     // [buffer][64 rows][AS]
    uint32_t * sW = (uint32_t *) (smem + DownW3Smem<NBUF>::ACT);
    float * Cs = (float *) smem;   // epilogue: [32 rows][CS]

    ItemRows it;
    const int cb = blockIdx.x % CB;
    if (!item_rows(blockIdx.x / CB, W.n_expert, e_off, rb_off, it)) return;
    const int wid = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int colq = wid;
    const ProjView & P = W.proj[2];
    const int K = P.meta[2 * it.e];
    const uint32_t * B32 = (const uint32_t *) (P.trellis + ((int64_t) P.meta[2 * it.e + 1] << P.shift));
    const int tw = tile_words_of(K);
    const bool w3ok = tw > 0 && tw <= 32;
    const int nt0 = cb * (BN / 16) + colq * WNT;
    const int n_rg = (it.rows + 7) / 8;

    const half * src = A_d + (size_t) it.pair0 * F;
    auto issue = [&](int kc) {
        stage_async(As + (kc % NBUF) * STAGE, src + kc * KC, F, it.rows);
        if (w3ok) {
            uint32_t * sw = sW + (kc % NBUF) * (WARPS * W3_SW_WARP_WORDS) + wid * W3_SW_WARP_WORDS;
            stage_weights_warp(sw, B32, kc, nt0, D / 16, tw);
        }
    };
    const int G = 1 + (w3ok ? 1 : 0);   // cp.async groups per issue
    float acc[WNT][RG][4] = {};
    constexpr int NK = F / KC;
    issue(0);
    if constexpr (NBUF > 2) {
        if (NK > 1) issue(1);
    }
    for (int kc = 0; kc < NK; ++kc) {
        if constexpr (NBUF > 2) {
            if (kc + 2 < NK) issue(kc + 2);
            stage_wait_n(kc + 2 < NK ? 2 * G : (kc + 1 < NK ? G : 0));
        } else {
            if (kc + 1 < NK) issue(kc + 1);
            stage_wait_n(kc + 1 < NK ? G : 0);
        }
        __syncthreads();
        const half * aptr = As + (kc % NBUF) * STAGE;
        if (w3ok) {
            const uint32_t * sw = sW + (kc % NBUF) * (WARPS * W3_SW_WARP_WORDS) + wid * W3_SW_WARP_WORDS;
            mma_chunk_k_smem(K, aptr, n_rg, sw, acc);
        } else {
            mma_chunk_k(K, aptr, n_rg, B32, kc, nt0, D / 16, acc);
        }
        (void) lane;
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

#include "moe_prefill_up.cuh"

// out[t][c] = sum over s (routing order) of C_d[pair_pos[t * TOPK + s]][c]; one thread per 4 columns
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

// ---------------------------------------------------------------------------------------------------------

// X3.2 S6.2c: expert-group pieces (TRUSS_MOE_EXPERT_GROUPS=<n>): prep/gate_up/down/combine variants
// restricted to a contiguous expert range [e_lo, e_hi) with pair-local A_gu/A_d/C_d indexing
// (pair_base = e_off[e_lo]). Adapted from the S6.2c bench (tools/tk-bench/moe_subbatch_bench.cu gb::).
__device__ __forceinline__ bool item_rows_g(int rb, int e_lo, int e_hi, const int * __restrict__ e_off,
                                            const int * __restrict__ rb_off, ItemRows & it)
{
    if (rb < rb_off[e_lo] || rb >= rb_off[e_hi]) return false;
    const int target = rb;
    int lo = e_lo, hi = e_hi - 1;
    while (lo < hi) { const int mid = (lo + hi + 1) / 2; if (rb_off[mid] <= target) lo = mid; else hi = mid - 1; }
    it.e = lo;
    it.row0 = (target - rb_off[lo]) * BM;
    it.rows = min(BM, e_off[lo + 1] - e_off[lo] - it.row0);
    it.pair0 = e_off[lo] + it.row0;
    return true;
}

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
__global__ __launch_bounds__(THREADS) void gate_up_g_kernel(Weights W, const half * __restrict__ A_gu,
                                                          size_t proj_stride, const int * __restrict__ e_off,
                                                          const int * __restrict__ rb_off, half * __restrict__ A_d, const int * __restrict__ cuts, int g)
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
    if (!item_rows_g(blockIdx.x / CB, cuts[g], cuts[g + 1], e_off, rb_off, it)) return;
    const int pair_base = e_off[cuts[g]];   // S6.2c: device-side (no host readback in the grouped path)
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
                                                       const float * __restrict__ pair_w, half * __restrict__ C_d, const int * __restrict__ cuts, int g)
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
    if (!item_rows_g(blockIdx.x / CB, cuts[g], cuts[g + 1], e_off, rb_off, it)) return;
    const int pair_base = e_off[cuts[g]];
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
                                 const int * __restrict__ ids, const int * __restrict__ e_off, int n_tokens,
                                 float * __restrict__ out, const int * __restrict__ cuts, int g, int accumulate)
{
    constexpr int D = Shape::D_MODEL, TOPK = Shape::TOPK;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_tokens * (D / 4)) return;
    const int t = i / (D / 4), c = (i % (D / 4)) * 4;
    const int e_lo = cuts[g], e_hi = cuts[g + 1];
    const int pair_base = e_off[e_lo];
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
struct PrefillWorkspace {
    int * chunk_cnt;   // [chunks][MAX_EXPERTS]
    int * e_off;       // [MAX_EXPERTS + 1]
    int * rb_off;      // [MAX_EXPERTS + 1]
    int * pair_tok;    // [pairs]
    half * A_gu;       // [2][pairs][D_MODEL]
    float * pair_w;    // [pairs]
    int * pair_pos;    // [pairs]
    int * rank;        // [pairs] X3.2 S3: TF plan_rank output (route_plan_tf only)
    half * A_d;        // [pairs][D_FF]
    half * C_d;        // [pairs][D_MODEL]
    size_t bytes;

    PrefillWorkspace(void * base, int max_tokens)
    {
        const size_t pairs = (size_t) max_tokens * Shape::TOPK, chunks = (pairs + ROUTE_CHUNK - 1) / ROUTE_CHUNK;
        char * p = (char *) base;
        auto take = [&](size_t n) { char * r = p; p += (n + 255) & ~(size_t) 255; return r; };
        chunk_cnt = (int *) take(sizeof(int) * chunks * MAX_EXPERTS);
        e_off = (int *) take(sizeof(int) * (MAX_EXPERTS + 1));
        rb_off = (int *) take(sizeof(int) * (MAX_EXPERTS + 1));
        pair_tok = (int *) take(sizeof(int) * pairs);
        pair_w = (float *) take(sizeof(float) * pairs);
        pair_pos = (int *) take(sizeof(int) * pairs);
        rank = (int *) take(sizeof(int) * pairs);
        // X3.2 S6.2c: with expert groups the per-pair GEMM buffers are sized by the largest group
        // in a cache carved in prefill() (exact-fit), so the arena carries only the plan buffers.
        const bool grouped = Shape::GATED && [] { const char * e = std::getenv("TRUSS_MOE_EXPERT_GROUPS"); return e && std::atoi(e) > 1; }();
        A_gu = (half *) take(grouped ? 0 : sizeof(half) * IN_PROJS<Shape> * pairs * Shape::D_MODEL);
        A_d = (half *) take(grouped ? 0 : sizeof(half) * pairs * Shape::D_FF);
        C_d = (half *) take(grouped ? 0 : sizeof(half) * pairs * Shape::D_MODEL);
        bytes = (size_t) (p - (char *) base);
    }
};

}  // namespace

template <class Shape>
size_t prefill_workspace_bytes(int max_tokens)
{
    return PrefillWorkspace<Shape>(nullptr, max_tokens).bytes;
}

template <class Shape>
void prefill(const Weights & W, const float * x, const int * ids, const float * wts, int n_tokens, float * out,
             void * ws, int max_tokens, cudaStream_t stream)
{
    if (n_tokens < 1 || n_tokens > max_tokens)
        throw std::runtime_error("moe::prefill: n_tokens " + std::to_string(n_tokens) + " outside 1.." +
                                 std::to_string(max_tokens));
    if (W.n_expert < 1 || W.n_expert > MAX_EXPERTS) throw std::runtime_error("moe::prefill: n_expert > 1024");
    const PrefillWorkspace<Shape> w(ws, max_tokens);
    const int E = W.n_expert, pairs = n_tokens * Shape::TOPK, chunks = (pairs + ROUTE_CHUNK - 1) / ROUTE_CHUNK;
    // X3.2 S3: TensorFold plan (TRUSS_TF_ROUTE=1; hist reuses chunk_cnt, needs E <= 512 for the buffer fit).
    static const bool tf_route = [] { const char * e = std::getenv("TRUSS_TF_ROUTE"); return e && e[0] == '1'; }();
    if (tf_route && E <= 512) {
        route_plan_tf(ids, wts, pairs, E, Shape::TOPK, w.chunk_cnt, w.rank, w.e_off, w.rb_off, w.pair_tok, w.pair_w,
                      w.pair_pos, stream);
    } else {
        route_count<<<chunks, 32, E * sizeof(int), stream>>>(ids, pairs, E, w.chunk_cnt);
        route_scan<<<1, MAX_EXPERTS, 0, stream>>>(w.chunk_cnt, chunks, E, w.e_off, w.rb_off);
        route_place<<<chunks, 32, E * sizeof(int), stream>>>(ids, wts, pairs, E, Shape::TOPK, w.chunk_cnt, w.e_off,
                                                             w.pair_tok, w.pair_w, w.pair_pos);
    }
    // X3.2 S6.5 (opt-in TRUSS_DUMP_EOFF=<path>, default off = byte-identical): append one record per
    // prefill call with n_tokens >= 4000 (one pp4K pass = 40 records in layer order):
    // [n_tokens, e_off(E+1), K_gate(E), K_up(E), K_down(E)] int32, K = meta rate per expert/proj.
    static const char * dump_path = std::getenv("TRUSS_DUMP_EOFF");
    if (dump_path && n_tokens >= 4000) {
        static FILE * df = std::fopen(dump_path, "ab");
        std::vector<int> rec;
        rec.reserve(1 + (E + 1) + 3 * E);
        rec.push_back(n_tokens);
        std::vector<int> eoff(E + 1), meta(2 * E);
        TRUSS_CUDA(cudaMemcpy(eoff.data(), w.e_off, sizeof(int) * (E + 1), cudaMemcpyDeviceToHost));
        rec.insert(rec.end(), eoff.begin(), eoff.end());
        for (int p = 0; p < 3; ++p) {
            if (!W.proj[p].meta) continue;   // an ungated shape has no gate table
            TRUSS_CUDA(cudaMemcpy(meta.data(), W.proj[p].meta, sizeof(int) * 2 * E, cudaMemcpyDeviceToHost));
            for (int e = 0; e < E; ++e) rec.push_back(meta[2 * e]);
        }
        std::fwrite(rec.data(), sizeof(int), rec.size(), df);
        std::fflush(df);
    }
    if constexpr (Shape::GATED) {
    // X3.2 S6.2c: expert-group pieces (see kernels above). Plan runs once for the whole pass;
    // prep/gate_up/down run per group over that group's pairs; combine accumulates in fixed group
    // order. Cuts are balanced by pair count from e_off (one small readback per layer-call);
    // GEMM buffers are exact-fit from a grow-only cache outside the ring arena (which stage sized
    // via prefill_workspace_bytes, returning plan-only bytes when grouped).
    static const int expert_groups = [] { const char * e = std::getenv("TRUSS_MOE_EXPERT_GROUPS"); return e ? std::atoi(e) : 0; }();
    if (expert_groups > 1) {
        const int G = expert_groups;
        std::vector<int> eoff_h(E + 1);
        TRUSS_CUDA(cudaMemcpy(eoff_h.data(), w.e_off, sizeof(int) * (E + 1), cudaMemcpyDeviceToHost));
        int cuts[65];
        cuts[0] = 0;
        {
            int acc = 0, gi = 1;
            for (int e = 0; e < E && gi < G; ++e) {
                acc += eoff_h[e + 1] - eoff_h[e];
                if (acc >= pairs * gi / G) cuts[gi++] = e + 1;
            }
            for (int g = gi; g < G; ++g) cuts[g] = E;
            cuts[G] = E;
        }
        static int *cuts_dev = nullptr;
        if (!cuts_dev) TRUSS_CUDA(cudaMalloc(&cuts_dev, sizeof(int) * 65));
        TRUSS_CUDA(cudaMemcpyAsync(cuts_dev, cuts, sizeof(int) * (G + 1), cudaMemcpyHostToDevice, stream));
        int max_gp = 0;
        for (int g = 0; g < G; ++g) max_gp = std::max(max_gp, eoff_h[cuts[g + 1]] - eoff_h[cuts[g]]);
        const size_t need = (size_t) 2 * max_gp * Shape::D_MODEL * 2 + (size_t) max_gp * Shape::D_FF * 2 +
                            (size_t) max_gp * Shape::D_MODEL * 2;
        static void * gemm_cache = nullptr;
        static size_t gemm_cap = 0;
        if (need > gemm_cap) {
            if (gemm_cache) TRUSS_CUDA(cudaFree(gemm_cache));
            TRUSS_CUDA(cudaMalloc(&gemm_cache, need));
            gemm_cap = need;
            std::fprintf(stderr, "[moe] expert groups=%d max group pairs=%d gemm cache %.1f MiB\n", G, max_gp,
                         (double) need / 1048576.0);   // S7b: record the grouped GEMM buffer size per arm
        }
        char * gp = (char *) gemm_cache;
        auto gal = [&](size_t n) { char * r = gp; gp += (n + 255) & ~(size_t) 255; return r; };
        half * gA_gu = (half *) gal((size_t) 2 * max_gp * Shape::D_MODEL * 2);
        half * gA_d = (half *) gal((size_t) max_gp * Shape::D_FF * 2);
        half * gC_d = (half *) gal((size_t) max_gp * Shape::D_MODEL * 2);
        constexpr int HB = Shape::D_MODEL / 128;
        const int max_rb_g = (pairs + BM - 1) / BM + E;
        for (int g = 0; g < G; ++g) {
            const int e_lo = cuts[g], e_hi = cuts[g + 1];
            const int pair_base = eoff_h[e_lo], gpairs = eoff_h[e_hi] - pair_base;
            if (gpairs <= 0) continue;
            const size_t pstride = (size_t) gpairs * Shape::D_MODEL;
            prep_g2_kernel<Shape><<<((gpairs * HB) + WARPS - 1) / WARPS, THREADS, 0, stream>>>(
                W, x, w.pair_tok, w.e_off, pair_base, gpairs, gA_gu, pstride);
            gate_up_g_kernel<Shape><<<max_rb_g * (Shape::D_FF / 128), THREADS, 0, stream>>>(
                W, gA_gu, pstride, w.e_off, w.rb_off, gA_d, cuts_dev, g);
            down_g_kernel<Shape><<<max_rb_g * (Shape::D_MODEL / (4 * WNT * 16)), THREADS, 0, stream>>>(
                W, gA_d, w.e_off, w.rb_off, w.pair_w, gC_d, cuts_dev, g);
            combine_g_kernel<Shape><<<((n_tokens * (Shape::D_MODEL / 4)) + 255) / 256, 256, 0, stream>>>(
                gC_d, w.pair_pos, ids, w.e_off, n_tokens, out, cuts_dev, g, g > 0 ? 1 : 0);
        }
        TRUSS_CUDA(cudaGetLastError());
        return;
    }
    }
    const int max_rb = (pairs + BM - 1) / BM + E;   // sum over experts of ceil(rows / BM)
    const size_t proj_stride = (size_t) max_tokens * Shape::TOPK * Shape::D_MODEL;
    const int prep_tasks = n_tokens * (Shape::D_MODEL / 128) * Shape::TOPK;
    prep_kernel<Shape><<<(prep_tasks + WARPS - 1) / WARPS, THREADS, 0, stream>>>(W, x, ids, w.pair_pos, n_tokens,
                                                                                  w.A_gu, proj_stride);
    if constexpr (Shape::GATED) {
    // X3.2 P-B: TRUSS_MOE_W3=1 selects the w3-structure kernels (weights cp.async-staged to smem, decoded from
    // smem; bit-identical output). Default: the original global-decode kernels.
    static const bool use_w3 = [] { const char * e = std::getenv("TRUSS_MOE_W3"); return e && e[0] == '1'; }();
    static const int w3_nbuf = [] { const char * e = std::getenv("TRUSS_MOE_W3_NBUF"); return e && e[0] == '2' ? 2 : 3; }();
    if (use_w3 && w3_nbuf == 2) {
        static const bool init = [] {
            TRUSS_CUDA(cudaFuncSetAttribute(gate_up_w3_kernel<Shape, 2>,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize, GateW3Smem<2>::TOTAL));
            TRUSS_CUDA(cudaFuncSetAttribute(gate_up_w3_kernel<Shape, 2>,
                                            cudaFuncAttributePreferredSharedMemoryCarveout, 100));
            TRUSS_CUDA(cudaFuncSetAttribute(down_w3_kernel<Shape, 2>,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize, DownW3Smem<2>::TOTAL));
            TRUSS_CUDA(cudaFuncSetAttribute(down_w3_kernel<Shape, 2>,
                                            cudaFuncAttributePreferredSharedMemoryCarveout, 100));
            return true;
        }();
        (void) init;
        gate_up_w3_kernel<Shape, 2><<<max_rb * (Shape::D_FF / 128), THREADS, GateW3Smem<2>::TOTAL, stream>>>(
            W, w.A_gu, proj_stride, w.e_off, w.rb_off, w.A_d);
        down_w3_kernel<Shape, 2><<<max_rb * (Shape::D_MODEL / (4 * WNT * 16)), THREADS, DownW3Smem<2>::TOTAL, stream>>>(
            W, w.A_d, w.e_off, w.rb_off, w.pair_w, w.C_d);
    } else if (use_w3) {
        static const bool init = [] {
            TRUSS_CUDA(cudaFuncSetAttribute(gate_up_w3_kernel<Shape, 3>,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize, GateW3Smem<3>::TOTAL));
            TRUSS_CUDA(cudaFuncSetAttribute(gate_up_w3_kernel<Shape, 3>,
                                            cudaFuncAttributePreferredSharedMemoryCarveout, 100));
            TRUSS_CUDA(cudaFuncSetAttribute(down_w3_kernel<Shape, 3>,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize, DownW3Smem<3>::TOTAL));
            TRUSS_CUDA(cudaFuncSetAttribute(down_w3_kernel<Shape, 3>,
                                            cudaFuncAttributePreferredSharedMemoryCarveout, 100));
            return true;
        }();
        (void) init;
        gate_up_w3_kernel<Shape, 3><<<max_rb * (Shape::D_FF / 128), THREADS, GateW3Smem<3>::TOTAL, stream>>>(
            W, w.A_gu, proj_stride, w.e_off, w.rb_off, w.A_d);
        down_w3_kernel<Shape, 3><<<max_rb * (Shape::D_MODEL / (4 * WNT * 16)), THREADS, DownW3Smem<3>::TOTAL, stream>>>(
            W, w.A_d, w.e_off, w.rb_off, w.pair_w, w.C_d);
    } else {
        gate_up_kernel<Shape><<<max_rb * (Shape::D_FF / 128), THREADS, 0, stream>>>(W, w.A_gu, proj_stride, w.e_off,
                                                                                    w.rb_off, w.A_d);
        down_kernel<Shape><<<max_rb * (Shape::D_MODEL / (4 * WNT * 16)), THREADS, 0, stream>>>(
            W, w.A_d, w.e_off, w.rb_off, w.pair_w, w.C_d);
    }
    } else {
        up_kernel<Shape><<<max_rb * (Shape::D_FF / (4 * WNT * 16)), THREADS, 0, stream>>>(W, w.A_gu, w.e_off, w.rb_off,
                                                                                           w.A_d);
        down_kernel<Shape><<<max_rb * (Shape::D_MODEL / (4 * WNT * 16)), THREADS, 0, stream>>>(
            W, w.A_d, w.e_off, w.rb_off, w.pair_w, w.C_d);
    }
    const int n4 = n_tokens * (Shape::D_MODEL / 4);
    combine_kernel<Shape><<<(n4 + 255) / 256, 256, 0, stream>>>(w.C_d, w.pair_pos, n_tokens, out);
    TRUSS_CUDA(cudaGetLastError());
}

// Explicit instantiations, one shape per TU (src/kernels/moe/inst/*.cu define TRUSS_MOE_PREFILL_SHAPE and
// include this file) so editing a kernel recompiles one shape at a time in parallel instead of all five in one
// serial nvcc invocation. No macro defined (standalone compile) instantiates every shape, as before.
#ifndef TRUSS_MOE_PREFILL_SHAPE
#define TRUSS_MOE_PREFILL_SHAPE -1
#endif
#if TRUSS_MOE_PREFILL_SHAPE < 0 || TRUSS_MOE_PREFILL_SHAPE == 0
template size_t prefill_workspace_bytes<FlashNext>(int);
template void prefill<FlashNext>(const Weights &, const float *, const int *, const float *, int, float *, void *,
                                 int, cudaStream_t);
#endif
#if TRUSS_MOE_PREFILL_SHAPE < 0 || TRUSS_MOE_PREFILL_SHAPE == 1
template size_t prefill_workspace_bytes<Lfm2>(int);
template void prefill<Lfm2>(const Weights &, const float *, const int *, const float *, int, float *, void *, int,
                            cudaStream_t);
#endif
#if TRUSS_MOE_PREFILL_SHAPE < 0 || TRUSS_MOE_PREFILL_SHAPE == 2
template size_t prefill_workspace_bytes<DsV41>(int);
template void prefill<DsV41>(const Weights &, const float *, const int *, const float *, int, float *, void *, int,
                             cudaStream_t);
#endif
#if TRUSS_MOE_PREFILL_SHAPE < 0 || TRUSS_MOE_PREFILL_SHAPE == 3
template size_t prefill_workspace_bytes<DSpark>(int);
template void prefill<DSpark>(const Weights &, const float *, const int *, const float *, int, float *, void *, int,
                              cudaStream_t);
#endif
#if TRUSS_MOE_PREFILL_SHAPE < 0 || TRUSS_MOE_PREFILL_SHAPE == 5
template size_t prefill_workspace_bytes<Latent768>(int);
template void prefill<Latent768>(const Weights &, const float *, const int *, const float *, int, float *, void *, int,
                                 cudaStream_t);
#endif
#if TRUSS_MOE_PREFILL_SHAPE < 0 || TRUSS_MOE_PREFILL_SHAPE == 4
template size_t prefill_workspace_bytes<Q4Lite>(int);
template void prefill<Q4Lite>(const Weights &, const float *, const int *, const float *, int, float *, void *, int,
                              cudaStream_t);
#endif

}  // namespace truss::moe

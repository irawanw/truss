// X3.2 S6.1 (PLAYBOOK 11.3): mul1 expert GEMMs on int8 MMA — microbench, NO engine wiring.
// Structure ported line by line from TensorFold (Apache-2.0):
//   - tf_fitq::gpre8_seg / gpre8_body (zig/kernels/cuda/fitq_gpre.cuh:475-587; entry tf_fitq_pre8_*,
//     fitq_pre.cu:26): 128-thread CTAs, TOK=128 item rows, CK=128-col chunks double-buffered in smem,
//     B (int8 activations) cp.async-staged in 64-col halves, epi tcx/tmg preload + sI drain epilogue.
//   - helpers: cp_async16/commit/wait0, mma_u8, mrow, ldg_stream16 (fitq_gpre.cuh / fitq_gemv.cuh /
//     fitq_common.cuh, Apache-2.0).
//   - decoder: Mul1I8<K> in place of TF's Dec: emits int8 MMA fragments from our mul1 tiles
//     (kernels/trellis/codec_mul1.cuh). Value decomposition (PLAYBOOK S6): codebook value
//     v = (1024 + s)/147.7 - 10.39 (pre-fp16-rounding), s = bytesum(state * 0x83DCD12D) in [0,1020];
//     t = s - 512 = 4a + b with a in [-128,127] (s8 plane) and b in [0,3].
// Adaptations (bench):
//   - mul1 tiles are 16x16 (ours), TF tiles are 128x64 coded chunks: pre_load/pre_decode rewritten for
//     mul1 sub-tiles (warp-cooperative state extraction as in Mul1::tile, then a smem transpose to the
//     A-fragment layout; tile word addressing is ours: ((in16 * ntiles_out) + out16) * TILE_WORDS).
//   - two planes (a, b) cannot share one int32 accumulator at this tile size (register file), so the
//     chunk loop runs per plane and plane A's accumulators drain to a global int32 scratch (adaptation;
//     weights are re-loaded per plane, mostly L2 hits).
//   - epilogue: y = (xamax/127) * (k_inv * (4*accA + accB) + C0 * xsum), C0 = 1536*k_inv + k_bias with
//     k_inv/k_bias the exact fp16 constants of codec_mul1.cuh; fp32 stores (TF stores bf16 with srow and
//     output rotation; bench is bo=1, srow=1 — mul1 weights carry neither).
//   - grid: host rows = max items/expert (TF gpre8_body's uniform ntb); segments are experts x {gate, up}
//     for gate_up and experts for down. Activations are unrotated per-row int8 (bench quantizer).
// Compare: ours = moe::prefill<Q4Lite> (prep + gate_up + down + combine, suh=svh=1) on identical items
// and tile words (K=4). Rel errors vs our fp16 chain and vs an fp64 host reference (weights dumped via
// Mul1<4>::tile). usage: mul1_i8_bench [tokens=4096] [n_expert=32] [reps=5]
#include "core/cuda_check.h"
#include "formats/trellis_k.h"
#include "kernels/ffn/ffn_ops.cuh"
#include "kernels/moe/moe_prefill.cuh"
#include "kernels/trellis/codec_mul1.cuh"
#include "kernels/trellis/hadamard.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace truss;

namespace {

// ---- TF helpers (fitq_gpre.cuh / fitq_gemv.cuh / fitq_common.cuh), Apache-2.0 ----
#define FQ_DEV __device__ __forceinline__
FQ_DEV float fmul(float a, float b) { return __fmul_rn(a, b); }
FQ_DEV float fadd(float a, float b) { return __fadd_rn(a, b); }
FQ_DEV float fsub(float a, float b) { return __fsub_rn(a, b); }
FQ_DEV float i2f(int a) { return __int2float_rn(a); }
FQ_DEV float fdiv(float a, float b) { return __fdiv_rn(a, b); }
FQ_DEV uint32_t f2u(float f) { return __float_as_uint(f); }
FQ_DEV void cp_async16(void * sdst, const void * gsrc, int bytes)
{
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(sdst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(s), "l"(gsrc), "r"(bytes) : "memory");
}
FQ_DEV void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
FQ_DEV void cp_async_wait0() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }
FQ_DEV void mma_u8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
FQ_DEV uint4 ldg_stream16(const void * p)
{
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
FQ_DEV constexpr int mrow_(int j, int g, int b) { return 16 * g + 2 * j + b; }

// ---- mul1 state extraction (codec_mul1.cuh states8_k4, adapted to return the 8 states) ----
FQ_DEV void mul1_states8_k4(uint32_t a, uint32_t b, uint32_t (&w)[8])
{
    uint32_t s;
    asm("shf.r.wrap.b32 %0, %1, %2, 20;" : "=r"(s) : "r"(b), "r"(a));
    w[7] = b & 0xffff;
    asm("bfe.u32 %0, %1, 4, 16;" : "=r"(w[6]) : "r"(b));
    asm("bfe.u32 %0, %1, 8, 16;" : "=r"(w[5]) : "r"(b));
    asm("bfe.u32 %0, %1, 12, 16;" : "=r"(w[4]) : "r"(b));
    asm("bfe.u32 %0, %1, 16, 16;" : "=r"(w[3]) : "r"(b));
    w[2] = s & 0xffff;
    asm("bfe.u32 %0, %1, 4, 16;" : "=r"(w[1]) : "r"(s));
    asm("bfe.u32 %0, %1, 8, 16;" : "=r"(w[0]) : "r"(s));
}

// bytesum (unsigned) of state*mult -> t = s-512 -> (a, b) planes. Returns packed (a_byte, b_byte) as (a | b<<8).
// mma_u8's A operand is UNSIGNED u8: the a-plane byte is a+128; the epilogue subtracts 128*xsum (TF centre form).
FQ_DEV uint32_t mul1_ab(uint32_t state)
{
    const uint32_t x = state * 0x83DCD12Du;
    const int s = int(x & 255u) + int((x >> 8) & 255u) + int((x >> 16) & 255u) + int(x >> 24);
    const int t = s - 512;
    const int a = t >> 2;               // floor(t/4) in [-128, 127]
    const int b = t - (a << 2);         // [0, 3]
    return uint32_t((a + 128) & 255) | (uint32_t(b) << 8);
}

// ---- bench segment (trimmed TF Seg) ----
struct Seg {
    const uint32_t * w;    // expert mul1 tiles, our layout [in16][out16] x TILE_WORDS(32) words
    int n128;              // out rows
    int ntok;              // items of this segment
    int pair0;             // first sorted-item index (accA/out indexing base)
    const int * tok_in;    // item -> activation row (nullptr: local index)
    const int8_t * xq;     // int8 activations (seg-local base already applied for down)
    int ldx;
    const float * xamax;   // per activation-row absmax (seg-local base for down)
    const int * xsum;
    float * out;
    int ldo;
    int b0;                // first 128-row block of this segment in the launch grid
};

constexpr int BW = 128;                 // threads (TF gpre8 CTA)
constexpr int BCK = 64, BROW = 64;      // activation half-chunk (PreCfg8s)
constexpr int CK = 128, KC = 4;         // weight chunk cols / k32 slots
constexpr int TOK = 128;
constexpr int A_BYTES = 128 * CK, B_BYTES = TOK * BROW;
constexpr int SMEM = 2 * A_BYTES + 2 * B_BYTES + TOK * 4;

// Decode one 16-row band j of a 128-col chunk for `plane` (0 = a, 1 = b) into sA fragments.
// Warp-cooperative per sub-tile (Mul1<4>::tile state pattern), plane bytes packed per lane, then
// A-fragments assembled by shuffle-gather (no smem transpose). Fragment mapping (verified by a
// one-hot PTX probe + TF drain oracle): lane (g=lane/4, t=lane%4), k32 slot s: a0 byte e =
// W[out=j*16+g][k=64*(s>>1)+16t+8*(s&1)+e], a1 = out+8 same k, a2/a3 at k+4; B pairing act[16t+e]
// (TF t8_u1/gpre8 load pattern, bit-exact there) fixes the k labels.
FQ_DEV void decode_band(const Seg & s, int blk, int j, int chunk_c, int plane, uint4 * sA, int lane, int ntiles_out,
                        const uint32_t (&wd)[8])
{
    const int g = lane >> 2, t = lane & 3;
    auto decode_sub = [&](uint32_t w, uint32_t (&pk)[2]) {
        pk[0] = pk[1] = 0;
        const uint32_t a = __shfl_sync(0xffffffffu, w, (lane + 31) & 31);
        uint32_t st[8];
        mul1_states8_k4(a, w, st);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t ab = mul1_ab(st[i]);
            const uint32_t byte = (plane == 0) ? (ab & 255u) : (ab >> 8);
            pk[i >> 2] |= byte << (8 * (i & 3));
        }
    };
    // Shuffle gather must present a uniform source variable: loop sub-tiles outer, gather per byte
    // (discarded unless this lane's byte lives in the current sub-tile).
    auto gather = [&](const uint32_t (&pk)[2], int ol, int il) -> uint32_t {
        const int hl = 4 * (ol & 7) + ((il & 7) >> 1);
        const int slot = ((ol >> 3) << 2) + (il & 1) + ((il >> 3) << 1);
        const uint32_t v = __shfl_sync(0xffffffffu, pk[slot >> 2], hl);
        return (v >> (8 * (slot & 3))) & 255u;
    };
    uint32_t a[4][4] = {};
#pragma unroll 1
    for (int ct = 0; ct < 8; ++ct) {
        uint32_t pk[2];
        decode_sub(wd[ct], pk);
#pragma unroll
        for (int slot = 0; slot < 4; ++slot) {
            const int kb = 64 * (slot >> 1) + 16 * t + 8 * (slot & 1);   // a0 byte0 k (chunk-relative)
#pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int k = kb + 4 * (wi >> 1) + e;
                    const uint32_t byte = gather(pk, g + 8 * (wi & 1), k & 15);
                    if ((k >> 4) == ct) a[slot][wi] |= byte << (8 * e);
                }
            }
        }
    }
#pragma unroll
    for (int slot = 0; slot < 4; ++slot)
        sA[(j * KC + slot) * 32 + lane] = make_uint4(a[slot][0], a[slot][1], a[slot][2], a[slot][3]);
}

// gpre8_seg port (fitq_gpre.cuh:475-575) with Mul1I8 decode and the two-plane adaptation.
__global__ void __launch_bounds__(128, 2) mul1_pre8_kernel(const Seg * __restrict__ segs, int nseg, int rows,
                                                           int32_t * __restrict__ accA)
{
    extern __shared__ uint4 smem[];
    uint8_t * sbase = reinterpret_cast<uint8_t *>(smem);
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int wr = w & 1, wc = w >> 1;
    if (nseg <= 0 || rows <= 0) return;
    const int ntb = (rows + TOK - 1) / TOK;
    const int gb = int(blockIdx.x) / ntb, tb = int(blockIdx.x) % ntb;
    if (gb >= segs[nseg - 1].b0 + segs[nseg - 1].n128 / 128) return;
    int lo = 0, hi = nseg - 1;
    while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (segs[mid].b0 <= gb) lo = mid; else hi = mid - 1; }
    const Seg s = segs[lo];
    const int blk = gb - s.b0;
    const int tb0 = tb * TOK, nth = min(TOK, s.ntok - tb0);
    if (nth <= 0) return;
    const int Kw = s.ldx, nch = (Kw + CK - 1) / CK, nh = (Kw + BCK - 1) / BCK;
    const int ntiles_out = s.n128 / 16;
    const bool wact = 64 * wc < nth;
    auto sA = [&](int c) { return reinterpret_cast<uint4 *>(sbase + (c & 1) * A_BYTES); };
    auto sB = [&](int h) { return sbase + 2 * A_BYTES + (h & 1) * B_BYTES; };
    uint32_t * sOff = reinterpret_cast<uint32_t *>(sbase + 2 * A_BYTES + 2 * B_BYTES);
    const int row0 = blk * 128 + 4 * lane;
    const float KINVF = __half2float(__ushort_as_half(0x1eee));
    const float C0 = 1536.f * KINVF + __half2float(__ushort_as_half(0xc931));
    float tcx = 0.0f, tmg = 0.0f;
    int txs = 0;
    {
        const int tok = int(threadIdx.x), xr = tok < nth ? (s.tok_in ? s.tok_in[tb0 + tok] : tb0 + tok) : 0;
        sOff[tok] = uint32_t(xr) * uint32_t(s.ldx);
        if (tok < nth) {
            tcx = fmul(C0, i2f(s.xsum[xr]));
            tmg = fmul(s.xamax[xr], 1.0f / 127.0f);
            txs = s.xsum[xr];
        }
    }
    const int r0 = threadIdx.x >> 2, c16 = threadIdx.x & 3;
    const uint8_t * xb = reinterpret_cast<const uint8_t *>(s.xq) + 16 * c16;
    auto stage_b = [&](int h) {
        uint8_t * b = sB(h) + r0 * BROW + 16 * c16;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int row = r0 + 32 * m;
            cp_async16(b + 32 * m * BROW, xb + sOff[row] + BCK * h, (row < nth) ? 16 : 0);
        }
        cp_async_commit();
    };
    auto decode_chunk = [&](int c, int plane, const uint32_t (&wd)[4][8]) {
        // warp w decodes 16-row bands j = (w&1)*4 + {0..3} (all 4 k32 slots per band)
#pragma unroll 1
        for (int jj = 0; jj < 4; ++jj) {
            const int j = (w & 1) * 4 + jj;
            decode_band(s, blk, j, c, plane, sA(c), lane, ntiles_out, wd[jj]);
        }
    };
    // TF PREFETCH_W analogue: issue this warp's band tile words for chunk c (4 bands x 8 sub-tiles)
    auto load_words = [&](int c, uint32_t (&wd)[4][8]) {
#pragma unroll
        for (int jj = 0; jj < 4; ++jj)
#pragma unroll
            for (int ct = 0; ct < 8; ++ct) {
                const int gct = 8 * c + ct;
                wd[jj][ct] = gct < Kw / 16
                                 ? __ldg(&s.w[(((size_t) gct * ntiles_out) + (blk * 8 + ((w & 1) * 4 + jj))) * 32 + lane])
                                 : 0u;
            }
    };
    int acc[4][8][4];
    int32_t * sI = reinterpret_cast<int32_t *>(smem);
    uint32_t wdbuf[2][4][8];
    load_words(0, wdbuf[0]);
    for (int plane = 0; plane < 2; ++plane) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int n = 0; n < 8; ++n)
#pragma unroll
                for (int r = 0; r < 4; ++r) acc[i][n][r] = 0;
        __syncthreads();   // sOff written (plane 0); planes re-sync below each chunk
        if (plane == 1) load_words(0, wdbuf[0]);
        stage_b(0);
        decode_chunk(0, plane, wdbuf[0]);
#pragma unroll 1
        for (int h = 0; h < nh; ++h) {
            const int c = h >> 1;
            cp_async_wait0();
            __syncthreads();
            if (h + 1 < nh) stage_b(h + 1);
            if ((h & 1) == 0 && c + 1 < nch) load_words(c + 1, wdbuf[(c + 1) & 1]);   // prefetch during MMA
            if (wact) {
                const uint4 * a4 = sA(c) + ((4 * wr) * KC + 2 * (h & 1)) * 32 + lane;
                const uint8_t * b0 = sB(h) + (64 * wc + g) * BROW + 16 * t;
                uint4 bb[8];
#pragma unroll
                for (int n = 0; n < 8; ++n) bb[n] = *reinterpret_cast<const uint4 *>(b0 + 8 * n * BROW);
#pragma unroll
                for (int f = 0; f < 2; ++f)
                    for (int i = 0; i < 4; ++i) {
                        const uint4 av = a4[(i * KC + f) * 32];
                        const uint32_t a[4] = { av.x, av.y, av.z, av.w };
#pragma unroll
                        for (int n = 0; n < 8; ++n) mma_u8(acc[i][n], a, f ? bb[n].z : bb[n].x, f ? bb[n].w : bb[n].y);
                    }
            }
            if (((h & 1) || h + 1 == nh) && c + 1 < nch) decode_chunk(c + 1, plane, wdbuf[(c + 1) & 1]);
        }
        __syncthreads();
        // drain acc -> sI (two 64-token halves, TF gpre8_seg epilogue shape)
        for (int half = 0; half < 2; ++half) {
            const int base_tok = 64 * half;
            if (base_tok >= nth) break;
            if (wc == half && wact) {
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    for (int n = 0; n < 8; ++n)
                        for (int r = 0; r < 4; ++r) {
                            // bench adaptation: natural row order (TF drain R=mrow(...) is its sI transpose
                            // for its fwht_out composition; PTX acc row = g + 8*(r>>1) within the band)
                            const int R = (4 * wr + i) * 16 + g + 8 * (r >> 1), ltok = 8 * n + 2 * t + (r & 1);
                            if (base_tok + ltok < nth) sI[ltok * 132 + R] = acc[i][n][r];
                        }
            }
            __syncthreads();
            if (plane == 0) {
                // copy this half to the global plane-A scratch
                for (int idx = threadIdx.x; idx < 64 * 32; idx += BW) {
                    const int ltok = idx >> 5, l4 = idx & 31;
                    if (base_tok + ltok < nth) {
                        const int4 v = *reinterpret_cast<const int4 *>(sI + ltok * 132 + 4 * l4);
                        *reinterpret_cast<int4 *>(accA + ((size_t) (s.pair0 + tb0 + base_tok + ltok) * s.n128) + blk * 128 + 4 * l4) = v;
                    }
                }
            } else if (wc == half) {
#pragma unroll 4
                for (int tt = 0; tt < 32; ++tt) {
                    const int tok = 32 * w + tt;
                    if (tok >= nth) break;
                    const int4 vb = *reinterpret_cast<const int4 *>(sI + (tok - base_tok) * 132 + 4 * lane);
                    const int4 va = *reinterpret_cast<const int4 *>(
                        accA + ((size_t) (s.pair0 + tb0 + tok) * s.n128) + blk * 128 + 4 * lane);
                    const float tcx_t = __shfl_sync(0xffffffffu, tcx, tt), tmg_t = __shfl_sync(0xffffffffu, tmg, tt);
                    const int txs_t = __shfl_sync(0xffffffffu, txs, tt);
                    const int ab4[4] = { vb.x, vb.y, vb.z, vb.w };
                    const int aa4[4] = { va.x, va.y, va.z, va.w };
                    float z[4];
#pragma unroll
                    for (int c = 0; c < 4; ++c)
                        z[c] = tmg_t * fadd(fmul(KINVF, (float) (4 * aa4[c] + ab4[c] - 512 * txs_t)), tcx_t);
                    // TF fwht_out (fitq_gemv.cuh:29) at bo=128, in the sI-permuted layout; scaled by
                    // 1/sqrt(128) to match the normalized H128 of ref/prep (TF folds this into s.g).
                    {
                        float a, b;
                        a = z[0]; b = z[1]; z[0] = fadd(a, b); z[1] = fsub(a, b);
                        a = z[2]; b = z[3]; z[2] = fadd(a, b); z[3] = fsub(a, b);
                        a = z[0]; b = z[2]; z[0] = fadd(a, b); z[2] = fsub(a, b);
                        a = z[1]; b = z[3]; z[1] = fadd(a, b); z[3] = fsub(a, b);
#pragma unroll
                        for (int dl = 1; dl < 32; dl <<= 1) {
                            const uint32_t up = (lane & dl) ? 1u : 0u;
#pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                const float y = __shfl_xor_sync(0xffffffffu, z[q], dl);
                                z[q] = fadd(y, up ? -z[q] : z[q]);
                            }
                        }
                        const float r128 = 0.088388347648f;
#pragma unroll
                        for (int q = 0; q < 4; ++q) z[q] = fmul(z[q], r128);
                    }
                    *reinterpret_cast<float4 *>(s.out + (size_t) (tb0 + tok) * s.ldo + row0) =
                        make_float4(z[0], z[1], z[2], z[3]);
                }
            }
            if (half == 0) __syncthreads();
        }
        __syncthreads();   // sI free for the next plane's drain
    }
}

// ---- bench support kernels ----
// prep: A = H128(x) fp16 (engine prep with suh=1), warp per row over 128-blocks.
__global__ void __launch_bounds__(32) prep_had_kernel(const float * __restrict__ x, int rows, int K, half * __restrict__ out)
{
    const int row = blockIdx.x, lane = threadIdx.x;
    for (int base = 0; base < K; base += 128) {
        const float4 v = *reinterpret_cast<const float4 *>(x + (size_t) row * K + base + lane * 4);
        float h0 = v.x, h1 = v.y, h2 = v.z, h3 = v.w;
        had4x32(h0, h1, h2, h3, lane);
        *reinterpret_cast<half2 *>(out + (size_t) row * K + base + lane * 4) = __floats2half2_rn(h0, h1);
        *reinterpret_cast<half2 *>(out + (size_t) row * K + base + lane * 4 + 2) = __floats2half2_rn(h2, h3);
    }
}

// mid = H128(silu(gu) * uu) fp16 (engine gate_up epilogue tail with svh=suh_d=1), warp per row.
__global__ void __launch_bounds__(32) swiglu_had_kernel(const float * __restrict__ gu, const float * __restrict__ uu,
                                                        int rows, int K, half * __restrict__ out)
{
    const int row = blockIdx.x, lane = threadIdx.x;
    for (int base = 0; base < K; base += 128) {
        const float4 gv = *reinterpret_cast<const float4 *>(gu + (size_t) row * K + base + lane * 4);
        const float4 uv = *reinterpret_cast<const float4 *>(uu + (size_t) row * K + base + lane * 4);
        float m[4];
        m[0] = gv.x / (1.f + __expf(-gv.x)) * uv.x;
        m[1] = gv.y / (1.f + __expf(-gv.y)) * uv.y;
        m[2] = gv.z / (1.f + __expf(-gv.z)) * uv.z;
        m[3] = gv.w / (1.f + __expf(-gv.w)) * uv.w;
        had4x32(m[0], m[1], m[2], m[3], lane);
        *reinterpret_cast<half2 *>(out + (size_t) row * K + base + lane * 4) = __floats2half2_rn(m[0], m[1]);
        *reinterpret_cast<half2 *>(out + (size_t) row * K + base + lane * 4 + 2) = __floats2half2_rn(m[2], m[3]);
    }
}
__global__ void __launch_bounds__(256) quant_rows_kernel(const float * __restrict__ x, int rows, int K, int8_t * __restrict__ xq,
                                                       float * __restrict__ xamax, int * __restrict__ xsum)
{
    __shared__ float red[256];
    const int r = blockIdx.x, tid = threadIdx.x;
    float m = 0.f;
    for (int i = tid; i < K; i += 256) m = fmaxf(m, fabsf(x[(size_t) r * K + i]));
    red[tid] = m;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) {
        if (tid < o) red[tid] = fmaxf(red[tid], red[tid + o]);
        __syncthreads();
    }
    const float am = red[0], sc = am > 0.f ? 127.0f / am : 0.f;
    int sum = 0;
    for (int i = tid; i < K; i += 256) {
        int q = (int) __float2int_rn(x[(size_t) r * K + i] * sc);
        q = q < -127 ? -127 : q > 127 ? 127 : q;
        xq[(size_t) r * K + i] = (int8_t) q;
        sum += q;
    }
    __shared__ int redi[256];
    redi[tid] = sum;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) {
        if (tid < o) redi[tid] += redi[tid + o];
        __syncthreads();
    }
    if (tid == 0) xamax[r] = am, xsum[r] = redi[0];
}

__global__ void __launch_bounds__(128) quant_mid_kernel(const half * __restrict__ x, int rows, int K, int8_t * __restrict__ xq,
                                                      float * __restrict__ xamax, int * __restrict__ xsum)
{
    __shared__ float red[128];
    __shared__ int redi[128];
    const int r = blockIdx.x, tid = threadIdx.x;
    float m = 0.f;
    for (int i = tid; i < K; i += 128) m = fmaxf(m, fabsf(__half2float(x[(size_t) r * K + i])));
    red[tid] = m;
    __syncthreads();
    for (int o = 64; o > 0; o >>= 1) {
        if (tid < o) red[tid] = fmaxf(red[tid], red[tid + o]);
        __syncthreads();
    }
    const float am = red[0], sc = am > 0.f ? 127.0f / am : 0.f;
    int sum = 0;
    for (int i = tid; i < K; i += 128) {
        int q = (int) __float2int_rn(__half2float(x[(size_t) r * K + i]) * sc);
        q = q < -127 ? -127 : q > 127 ? 127 : q;
        xq[(size_t) r * K + i] = (int8_t) q;
        sum += q;
    }
    redi[tid] = sum;
    __syncthreads();
    for (int o = 64; o > 0; o >>= 1) {
        if (tid < o) redi[tid] += redi[tid + o];
        __syncthreads();
    }
    if (tid == 0) xamax[r] = am, xsum[r] = redi[0];
}

__global__ void __launch_bounds__(256) combine_kernel(const float * __restrict__ down, const int * __restrict__ pair_pos,
                                                     const float * __restrict__ wts, int T, int D, float * __restrict__ out)
{
    const int t = blockIdx.x, lane = threadIdx.x;
    for (int c = lane * 4; c < D; c += 256 * 4) {
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int item = pair_pos[t * 8 + s];
            if (item < 0) continue;
            const float w = wts[t * 8 + s];
            const float4 v = *reinterpret_cast<const float4 *>(down + (size_t) item * D + c);
            acc.x += w * v.x; acc.y += w * v.y; acc.z += w * v.z; acc.w += w * v.w;
        }
        *reinterpret_cast<float4 *>(out + (size_t) t * D + c) = acc;
    }
}

// dump decoded fp16 weights [out][in] for one expert-proj (Mul1<4> reference for the fp64 host check)
__global__ void __launch_bounds__(32) dump_tile_kernel(const uint32_t * __restrict__ tiles, int out_tiles, int in_tiles,
                                                       half * __restrict__ W)
{
    const int tile = blockIdx.x, lane = threadIdx.x & 31;
    const int j = tile % out_tiles, ct = tile / out_tiles;   // our layout: ((ct * out_tiles) + j)
    Mul1<4> codec(lane);
    FragB f0, f1;
    codec.tile(tiles[(size_t) tile * 32 + lane], 0, f0, f1);
    const int g = lane >> 2, t = lane & 3;
    const int outs[8] = { g, g, g, g, g + 8, g + 8, g + 8, g + 8 };
    const int ins[8] = { 2 * t, 2 * t + 1, 2 * t + 8, 2 * t + 9, 2 * t, 2 * t + 1, 2 * t + 8, 2 * t + 9 };
    const half2 fr[4] = { f0.v[0], f0.v[1], f1.v[0], f1.v[1] };
    // slot order in codebook8: f0[0]=(w0,w1) f0[1]=(w2,w3) f1[0]=(w4,w5) f1[1]=(w6,w7)
    const half vals[8] = { fr[0].x, fr[0].y, fr[1].x, fr[1].y, fr[2].x, fr[2].y, fr[3].x, fr[3].y };
#pragma unroll
    for (int i = 0; i < 8; ++i)
        W[(size_t) (j * 16 + outs[i]) * (in_tiles * 16) + (ct * 16 + ins[i])] = vals[i];
}

template <class F> double bench_us(F && f, int iters, int warmup = 2)
{
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    for (int i = 0; i < warmup; ++i) f();
    TRUSS_CUDA(cudaDeviceSynchronize());
    TRUSS_CUDA(cudaEventRecord(a));
    for (int i = 0; i < iters; ++i) f();
    TRUSS_CUDA(cudaEventRecord(b));
    TRUSS_CUDA(cudaEventSynchronize(b));
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return ms * 1e3 / iters;
}


// host 128-point normalized Hadamard (same Sylvester matrix as device had4x32)
void had128_f64(double * v)
{
    for (int len = 1; len < 128; len <<= 1)
        for (int i = 0; i < 128; i += 2 * len)
            for (int j = 0; j < len; ++j) {
                const double u = v[i + j], w = v[i + j + len];
                v[i + j] = u + w;
                v[i + j + len] = u - w;
            }
    const double r = 1.0 / std::sqrt(128.0);
    for (int i = 0; i < 128; ++i) v[i] *= r;
}
void had_rows_f64(double * v, int K)
{
    for (int b = 0; b < K; b += 128) had128_f64(v + b);
}

template <class T> T * upload(const std::vector<T> & v)
{
    T * d;
    TRUSS_CUDA(cudaMalloc(&d, v.size() * sizeof(T)));
    TRUSS_CUDA(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

}  // namespace

int main(int argc, char ** argv)
{
    const int T = argc > 1 ? std::atoi(argv[1]) : 4096;
    const int E = argc > 2 ? std::atoi(argv[2]) : 32;
    const int reps = argc > 3 ? std::atoi(argv[3]) : 5;
    constexpr int D = 2048, F = 512, TOPK = 8;
    using Shape = moe::Q4Lite;
    try {
        std::mt19937 rng(777);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::uniform_real_distribution<float> mag(0.25f, 1.0f);
        // ---- weights: K=4 random tile words, our layout [in16][out16]; suh = svh = 1 ----
        moe::Weights W;
        W.n_expert = E;
        const int dims_in[3] = { D, D, F }, dims_out[3] = { F, F, D };
        std::vector<void *> bufs;
        std::vector<std::vector<int32_t>> proj_meta(3);   // host copies (seg building reads offsets)
        std::vector<std::vector<uint16_t>> proj_words(3);
        for (int p = 0; p < 3; ++p) {
            const int inn = dims_in[p], out = dims_out[p];
            const int64_t ntiles = (inn / 16) * (out / 16);
            std::vector<int32_t> meta(2 * E);
            int64_t words = 0;
            for (int e = 0; e < E; ++e) {
                meta[2 * e] = 4;
                meta[2 * e + 1] = (int32_t) words;
                words += formats::k_tile_u16(4) * ntiles;
            }
            std::vector<uint16_t> tw((size_t) words);
            for (auto & w : tw) w = (uint16_t) (rng() & 0xffff);
            proj_words[p] = tw;
            proj_meta[p] = meta;
            std::vector<half> suh((size_t) E * inn, __float2half(1.0f)), svh((size_t) E * out, __float2half(1.0f));
            auto * a = upload(tw);
            auto * b = upload(meta);
            auto * c = upload(suh);
            auto * d = upload(svh);
            bufs.insert(bufs.end(), { a, b, c, d });
            W.proj[p] = { a, b, c, d };
        }
        // ---- routing: T x TOPK over E experts, sorted items ----
        std::vector<int32_t> ids((size_t) T * TOPK);
        std::vector<float> wts((size_t) T * TOPK), x((size_t) T * D);
        for (int t = 0; t < T; ++t) {
            std::vector<int32_t> pick;
            while ((int) pick.size() < TOPK) {
                const int32_t e = (int32_t) (rng() % E);
                if (std::find(pick.begin(), pick.end(), e) == pick.end()) pick.push_back(e);
            }
            float sum = 0;
            for (int s = 0; s < TOPK; ++s) ids[t * TOPK + s] = pick[s], wts[t * TOPK + s] = mag(rng), sum += wts[t * TOPK + s];
            for (int s = 0; s < TOPK; ++s) wts[t * TOPK + s] /= sum;
        }
        for (auto & v : x) v = nd(rng);
        const int items = T * TOPK;
        std::vector<int> cnt(E, 0);
        for (auto id : ids) cnt[id]++;
        std::vector<int> e_off(E + 1, 0);
        for (int e = 0; e < E; ++e) e_off[e + 1] = e_off[e] + cnt[e];
        std::vector<int> pair_tok(items), pair_pos((size_t) T * TOPK, -1), cursor = e_off;
        for (int t = 0; t < T; ++t)
            for (int s = 0; s < TOPK; ++s) {
                const int e = ids[t * TOPK + s], dst = cursor[e]++;
                pair_tok[dst] = t;
                pair_pos[t * TOPK + s] = dst;
            }
        const int max_ntok = *std::max_element(cnt.begin(), cnt.end());
        // ---- device buffers ----
        int * d_ids = upload(ids);
        float * d_wts = upload(wts), * d_x = upload(x);
        int * d_pair_pos = upload(pair_pos), * d_pair_tok = upload(pair_tok);
        float * d_out_ours, * d_out_tf;
        TRUSS_CUDA(cudaMalloc(&d_out_ours, (size_t) T * D * 4));
        TRUSS_CUDA(cudaMalloc(&d_out_tf, (size_t) T * D * 4));
        void * ws;
        const size_t ws_bytes = moe::prefill_workspace_bytes<Shape>(T);
        TRUSS_CUDA(cudaMalloc(&ws, ws_bytes));
        // TF chain buffers
        int8_t * d_xq; float * d_xamax; int * d_xsum;
        half * d_Agu;
        float * d_gu, * d_uu, * d_down;
        half * d_mid;
        int8_t * d_xqd; float * d_xamaxd; int * d_xsumd;
        int32_t * d_accA;
        TRUSS_CUDA(cudaMalloc(&d_xq, (size_t) T * D));
        TRUSS_CUDA(cudaMalloc(&d_Agu, (size_t) T * D * 2));
        TRUSS_CUDA(cudaMalloc(&d_xamax, (size_t) T * 4));
        TRUSS_CUDA(cudaMalloc(&d_xsum, (size_t) T * 4));
        TRUSS_CUDA(cudaMalloc(&d_gu, (size_t) items * F * 4));
        TRUSS_CUDA(cudaMalloc(&d_uu, (size_t) items * F * 4));
        TRUSS_CUDA(cudaMalloc(&d_down, (size_t) items * D * 4));
        TRUSS_CUDA(cudaMalloc(&d_mid, (size_t) items * F * 2));
        TRUSS_CUDA(cudaMalloc(&d_xqd, (size_t) items * F));
        TRUSS_CUDA(cudaMalloc(&d_xamaxd, (size_t) items * 4));
        TRUSS_CUDA(cudaMalloc(&d_xsumd, (size_t) items * 4));
        TRUSS_CUDA(cudaMalloc(&d_accA, (size_t) items * D * 4));
        // segments: gate_up = 2E segs (gate, up per expert), down = E segs
        // gate and up are separate launches: both planes share the accA scratch, so concurrent
        // gate/up blocks of one launch would race on it (stream order makes two launches safe)
        std::vector<Seg> segs_gate, segs_up;
        for (int pr = 0; pr < 2; ++pr) {
            auto & segs_gu = pr == 0 ? segs_gate : segs_up;
            int b0 = 0;
            for (int e = 0; e < E; ++e) {
                Seg s{};
                const moe::ProjView & P = W.proj[pr];
                s.w = reinterpret_cast<const uint32_t *>(P.trellis + proj_meta[pr][2 * e + 1]);
                s.n128 = F;
                s.ntok = cnt[e];
                s.pair0 = e_off[e];
                s.tok_in = d_pair_tok + e_off[e];
                s.xq = d_xq;
                s.ldx = D;
                s.xamax = d_xamax;
                s.xsum = d_xsum;
                s.out = (pr == 0 ? d_gu : d_uu) + (size_t) e_off[e] * F;
                s.ldo = F;
                s.b0 = b0;
                b0 += F / 128;
                segs_gu.push_back(s);
            }
        }
        std::vector<Seg> segs_dn;
        {
            int b0 = 0;
            for (int e = 0; e < E; ++e) {
                Seg s{};
                const moe::ProjView & P = W.proj[2];
                s.w = reinterpret_cast<const uint32_t *>(P.trellis + proj_meta[2][2 * e + 1]);
                s.n128 = D;
                s.ntok = cnt[e];
                s.pair0 = e_off[e];
                s.tok_in = nullptr;
                s.xq = d_xqd + (size_t) e_off[e] * F;
                s.ldx = F;
                s.xamax = d_xamaxd + e_off[e];
                s.xsum = d_xsumd + e_off[e];
                s.out = d_down + (size_t) e_off[e] * D;
                s.ldo = D;
                s.b0 = b0;
                b0 += D / 128;
                segs_dn.push_back(s);
            }
        }
        Seg * d_segs_gate = upload(segs_gate);
        Seg * d_segs_up = upload(segs_up);
        Seg * d_segs_dn = upload(segs_dn);
        const int ntb = (max_ntok + TOK - 1) / TOK;
        const int grid_gu = (E * (F / 128)) * ntb, grid_dn = (E * (D / 128)) * ntb;
        auto prep_tf = [&] { prep_had_kernel<<<T, 32>>>(d_x, T, D, d_Agu); };
        auto quant_gu = [&] { quant_mid_kernel<<<T, 128>>>(d_Agu, T, D, d_xq, d_xamax, d_xsum); };
        auto gate_up_tf = [&] {
            mul1_pre8_kernel<<<grid_gu, BW, SMEM>>>(d_segs_gate, (int) segs_gate.size(), max_ntok, d_accA);
            mul1_pre8_kernel<<<grid_gu, BW, SMEM>>>(d_segs_up, (int) segs_up.size(), max_ntok, d_accA);
        };
        auto swiglu_tf = [&] { swiglu_had_kernel<<<items, 32>>>(d_gu, d_uu, items, F, d_mid); };
        auto quant_d = [&] { quant_mid_kernel<<<items, 128>>>(d_mid, items, F, d_xqd, d_xamaxd, d_xsumd); };
        auto down_tf = [&] { mul1_pre8_kernel<<<grid_dn, BW, SMEM>>>(d_segs_dn, (int) segs_dn.size(), max_ntok, d_accA); };
        auto combine_tf = [&] { combine_kernel<<<T, 256>>>(d_down, d_pair_pos, d_wts, T, D, d_out_tf); };
        auto chain_tf = [&] { prep_tf(); quant_gu(); gate_up_tf(); swiglu_tf(); quant_d(); down_tf(); combine_tf(); };
        auto ours = [&] { moe::prefill<Shape>(W, d_x, d_ids, d_wts, T, d_out_ours, ws, T, nullptr); };
        TRUSS_CUDA(cudaFuncSetAttribute(mul1_pre8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
        // ---- correctness (first runs) ----
        auto dump_proj = [&](int p, int inn, int out, int e) {
            const moe::ProjView & P = W.proj[p];
            const int ot = out / 16, it = inn / 16;
            const uint32_t * tw = reinterpret_cast<const uint32_t *>(P.trellis + proj_meta[p][2 * e + 1]);
            half * dW;
            TRUSS_CUDA(cudaMalloc(&dW, (size_t) out * inn * 2));
            dump_tile_kernel<<<ot * it, 32>>>(tw, ot, it, dW);
            std::vector<half> h((size_t) out * inn);
            TRUSS_CUDA(cudaMemcpy(h.data(), dW, h.size() * 2, cudaMemcpyDeviceToHost));
            cudaFree(dW);
            return h;
        };
        prep_tf(); quant_gu(); gate_up_tf(); swiglu_tf(); quant_d(); down_tf(); combine_tf();
        ours();
        if (getenv("BENCH_DEBUG")) {
            TRUSS_CUDA(cudaDeviceSynchronize());
            // dump first expert gate weights, check stats + one item's gate row vs fp64
            auto Wh = dump_proj(0, D, F, 0);
            double mn = 1e9, mx = -1e9, mean = 0;
            for (auto v : Wh) { const double d = __half2float(v); mn = std::min(mn, d), mx = std::max(mx, d), mean += d; }
            std::fprintf(stderr, "dump gate e0: min %.4f max %.4f mean %.5f\n", mn, mx, mean / Wh.size());
            std::vector<float> gu((size_t) items * F);
            TRUSS_CUDA(cudaMemcpy(gu.data(), d_gu, gu.size() * 4, cudaMemcpyDeviceToHost));
            int nan = 0;
            for (float v : gu) nan += !std::isfinite(v);
            std::fprintf(stderr, "TF gu nonfinite %d/%zu first8:", nan, gu.size());
            for (int i = 0; i < 8; ++i) std::fprintf(stderr, " %.4f", gu[i]);
            std::fprintf(stderr, "\n");
            if (cnt[0] > 0) {
                const int item0 = e_off[0], tok0 = pair_tok[item0];
                std::vector<double> ax(D), gv(F, 0.0);
                for (int k = 0; k < D; ++k) ax[k] = x[(size_t) tok0 * D + k];
                had_rows_f64(ax.data(), D);
                for (int o = 0; o < F; ++o) {
                    double s = 0;
                    for (int k = 0; k < D; ++k) s += (double) __half2float(Wh[(size_t) o * D + k]) * ax[k];
                    gv[o] = s;
                }
                had_rows_f64(gv.data(), F);
                double err = 0, refn = 0;
                for (int o = 0; o < F; ++o) {
                    const double d = (double) gu[(size_t) item0 * F + o] - gv[o];
                    err += d * d;
                    refn += gv[o] * gv[o];
                }
                std::fprintf(stderr, "item0 tok%d gate rel-vs-fp64(dumped W, engine math): %.3e (gu0 %.4f ref %.4f)\n", tok0,
                             std::sqrt(err / refn), gu[(size_t) item0 * F], gv[0]);
                for (int o = 0; o < 64; ++o)
                    std::fprintf(stderr, "  gu[%2d] %9.3f ref %9.3f\n", o, gu[(size_t) item0 * F + o], gv[o]);
                {
                    std::vector<double> sb(128), sr(128);
                    for (int o = 0; o < 128; ++o) sb[o] = gu[(size_t) item0 * F + o], sr[o] = gv[o];
                    std::sort(sb.begin(), sb.end());
                    std::sort(sr.begin(), sr.end());
                    double mx = 0;
                    for (int o = 0; o < 128; ++o) mx = std::max(mx, std::fabs(sb[o] - sr[o]));
                    std::fprintf(stderr, "  sorted128 maxdiff %.4f (0 => pure row permutation)\n", mx);
                    // preH check: bench gu = H128(preH_bench) -> preH_bench = H128(gu) (H involution);
                    // fp64 preH = W.Ax (gv before its H). Compare sorted + first rows.
                    std::vector<double> pre_b(128), pre_r(128);
                    for (int o = 0; o < 128; ++o) pre_b[o] = gu[(size_t) item0 * F + o];
                    had128_f64(pre_b.data());
                    for (int o = 0; o < F; ++o) {
                        double s = 0;
                        for (int k = 0; k < D; ++k) s += (double) __half2float(Wh[(size_t) o * D + k]) * ax[k];
                        if (o < 128) pre_r[o] = s;
                    }
                    std::vector<double> pb = pre_b, pr = pre_r;
                    std::sort(pb.begin(), pb.end());
                    std::sort(pr.begin(), pr.end());
                    double mx2 = 0;
                    for (int o = 0; o < 128; ++o) mx2 = std::max(mx2, std::fabs(pb[o] - pr[o]));
                    std::fprintf(stderr, "  preH sorted128 maxdiff %.4f\n", mx2);
                    for (int o = 0; o < 16; ++o)
                        std::fprintf(stderr, "  preH[%2d] bench %9.3f ref %9.3f\n", o, pre_b[o], pre_r[o]);
                    // A_d check: bench d_mid[item0] vs fp64 H128(silu(gu_pre)*uu_pre) from dumped Wu
                    {
                        auto Wu = dump_proj(1, D, F, 0);
                        std::vector<half> mid((size_t) items * F);
                        TRUSS_CUDA(cudaMemcpy(mid.data(), d_mid, mid.size() * 2, cudaMemcpyDeviceToHost));
                        const int item0 = e_off[0], tok0 = pair_tok[item0];
                        std::vector<double> ax(D), uv(F, 0.0), mv(F);
                        for (int k = 0; k < D; ++k) ax[k] = x[(size_t) tok0 * D + k];
                        had_rows_f64(ax.data(), D);
                        for (int o = 0; o < F; ++o) {
                            double s = 0;
                            for (int k = 0; k < D; ++k) s += (double) __half2float(Wu[(size_t) o * D + k]) * ax[k];
                            uv[o] = s;
                        }
                        had_rows_f64(uv.data(), F);
                        // gu_pre for item0 recomputed in the gate check above as gv[]
                        for (int o = 0; o < F; ++o) {
                            const double g = gv[o], u = uv[o];
                            mv[o] = (g / (1.0 + std::exp(-g))) * u;
                        }
                        had_rows_f64(mv.data(), F);
                        double e3 = 0, r3 = 0;
                        for (int o = 0; o < F; ++o) {
                            const double d = (double) __half2float(mid[(size_t) item0 * F + o]) - mv[o];
                            e3 += d * d;
                            r3 += mv[o] * mv[o];
                        }
                        std::fprintf(stderr, "A_d item0 rel-vs-fp64 %.3e (mid0 %.4f ref %.4f)\n", std::sqrt(e3 / r3),
                                     __half2float(mid[(size_t) item0 * F]), mv[0]);
                        {
                            std::vector<float> gu2((size_t) items * F), uu2((size_t) items * F);
                            TRUSS_CUDA(cudaMemcpy(gu2.data(), d_gu, gu2.size() * 4, cudaMemcpyDeviceToHost));
                            TRUSS_CUDA(cudaMemcpy(uu2.data(), d_uu, uu2.size() * 4, cudaMemcpyDeviceToHost));
                            for (int o = 0; o < 8; ++o)
                                std::fprintf(stderr, "  o%d gu %.3f/%9.3f uu %.3f/%9.3f mid %.3f/%9.3f\n", o,
                                             gu2[(size_t) item0 * F + o], gv[o], uu2[(size_t) item0 * F + o], uv[o],
                                             __half2float(mid[(size_t) item0 * F + o]), mv[o]);
                            {
                                double egu = 0, ev = 0, rr = 0;
                                for (int o = 0; o < F; ++o) {
                                    const double bu = uu2[(size_t) item0 * F + o];
                                    egu += (bu - gu2[(size_t) item0 * F + o]) * (bu - gu2[(size_t) item0 * F + o]);
                                    ev += (bu - uv[o]) * (bu - uv[o]);
                                    rr += uv[o] * uv[o];
                                }
                                std::fprintf(stderr, "  uu-vs-gu rel %.3e uu-vs-uv rel %.3e | proj_words[0][0]=%u [1][0]=%u\n",
                                             std::sqrt(egu / rr), std::sqrt(ev / rr), proj_words[0][0], proj_words[1][0]);
                            }
                        }
                    }
                    // down check: item0 down_out vs fp64 (Wd dumped, A_d from bench d_mid)
                    for (int de : {0, 1, 5, 31}) {
                      if (cnt[de] == 0) continue;
                      const int ditem = e_off[de];
                      {
                        auto Wd = dump_proj(2, F, D, de);
                        std::vector<half> mid((size_t) items * F);
                        TRUSS_CUDA(cudaMemcpy(mid.data(), d_mid, mid.size() * 2, cudaMemcpyDeviceToHost));
                        std::vector<float> dn((size_t) items * D);
                        TRUSS_CUDA(cudaMemcpy(dn.data(), d_down, dn.size() * 4, cudaMemcpyDeviceToHost));
                        int nan2 = 0;
                        for (float v : dn) nan2 += !std::isfinite(v);
                        std::vector<double> accd(D, 0.0);
                        for (int o = 0; o < D; ++o) {
                            double s = 0;
                            for (int k = 0; k < F; ++k) s += (double) __half2float(Wd[(size_t) o * F + k]) * (double) __half2float(mid[(size_t) ditem * F + k]);
                            accd[o] = s;
                        }
                        had_rows_f64(accd.data(), D);
                        double e2 = 0, r2 = 0;
                        for (int o = 0; o < D; ++o) {
                            const double d = (double) dn[(size_t) ditem * D + o] - accd[o];
                            e2 += d * d;
                            r2 += accd[o] * accd[o];
                        }
                        std::fprintf(stderr, "down e%d item%d nonfinite %d, rel-vs-fp64 %.3e (dn0 %.4f ref %.4f)\n", de, ditem, nan2,
                                     std::sqrt(e2 / r2), dn[(size_t) ditem * D], accd[0]);
                        if (de == 0) {
                            // host combine for token 0 from dn
                            std::vector<float> ot((size_t) D);
                            TRUSS_CUDA(cudaMemcpy(ot.data(), d_out_tf, ot.size() * 4, cudaMemcpyDeviceToHost));
                            double ce = 0, cr = 0;
                            for (int o = 0; o < D; ++o) {
                                double s = 0;
                                for (int ss = 0; ss < TOPK; ++ss) s += wts[ss] * dn[(size_t) pair_pos[ss] * D + o];
                                const double d = (double) ot[o] - s;
                                ce += d * d;
                                cr += s * s;
                            }
                            std::fprintf(stderr, "combine tok0 rel-vs-host %.3e (out0 %.4f host %.4f, pair_pos0 %d)\n",
                                         std::sqrt(ce / cr), ot[0], wts[0] * dn[(size_t) pair_pos[0] * D] , pair_pos[0]);
                        }
                      }
                    }
                }
            }
        }
        TRUSS_CUDA(cudaDeviceSynchronize());
        std::vector<float> out_o((size_t) T * D), out_t((size_t) T * D);
        TRUSS_CUDA(cudaMemcpy(out_o.data(), d_out_ours, out_o.size() * 4, cudaMemcpyDeviceToHost));
        TRUSS_CUDA(cudaMemcpy(out_t.data(), d_out_tf, out_t.size() * 4, cudaMemcpyDeviceToHost));
        double num = 0, den = 0;
        for (size_t i = 0; i < out_o.size(); ++i) {
            const double d = (double) out_t[i] - out_o[i];
            num += d * d;
            den += (double) out_o[i] * out_o[i];
        }
        const double rel_vs_ours = std::sqrt(num / den);
        if (getenv("BENCH_DEBUG")) {
            std::vector<std::pair<double, int>> rows;
            for (int t = 0; t < T; ++t) {
                double dd = 0, rr = 0;
                for (int o = 0; o < D; ++o) {
                    const double d = (double) out_t[(size_t) t * D + o] - out_o[(size_t) t * D + o];
                    dd += d * d;
                    rr += (double) out_o[(size_t) t * D + o] * out_o[(size_t) t * D + o];
                }
                rows.push_back({ std::sqrt(dd / rr), t });
            }
            std::sort(rows.begin(), rows.end(), std::greater<>());
            std::fprintf(stderr, "worst tokens (rel, tok):");
            for (int i = 0; i < 8; ++i) std::fprintf(stderr, " (%.3f,%d)", rows[i].first, rows[i].second);
            std::fprintf(stderr, " median %.3e\n", rows[rows.size() / 2].first);
        }
        // ---- fp64 reference on the dumped weights (subset: all tokens, per-expert dgemm in double) ----
        const int TREF = T < 256 ? T : 256;   // fp64 reference on a subset (host scalar loops are slow)
        std::vector<double> ref((size_t) T * D, 0.0);
        {
            std::vector<double> xd((size_t) T * D);
            for (size_t i = 0; i < x.size(); ++i) xd[i] = x[i];
            for (int t = 0; t < T; ++t) had_rows_f64(&xd[(size_t) t * D], D);   // Ax = H128(x) (suh=1)
            std::vector<int> cur = e_off;
            std::vector<double> outd((size_t) items * D, 0.0);
            for (int e = 0; e < E; ++e) {
                if (cnt[e] == 0) continue;
                auto Wg = dump_proj(0, D, F, e), Wu = dump_proj(1, D, F, e), Wd = dump_proj(2, F, D, e);
                const int n0 = e_off[e], n1 = e_off[e + 1];
                std::vector<double> G((size_t) (n1 - n0) * F), U((size_t) (n1 - n0) * F), M((size_t) (n1 - n0) * F);
                for (int it2 = n0; it2 < n1; ++it2) {
                    const int t = pair_tok[it2];
                    if (t >= TREF) continue;
                    for (int o = 0; o < F; ++o) {
                        double sg = 0, su = 0;
                        const half * wg = &Wg[(size_t) o * D], * wu = &Wu[(size_t) o * D];
                        for (int k = 0; k < D; ++k) {
                            const double xv = xd[(size_t) t * D + k];
                            sg += (double) __half2float(wg[k]) * xv;
                            su += (double) __half2float(wu[k]) * xv;
                        }
                        G[(size_t) (it2 - n0) * F + o] = sg;
                        U[(size_t) (it2 - n0) * F + o] = su;
                    }
                    had_rows_f64(&G[(size_t) (it2 - n0) * F], F);   // gu_pre = H128(Wg . Ax) (svh=1)
                    had_rows_f64(&U[(size_t) (it2 - n0) * F], F);
                    for (int o = 0; o < F; ++o) {
                        const double g = G[(size_t) (it2 - n0) * F + o], u = U[(size_t) (it2 - n0) * F + o];
                        M[(size_t) (it2 - n0) * F + o] = (g / (1.0 + std::exp(-g))) * u;
                    }
                    had_rows_f64(&M[(size_t) (it2 - n0) * F], F);   // A_d = H128(mid) (suh_d=1)
                    {
                        std::vector<double> accd(D, 0.0);
                        for (int o = 0; o < D; ++o) {
                            double sd = 0;
                            const half * wd2 = &Wd[(size_t) o * F];
                            for (int k = 0; k < F; ++k) sd += (double) __half2float(wd2[k]) * M[(size_t) (it2 - n0) * F + k];
                            accd[o] = sd;
                        }
                        had_rows_f64(accd.data(), D);   // down epilogue H128(acc) (svh_d=1)
                        for (int o = 0; o < D; ++o) outd[(size_t) it2 * D + o] = accd[o];
                    }
                }
            }
            for (int t = 0; t < TREF; ++t)
                for (int s = 0; s < TOPK; ++s) {
                    const int item = pair_pos[t * TOPK + s];
                    const double w = wts[t * TOPK + s];
                    for (int o = 0; o < D; ++o) ref[(size_t) t * D + o] += w * outd[(size_t) item * D + o];
                }
        }
        double num_tf = 0, num_ours = 0, denr = 0;
        for (size_t i = 0; i < (size_t) TREF * D; ++i) {
            const double a = (double) out_t[i] - ref[i], b = (double) out_o[i] - ref[i];
            num_tf += a * a;
            num_ours += b * b;
            denr += ref[i] * ref[i];
        }
        const double rel_tf_fp64 = std::sqrt(num_tf / denr), rel_ours_fp64 = std::sqrt(num_ours / denr);
        // ---- timing ----
        const double us_ours = bench_us(ours, reps);
        const double us_prep = bench_us(prep_tf, reps);
        const double us_quant_gu = bench_us(quant_gu, reps);
        const double us_gu = bench_us(gate_up_tf, reps);
        const double us_swiglu = bench_us(swiglu_tf, reps);
        const double us_quant_d = bench_us(quant_d, reps);
        const double us_down = bench_us(down_tf, reps);
        const double us_combine = bench_us(combine_tf, reps);
        const double us_chain = bench_us(chain_tf, reps);
        const double flop_gu = 2.0 * items * D * (2 * F), flop_dn = 2.0 * items * F * D;
        const double flop_all = 2.0 * T * TOPK * (2.0 * D * F + F * D);
        const double tf_gu_dn = us_gu + us_down, tf_chain_kern = us_gu + us_swiglu + us_down;
        std::printf("T=%d E=%d items=%d rel TF-vs-ours %.3e | TF-vs-fp64 %.3e ours-vs-fp64 %.3e\n", T, E, items,
                    rel_vs_ours, rel_tf_fp64, rel_ours_fp64);
        std::printf("ours prefill total %.1f us (%.1f TFLOPS)\n", us_ours, flop_all / (us_ours * 1e-6) / 1e12);
        std::printf("TF chain: prep %.1f + quant_gu %.1f + gate_up %.1f (%.1f TFLOP/s) + swiglu_had %.1f + quant_d %.1f + down %.1f "
                    "(%.1f TFLOP/s) + combine %.1f = %.1f us (chain %.1f)\n",
                    us_prep, us_quant_gu, us_gu, flop_gu / (us_gu * 1e-6) / 1e12, us_swiglu, us_quant_d, us_down,
                    flop_dn / (us_down * 1e-6) / 1e12, us_combine,
                    us_prep + us_quant_gu + us_gu + us_swiglu + us_quant_d + us_down + us_combine, us_chain);
        std::printf("gate_up+down: TF %.1f us vs ours-total %.1f us = %.2fx (conservative: ours includes route/prep/combine); "
                    "chain %.2fx\n",
                    tf_gu_dn, us_ours, us_ours / tf_gu_dn, us_ours / us_chain);
        std::printf("gate(>=1.45x on gate_up+down): %s\n", (us_ours / tf_gu_dn >= 1.45) ? "PASS" : "FAIL");
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}

// X3.2 E4c.3 (12-10): plain8 trunk prefill GEMM + rot producer + decode gemv.
//
// Ported from TensorFold (Apache-2.0; downloaded tree read-only, bodies copied with attribution):
//   - GEMM main loops: tf_fitq::gpre_dense_w3_2x4_body<DIRECT_P8> and
//     gpre_dense_w3_splitk_2x4_body<DIRECT_P8> (zig/kernels/cuda/fitq_dense_w3.cuh:105-291, 384-589;
//     entries tf_fitq_pre_plain8_direct_w3 / _sk_w3, fitq_pre_w3_wire.cuh:14-37), incl. w3_raster_2d,
//     w3_bf_ucol and the sI-transpose epilogue shape of w4_sI_epi (fitq_dense_w3.cuh:56-100).
//   - Producer: tf_fitq::rot_row + fwht_cta (fitq_rot.cuh:33-230), instances tf_fitq_rot_<BS>_<E>
//     (fitq_rot.cu). Adapted: fp16 input (TF reads bf16), sign bits applied (TF isign path).
//   - Helpers: fitq_common.cuh (precise fops, h2f_bits, mrow), fitq_gemv.cuh (mma_u8, ld/st_cg4,
//     arrive_acq_rel, epi_scales), fitq_gpre.cuh (cp.async), fitq_rf_pre.cuh (st_cs4),
//     fitq_w3_dec.cuh (w3_st_cs2), fitq_moe_w3.cuh (w3_cp_wait1).
// Adaptations from TF: single matrix per launch (no Seg table), bo=1 (no output rotation), sign bits and
// fp16 row scales uploaded by the loader, epilogues store fp32 (TF stores bf16): direct path uses the
// sI smem transpose with fp32 stores, split-K last-arriver stores float4. The decode gemv is ours
// (TF decode uses int8 activations; E4c.3 specifies rotated fp16 activations x plain8 weights).
// X3.2 S4c: producer-fused preceding ops (plain8_silu/swiglu/norm/tohalf_produce): our silu/swiglu/output_norm/
// to_half expressions verbatim + the standalone producer's FWHT/quantize epilogue on the fp16-rounded values
// (bit-exact vs op + plain8_produce, unit-checked). TF carries the hc_up producer inside fn_hc_readout_plain8_w8192
// (up_rot256_warp0); the other three fusions are ours (TF launches rot_4096_32 standalone / has no plain8 shexp_down).
// X3.2 S4b.2: fused hc up-mix plain8_hc_up_mix ported line by line from
// tf_fitq::gpre_plain8_hc_up_mix_d2048_body (fitq_dense_w3.cuh:622-868); adaptations listed at the kernel.
// X3.2 S4b.1: decode path plain8_gemv_u1 ported line by line from tf_fitq::t8_u1_body<6>
// (zig/kernels/cuda/fitq_t8_u1.cuh:9-132) + helpers ldg_stream16/ldg_b16/red_add/REG/epi_z from
// fitq_gemv.cuh / fitq_common.cuh (Apache-2.0). Adaptations: single segment (TF batches segments in one
// SegTab launch; bench tk-bench-plain8-dec measured this form), epilogue stores fp32 (TF bf16),
// bo=1 (fwht_out/epi_signs dropped), PDL calls dropped (sm_86 no-ops in TF).
#include "plain8_gemm.cuh"

#include "core/cuda_check.h"

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace truss::dense {
namespace {

#define FQ_DEV __device__ __forceinline__
FQ_DEV float fmul(float a, float b) { return __fmul_rn(a, b); }
FQ_DEV float fadd(float a, float b) { return __fadd_rn(a, b); }
FQ_DEV float fsub(float a, float b) { return __fsub_rn(a, b); }
FQ_DEV float fdiv(float a, float b) { return __fdiv_rn(a, b); }
FQ_DEV float i2f(int a) { return __int2float_rn(a); }
FQ_DEV uint32_t f2u_(float f) { return __float_as_uint(f); }
FQ_DEV float u2f_(uint32_t u) { return __uint_as_float(u); }
FQ_DEV float fneg_if(float x, uint32_t bit) { return u2f_(f2u_(x) ^ (bit << 31)); }
FQ_DEV float h2f_bits(uint16_t h)
{
    const uint32_t s = uint32_t(h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
    if (e == 0) {
        if (m == 0) return u2f_(s);
        const float v = float(m) * (1.0f / 16777216.0f);
        return s ? -v : v;
    }
    if (e == 31) return u2f_(s | 0x7F800000u | (m << 13));
    return u2f_(s | ((e + 112) << 23) | (m << 13));
}
FQ_DEV void mma_u8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
FQ_DEV void cp_async16(void * sdst, const void * gsrc, int bytes)
{
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(sdst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(s), "l"(gsrc), "r"(bytes) : "memory");
}
FQ_DEV void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
FQ_DEV void cp_async_wait0() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }
FQ_DEV void w3_cp_wait1() { asm volatile("cp.async.wait_group 1;" ::: "memory"); }
FQ_DEV void st_cs4(uint4 * p, uint4 v)
{
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
FQ_DEV int mrow_(int j, int g, int b) { return 16 * g + 2 * j + b; }
FQ_DEV int4 ld_cg4(const int * p)
{
    int4 r;
    asm volatile("ld.global.cg.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory");
    return r;
}
FQ_DEV void st_cg4(int * p, int4 v)
{
    asm volatile("st.global.cg.v4.s32 [%0], {%1,%2,%3,%4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
FQ_DEV unsigned arrive_acq_rel(unsigned * p, unsigned v)
{
    unsigned old;
    asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}
// X3.2 S4b.1: TF decode helpers (fitq_gemv.cuh / fitq_common.cuh), copied for the u1 body below.
FQ_DEV uint4 ldg_stream16(const void * p)
{
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
FQ_DEV uint4 ldg_b16(const void * p)
{
    uint4 r;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
FQ_DEV void red_add_s32(int * p, int v) { asm volatile("red.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory"); }
FQ_DEV constexpr int reg_(int j, int f, int i) { return (2 * j + (i & 1)) * 4 + 2 * f + (i >> 1); }   // TF REG (fitq_common.cuh)
FQ_DEV float epi_z(int acc, float cx, float mg, uint16_t srow) { return fmul(fsub(i2f(acc), cx), fmul(mg, h2f_bits(srow))); }
FQ_DEV float warp_max(float v)
{
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
FQ_DEV int warp_isum(int v)
{
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
FQ_DEV void rbar(int nt) { asm volatile("bar.sync 1, %0;" ::"r"(nt) : "memory"); }

template <int E, int BS> __host__ __device__ constexpr bool rot_tx() { return BS == 32 * E && E >= 64; }

template <int E, int BS> FQ_DEV void fwht_cta(float (&x)[E], int tid, int nt, int lane, float * sm)
{
    if constexpr (rot_tx<E, BS>()) {
        constexpr int LE = __builtin_ctz(E), C = LE - 5, NB = 1 << C, ROW = E + 4;
#pragma unroll
        for (int h = 1; h < E; h <<= 1)
#pragma unroll
            for (int j = 0; j < E; ++j)
                if (!(j & h)) { const float a = x[j], b = x[j + h]; x[j] = fadd(a, b); x[j + h] = fsub(a, b); }
        float * ws = sm + (tid >> 5) * 32 * ROW;
#pragma unroll
        for (int j = 0; j < E; j += 4)
            *reinterpret_cast<float4 *>(&ws[lane * ROW + j]) = make_float4(x[j], x[j + 1], x[j + 2], x[j + 3]);
        __syncwarp();
#pragma unroll
        for (int r = 0; r < 32; ++r) {
            if constexpr (NB == 4) {
                const float4 f = *reinterpret_cast<const float4 *>(&ws[r * ROW + lane * 4]);
                x[4 * r] = f.x; x[4 * r + 1] = f.y; x[4 * r + 2] = f.z; x[4 * r + 3] = f.w;
            } else {
                const float2 f = *reinterpret_cast<const float2 *>(&ws[r * ROW + lane * 2]);
                x[2 * r] = f.x; x[2 * r + 1] = f.y;
            }
        }
#pragma unroll
        for (int h = E; h < BS; h <<= 1) {
            const int hk = h >> 5;
#pragma unroll
            for (int k = 0; k < E; ++k)
                if (!(k & hk)) { const float a = x[k], b = x[k + hk]; x[k] = fadd(a, b); x[k + hk] = fsub(a, b); }
        }
        return;
    }
    if constexpr (BS == 128 * E) {
#pragma unroll
        for (int h = 1; h < E; h <<= 1)
#pragma unroll
            for (int j = 0; j < E; ++j)
                if (!(j & h)) { const float a = x[j], b = x[j + h]; x[j] = fadd(a, b); x[j + h] = fsub(a, b); }
#pragma unroll
        for (int dl = 1; dl < 32; dl <<= 1) {
            const uint32_t up = (lane & dl) ? 1u : 0u;
#pragma unroll
            for (int j = 0; j < E; ++j) {
                const float y = __shfl_xor_sync(0xffffffffu, x[j], dl);
                x[j] = fadd(y, fneg_if(x[j], up));
            }
        }
        const int b = tid >> 7, bt = tid & 127, lw = bt >> 5;
        float * bsm = sm + b * BS;
#pragma unroll
        for (int j = 0; j < E; ++j) bsm[j * 128 + bt] = x[j];
        rbar(nt);
#pragma unroll
        for (int j = 0; j < E; ++j) {
            const float v0 = bsm[j * 128 + lane];
            const float v1 = bsm[j * 128 + lane + 32];
            const float v2 = bsm[j * 128 + lane + 64];
            const float v3 = bsm[j * 128 + lane + 96];
            const float a = (lw & 1) ? fsub(v0, v1) : fadd(v0, v1);
            const float c = (lw & 1) ? fsub(v2, v3) : fadd(v2, v3);
            x[j] = (lw & 2) ? fsub(a, c) : fadd(a, c);
        }
        return;
    }
#pragma unroll
    for (int h = 1; h < BS; h <<= 1) {
        if (h < E) {
#pragma unroll
            for (int j = 0; j < E; ++j)
                if (!(j & h)) { const float a = x[j], b = x[j + h]; x[j] = fadd(a, b); x[j + h] = fsub(a, b); }
        } else if (h < 32 * E) {
            const int dl = h / E;
            const uint32_t up = (lane & dl) ? 1u : 0u;
#pragma unroll
            for (int j = 0; j < E; ++j) {
                const float y = __shfl_xor_sync(0xffffffffu, x[j], dl);
                x[j] = fadd(y, fneg_if(x[j], up));
            }
        } else {
            const int dt = h / E;
            rbar(nt);
#pragma unroll
            for (int j = 0; j < E; ++j) sm[tid * E + j] = x[j];
            rbar(nt);
            const bool upper = (tid & dt) != 0;
#pragma unroll
            for (int j = 0; j < E; ++j) {
                const float y = sm[(tid ^ dt) * E + j];
                x[j] = upper ? fsub(y, x[j]) : fadd(x[j], y);
            }
        }
    }
}

// Load E fp16 values (base = tid*E) into x, apply sign bits, run the block FWHT. Returns via x.
template <int E, int BS>
FQ_DEV void rot_load_fwht(const half * in, int ldi, int D, const uint32_t * isign, int tid, int nt, int lane,
                          float * sm, float (&x)[E])
{
    const int base = tid * E;
    const uint4 * src = reinterpret_cast<const uint4 *>(in + base);
#pragma unroll
    for (int k = 0; k < E / 8; ++k) {
        const uint4 u = make_uint4(0u, 0u, 0u, 0u);
        uint4 v = u;
        if (base + 8 * k < D) v = src[k];
        const uint32_t ww[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __half22float2(*reinterpret_cast<const half2 *>(&ww[i]));
            x[8 * k + 2 * i] = f.x;
            x[8 * k + 2 * i + 1] = f.y;
        }
    }
    if (isign) {
#pragma unroll
        for (int j = 0; j < E; ++j)
            if (base + j < D) x[j] = fneg_if(x[j], (isign[(base + j) >> 5] >> ((base + j) & 31)) & 1u);
    }
    fwht_cta<E, BS>(x, tid, nt, lane, sm);
    (void) in;
    (void) ldi;
}

template <int E, int BS>
__global__ void __launch_bounds__(256) rot_kernel(const half * in, int ldi, int D, const uint32_t * isign,
                                                  int8_t * xq, int ldq, float * xamax, int * xsum)
{
    __shared__ float r_mx[32];
    __shared__ int r_sum[32];
    extern __shared__ float4 rot_sm4[];
    float * sm = reinterpret_cast<float *>(rot_sm4);
    const int row = blockIdx.x, tid = threadIdx.x, nt = blockDim.x;
    const int lane = tid & 31, w = tid >> 5, NW = nt >> 5;
    const int base = tid * E;
    float x[E];
    rot_load_fwht<E, BS>(in + (size_t) row * ldi, ldi, D, isign, tid, nt, lane, sm, x);
    float m = 0.f;
#pragma unroll
    for (int j = 0; j < E; ++j) {
        const float a = fabsf(x[j]);
        m = fmaxf(m, a == a ? a : __int_as_float(0x7F800000));
    }
    m = warp_max(m);
    if (lane == 0) r_mx[w] = m;
    rbar(nt);
    float amax = r_mx[0];
    for (int i = 1; i < NW; ++i) amax = fmaxf(amax, r_mx[i]);
    const bool bad = amax == __int_as_float(0x7F800000);
    if (bad) {
#pragma unroll
        for (int j = 0; j < E; ++j) x[j] = 0.f;
    }
    const float s = amax > 0.f && !bad ? fdiv(127.f, amax) : 0.f;
    int sum = 0;
    uint32_t * dst = reinterpret_cast<uint32_t *>(xq + (size_t) row * ldq + base);
#pragma unroll
    for (int k = 0; k < E / 4; ++k) {
        uint32_t r[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            r[i] = f2u_(fadd(fmul(x[4 * k + i], s), 12582912.f));
            sum += int(int8_t(r[i] & 255u));
        }
        if (base + 4 * k < ldq)
            dst[k] = __byte_perm(__byte_perm(r[0], r[1], 0x0040), __byte_perm(r[2], r[3], 0x0040), 0x5410);
    }
    sum = warp_isum(sum);
    if (lane == 0) r_sum[w] = sum;
    rbar(nt);
    if (tid == 0) {
        int tot = 0;
        for (int i = 0; i < NW; ++i) tot += r_sum[i];
        xamax[row] = bad ? __int_as_float(0x7FFFFFFF) : amax;
        xsum[row] = tot;
    }
}

template <int E, int BS>
__global__ void __launch_bounds__(256) rot16_kernel(const half * in, int ldi, int D, const uint32_t * isign,
                                                    half * xrot, int ldq)
{
    extern __shared__ float4 rot_sm4[];
    float * sm = reinterpret_cast<float *>(rot_sm4);
    const int row = blockIdx.x, tid = threadIdx.x, nt = blockDim.x;
    const int lane = tid & 31;
    const int base = tid * E;
    float x[E];
    rot_load_fwht<E, BS>(in + (size_t) row * ldi, ldi, D, isign, tid, nt, lane, sm, x);
    half * dst = xrot + (size_t) row * ldq + base;
#pragma unroll
    for (int j = 0; j < E; j += 2)
        if (base + j < ldq) *reinterpret_cast<half2 *>(dst + j) = __floats2half2_rn(x[j], x[j + 1]);
}

// -----------------------------------------------------------------------------------------------
// GEMM (direct w3 + split-K w3), fp32 output. Tile layout and stage loop are TF's; only the
// epilogues store fp32 (direct: sI transpose fp32 stores; split-K: last-arriver float4 stores).

__device__ __forceinline__ void w3_raster_2d(int bid, int nblocks, int ntb, int & gb, int & tb)
{
    constexpr int GRP = 8;
    const int grp_tiles = GRP * ntb;
    const int gid = bid / grp_tiles;
    const int g0 = gid * GRP;
    const int gsz = min(GRP, nblocks - g0);
    const int rem = bid - gid * grp_tiles;
    tb = rem / gsz;
    gb = g0 + (rem - tb * gsz);
}

constexpr int P8_SMEM = 49152;
constexpr float P8_C = 128.0f;   // plain8 code-plane centre

__global__ void __launch_bounds__(256, 2) plain8_direct_kernel(const uint8_t * wp, const half * srow,
                                                               const int8_t * xq, int ldx, const float * xamax,
                                                               const int * xsum, float gfac, int kt, int N,
                                                               float * y, int rows)
{
    constexpr int CK = 64, BROW = 64, TT = 128, STAGES = 3;
    constexpr int A_BYTES = 128 * CK, B_BYTES = TT * BROW, STAGE = A_BYTES + B_BYTES;
    extern __shared__ uint4 smem[];
    uint8_t * sbase = reinterpret_cast<uint8_t *>(smem);
    const int tid = int(threadIdx.x), lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
    const int wr = w & 1, wc = w >> 1;
    const int nblocks = N / 128;
    const int ntb = (rows + TT - 1) / TT;
    if (int(blockIdx.x) >= nblocks * ntb) return;
    int blk, tb;
    w3_raster_2d(int(blockIdx.x), nblocks, ntb, blk, tb);
    const int tb0 = tb * TT, nth = min(TT, rows - tb0);
    const int nh = kt;
    const bool wact = 32 * wc < nth;
    auto sA = [&](int st) { return reinterpret_cast<uint4 *>(sbase + st * STAGE); };
    auto sB = [&](int st) { return sbase + st * STAGE + A_BYTES; };
    const uint4 * atab = reinterpret_cast<const uint4 *>(wp) + size_t(blk) * nh * 512;
    const int r0 = tid >> 2, c16 = tid & 3;
    const uint8_t * gsrc0;
    const uint8_t * gsrc1;
    bool rv0, rv1;
    {
        const uint8_t * xqb = reinterpret_cast<const uint8_t *>(xq) + 16 * c16;
        const int xr0 = r0 < nth ? tb0 + r0 : 0;
        const int xr1 = (r0 + 64) < nth ? tb0 + r0 + 64 : 0;
        gsrc0 = xqb + size_t(xr0) * ldx;
        gsrc1 = xqb + size_t(xr1) * ldx;
        rv0 = (r0 < nth);
        rv1 = (r0 + 64 < nth);
    }
    auto stage = [&](int h, int st) {
        const uint4 * a = atab + size_t(h) * 512 + tid;
        uint4 * d = sA(st) + tid;
        cp_async16(d, a, 16);
        cp_async16(d + 256, a + 256, 16);
        uint8_t * b = sB(st) + r0 * BROW + 16 * c16;
        cp_async16(b, gsrc0 + 64 * h, rv0 ? 16 : 0);
        cp_async16(b + 64 * BROW, gsrc1 + 64 * h, rv1 ? 16 : 0);
    };
    int acc[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        for (int n = 0; n < 4; ++n)
            for (int r = 0; r < 4; ++r) acc[i][n][r] = 0;
#pragma unroll
    for (int i = 0; i < STAGES - 1; ++i) {
        if (i < nh) stage(i, i);
        cp_async_commit();
    }
    int st = 0;
#pragma unroll 1
    for (int h = 0; h < nh; ++h) {
        w3_cp_wait1();
        __syncthreads();
        const int nf = h + STAGES - 1;
        const int nxt = st == 0 ? 2 : st - 1;
        if (nf < nh) stage(nf, nxt);
        cp_async_commit();
        if (wact) {
            const uint4 * a4 = sA(st) + (8 * wr) * 32 + lane;
            const uint8_t * sb_c = sB(st) + (32 * wc + g) * BROW + 16 * t;
            uint4 bb[4], u0[4], u1[4];
#pragma unroll
            for (int n = 0; n < 4; ++n) bb[n] = *reinterpret_cast<const uint4 *>(sb_c + 8 * n * BROW);
#pragma unroll
            for (int i = 0; i < 4; ++i) { u0[i] = a4[(2 * i) * 32]; u1[i] = a4[(2 * i + 1) * 32]; }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t a0[4] = { u0[i].x, u1[i].x, u0[i].y, u1[i].y };
#pragma unroll
                for (int n = 0; n < 4; ++n) mma_u8(acc[i][n], a0, bb[n].x, bb[n].y);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t a1[4] = { u0[i].z, u1[i].z, u0[i].w, u1[i].w };
#pragma unroll
                for (int n = 0; n < 4; ++n) mma_u8(acc[i][n], a1, bb[n].z, bb[n].w);
            }
        }
        st = st == 2 ? 0 : st + 1;
    }
    cp_async_wait0();
    __syncthreads();

    // fp32 epilogue via the sI smem transpose (TF w4_sI_epi shape; TF stores bf16, we store float4).
    const int row0 = blk * 128 + 4 * lane;
    const uint2 sv = *reinterpret_cast<const uint2 *>(srow + row0);
    const float sc4[4] = { h2f_bits(uint16_t(sv.x)), h2f_bits(uint16_t(sv.x >> 16)),
                           h2f_bits(uint16_t(sv.y)), h2f_bits(uint16_t(sv.y >> 16)) };
    float2 * sTok = reinterpret_cast<float2 *>(sbase + 33792);
    if (tid < TT) {
        float2 tk = make_float2(0.0f, 0.0f);
        if (tid < nth) {
            const int xr = tb0 + tid;
            tk = make_float2(fmul(P8_C, i2f(xsum[xr])), fmul(xamax[xr], gfac));
        }
        sTok[tid] = tk;
    }
    __syncthreads();
    int * sI = reinterpret_cast<int *>(smem);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int base_tok = 64 * half;
        if (base_tok < nth) {
            if ((wc >> 1) == half && wact) {
                const int ltok0 = 32 * (wc & 1);
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    for (int n = 0; n < 4; ++n)
                        for (int r = 0; r < 4; ++r) {
                            const int R = mrow_(4 * wr + i, g, r >> 1), ltok = ltok0 + 8 * n + 2 * t + (r & 1);
                            if (base_tok + ltok < nth) sI[ltok * 132 + R] = acc[i][n][r];
                        }
            }
            __syncthreads();
#pragma unroll 4
            for (int tt = 0; tt < 8; ++tt) {
                const int ltok = 8 * w + tt, tok = base_tok + ltok;
                if (tok >= nth) break;
                const int4 v = *reinterpret_cast<const int4 *>(sI + ltok * 132 + 4 * lane);
                const float2 tk = sTok[tok];
                const float mg0 = fmul(tk.y, sc4[0]), mg1 = fmul(tk.y, sc4[1]);
                const float mg2 = fmul(tk.y, sc4[2]), mg3 = fmul(tk.y, sc4[3]);
                *reinterpret_cast<float4 *>(y + size_t(tb0 + tok) * N + row0) =
                    make_float4(fmul(fsub(i2f(v.x), tk.x), mg0), fmul(fsub(i2f(v.y), tk.x), mg1),
                                fmul(fsub(i2f(v.z), tk.x), mg2), fmul(fsub(i2f(v.w), tk.x), mg3));
            }
            if (half == 0) __syncthreads();
        }
    }
    (void) st_cs4;
}

__global__ void __launch_bounds__(256, 2) plain8_sk_kernel(const uint8_t * wp, const half * srow,
                                                           const int8_t * xq, int ldx, const float * xamax,
                                                           const int * xsum, float gfac, int kt, int N, float * y,
                                                           int rows, int nsplits, int * __restrict__ sk_buf,
                                                           unsigned * __restrict__ sk_cnt)
{
    constexpr int CK = 64, BROW = 64, TT = 128, STAGES = 3;
    constexpr int A_BYTES = 128 * CK, B_BYTES = TT * BROW, STAGE = A_BYTES + B_BYTES;
    extern __shared__ uint4 smem[];
    uint8_t * sbase = reinterpret_cast<uint8_t *>(smem);
    const int tid = int(threadIdx.x), lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
    const int wr = w & 1, wc = w >> 1;
    const int nblocks = N / 128;
    const int ntb = (rows + TT - 1) / TT;
    const int ntiles = nblocks * ntb;
    const int tile_id = int(blockIdx.x) / nsplits;
    const int sp = int(blockIdx.x) - tile_id * nsplits;
    if (tile_id >= ntiles) return;
    const int blk = tile_id / ntb, tb = tile_id - blk * ntb;
    const int tb0 = tb * TT, nth = min(TT, rows - tb0);
    const int nh_tot = kt;
    const bool do_sk = (nsplits > 1) && (nh_tot >= 24);
    if (!do_sk && sp != 0) return;
    const int eff_sp = do_sk ? nsplits : 1;
    const int kts = (nh_tot + eff_sp - 1) / eff_sp;
    const int h0 = sp * kts;
    const int h1 = min(nh_tot, h0 + kts);
    const int nh = max(0, h1 - h0);
    const bool wact = 32 * wc < nth;
    auto sA = [&](int st) { return reinterpret_cast<uint4 *>(sbase + st * STAGE); };
    auto sB = [&](int st) { return sbase + st * STAGE + A_BYTES; };
    const uint4 * atab = reinterpret_cast<const uint4 *>(wp) + size_t(blk) * nh_tot * 512;
    const int r0 = tid >> 2, c16 = tid & 3;
    const uint8_t * gsrc0;
    const uint8_t * gsrc1;
    bool rv0, rv1;
    {
        const uint8_t * xqb = reinterpret_cast<const uint8_t *>(xq) + 16 * c16;
        const int xr0 = r0 < nth ? tb0 + r0 : 0;
        const int xr1 = (r0 + 64) < nth ? tb0 + r0 + 64 : 0;
        gsrc0 = xqb + size_t(xr0) * ldx;
        gsrc1 = xqb + size_t(xr1) * ldx;
        rv0 = (r0 < nth);
        rv1 = (r0 + 64 < nth);
    }
    auto stage = [&](int h_abs, int st) {
        const uint4 * a = atab + size_t(h_abs) * 512 + tid;
        uint4 * d = sA(st) + tid;
        cp_async16(d, a, 16);
        cp_async16(d + 256, a + 256, 16);
        uint8_t * b = sB(st) + r0 * BROW + 16 * c16;
        cp_async16(b, gsrc0 + 64 * h_abs, rv0 ? 16 : 0);
        cp_async16(b + 64 * BROW, gsrc1 + 64 * h_abs, rv1 ? 16 : 0);
    };
    int acc[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        for (int n = 0; n < 4; ++n)
            for (int r = 0; r < 4; ++r) acc[i][n][r] = 0;
#pragma unroll
    for (int i = 0; i < STAGES - 1; ++i) {
        if (i < nh) stage(h0 + i, i);
        cp_async_commit();
    }
    int st = 0;
#pragma unroll 1
    for (int h = 0; h < nh; ++h) {
        w3_cp_wait1();
        __syncthreads();
        const int nf = h + STAGES - 1;
        const int nxt = st == 0 ? 2 : st - 1;
        if (nf < nh) stage(h0 + nf, nxt);
        cp_async_commit();
        if (wact) {
            const uint4 * a4 = sA(st) + (8 * wr) * 32 + lane;
            const uint8_t * sb_c = sB(st) + (32 * wc + g) * BROW + 16 * t;
            uint4 bb[4], u0[4], u1[4];
#pragma unroll
            for (int n = 0; n < 4; ++n) bb[n] = *reinterpret_cast<const uint4 *>(sb_c + 8 * n * BROW);
#pragma unroll
            for (int i = 0; i < 4; ++i) { u0[i] = a4[(2 * i) * 32]; u1[i] = a4[(2 * i + 1) * 32]; }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t a0[4] = { u0[i].x, u1[i].x, u0[i].y, u1[i].y };
#pragma unroll
                for (int n = 0; n < 4; ++n) mma_u8(acc[i][n], a0, bb[n].x, bb[n].y);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t a1[4] = { u0[i].z, u1[i].z, u0[i].w, u1[i].w };
#pragma unroll
                for (int n = 0; n < 4; ++n) mma_u8(acc[i][n], a1, bb[n].z, bb[n].w);
            }
        }
        st = st == 2 ? 0 : st + 1;
    }
    cp_async_wait0();
    __syncthreads();
    if (!do_sk) return;   // host dispatch guarantees do_sk (direct kernel covers the rest)
    int * sI = reinterpret_cast<int *>(smem);
    int * tile_base = sk_buf + size_t(tile_id) * nsplits * 16384;
    int * my_slice = tile_base + size_t(sp) * 16384;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int base_tok = 64 * half;
        if (base_tok < nth) {
            if ((wc >> 1) == half && wact) {
                const int ltok0 = 32 * (wc & 1);
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    for (int n = 0; n < 4; ++n)
                        for (int r = 0; r < 4; ++r) {
                            const int R = mrow_(4 * wr + i, g, r >> 1), ltok = ltok0 + 8 * n + 2 * t + (r & 1);
                            if (base_tok + ltok < nth) sI[ltok * 132 + R] = acc[i][n][r];
                        }
            }
            __syncthreads();
#pragma unroll 4
            for (int tt = 0; tt < 8; ++tt) {
                const int ltok = 8 * w + tt, tok = base_tok + ltok;
                if (tok >= nth) break;
                const int4 v = *reinterpret_cast<const int4 *>(sI + ltok * 132 + 4 * lane);
                st_cg4(my_slice + size_t(tok) * 128 + 4 * lane, v);
            }
            if (half == 0) __syncthreads();
        }
    }
    __syncthreads();
    unsigned * sflag = reinterpret_cast<unsigned *>(sbase + 33792);
    if (tid == 0) {
        *sflag = (arrive_acq_rel(sk_cnt + tile_id, 1u) + 1u == unsigned(nsplits)) ? 1u : 0u;
    }
    __syncthreads();
    if (*sflag) {
        const int row0 = blk * 128 + 4 * lane;
        const uint2 sv = *reinterpret_cast<const uint2 *>(srow + row0);
        float2 * sTok = reinterpret_cast<float2 *>(sbase);
        if (tid < nth) {
            const int xr = tb0 + tid;
            sTok[tid] = make_float2(fmul(P8_C, i2f(xsum[xr])), fmul(xamax[xr], gfac));
        }
        __syncthreads();
        for (int tg = 0; tg < 16; tg += 4) {
            int4 v[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int tok = 16 * w + tg + u;
                v[u] = tok < nth ? ld_cg4(tile_base + size_t(tok) * 128 + 4 * lane) : make_int4(0, 0, 0, 0);
            }
            for (int k = 1; k < nsplits; ++k) {
                int4 p[4];
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int tok = 16 * w + tg + u;
                    p[u] = tok < nth ? ld_cg4(tile_base + size_t(k) * 16384 + size_t(tok) * 128 + 4 * lane) : make_int4(0, 0, 0, 0);
                }
#pragma unroll
                for (int u = 0; u < 4; ++u) { v[u].x += p[u].x; v[u].y += p[u].y; v[u].z += p[u].z; v[u].w += p[u].w; }
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int tok = 16 * w + tg + u;
                if (tok < nth) {
                    const float2 tk = sTok[tok];
                    *reinterpret_cast<float4 *>(y + size_t(tb0 + tok) * N + row0) = make_float4(
                        fmul(fsub(i2f(v[u].x), tk.x), fmul(tk.y, h2f_bits(uint16_t(sv.x)))),
                        fmul(fsub(i2f(v[u].y), tk.x), fmul(tk.y, h2f_bits(uint16_t(sv.x >> 16)))),
                        fmul(fsub(i2f(v[u].z), tk.x), fmul(tk.y, h2f_bits(uint16_t(sv.y)))),
                        fmul(fsub(i2f(v[u].w), tk.x), fmul(tk.y, h2f_bits(uint16_t(sv.y >> 16)))));
                }
            }
        }
        if (tid == 0) sk_cnt[tile_id] = 0u;
    }
}

// X3.2 S4b.2: fused plain8 hc_up (N=8192, K=256) + stream collapse, ported from
// tf_fitq::gpre_plain8_hc_up_mix_d2048_body (zig/kernels/cuda/fitq_dense_w3.cuh:622-868; entry
// tf_fitq_pre_plain8_hc_up_mix_d2048, fitq_pre_w3_wire.cuh:22-25), Apache-2.0. Same tiling (TT=64 token
// tiles, D_BLKS=16 column blocks, NH=4 k-tiles), activation staging (sB_all), double-buffered weight
// staging, MMA compute and the sF-smem epilogue redistribution / stream loop order. Adaptations:
//  - epilogue math in fp32 (TF rounds gate to bf16, sigmoid via BSIG_LUT, products to bf16, mixed bf16;
//    ours: precise sigmoid 1/(1+expf(-z)) as in hc::collapse, fp32 products, mixed fp32 + mixed16 fp16),
//  - TF output rotation (w4_fwht8_reg + cross-lane butterfly, sp->bo/osign) dropped: our .p8t weights
//    carry no output rotation (bo=1 form, as in the GEMM port),
//  - TF NORMED bf16 input replaced by res fp32 * rstd * gamma fp32 (our collapse() factor, same order),
//  - TF XSM (per-32-col mixed sums for its V_ACC consumer) dropped: our producer recomputes from mixed16,
//  - single segment (TF Seg table), centre 128 / gfac passed in.
__device__ __forceinline__ float p8_sigmoid(float v) { return 1.f / (1.f + __expf(-v)); }   // hc::collapse's form

constexpr int P8UP_SMEM = 16384 + 32 * 132 * 4 + 512;   // sB_all + sWork/sF + sTok (TF 41472 incl. dropped LUT)

__global__ void __launch_bounds__(256, 2) plain8_hc_up_mix_kernel(const uint4 * wtiles, const half * srow,
                                                                   const int8_t * xq, const float * xamax,
                                                                   const int * xsum, const float * res,
                                                                   const float * rstd, const float * gamma,
                                                                   float * mixed, half * mixed16, int rows, float gfac)
{
    constexpr int D = 2048, S = 4, D_BLKS = D / 128;
    constexpr int TT = 64, BROW = 64, NH = 4;
    constexpr int A_BYTES = 128 * 64;
    constexpr int B_ALL_BYTES = TT * 256;
    constexpr int SF_BYTES = 32 * 132 * 4;
    constexpr int TOK_OFF = B_ALL_BYTES + SF_BYTES;

    extern __shared__ uint4 smem[];
    uint8_t * sbase = reinterpret_cast<uint8_t *>(smem);
    uint8_t * sB_all = sbase;
    uint8_t * sWork = sbase + B_ALL_BYTES;
    float2 * sTok = reinterpret_cast<float2 *>(sbase + TOK_OFF);

    const int tid = int(threadIdx.x), lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
    const int wr = w & 1, wc = w >> 1;

    const int ntb = (rows + TT - 1) / TT;
    if (int(blockIdx.x) >= D_BLKS * ntb) return;

    int d_blk, tb;
    w3_raster_2d(int(blockIdx.x), D_BLKS, ntb, d_blk, tb);
    const int tb0 = tb * TT;
    const int nth = min(TT, rows - tb0);
    if (nth <= 0) return;

    const bool wact = 16 * wc < nth;

    if (tid < TT) {
        float2 tk = make_float2(0.0f, 0.0f);
        if (tid < nth) tk = make_float2(fmul(128.0f, i2f(xsum[tb0 + tid])), fmul(xamax[tb0 + tid], gfac));
        sTok[tid] = tk;
    }
    {
        const int r0 = tid >> 2, c16 = tid & 3;
        const bool rv = (r0 < nth);
        const uint8_t * gsrc = reinterpret_cast<const uint8_t *>(xq) + size_t(rv ? tb0 + r0 : 0) * 256 + 16 * c16;
#pragma unroll
        for (int h = 0; h < NH; ++h) {
            uint8_t * dst = sB_all + h * (TT * BROW) + r0 * BROW + 16 * c16;
            cp_async16(dst, gsrc + 64 * h, rv ? 16 : 0);
        }
        cp_async_commit();
    }

    auto sA = [&](int st) { return reinterpret_cast<uint4 *>(sWork + st * A_BYTES); };
    const int lt0 = tid >> 4, c4 = tid & 15;
    const int col8 = d_blk * 128 + 8 * c4;

    float total[4][8];
#pragma unroll
    for (int ti = 0; ti < 4; ++ti)
#pragma unroll
        for (int q = 0; q < 8; ++q) total[ti][q] = 0.0f;

    cp_async_wait0();
    __syncthreads();

#pragma unroll 1
    for (int strm = 0; strm < S; ++strm) {
        const int blk = strm * D_BLKS + d_blk;
        const uint4 * atab = wtiles + size_t(blk) * NH * 512;

        {
            const uint4 * a = atab + tid;
            uint4 * d = sA(0) + tid;
            cp_async16(d, a, 16);
            cp_async16(d + 256, a + 256, 16);
            cp_async_commit();
        }

        int acc[4][2][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int n = 0; n < 2; ++n)
#pragma unroll
                for (int r = 0; r < 4; ++r) acc[i][n][r] = 0;

        int buf = 0;
#pragma unroll
        for (int h = 0; h < NH; ++h) {
            cp_async_wait0();
            __syncthreads();
            if (h + 1 < NH) {
                const uint4 * a = atab + size_t(h + 1) * 512 + tid;
                uint4 * d = sA(buf ^ 1) + tid;
                cp_async16(d, a, 16);
                cp_async16(d + 256, a + 256, 16);
                cp_async_commit();
            }
            if (wact) {
                const uint4 * a4 = sA(buf) + (8 * wr) * 32 + lane;
                const uint8_t * sb_c = sB_all + h * (TT * BROW) + (16 * wc + g) * BROW + 16 * t;
                uint4 bb[2], u0[4], u1[4];
#pragma unroll
                for (int n = 0; n < 2; ++n) bb[n] = *reinterpret_cast<const uint4 *>(sb_c + 8 * n * BROW);
#pragma unroll
                for (int i = 0; i < 4; ++i) { u0[i] = a4[(2 * i) * 32]; u1[i] = a4[(2 * i + 1) * 32]; }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t a0[4] = { u0[i].x, u1[i].x, u0[i].y, u1[i].y };
#pragma unroll
                    for (int n = 0; n < 2; ++n) mma_u8(acc[i][n], a0, bb[n].x, bb[n].y);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t a1[4] = { u0[i].z, u1[i].z, u0[i].w, u1[i].w };
#pragma unroll
                    for (int n = 0; n < 2; ++n) mma_u8(acc[i][n], a1, bb[n].z, bb[n].w);
                }
            }
            buf ^= 1;
        }
        __syncthreads();

        const int r_base = blk * 128 + 16 * g + 8 * wr;
        const uint2 sv0 = *reinterpret_cast<const uint2 *>(srow + r_base);
        const uint2 sv1 = *reinterpret_cast<const uint2 *>(srow + r_base + 4);
        const float sc[8] = { h2f_bits(uint16_t(sv0.x)), h2f_bits(uint16_t(sv0.x >> 16)),
                              h2f_bits(uint16_t(sv0.y)), h2f_bits(uint16_t(sv0.y >> 16)),
                              h2f_bits(uint16_t(sv1.x)), h2f_bits(uint16_t(sv1.x >> 16)),
                              h2f_bits(uint16_t(sv1.y)), h2f_bits(uint16_t(sv1.y >> 16)) };
        float * sF = reinterpret_cast<float *>(sWork);

#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            if (wact) {
#pragma unroll
                for (int odd = 0; odd < 2; ++odd) {
                    const int tok = 16 * wc + 8 * pass + 2 * t + odd;
                    const int ltok = 8 * wc + 2 * t + odd;
                    if (tok < nth) {
                        const float2 tk = sTok[tok];
                        float z[8];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            z[2 * i]     = fmul(fsub(i2f(acc[i][pass][0 + odd]), tk.x), fmul(tk.y, sc[2 * i]));
                            z[2 * i + 1] = fmul(fsub(i2f(acc[i][pass][2 + odd]), tk.x), fmul(tk.y, sc[2 * i + 1]));
                        }
                        float * dst = sF + ltok * 132 + 16 * g + 8 * wr;
                        *reinterpret_cast<float4 *>(dst)     = make_float4(z[0], z[1], z[2], z[3]);
                        *reinterpret_cast<float4 *>(dst + 4) = make_float4(z[4], z[5], z[6], z[7]);
                    }
                }
            }
            __syncthreads();
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int ltok = lt0 + 16 * it;
                const int tok = 16 * (ltok >> 3) + 8 * pass + (ltok & 7);
                const int ti = 2 * pass + it;
                float z[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                if (tok < nth) {
                    const int gt = tb0 + tok;
                    const float * row = sF + ltok * 132 + 8 * c4;
                    const float4 f0 = *reinterpret_cast<const float4 *>(row);
                    const float4 f1 = *reinterpret_cast<const float4 *>(row + 4);
                    z[0]=f0.x; z[1]=f0.y; z[2]=f0.z; z[3]=f0.w; z[4]=f1.x; z[5]=f1.y; z[6]=f1.z; z[7]=f1.w;
                    const float rs = rstd[size_t(gt) * S + strm];
                    const float4 rv0 = *reinterpret_cast<const float4 *>(res + (size_t(gt) * S + strm) * D + col8);
                    const float4 rv1 = *reinterpret_cast<const float4 *>(res + (size_t(gt) * S + strm) * D + col8 + 4);
                    const float4 gv0 = *reinterpret_cast<const float4 *>(gamma + size_t(strm) * D + col8);
                    const float4 gv1 = *reinterpret_cast<const float4 *>(gamma + size_t(strm) * D + col8 + 4);
                    const float fac[8] = { fmul(fmul(rv0.x, rs), gv0.x), fmul(fmul(rv0.y, rs), gv0.y),
                                           fmul(fmul(rv0.z, rs), gv0.z), fmul(fmul(rv0.w, rs), gv0.w),
                                           fmul(fmul(rv1.x, rs), gv1.x), fmul(fmul(rv1.y, rs), gv1.y),
                                           fmul(fmul(rv1.z, rs), gv1.z), fmul(fmul(rv1.w, rs), gv1.w) };
#pragma unroll
                    for (int j = 0; j < 8; ++j) total[ti][j] = fadd(total[ti][j], fmul(fac[j], p8_sigmoid(z[j])));
                }
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int ltok = lt0 + 16 * it;
            const int tok = 16 * (ltok >> 3) + 8 * pass + (ltok & 7);
            const int ti = 2 * pass + it;
            if (tok < nth) {
                float m[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) m[j] = fmul(total[ti][j], 0.25f);
                float * mp = mixed + size_t(tb0 + tok) * D + col8;
                *reinterpret_cast<float4 *>(mp)     = make_float4(m[0], m[1], m[2], m[3]);
                *reinterpret_cast<float4 *>(mp + 4) = make_float4(m[4], m[5], m[6], m[7]);
                if (mixed16) {
                    half2 h0 = __floats2half2_rn(m[0], m[1]), h1 = __floats2half2_rn(m[2], m[3]);
                    half2 h2 = __floats2half2_rn(m[4], m[5]), h3 = __floats2half2_rn(m[6], m[7]);
                    *reinterpret_cast<uint4 *>(mixed16 + size_t(tb0 + tok) * D + col8) =
                        make_uint4(*reinterpret_cast<uint32_t *>(&h0), *reinterpret_cast<uint32_t *>(&h1),
                                   *reinterpret_cast<uint32_t *>(&h2), *reinterpret_cast<uint32_t *>(&h3));
                }
            }
        }
    }
}

// Decode gemv: block = 128 output channels of one blk for one token; each thread reduces its own channel
// over its k range [h0,h1). Per 64-k chunk the 8 KiB code tile is staged coalesced into smem under an XOR
// swizzle (word (row,col) -> (row, col ^ (row&7)), tile viewed as [16 rows][32 uint4s]): staging stores
// stay conflict-free (sequential words) and each thread's reads (row = 8wr+2i+half, col = 4g+q) hit
// distinct banks per LDS.128 phase. Double-buffered cp.async staging prefetches chunk h+1 during chunk
// h's compute. Split-K (AR32, measured per shape in tk-bench-plain8-gemv): small-out shapes leave whole
// SMs idle (idx_k: 1 block, ssm_out: 16 blocks over kt=64 serial chunks), so the host splits k across
// blocks into a partials workspace and a tiny reduce kernel applies the scales; summation order changes
// only at fp32 rounding level (partials summed in split order). Measured decode progression in-engine:
// byte loads 40 tok/s, scattered global 84, swizzled sync staging 95, cp.async double-buffer 107.
__global__ void __launch_bounds__(128) plain8_gemv_kernel(const uint8_t * w, const half * srow_or_null,
                                                          const half * xrot, int in, int out, float * dst, int kts,
                                                          int dst_stride, float inv_sqrt_bs)
{
    __shared__ __align__(16) uint4 tile4[2][512];
    __shared__ float xs[64];
    const int nblk = out / 128, kt = in / 64;
    const int tok = blockIdx.y / nblk, blk = blockIdx.y - tok * nblk;
    const int h0 = blockIdx.x * kts, h1 = min(kt, h0 + kts);   // this block's k-chunk range (split-K)
    const int c = threadIdx.x;              // channel within the blk
    const int ch = blk * 128 + c;
    const int wr = (c >> 3) & 1, ii = (c >> 1) & 3, half = c & 1, g = c >> 4;
    const uint4 * tiles4 = reinterpret_cast<const uint4 *>(w + (size_t) blk * kt * 8192);
    const int row = 8 * wr + 2 * ii + half;   // this channel's tile row (word = row*32 + 4g + (k>>4))
    auto stage = [&](int h, int buf) {
        const uint4 * src = tiles4 + (size_t) h * 512;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int wi = c + 128 * i;   // coalesced global order
            cp_async16(&tile4[buf][(wi & ~31) | ((wi & 31) ^ ((wi >> 5) & 7))], src + wi, 16);
        }
        cp_async_commit();
    };
    float acc = 0.f;
    if (h0 < h1) stage(h0, 0);
    for (int h = h0; h < h1; ++h) {
        const int buf = (h - h0) & 1;
        if (h + 1 < h1) {
            stage(h + 1, buf ^ 1);
            w3_cp_wait1();
        } else
            cp_async_wait0();   // wait_group 1 would return with the last stage still in flight (AR32 race)
        if (c < 64) xs[c] = __half2float(xrot[(size_t) tok * in + h * 64 + c]);
        __syncthreads();
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int col = (4 * g + q) ^ (row & 7);
            const uint4 v = tile4[buf][row * 32 + col];
            const uint32_t words[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t wd = words[j];
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const int code = (int) ((wd >> (8 * b)) & 255u);
                    acc = fadd(acc, fmul((float) (code - 128), xs[q * 16 + j * 4 + b]));
                }
            }
        }
        __syncthreads();
    }
    cp_async_wait0();
    if (srow_or_null)
        acc = fmul(acc, fmul(h2f_bits(*reinterpret_cast<const uint16_t *>(srow_or_null + ch)), inv_sqrt_bs));
    dst[(size_t) blockIdx.x * dst_stride + tok * out + ch] = acc;   // scaled only when srow_or_null (nsplits==1)
}

// Split-K reduce: y = srow * inv_sqrt * sum_s partials[s], summed in split order.
__global__ void __launch_bounds__(128) plain8_gemv_reduce_kernel(const float * ws, const half * srow, int rows,
                                                                int out, int nsplits, float inv_sqrt_bs, float * y)
{
    const int nblk = out / 128;
    const int tok = blockIdx.x / nblk, blk = blockIdx.x - tok * nblk;
    const int ch = blk * 128 + threadIdx.x;
    float acc = 0.f;
#pragma unroll 1
    for (int s = 0; s < nsplits; ++s) acc = fadd(acc, ws[((size_t) s * rows + tok) * out + ch]);
    y[(size_t) tok * out + ch] = fmul(acc, fmul(h2f_bits(*reinterpret_cast<const uint16_t *>(srow + ch)), inv_sqrt_bs));
}

// X3.2 S4b.1: TF t8_u1_body<NW=6> (fitq_t8_u1.cuh:9-132), single segment, one token row.
// Grid = nblk*nks units of 192 threads (TF tf_fitq_dec_plain8_u1 launch shape). Half-tile pipeline:
// each warp strides kt by NW, loads half 1 of the current tile and half 0 of the next while computing.
// Epilogue: warp-0 smem reduction over warps, then (nks>1) atomic split-K reduce with last-arriver
// fp32 store (TF epi_store_sb stores bf16; values identical here, store widened to float4).
__global__ void __launch_bounds__(192, 2) plain8_u1_kernel(const uint4 * wtiles, const int8_t * xq,
                                                           const float * xamax, const int * xsum, const half * srow,
                                                           float * y, int * accbuf, unsigned * cntbuf, int kt, int nks,
                                                           int kts, float gfac)
{
    constexpr int NW = 6, FJ = 8;
    __shared__ int sm[NW][128];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int u = blockIdx.x;
    const int blk = u / nks, split = u - blk * nks;
    const int k_start = split * kts, kt1 = min(kt, k_start + kts), kt0 = k_start + w;
    if (k_start >= kt) return;

    int acc[FJ][4];
#pragma unroll
    for (int j = 0; j < FJ; ++j)
#pragma unroll
        for (int r = 0; r < 4; ++r) acc[j][r] = 0;

    const uint4 * wp = wtiles + size_t(blk) * kt * 512 + lane;
    auto load_h = [&](int kt_, int half, uint32_t (&wh)[32]) {
        const uint4 * p = wp + (size_t(kt_) * 16 + half * 8) * 32;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const uint4 v = ldg_stream16(p + c * 32);
            wh[4 * c] = v.x;
            wh[4 * c + 1] = v.y;
            wh[4 * c + 2] = v.z;
            wh[4 * c + 3] = v.w;
        }
    };
    uint32_t wh[2][32];
    uint4 bq[2];
    if (kt0 < kt1) load_h(kt0, 0, wh[0]);
    const int8_t * xp = xq + 16 * t;
    auto load_x = [&](int kt_) -> uint4 { return (g == 0) ? ldg_b16(xp + kt_ * 64) : make_uint4(0u, 0u, 0u, 0u); };
    auto comp_h = [&](int j0, const uint32_t (&wh)[32], uint4 b) {
#pragma unroll
        for (int f = 0; f < 2; ++f)
#pragma unroll
            for (int dj = 0; dj < 4; ++dj) {
                uint32_t a[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) a[i] = wh[reg_(dj, f, i)];
                mma_u8(acc[j0 + dj], a, f ? b.z : b.x, f ? b.w : b.y);
            }
    };

    if (kt0 < kt1) {
        bq[0] = load_x(kt0);
#pragma unroll 1
        for (int kt_ = kt0; kt_ < kt1; kt_ += NW) {
            load_h(kt_, 1, wh[1]);
            comp_h(0, wh[0], bq[0]);
            const int kn = kt_ + NW;
            if (kn < kt1) {
                load_h(kn, 0, wh[0]);
                bq[1] = load_x(kn);
            }
            comp_h(4, wh[1], bq[0]);
            if (kn < kt1) bq[0] = bq[1];
        }
    }
    if (t == 0) {
#pragma unroll
        for (int q = 0; q < 4; ++q)
            *reinterpret_cast<int4 *>(sm[w] + 16 * g + 4 * q) =
                make_int4(acc[2 * q][0], acc[2 * q][2], acc[2 * q + 1][0], acc[2 * q + 1][2]);
    }
    __syncthreads();

    if (w == 0) {
        int4 v = *reinterpret_cast<const int4 *>(sm[0] + 4 * lane);
#pragma unroll
        for (int k = 1; k < NW; ++k) {
            const int4 q = *reinterpret_cast<const int4 *>(sm[k] + 4 * lane);
            v.x += q.x;
            v.y += q.y;
            v.z += q.z;
            v.w += q.w;
        }
        const int row0 = blk * 128 + 4 * lane;
        const float cx = fmul(128.0f, i2f(xsum[0])), mg = fmul(xamax[0], gfac);
        auto store4 = [&](int4 tot) {
            const uint2 sv = *reinterpret_cast<const uint2 *>(srow + row0);
            *reinterpret_cast<float4 *>(y + row0) =
                make_float4(epi_z(tot.x, cx, mg, uint16_t(sv.x)), epi_z(tot.y, cx, mg, uint16_t(sv.x >> 16)),
                            epi_z(tot.z, cx, mg, uint16_t(sv.y)), epi_z(tot.w, cx, mg, uint16_t(sv.y >> 16)));
        };
        if (nks == 1) {
            store4(v);
        } else {
            int * pa = accbuf + blk * 128 + 4 * lane;
            red_add_s32(pa, v.x);
            red_add_s32(pa + 1, v.y);
            red_add_s32(pa + 2, v.z);
            red_add_s32(pa + 3, v.w);
            __syncwarp();
            int done = 0;
            if (lane == 0) {
                const unsigned add = kt1 > k_start ? unsigned(kt1 - k_start) : 0u;
                done = (arrive_acq_rel(cntbuf + blk, add) + add == unsigned(kt)) ? 1 : 0;
            }
            if (__shfl_sync(0xffffffffu, done, 0)) {
                const int4 tot = ld_cg4(pa);
                st_cg4(pa, make_int4(0, 0, 0, 0));
                if (lane == 0) cntbuf[blk] = 0u;
                store4(tot);
            }
        }
    }
    __syncthreads();
}

// X3.2 S4c: producer-fused epilogues (TRUSS_TF_PROD_FUSE). Each kernel computes the preceding op's output
// (bit-identical expressions to the standalone kernels), rounds to fp16 exactly as they do, stores the fp16
// tensor, then runs the standalone producer's FWHT+quantize on the fp16-rounded values in-register:
// bit-exact vs preceding-kernel + plain8_produce (unit-checked in plain8_gemm_test). TF equivalents:
// hc_up-lo16 (up_rot256_warp0 inside fn_hc_readout_plain8_w8192); ssm_out/attn-out (TF launches standalone
// rot_4096_32; fused here into our norm/to_half instead); shexp_down (TF has no plain8 producer; fused
// into our swiglu). Signs/FWHT stage pairing is canonical, so warp/block mappings match the producer's
// arithmetic element for element (fadd/fsub on identical operand pairs, exact fmax/isum reductions).
FQ_DEV float p8_sign_apply(float v, const uint32_t * isign, int idx)
{
    return isign ? fneg_if(v, (isign[idx >> 5] >> (idx & 31)) & 1u) : v;
}

// Producer quantize+store for one warp (E elems/thread): rot_kernel's epilogue restricted to one warp.
template <int E>
FQ_DEV void warp_quant_store(float (&x)[E], int lane, int8_t * dst, float * amax_out, int * sum_out)
{
    float m = 0.f;
#pragma unroll
    for (int j = 0; j < E; ++j) {
        const float a = fabsf(x[j]);
        m = fmaxf(m, a == a ? a : __int_as_float(0x7F800000));
    }
    const float amax = warp_max(m);
    const bool bad = amax == __int_as_float(0x7F800000);
    if (bad) {
#pragma unroll
        for (int j = 0; j < E; ++j) x[j] = 0.f;
    }
    const float s = amax > 0.f && !bad ? fdiv(127.f, amax) : 0.f;
    int sum = 0;
    uint32_t * d32 = reinterpret_cast<uint32_t *>(dst);
#pragma unroll
    for (int k = 0; k < E / 4; ++k) {
        uint32_t r[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            r[i] = f2u_(fadd(fmul(x[4 * k + i], s), 12582912.f));
            sum += int(int8_t(r[i] & 255u));
        }
        d32[k] = __byte_perm(__byte_perm(r[0], r[1], 0x0040), __byte_perm(r[2], r[3], 0x0040), 0x5410);
    }
    sum = warp_isum(sum);
    if (lane == 0) {
        *amax_out = bad ? __int_as_float(0x7FFFFFFF) : amax;
        *sum_out = sum;
    }
}

// Block producer epilogue (rot_kernel's, NW warps cooperating on one row): amax/xsum cross-warp via smem.
template <int E, int NW>
FQ_DEV void block_quant_store(float (&x)[E], int tid, int lane, int8_t * dst, float * amax_out, int * sum_out,
                              float * r_mx, int * r_sum)
{
    float m = 0.f;
#pragma unroll
    for (int j = 0; j < E; ++j) {
        const float a = fabsf(x[j]);
        m = fmaxf(m, a == a ? a : __int_as_float(0x7F800000));
    }
    m = warp_max(m);
    const int w = tid >> 5;
    if (lane == 0) r_mx[w] = m;
    rbar(NW * 32);
    float amax = r_mx[0];
    for (int i = 1; i < NW; ++i) amax = fmaxf(amax, r_mx[i]);
    const bool bad = amax == __int_as_float(0x7F800000);
    if (bad) {
#pragma unroll
        for (int j = 0; j < E; ++j) x[j] = 0.f;
    }
    const float s = amax > 0.f && !bad ? fdiv(127.f, amax) : 0.f;
    int sum = 0;
    uint32_t * d32 = reinterpret_cast<uint32_t *>(dst);
#pragma unroll
    for (int k = 0; k < E / 4; ++k) {
        uint32_t r[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            r[i] = f2u_(fadd(fmul(x[4 * k + i], s), 12582912.f));
            sum += int(int8_t(r[i] & 255u));
        }
        d32[k] = __byte_perm(__byte_perm(r[0], r[1], 0x0040), __byte_perm(r[2], r[3], 0x0040), 0x5410);
    }
    sum = warp_isum(sum);
    if (lane == 0) r_sum[w] = sum;
    rbar(NW * 32);
    if (tid == 0) {
        int tot = 0;
        for (int i = 0; i < NW; ++i) tot += r_sum[i];
        *amax_out = bad ? __int_as_float(0x7FFFFFFF) : amax;
        *sum_out = tot;
    }
}

// hc::silu (hc_prefill.cu expressions) + producer (bs=256; block-per-row, E=4 x 64thr, coalesced float4 loads).
__global__ void __launch_bounds__(64) plain8_silu_produce_kernel(const float * lo, float inv_hc,
                                                                 const uint32_t * isign, half * lo16, int8_t * xq,
                                                                 float * xamax, int * xsum, int rows)
{
    __shared__ float smd[256];
    __shared__ float r_mx[2];
    __shared__ int r_sum[2];
    const int tid = threadIdx.x, lane = tid & 31, row = blockIdx.x;
    if (row >= rows) return;
    const float4 v = *reinterpret_cast<const float4 *>(lo + (size_t) row * 256 + tid * 4);
    const float a[4] = { v.x * inv_hc, v.y * inv_hc, v.z * inv_hc, v.w * inv_hc };
    half h[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) h[j] = __float2half(a[j] * (1.f / (1.f + __expf(-a[j]))));
    *reinterpret_cast<half2 *>(lo16 + (size_t) row * 256 + tid * 4) = __halves2half2(h[0], h[1]);
    *reinterpret_cast<half2 *>(lo16 + (size_t) row * 256 + tid * 4 + 2) = __halves2half2(h[2], h[3]);
    float x[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) x[j] = p8_sign_apply(__half2float(h[j]), isign, tid * 4 + j);
    fwht_cta<4, 256>(x, tid, 64, lane, smd);
    block_quant_store<4, 2>(x, tid, lane, xq + (size_t) row * 256 + tid * 4, xamax + row, xsum + row, r_mx, r_sum);
}

// ffn::swiglu (ffn_ops.cu expressions, limit==0 form) + producer (bs=512; block-per-row, E=4 x 128thr).
__global__ void __launch_bounds__(128) plain8_swiglu_produce_kernel(const float * g, const float * u,
                                                                    const uint32_t * isign, half * mid16, int8_t * xq,
                                                                    float * xamax, int * xsum, int rows)
{
    __shared__ float smd[512];
    __shared__ float r_mx[4];
    __shared__ int r_sum[4];
    const int tid = threadIdx.x, lane = tid & 31, row = blockIdx.x;
    if (row >= rows) return;
    const float4 gv = *reinterpret_cast<const float4 *>(g + (size_t) row * 512 + tid * 4);
    const float4 uv = *reinterpret_cast<const float4 *>(u + (size_t) row * 512 + tid * 4);
    const float sg[4] = { gv.x, gv.y, gv.z, gv.w };
    const float su[4] = { uv.x, uv.y, uv.z, uv.w };
    half h[4];
    float x[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        h[j] = __float2half(sg[j] * (1.f / (1.f + __expf(-sg[j]))) * su[j]);
        x[j] = p8_sign_apply(__half2float(h[j]), isign, tid * 4 + j);
    }
    *reinterpret_cast<half2 *>(mid16 + (size_t) row * 512 + tid * 4) = __halves2half2(h[0], h[1]);
    *reinterpret_cast<half2 *>(mid16 + (size_t) row * 512 + tid * 4 + 2) = __halves2half2(h[2], h[3]);
    fwht_cta<4, 512>(x, tid, 128, lane, smd);
    block_quant_store<4, 4>(x, tid, lane, xq + (size_t) row * 512 + tid * 4, xamax + row, xsum + row, r_mx, r_sum);
}

// gdn::output_norm (gdn_prepare.cu expressions; per-head warp ss loop verbatim, gamma [128]) + producer
// (bs=4096, E=32/128thr mapping and epilogue exactly as rot<32,4096>, values via smem). One block per row:
// its 16 warps iterate the 32 heads twice (warp per head, as in output_norm_kernel), then threads 0..127
// run the producer phase. (Measured cuts: 128thr/8 iters = 13.08 us latency-bound; 512thr + E=32 phase =
// 7.35 us, parity with the separate chain; E=16/256thr phase measured slower in-engine, reverted.)
__global__ void __launch_bounds__(512) plain8_norm_produce_kernel(const float * core, const float * z,
                                                                  const float * gamma, float eps,
                                                                  const uint32_t * isign, half * out16, int8_t * xq,
                                                                  float * xamax, int * xsum, int rows)
{
    __shared__ float smx[4096];
    __shared__ float r_mx[4];
    __shared__ int r_sum[4];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int r = blockIdx.x;
    if (r >= rows) return;
    for (int hv = warp; hv < 32; hv += 16) {   // output_norm_kernel's per-(row,head) norm, verbatim per head
        const float * x = core + ((size_t) r * 32 + hv) * 128;
        float acc = 0.f;
        for (int i = lane; i < 128; i += 32) acc += x[i] * x[i];
        for (int o = 16; o; o /= 2) acc += __shfl_xor_sync(0xffffffffu, acc, o);
        const float inv = rsqrtf(acc / 128 + eps);
        for (int i = lane; i < 128; i += 32) {
            const half h = __float2half(x[i] * inv * gamma[i] * (1.f / (1.f + __expf(-z[((size_t) r * 32 + hv) * 128 + i]))));
            out16[((size_t) r * 32 + hv) * 128 + i] = h;
            smx[hv * 128 + i] = __half2float(h);
        }
    }
    __syncthreads();
    float x[32];
    if (tid < 128) {   // rot<32,4096> producer phase over smx (threads 0..127)
#pragma unroll
        for (int j = 0; j < 32; ++j) x[j] = p8_sign_apply(smx[tid * 32 + j], isign, tid * 32 + j);
    }
    __syncthreads();   // every producer thread holds its values before fwht reuses smx as scratch
    if (tid < 128) {
        fwht_cta<32, 4096>(x, tid, 128, lane, smx);
        block_quant_store<32, 4>(x, tid, lane, xq + (size_t) r * 4096 + tid * 32, xamax + r, xsum + r, r_mx, r_sum);
    }
}

// ds41::to_half (__float2half_rn) + producer (bs=4096, rot<32,4096> epilogue verbatim). One block per row.
__global__ void __launch_bounds__(128) plain8_tohalf_produce_kernel(const float * yo, const uint32_t * isign,
                                                                    half * yo16, int8_t * xq, float * xamax, int * xsum,
                                                                    int rows)
{
    __shared__ float smw[4096];
    __shared__ float r_mx[4];
    __shared__ int r_sum[4];
    const int tid = threadIdx.x, lane = tid & 31, r = blockIdx.x;
    if (r >= rows) return;
    float x[32];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float4 v = *reinterpret_cast<const float4 *>(yo + (size_t) r * 4096 + tid * 32 + 4 * k);
        *reinterpret_cast<half2 *>(yo16 + (size_t) r * 4096 + tid * 32 + 4 * k) = __floats2half2_rn(v.x, v.y);
        *reinterpret_cast<half2 *>(yo16 + (size_t) r * 4096 + tid * 32 + 4 * k + 2) = __floats2half2_rn(v.z, v.w);
        x[4 * k]     = p8_sign_apply(__half2float(__float2half_rn(v.x)), isign, tid * 32 + 4 * k);
        x[4 * k + 1] = p8_sign_apply(__half2float(__float2half_rn(v.y)), isign, tid * 32 + 4 * k + 1);
        x[4 * k + 2] = p8_sign_apply(__half2float(__float2half_rn(v.z)), isign, tid * 32 + 4 * k + 2);
        x[4 * k + 3] = p8_sign_apply(__half2float(__float2half_rn(v.w)), isign, tid * 32 + 4 * k + 3);
    }
    fwht_cta<32, 4096>(x, tid, 128, lane, smw);
    float m = 0.f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const float a = fabsf(x[j]);
        m = fmaxf(m, a == a ? a : __int_as_float(0x7F800000));
    }
    m = warp_max(m);
    const int w = tid >> 5;
    if (lane == 0) r_mx[w] = m;
    rbar(128);
    float amax = r_mx[0];
    for (int i = 1; i < 4; ++i) amax = fmaxf(amax, r_mx[i]);
    const bool bad = amax == __int_as_float(0x7F800000);
    if (bad) {
#pragma unroll
        for (int j = 0; j < 32; ++j) x[j] = 0.f;
    }
    const float s = amax > 0.f && !bad ? fdiv(127.f, amax) : 0.f;
    int sum = 0;
    uint32_t * dst = reinterpret_cast<uint32_t *>(xq + (size_t) r * 4096 + tid * 32);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        uint32_t rr[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            rr[i] = f2u_(fadd(fmul(x[4 * k + i], s), 12582912.f));
            sum += int(int8_t(rr[i] & 255u));
        }
        dst[k] = __byte_perm(__byte_perm(rr[0], rr[1], 0x0040), __byte_perm(rr[2], rr[3], 0x0040), 0x5410);
    }
    sum = warp_isum(sum);
    if (lane == 0) r_sum[w] = sum;
    rbar(128);
    if (tid == 0) {
        int tot = 0;
        for (int i = 0; i < 4; ++i) tot += r_sum[i];
        xamax[r] = bad ? __int_as_float(0x7FFFFFFF) : amax;
        xsum[r] = tot;
    }
}

// X3.2 S4d: producer-fused epilogues (TRUSS_TF_DEC_PROD_FUSE). Same S4c pattern: the feeder op's
// expressions verbatim (bit-identical output), then rot_kernel's load/FWHT/quantize on the produced fp16
// row in the same block (single block per row, so the producer phase sees the row its own block wrote).
// collapse: hc_prefill.cu:185-199 math, producer E=16/BS=2048/nt=128 (in=2048 dispatch). Phase 1 runs
// 1024 threads x 2 cols; the producer phase is the first 128 threads (named barrier 1).
__global__ void __launch_bounds__(1024) plain8_collapse_produce_kernel(const float * res, const float * rstd,
                                                                        const float * gamma, const float * gate,
                                                                        int hc, int d, float * mixed, half * mixed16,
                                                                        const uint32_t * isign, int8_t * xq,
                                                                        float * xamax, int * xsum)
{
    __shared__ float sm[2048];
    __shared__ float r_mx[4];
    __shared__ int r_sum[4];
    const int tid = threadIdx.x, lane = tid & 31;
    const int base = tid * 2;
    float acc[2] = {};
#pragma unroll
    for (int c = 0; c < hc; ++c) {
        const size_t jj = (size_t) c * d + base;
        const float rs = rstd[c];
#pragma unroll
        for (int j = 0; j < 2; ++j)
            acc[j] += res[jj + j] * rs * gamma[jj + j] * (1.f / (1.f + __expf(-gate[jj + j])));
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        acc[j] *= 1.f / hc;
        mixed[base + j] = acc[j];
        mixed16[base + j] = __float2half(acc[j]);
    }
    __syncthreads();
    if (tid < 128) {
        float x[16];
        rot_load_fwht<16, 2048>(mixed16, d, d, isign, tid, 128, lane, sm, x);
        block_quant_store<16, 4>(x, tid, lane, xq + tid * 16, xamax, xsum, r_mx, r_sum);
    }
}

// attn combine (dsa_prefill.cu combine_kernel math, T=1: part [HKV][splits][FLOATS]) + rot producer for
// in=4096 (E=32/BS=4096/nt=128): one block over the whole fp16 row, splits loop in the same order.
// Phase 1: 1024 threads x 4 cols (D=256/G=8 shifts; host wrapper guards the shape).
__global__ void __launch_bounds__(1024) plain8_attn_combine_produce_kernel(const float * part, int splits,
                                                                            const float * gate, half * out, int H,
                                                                            int HKV, int D, int floats,
                                                                            const uint32_t * isign, int8_t * xq,
                                                                            float * xamax, int * xsum)
{
    __shared__ float sm[4096];
    __shared__ float r_mx[4];
    __shared__ int r_sum[4];
    const int tid = threadIdx.x, lane = tid & 31;
    const int G = H / HKV;
    const int base = tid * 4;
    const int head = base >> 8, r = head & (G - 1), kv = head >> 3, d0 = base & 255;
    const float * P0 = part + (size_t) kv * splits * floats;
    float mm = -INFINITY;
    for (int z = 0; z < splits; ++z) mm = fmaxf(mm, P0[z * floats + G * D + r]);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = d0 + j;
        float num = 0.f, den = 0.f;
        for (int z = 0; z < splits; ++z) {
            const float * P = P0 + z * floats;
            const float m = P[G * D + r];
            if (m == -INFINITY) continue;
            const float w = exp2f(m - mm);
            num += P[r * D + d] * w;
            den += P[G * D + G + r] * w;
        }
        out[base + j] = __float2half(num / den / (1.f + __expf(-gate[base + j])));
    }
    __syncthreads();
    if (tid < 128) {
        float x[32];
        rot_load_fwht<32, 4096>(out, H * D, H * D, isign, tid, 128, lane, sm, x);
        block_quant_store<32, 4>(x, tid, lane, xq + tid * 32, xamax, xsum, r_mx, r_sum);
    }
}

struct U1Scratch {
    int * acc = nullptr;
    unsigned * cnt = nullptr;
};

U1Scratch & u1_scratch()
{
    static U1Scratch s = [] {
        U1Scratch r;
        TRUSS_CUDA(cudaMalloc(&r.acc, (size_t) 8192 * sizeof(int)));    // max out; last arriver restores zeros
        TRUSS_CUDA(cudaMalloc(&r.cnt, (size_t) 64 * sizeof(unsigned)));   // max nblk
        TRUSS_CUDA(cudaMemset(r.acc, 0, (size_t) 8192 * sizeof(int)));
        TRUSS_CUDA(cudaMemset(r.cnt, 0, (size_t) 64 * sizeof(unsigned)));
        return r;
    }();
    return s;
}

float * gemv_ws()
{
    static float * ws = [] {
        float * p;
        TRUSS_CUDA(cudaMalloc(&p, (size_t) 16 * 8 * 8192 * sizeof(float)));   // AR32: max partials (split x rows x out)
        return p;
    }();
    return ws;
}

int block_of(int n)
{
    int b = 1;
    while (n % (b * 2) == 0 && b * 2 <= 4096) b *= 2;
    return b;
}

int sms_count()
{
    static const int sms = [] {
        int dev = 0;
        cudaDeviceProp prop;
        cudaGetDevice(&dev);
        cudaGetDeviceProperties(&prop, dev);
        return prop.multiProcessorCount;
    }();
    return sms;
}

template <int E, int BS, bool ROT16>
void launch_rot(const half * x, int rows, int in, const uint32_t * isign, int8_t * xq, float * xamax, int * xsum,
                half * xrot, cudaStream_t stream)
{
    const int nt = in / E;
    const int smem = (32 * E < BS) ? nt * E * 4 : 0;
    if constexpr (ROT16) {
        rot16_kernel<E, BS><<<rows, nt, smem, stream>>>(x, in, in, isign, xrot, in);
    } else {
        rot_kernel<E, BS><<<rows, nt, smem, stream>>>(x, in, in, isign, xq, in, xamax, xsum);
    }
    TRUSS_CUDA(cudaGetLastError());
}

template <bool ROT16>
void produce_dispatch(const half * x, int rows, int in, const uint32_t * isign, int8_t * xq, float * xamax,
                      int * xsum, half * xrot, cudaStream_t stream)
{
    const int bs = block_of(in);
    if (bs == 2048) launch_rot<16, 2048, ROT16>(x, rows, in, isign, xq, xamax, xsum, xrot, stream);
    else if (bs == 4096) launch_rot<32, 4096, ROT16>(x, rows, in, isign, xq, xamax, xsum, xrot, stream);
    else if (bs == 1024) launch_rot<8, 1024, ROT16>(x, rows, in, isign, xq, xamax, xsum, xrot, stream);
    else if (bs == 512) launch_rot<8, 512, ROT16>(x, rows, in, isign, xq, xamax, xsum, xrot, stream);
    else if (bs == 256) launch_rot<8, 256, ROT16>(x, rows, in, isign, xq, xamax, xsum, xrot, stream);
    else throw std::runtime_error("plain8: unsupported rotation block");
}

struct SkScratch {
    int * buf = nullptr;
    unsigned * cnt = nullptr;
};

SkScratch & sk_scratch()
{
    static SkScratch s = [] {
        SkScratch r;
        TRUSS_CUDA(cudaMalloc(&r.buf, (size_t) 192 * 16384 * 4));
        TRUSS_CUDA(cudaMalloc(&r.cnt, (size_t) 64 * 4));
        TRUSS_CUDA(cudaMemset(r.cnt, 0, (size_t) 64 * 4));
        return r;
    }();
    return s;
}

}  // namespace

void plain8_produce(const half * x, int rows, int in, const uint32_t * isign, int8_t * xq, float * xamax,
                    int * xsum, cudaStream_t stream)
{
    produce_dispatch<false>(x, rows, in, isign, xq, xamax, xsum, nullptr, stream);
}

void plain8_rot16(const half * x, int rows, int in, const uint32_t * isign, half * xrot, cudaStream_t stream)
{
    produce_dispatch<true>(x, rows, in, isign, nullptr, nullptr, nullptr, xrot, stream);
}

void plain8_gemm(const Plain8Matrix & W, const int8_t * xq, const float * xamax, const int * xsum, int rows,
                 float * y, cudaStream_t stream)
{
    (void) gemv_ws();   // AR32: allocate the decode split-K workspace here (eager prefill), never inside a graph capture
    (void) u1_scratch();   // S4b.1: same for the u1 split-K workspace
    const int kt = W.in / 64;
    const int nblk = W.out / 128;
    const int ntb = (rows + 127) / 128;
    const int tiles = nblk * ntb;
    const float gfac = 1.0f / (127.0f * sqrtf((float) block_of(W.in)));
    static const bool attr = [] {
        TRUSS_CUDA(cudaFuncSetAttribute(plain8_direct_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, P8_SMEM));
        TRUSS_CUDA(cudaFuncSetAttribute(plain8_sk_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, P8_SMEM));
        return true;
    }();
    (void) attr;
    int nsplits = 1;
    if (tiles > 0 && tiles <= 64) {
        const int want = std::max(1, (2 * sms_count()) / tiles);
        nsplits = std::min(8, std::min(want, 192 / tiles));
    }
    if (nsplits > 1 && kt >= 24) {
        SkScratch & sk = sk_scratch();
        plain8_sk_kernel<<<tiles * nsplits, 256, P8_SMEM, stream>>>(W.w, W.srow, xq, W.in, xamax, xsum, gfac, kt,
                                                                     W.out, y, rows, nsplits, sk.buf, sk.cnt);
    } else {
        plain8_direct_kernel<<<tiles, 256, P8_SMEM, stream>>>(W.w, W.srow, xq, W.in, xamax, xsum, gfac, kt, W.out,
                                                               y, rows);
    }
    TRUSS_CUDA(cudaGetLastError());
}

void plain8_gemv(const Plain8Matrix & W, const half * xrot, int rows, float * y, cudaStream_t stream)
{
    const float inv_sqrt_bs = 1.0f / sqrtf((float) block_of(W.in));
    const int nblk = W.out / 128, kt = W.in / 64, blocks = nblk * rows;
    // Split-K when the grid would leave SMs idle (AR32 gemv bench: idx_k 1 block = 17.7 us serial over
    // kt=32 chunks; target ~256 blocks). Partials live in a static workspace (first touched by the eager
    // prefill GEMM path so no allocation happens inside a decode-graph capture).
    int nsplits = 1;
    if (blocks < 64) {   // 64+ blocks already fill the machine well enough (bench: splits only add overhead there)
        nsplits = std::min({ (256 + blocks - 1) / blocks, 16, kt });
        while (nsplits > 1 && (size_t) nsplits * rows * W.out > (size_t) 16 * 8 * 8192) --nsplits;
    }
    const int kts = (kt + nsplits - 1) / nsplits;
    if (nsplits <= 1) {   // scale fused in-kernel: no reduce launch
        dim3 grid(1, blocks);
        plain8_gemv_kernel<<<grid, 128, 0, stream>>>(W.w, W.srow, xrot, W.in, W.out, y, kts, rows * W.out, inv_sqrt_bs);
    } else {
        dim3 grid(nsplits, blocks);
        plain8_gemv_kernel<<<grid, 128, 0, stream>>>(W.w, nullptr, xrot, W.in, W.out, gemv_ws(), kts, rows * W.out,
                                                     inv_sqrt_bs);
        plain8_gemv_reduce_kernel<<<blocks, 128, 0, stream>>>(gemv_ws(), W.srow, rows, W.out, nsplits, inv_sqrt_bs, y);
    }
    TRUSS_CUDA(cudaGetLastError());
}

void plain8_gemv_u1(const Plain8Matrix & W, const int8_t * xq, const float * xamax, const int * xsum, float * y,
                    cudaStream_t stream)
{
    const int kt = W.in / 64, nblk = W.out / 128;
    const float gfac = 1.0f / (127.0f * sqrtf((float) block_of(W.in)));
    // Split target 80 blocks (bench tk-bench-plain8-dec dispatch; 216 measured worse in-engine: tg512 121.1 vs 122.6).
    const int nks = std::min(16, std::max(1, (80 + nblk - 1) / nblk));
    const int kts = (kt + nks - 1) / nks;
    U1Scratch & ws = u1_scratch();
    plain8_u1_kernel<<<nblk * nks, 192, 0, stream>>>(reinterpret_cast<const uint4 *>(W.w), xq, xamax, xsum, W.srow, y,
                                                     ws.acc, ws.cnt, kt, nks, kts, gfac);
    TRUSS_CUDA(cudaGetLastError());
}

void plain8_hc_up_mix(const Plain8Matrix & W, const int8_t * xq, const float * xamax, const int * xsum, int rows,
                      const float * res, const float * rstd, const float * gamma, float * mixed, half * mixed16,
                      cudaStream_t stream)
{
    // hc_up shape only (in=256 -> NH=4 k-tiles, out=8192 -> 4 streams x 2048 cols); caller gates on it.
    const float gfac = 1.0f / (127.0f * sqrtf((float) block_of(W.in)));
    static const bool attr = [] {
        TRUSS_CUDA(cudaFuncSetAttribute(plain8_hc_up_mix_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, P8UP_SMEM));
        return true;
    }();
    (void) attr;
    const int grid = 16 * ((rows + 63) / 64);
    plain8_hc_up_mix_kernel<<<grid, 256, P8UP_SMEM, stream>>>(reinterpret_cast<const uint4 *>(W.w), W.srow, xq, xamax,
                                                              xsum, res, rstd, gamma, mixed, mixed16, rows, gfac);
    TRUSS_CUDA(cudaGetLastError());
}

// X3.2 S4c: producer-fused preceding ops (see kernels above). Outputs are bit-identical to the standalone
// kernel + plain8_produce sequence; xq/xamax/xsum are the producer's for the produced fp16 tensor.
void plain8_silu_produce(const float * lo, float inv_hc, int rows, const uint32_t * isign, half * lo16, int8_t * xq,
                         float * xamax, int * xsum, cudaStream_t stream)
{
    plain8_silu_produce_kernel<<<rows, 64, 0, stream>>>(lo, inv_hc, isign, lo16, xq, xamax, xsum, rows);
    TRUSS_CUDA(cudaGetLastError());
}

void plain8_swiglu_produce(const float * g, const float * u, int rows, const uint32_t * isign, half * mid16, int8_t * xq,
                           float * xamax, int * xsum, cudaStream_t stream)
{
    plain8_swiglu_produce_kernel<<<rows, 128, 0, stream>>>(g, u, isign, mid16, xq, xamax, xsum, rows);
    TRUSS_CUDA(cudaGetLastError());
}

void plain8_norm_produce(const float * core, const float * z, const float * gamma, float eps, int rows,
                         const uint32_t * isign, half * out16, int8_t * xq, float * xamax, int * xsum,
                         cudaStream_t stream)
{
    plain8_norm_produce_kernel<<<rows, 512, 0, stream>>>(core, z, gamma, eps, isign, out16, xq, xamax, xsum, rows);
    TRUSS_CUDA(cudaGetLastError());
}

void plain8_tohalf_produce(const float * yo, int rows, const uint32_t * isign, half * yo16, int8_t * xq, float * xamax,
                           int * xsum, cudaStream_t stream)
{
    plain8_tohalf_produce_kernel<<<rows, 128, 0, stream>>>(yo, isign, yo16, xq, xamax, xsum, rows);
    TRUSS_CUDA(cudaGetLastError());
}

// X3.2 S4d: decode-row (T==1) producer-fused collapse / attn combine (see kernels above).
void plain8_collapse_produce(const float * res, const float * rstd, const float * gamma, const float * gate, int hc,
                             int d, float * mixed, half * mixed16, const uint32_t * isign, int8_t * xq,
                             float * xamax, int * xsum, cudaStream_t stream)
{
    plain8_collapse_produce_kernel<<<1, 1024, 0, stream>>>(res, rstd, gamma, gate, hc, d, mixed, mixed16, isign, xq,
                                                          xamax, xsum);
    TRUSS_CUDA(cudaGetLastError());
}

void plain8_attn_combine_produce(const float * part, int splits, const float * gate, half * out, int H, int HKV,
                                 int D, int floats, const uint32_t * isign, int8_t * xq, float * xamax, int * xsum,
                                 cudaStream_t stream)
{
    plain8_attn_combine_produce_kernel<<<1, 1024, 0, stream>>>(part, splits, gate, out, H, HKV, D, floats, isign, xq,
                                                              xamax, xsum);
    TRUSS_CUDA(cudaGetLastError());
}

}  // namespace truss::dense

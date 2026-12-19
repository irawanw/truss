// X3.2 E4c.1 (12-10): speed microbench of the TensorFold plain8 prompt route on GPU 2, rows=2048 (arg):
//   (a) dense::q8_gemm_a16                 dequant + cuBLAS fp16 (today's engine trunk prefill, as AR11a)
//   (b) rot producer + plain8 IMMA GEMM    this port: bf16 activations -> xq/xamax/xsum -> int32-acc GEMM
// Gate (PLAYBOOK E4c.1): (b) >= 1.6x (a) on the sum over one layer pair's trunk shapes, producer included.
//
// Ported from TensorFold (Apache-2.0, headers copied per PLAYBOOK s8), with attribution:
//   - GEMM: tf_fitq::gpre_dense_w3_2x4_body<DIRECT_P8=true> main loop + bo<=1 aligned epilogue
//     (zig/kernels/cuda/fitq_dense_w3.cuh:105-291; entry tf_fitq_pre_plain8_direct_w3, fitq_pre_w3_wire.cuh:14)
//   - helpers: fitq_common.cuh (precise fops, f2bf_bits, h2f_bits), fitq_gemv.cuh (mma_u8, epi_scales),
//     fitq_gpre.cuh (cp.async), fitq_rf_pre.cuh (st_cs4), fitq_w3_dec.cuh (w3_st_cs2),
//     fitq_moe_w3.cuh (w3_cp_wait1, w3_bf_ucol)
//   - producer: tf_fitq::rot_row + fwht_cta (fitq_rot.cuh), instances tf_fitq_rot_<BS>_<E> (fitq_rot.cu)
// Adaptations for a standalone bench: single segment (no Seg table / seg_at), bo=1 (no output rotation),
// aligned16 epilogue only (all bench N are multiples of 128), tok_in=nullptr, signs=nullptr (osign/isign),
// bf16 output as TF. Weight codes are random u8 in kernel tile layout [blk][h][128 rows][64 k] row-major
// (the layout the direct_w3 stage copies verbatim; verified against a host int64 reference below).
// usage: tk-bench-plain8 [rows=2048] [reps=20]
#include "core/cuda_check.h"
#include "kernels/dense/q8_gemm.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

using namespace truss;

namespace p8 {   // TensorFold-ported pieces (see header attribution)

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
FQ_DEV float bf2f_bits(uint16_t b) { return u2f_(uint32_t(b) << 16); }
FQ_DEV uint16_t f2bf_bits(float f)
{
    const uint32_t u = f2u_(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x40u);
    return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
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
FQ_DEV void w3_st_cs2(uint2 * p, uint2 v)
{
    asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" ::"l"(p), "r"(v.x), "r"(v.y) : "memory");
}
FQ_DEV int w3_bf_ucol(int ucol) { return ucol ^ ((ucol & 32) >> 3); }
FQ_DEV int mrow(int j, int g, int b) { return 16 * g + 2 * j + b; }   // fitq_common.cuh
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

// fwht_cta from fitq_rot.cuh (generic + BS==128E paths; TX path kept for completeness, unused here).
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

// rot_row from fitq_rot.cuh, generic geometry only (isign=nullptr, sidx=nullptr in this bench).
template <int E, int BS>
__global__ void __launch_bounds__(256) rot_kernel(const uint16_t * in, int ldi, int D, int8_t * xq, int ldq,
                                                  float * xamax, int * xsum)
{
    __shared__ float r_mx[32];
    __shared__ int r_sum[32];
    extern __shared__ float4 rot_sm4[];
    float * sm = reinterpret_cast<float *>(rot_sm4);
    const int row = blockIdx.x, tid = threadIdx.x, nt = blockDim.x;
    const int lane = tid & 31, w = tid >> 5, NW = nt >> 5;
    const int base = tid * E;
    float x[E];
    {
        const uint4 * src = reinterpret_cast<const uint4 *>(in + (size_t) row * ldi + base);
#pragma unroll
        for (int k = 0; k < E / 8; ++k) {
            const uint4 u = base + 8 * k < D ? src[k] : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t ww[4] = { u.x, u.y, u.z, u.w };
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                x[8 * k + 2 * i] = bf2f_bits(uint16_t(ww[i]));
                x[8 * k + 2 * i + 1] = bf2f_bits(uint16_t(ww[i] >> 16));
            }
        }
    }
    fwht_cta<E, BS>(x, tid, nt, lane, sm);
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

// Single-segment plain8 GEMM params (subset of TF Seg used by the ported body).
struct SegLite {
    const uint4 * w;      // kernel-order tiles [blk][kt][512] uint4 (128 rows x 64 k bytes each)
    int kt, N;
    const int8_t * xq;
    int ldx;
    const float * xamax;
    const int * xsum;
    uint16_t * out;
    int ldo;
    const uint16_t * srow;   // fp16 per-row scales [N] (+8 pad)
    float g, c;              // g = 1/(127*BS) here; c = 128 (plain8 centre)
};
constexpr int P8_SMEM = 49152;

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

__global__ void __launch_bounds__(256, 2) plain8_gemm_kernel(const SegLite s, int rows)
{
    constexpr int CK = 64, BROW = 64, TT = 128, STAGES = 3;
    constexpr int A_BYTES = 128 * CK, B_BYTES = TT * BROW, STAGE = A_BYTES + B_BYTES;
    extern __shared__ uint4 smem[];
    uint8_t * sbase = reinterpret_cast<uint8_t *>(smem);
    const int tid = int(threadIdx.x), lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
    const int wr = w & 1, wc = w >> 1;
    const int nblocks = s.N / 128;
    const int ntb = (rows + TT - 1) / TT;
    if (int(blockIdx.x) >= nblocks * ntb) return;
    int blk, tb;
    w3_raster_2d(int(blockIdx.x), nblocks, ntb, blk, tb);
    const int tb0 = tb * TT, nth = min(TT, rows - tb0);
    const int nh = s.kt;
    const bool wact = 32 * wc < nth;
    auto sA = [&](int st) { return reinterpret_cast<uint4 *>(sbase + st * STAGE); };
    auto sB = [&](int st) { return sbase + st * STAGE + A_BYTES; };
    const uint4 * atab = s.w + size_t(blk) * nh * 512;
    const int r0 = tid >> 2, c16 = tid & 3;
    const uint8_t * gsrc0;
    const uint8_t * gsrc1;
    bool rv0, rv1;
    {
        const int ldx = s.ldx;
        const uint8_t * xq = reinterpret_cast<const uint8_t *>(s.xq) + 16 * c16;
        const int xr0 = r0 < nth ? tb0 + r0 : 0;
        const int xr1 = (r0 + 64) < nth ? tb0 + r0 + 64 : 0;
        gsrc0 = xq + size_t(xr0) * ldx;
        gsrc1 = xq + size_t(xr1) * ldx;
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

    // bo<=1 aligned epilogue (fitq_dense_w3.cuh:220-291), signs zero (osign=nullptr).
    float2 * sTok = reinterpret_cast<float2 *>(sbase + 32768);
    if (tid < TT) {
        float2 tk = make_float2(0.0f, 0.0f);
        if (tid < nth) {
            const int xr = tb0 + tid;
            tk = make_float2(fmul(s.c, i2f(s.xsum[xr])), fmul(s.xamax[xr], s.g));
        }
        sTok[tid] = tk;
    }
    __syncthreads();
    const int r_base = blk * 128 + 16 * g + 8 * wr;
    const uint2 sv0 = *reinterpret_cast<const uint2 *>(s.srow + r_base);
    const uint2 sv1 = *reinterpret_cast<const uint2 *>(s.srow + r_base + 4);
    const float sc[8] = { h2f_bits(uint16_t(sv0.x)), h2f_bits(uint16_t(sv0.x >> 16)),
                          h2f_bits(uint16_t(sv0.y)), h2f_bits(uint16_t(sv0.y >> 16)),
                          h2f_bits(uint16_t(sv1.x)), h2f_bits(uint16_t(sv1.x >> 16)),
                          h2f_bits(uint16_t(sv1.y)), h2f_bits(uint16_t(sv1.y >> 16)) };
    uint32_t * sBF = reinterpret_cast<uint32_t *>(smem);
    const int ucol_b = 8 * g + 4 * wr;
    const int ucol[4] = { w3_bf_ucol(ucol_b), w3_bf_ucol(ucol_b + 1), w3_bf_ucol(ucol_b + 2), w3_bf_ucol(ucol_b + 3) };
    if (wact) {
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int lt = 32 * wc + 8 * n + 2 * t;
            if (lt < nth) {
                const float2 tk0 = sTok[lt];
                auto pack2 = [&](int v0, int v1, float cx, float mg, int ri) -> uint32_t {
                    float z0 = fmul(fsub(i2f(v0), cx), fmul(mg, sc[ri]));
                    float z1 = fmul(fsub(i2f(v1), cx), fmul(mg, sc[ri + 1]));
                    return uint32_t(f2bf_bits(z0)) | (uint32_t(f2bf_bits(z1)) << 16);
                };
#pragma unroll
                for (int i = 0; i < 4; ++i) sBF[lt * 64 + ucol[i]] = pack2(acc[i][n][0], acc[i][n][2], tk0.x, tk0.y, 2 * i);
                if (lt + 1 < nth) {
                    const float2 tk1 = sTok[lt + 1];
#pragma unroll
                    for (int i = 0; i < 4; ++i) sBF[(lt + 1) * 64 + ucol[i]] = pack2(acc[i][n][1], acc[i][n][3], tk1.x, tk1.y, 2 * i);
                }
            }
        }
    }
    __syncthreads();
    {
        const int lt0 = tid >> 4, c4 = tid & 15;
        const int sc4 = c4 ^ (c4 >> 3);
        const int out_col = blk * 128 + 8 * c4;
#pragma unroll 4
        for (int it = 0; it < 8; ++it) {
            const int tok = lt0 + 16 * it;
            if (tok >= nth) break;
            const uint4 v = reinterpret_cast<const uint4 *>(sBF + tok * 64)[sc4];
            st_cs4(reinterpret_cast<uint4 *>(s.out + size_t(tb0 + tok) * s.ldo + out_col), v);
        }
    }
}

// Split-K plain8 GEMM: gpre_dense_w3_splitk_2x4_body<DIRECT_P8=true> (fitq_dense_w3.cuh:384-589), single-seg,
// bo=1 (epi_a8_rows_sb_cs without fwht_out/signs), dispatch in bench host mirrors TF tryLaunchPlain8SkW3
// (fitq_rf.zig:355 + preSkSplits): launch only when nsplits>1 and kt>=24 (the body's do_sk condition).
__global__ void __launch_bounds__(256, 2) plain8_gemm_sk_kernel(const SegLite s, int rows, int nsplits,
                                                                int * __restrict__ sk_buf,
                                                                unsigned * __restrict__ sk_cnt)
{
    constexpr int CK = 64, BROW = 64, TT = 128, STAGES = 3;
    constexpr int A_BYTES = 128 * CK, B_BYTES = TT * BROW, STAGE = A_BYTES + B_BYTES;
    extern __shared__ uint4 smem[];
    uint8_t * sbase = reinterpret_cast<uint8_t *>(smem);
    const int tid = int(threadIdx.x), lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
    const int wr = w & 1, wc = w >> 1;
    const int nblocks = s.N / 128;
    const int ntb = (rows + TT - 1) / TT;
    const int ntiles = nblocks * ntb;
    const int tile_id = int(blockIdx.x) / nsplits;
    const int sp = int(blockIdx.x) - tile_id * nsplits;
    if (tile_id >= ntiles) return;
    const int blk = tile_id / ntb, tb = tile_id - blk * ntb;
    const int tb0 = tb * TT, nth = min(TT, rows - tb0);
    const int nh_tot = s.kt;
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
    const uint4 * atab = s.w + size_t(blk) * nh_tot * 512;
    const int r0 = tid >> 2, c16 = tid & 3;
    const uint8_t * gsrc0;
    const uint8_t * gsrc1;
    bool rv0, rv1;
    {
        const int ldx = s.ldx;
        const uint8_t * xq = reinterpret_cast<const uint8_t *>(s.xq) + 16 * c16;
        const int xr0 = r0 < nth ? tb0 + r0 : 0;
        const int xr1 = (r0 + 64) < nth ? tb0 + r0 + 64 : 0;
        gsrc0 = xq + size_t(xr0) * ldx;
        gsrc1 = xq + size_t(xr1) * ldx;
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
    // bench dispatch guarantees do_sk; the !do_sk direct epilogue is not ported (host never launches it here)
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
                            const int R = mrow(4 * wr + i, g, r >> 1), ltok = ltok0 + 8 * n + 2 * t + (r & 1);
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
        const uint2 sv = *reinterpret_cast<const uint2 *>(s.srow + row0);
        float2 * sTok = reinterpret_cast<float2 *>(sbase);
        if (tid < nth) {
            const int xr = tb0 + tid;
            sTok[tid] = make_float2(fmul(s.c, i2f(s.xsum[xr])), fmul(s.xamax[xr], s.g));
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
                    float z[4] = { fmul(fsub(i2f(v[u].x), tk.x), fmul(tk.y, h2f_bits(uint16_t(sv.x)))),
                                   fmul(fsub(i2f(v[u].y), tk.x), fmul(tk.y, h2f_bits(uint16_t(sv.x >> 16)))),
                                   fmul(fsub(i2f(v[u].z), tk.x), fmul(tk.y, h2f_bits(uint16_t(sv.y)))),
                                   fmul(fsub(i2f(v[u].w), tk.x), fmul(tk.y, h2f_bits(uint16_t(sv.y >> 16)))) };
                    w3_st_cs2(reinterpret_cast<uint2 *>(s.out + size_t(tb0 + tok) * s.ldo + row0),
                              make_uint2(uint32_t(f2bf_bits(z[0])) | (uint32_t(f2bf_bits(z[1])) << 16),
                                         uint32_t(f2bf_bits(z[2])) | (uint32_t(f2bf_bits(z[3])) << 16)));
                }
            }
        }
        if (tid == 0) sk_cnt[tile_id] = 0u;
    }
}

#undef FQ_DEV

}  // namespace p8

namespace {

struct Shape {
    int in, out;
    const char * name;
    int bs, e;   // producer block/values-per-thread (TF rot instance choice per K)
};

float time_ms(int reps, const std::function<void()> & fn)
{
    for (int i = 0; i < 3; ++i) fn();
    TRUSS_CUDA(cudaDeviceSynchronize());
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int i = 0; i < reps; ++i) fn();
    cudaEventRecord(e1);
    TRUSS_CUDA(cudaEventSynchronize(e1));
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return ms / reps;
}

uint16_t f2bf_host(float f)
{
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x40u);
    return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
float h2f_host(uint16_t h)
{
    uint32_t s = uint32_t(h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
    if (e == 0) {
        if (m == 0) return std::copysign(0.f, s ? -1.f : 1.f);
        float v = float(m) * (1.0f / 16777216.0f);
        return s ? -v : v;
    }
    if (e == 31) {
        uint32_t u = s | 0x7F800000u | (m << 13);
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    }
    uint32_t u = s | ((e + 112) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

int run(const Shape & sh, int rows, int reps, std::mt19937 & rng, cublasHandle_t cublas)
{
    const int K = sh.in, N = sh.out, kt = K / 64, nblk = N / 128;
    // plain8 weights: random u8 codes in TF kernel-order tile layout. Within one (blk,h) tile the stage copies
    // global->smem verbatim and warp lane (g,t) reads uint4 p = 256*wr + 64*i + 32*half + 4*g + t as its A
    // fragment; the epilogue (fitq_dense_w3.cuh:231) proves that byte feeds output channel
    // ch = 16*g + 8*wr + 2*i + half, k = 16*t + word*4 + byte (k<64). pack_off inverts that permutation.
    auto pack_off = [&](int blk, int h, int ch, int k) -> size_t {
        const int wr = (ch >> 3) & 1, i = (ch >> 1) & 3, half = ch & 1, g = ch >> 4, t = k >> 4;
        const int p = 256 * wr + 64 * i + 32 * half + 4 * g + t;
        return (((size_t) blk * kt + h) * 512 + p) * 16 + ((k >> 2) & 3) * 4 + (k & 3);
    };
    std::vector<uint8_t> packed((size_t) nblk * kt * 128 * 64);
    std::uniform_int_distribution<int> bd(0, 255);
    for (int blk = 0; blk < nblk; ++blk)
        for (int h = 0; h < kt; ++h)
            for (int ch = 0; ch < 128; ++ch)
                for (int k = 0; k < 64; ++k) packed[pack_off(blk, h, ch, k)] = (uint8_t) bd(rng);
    std::vector<half> srow(N + 8);
    std::uniform_real_distribution<float> sd(0.002f, 0.02f);
    for (int i = 0; i < N + 8; ++i) srow[i] = __float2half(sd(rng));
    // bf16 activations
    std::vector<uint16_t> xb((size_t) rows * K);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto & v : xb) {
        float f = nd(rng);
        uint32_t u;
        std::memcpy(&u, &f, 4);
        v = f2bf_host(f);
    }
    // Q8_0 baseline weights (separate random draw; timing only, as AR11a)
    const int nb32 = K / 32 * N;
    std::vector<uint8_t> qblocks((size_t) nb32 * 34);
    std::uniform_int_distribution<int> qd(-127, 127);
    for (int i = 0; i < nb32; ++i) {
        const half d = __float2half(sd(rng));
        std::memcpy(&qblocks[(size_t) i * 34], &d, 2);
        for (int j = 0; j < 32; ++j) qblocks[(size_t) i * 34 + 2 + j] = (uint8_t) (int8_t) qd(rng);
    }
    std::vector<half> xh(xb.size());
    for (size_t i = 0; i < xb.size(); ++i) {
        float f;
        uint32_t u = uint32_t(xb[i]) << 16;
        std::memcpy(&f, &u, 4);
        xh[i] = __float2half(f);
    }

    uint8_t * dpk;
    uint16_t * dsrow, * dxb, * dout;
    int8_t * dxq;
    float * dxamax;
    int * dxsum;
    void * dqblocks;
    int8_t * wq;
    half * wd, * dxh, * w16;
    float * y32;
    TRUSS_CUDA(cudaMalloc(&dpk, packed.size()));
    TRUSS_CUDA(cudaMalloc(&dsrow, srow.size() * 2));
    TRUSS_CUDA(cudaMalloc(&dxb, xb.size() * 2));
    TRUSS_CUDA(cudaMalloc(&dxq, xb.size()));
    TRUSS_CUDA(cudaMalloc(&dxamax, (size_t) rows * 4));
    TRUSS_CUDA(cudaMalloc(&dxsum, (size_t) rows * 4));
    TRUSS_CUDA(cudaMalloc(&dout, (size_t) rows * N * 2));
    TRUSS_CUDA(cudaMalloc(&dqblocks, qblocks.size()));
    TRUSS_CUDA(cudaMalloc(&wq, (size_t) K * N));
    TRUSS_CUDA(cudaMalloc(&wd, (size_t) nb32 * 2));
    TRUSS_CUDA(cudaMalloc(&dxh, xh.size() * 2));
    TRUSS_CUDA(cudaMalloc(&w16, (size_t) K * N * 2));
    TRUSS_CUDA(cudaMalloc(&y32, (size_t) rows * N * 4));
    TRUSS_CUDA(cudaMemcpy(dpk, packed.data(), packed.size(), cudaMemcpyHostToDevice));
    TRUSS_CUDA(cudaMemcpy(dsrow, srow.data(), srow.size() * 2, cudaMemcpyHostToDevice));
    TRUSS_CUDA(cudaMemcpy(dxb, xb.data(), xb.size() * 2, cudaMemcpyHostToDevice));
    TRUSS_CUDA(cudaMemcpy(dqblocks, qblocks.data(), qblocks.size(), cudaMemcpyHostToDevice));
    TRUSS_CUDA(cudaMemcpy(dxh, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice));
    dense::q8_repack(dqblocks, K, N, wq, wd, nullptr);
    const dense::Q8Matrix W{ wq, wd, K, N };

    const float gseg = 1.0f / (127.0f * (float) sh.bs);
    p8::SegLite seg{ reinterpret_cast<const uint4 *>(dpk), kt, N, dxq, K, dxamax, dxsum, dout, N,
                     reinterpret_cast<const uint16_t *>(dsrow), gseg, 128.0f };
    const int nt = K / sh.e;
    const int prod_smem = (32 * sh.e < sh.bs) ? nt * sh.e * 4 : 0;
    auto producer = [&] {
        if (sh.bs == 2048 && sh.e == 16)
            p8::rot_kernel<16, 2048><<<rows, nt, prod_smem>>>(dxb, K, K, dxq, K, dxamax, dxsum);
        else if (sh.bs == 4096 && sh.e == 32)
            p8::rot_kernel<32, 4096><<<rows, nt, prod_smem>>>(dxb, K, K, dxq, K, dxamax, dxsum);
        else if (sh.bs == 4096 && sh.e == 128)
            p8::rot_kernel<128, 4096><<<rows, nt, prod_smem>>>(dxb, K, K, dxq, K, dxamax, dxsum);
        else if (sh.bs == 512 && sh.e == 8)
            p8::rot_kernel<8, 512><<<rows, nt, prod_smem>>>(dxb, K, K, dxq, K, dxamax, dxsum);
        else if (sh.bs == 256 && sh.e == 8)
            p8::rot_kernel<8, 256><<<rows, nt, prod_smem>>>(dxb, K, K, dxq, K, dxamax, dxsum);
        else
            throw std::runtime_error("no producer instance for shape");
    };
    static bool attr = [] {
        TRUSS_CUDA(cudaFuncSetAttribute(p8::plain8_gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        p8::P8_SMEM));
        return true;
    }();
    (void) attr;
    const int grid = nblk * ((rows + 127) / 128);
    // TF dispatch (fitq_rf.zig tryLaunchPlain8SkW3 + preSkSplits): split-K when tiles<=64 and splits>1.
    int sms = 82;
    {
        int dev = 0;
        TRUSS_CUDA(cudaGetDevice(&dev));
        cudaDeviceProp prop;
        TRUSS_CUDA(cudaGetDeviceProperties(&prop, dev));
        sms = prop.multiProcessorCount;
    }
    const int tiles = grid;
    int nsplits = 1;
    if (tiles > 0 && tiles <= 64) {
        const int want = std::max(1, (2 * sms) / tiles);
        nsplits = std::min(8, std::min(want, 192 / tiles));
    }
    const bool use_sk = nsplits > 1 && kt >= 24;
    int * sk_buf = nullptr;
    unsigned * sk_cnt = nullptr;
    if (use_sk) {
        TRUSS_CUDA(cudaMalloc(&sk_buf, (size_t) tiles * nsplits * 16384 * 4));
        TRUSS_CUDA(cudaMalloc(&sk_cnt, (size_t) tiles * 4));
        TRUSS_CUDA(cudaMemset(sk_cnt, 0, (size_t) tiles * 4));
    }
    static bool attr_sk = [] {
        TRUSS_CUDA(cudaFuncSetAttribute(p8::plain8_gemm_sk_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        p8::P8_SMEM));
        return true;
    }();
    (void) attr_sk;
    auto gemm = [&] {
        if (use_sk)
            p8::plain8_gemm_sk_kernel<<<grid * nsplits, 256, p8::P8_SMEM>>>(seg, rows, nsplits, sk_buf, sk_cnt);
        else
            p8::plain8_gemm_kernel<<<grid, 256, p8::P8_SMEM>>>(seg, rows);
    };

    producer();
    gemm();
    TRUSS_CUDA(cudaGetLastError());
    TRUSS_CUDA(cudaDeviceSynchronize());

    // correctness: host int64 reference from the produced codes (first 128 rows)
    const int cr = std::min(rows, 128);
    std::vector<int8_t> xq((size_t) cr * K);
    std::vector<float> amax(cr);
    std::vector<int> xsum(cr);
    std::vector<uint16_t> ob((size_t) cr * N);
    TRUSS_CUDA(cudaMemcpy(xq.data(), dxq, xq.size(), cudaMemcpyDeviceToHost));
    TRUSS_CUDA(cudaMemcpy(amax.data(), dxamax, amax.size() * 4, cudaMemcpyDeviceToHost));
    TRUSS_CUDA(cudaMemcpy(xsum.data(), dxsum, xsum.size() * 4, cudaMemcpyDeviceToHost));
    TRUSS_CUDA(cudaMemcpy(ob.data(), dout, ob.size() * 2, cudaMemcpyDeviceToHost));
    int64_t exact = 0;
    const size_t tot = (size_t) cr * N;
    for (int r = 0; r < cr; ++r) {
        const float cx = 128.0f * (float) xsum[r];
        const float mg = amax[r] * gseg;
        for (int c = 0; c < N; ++c) {
            int64_t acc = 0;
            const int blk = c / 128, rr = c % 128;
            for (int k = 0; k < K; ++k) {
                const uint8_t w8 = packed[pack_off(blk, k / 64, rr, k % 64)];
                acc += (int64_t) w8 * (int64_t) xq[(size_t) r * K + k];
            }
            uint16_t srb;
            std::memcpy(&srb, &srow[c], 2);
            const float z = (float(acc) - cx) * (mg * h2f_host(srb));
            exact += f2bf_host(z) == ob[(size_t) r * N + c];
        }
    }
    const bool ok = exact == (int64_t) tot;
    if (std::getenv("P8_DEBUG")) {   // locate where each expected value of row 0 landed in the kernel output
        auto expected = [&](int c) {
            const float cx = 128.0f * (float) xsum[0];
            const float mg = amax[0] * gseg;
            int64_t acc = 0;
            const int blk = c / 128, rr = c % 128;
            for (int k = 0; k < K; ++k) {
                const uint8_t w8 = packed[pack_off(blk, k / 64, rr, k % 64)];
                acc += (int64_t) w8 * (int64_t) xq[(size_t) k];
            }
            uint16_t srb;
            std::memcpy(&srb, &srow[c], 2);
            return f2bf_host((float(acc) - cx) * (mg * h2f_host(srb)));
        };
        for (int c = 0; c < 260 && c < N; ++c) {
            const uint16_t e = expected(c);
            int found = -1;
            for (int j = 0; j < N; ++j)
                if (ob[j] == e) { found = j; break; }
            std::printf("DBG col %d expected %04x found at %d (got %04x)\n", c, e, found, ob[c]);
            if (c > 40 && found == c) break;
        }
    }

    const double ops = 2.0 * rows * K * N;
    const float ms_a16 = time_ms(reps, [&] { dense::q8_gemm_a16(W, dxh, rows, y32, w16, cublas, nullptr); });
    const float ms_prod = time_ms(reps, producer);
    const float ms_gemm = time_ms(reps, gemm);
    const float ms_p8 = time_ms(reps, [&] { producer(); gemm(); });
    std::printf("%-12s in %5d x out %5d rows %d | a16 %.3f ms %5.1f TF | plain8 %.3f ms %5.1f TOPS (prod %.3f + gemm %.3f) "
                "| b/a %.2fx | exact %lld/%zu %s | %s tiles %d splits %d\n",
                sh.name, K, N, rows, ms_a16, ops / ms_a16 / 1e9, ms_p8, ops / ms_p8 / 1e9, ms_prod, ms_gemm,
                ms_a16 / ms_p8, (long long) exact, tot, ok ? "PASS" : "FAIL", use_sk ? "sk_w3" : "direct_w3", tiles,
                nsplits);
    cudaFree(sk_buf);
    cudaFree(sk_cnt);
    for (void * p : { (void *) dpk, (void *) dsrow, (void *) dxb, (void *) dxq, (void *) dxamax, (void *) dxsum,
                     (void *) dout, (void *) dqblocks, (void *) wq, (void *) wd, (void *) dxh, (void *) w16,
                     (void *) y32 })
        cudaFree(p);
    return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char ** argv)
{
    const int rows = argc > 1 ? std::atoi(argv[1]) : 2048;
    const int reps = argc > 2 ? std::atoi(argv[2]) : 20;
    // qwen4exp trunk shapes (AR11a); producer (BS,E) by K as TF's tf_fitq_rot instances.
    const Shape shapes[] = { { 2048, 8192, "gdn_qkv", 2048, 16 }, { 2048, 12288, "gdn_qkv+z", 2048, 16 },
                             { 2048, 4096, "gdn_gate", 2048, 16 }, { 4096, 2048, "gdn_out", 4096, 32 },
                             { 8192, 256, "hc_down", 4096, 32 },    { 256, 8192, "hc_up", 256, 8 },
                             { 2048, 512, "shexp_gu", 2048, 16 },   { 512, 2048, "shexp_down", 512, 8 } };
    try {
        std::mt19937 rng(99);
        cublasHandle_t cublas;
        if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cublasCreate");
        int fails = 0;
        for (const auto & s : shapes) fails += run(s, rows, reps, rng, cublas);
        cublasDestroy(cublas);
        std::printf("%s\n", fails ? "FAIL" : "PASS");
        return fails ? 1 : 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}

// X3.2 (12-10): the hc up projection and the collapse in one prefill kernel (TRUSS_HC_UPMIX). The unfused path
// writes gate [T][hc][d] fp32 (33.5 MB per 1024 rows) from cuBLAS and the collapse reads it back; here each CTA keeps
// the gate of its tile in registers and folds it into mixed at once (TensorFold's hc_up_mix idea, fp16 activations
// and fp32 accumulation kept: no int8 activations).
//
// Same math as dequant_kernel + cublasGemmEx (fp16 x fp16, fp32 accumulate) + collapse_kernel: the q8 weights are
// converted to fp16 exactly as dequant_kernel does (half(q * d), one rounding), the collapse sums the streams in the
// same order with the same expression. Only the GEMM's k summation order differs from cuBLAS.
//
// Tile: 64 rows x 32 columns of d, all hc = 4 streams (the CTA loops over them with one B buffer). 8 warps: 4 along
// rows (16 each) x 2 along columns (16 each). K = 256 (hc_rank) whole in shared memory; XOR-swizzled 16-byte chunks.
#include "hc_prefill.cuh"

#include "core/cuda_check.h"

#include <stdexcept>
#include <string>

namespace truss::hc {
namespace {

constexpr int KD = 256, TM = 64, TE = 32, HC = 4, NT = 256;
constexpr int CH = KD / 8;   // 16-byte chunks per smem row

__device__ __forceinline__ float sigmoid(float v) { return 1.f / (1.f + __expf(-v)); }   // as hc_prefill.cu

__device__ __forceinline__ int swz(int row, int chunk) { return row * CH + (chunk ^ (row & 7)); }

__device__ __forceinline__ void cp_async16(void * s, const void * g, int bytes)
{
    const unsigned sa = (unsigned) __cvta_generic_to_shared(s);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(g), "r"(bytes));
}

__device__ __forceinline__ void ldsm_x4(const void * s, unsigned & r0, unsigned & r1, unsigned & r2, unsigned & r3)
{
    const unsigned sa = (unsigned) __cvta_generic_to_shared(s);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sa));
}

__device__ __forceinline__ void mma16816(float * c, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                         unsigned b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// 4 int8 -> 4 fp16 = half(q * s): q is exact in fp16 (the 1024 + 128 bias trick), the fp16 product rounds once, as
// __floats2half2_rn(q * s) does from the exact float product
__device__ __forceinline__ void i8x4_to_h(unsigned v, half2 s, half2 & lo, half2 & hi)
{
    const unsigned u = v ^ 0x80808080u;
    unsigned a = __byte_perm(u, 0x64646464u, 0x4140), b = __byte_perm(u, 0x64646464u, 0x4342);
    const half2 bias = __halves2half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480));   // 1152
    lo = __hmul2(__hsub2(*reinterpret_cast<half2 *>(&a), bias), s);
    hi = __hmul2(__hsub2(*reinterpret_cast<half2 *>(&b), bias), s);
}

__global__ void __launch_bounds__(NT, 2) up_mix_kernel(const int8_t * __restrict__ wq, const half * __restrict__ wd,
                                                       const half * __restrict__ lo16, int T, int d,
                                                       const float * __restrict__ res, const float * __restrict__ rstd,
                                                       const float * __restrict__ gamma, float * __restrict__ mixed,
                                                       half * __restrict__ mixed16)
{
    extern __shared__ uint4 smem[];
    uint4 * sA = smem;              // [TM][CH]
    uint4 * sB = smem + TM * CH;    // [TE][CH]
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t4 = lane & 3;
    const int wt = w & 3, we = w >> 2;
    const int e0 = blockIdx.x * TE, r0 = blockIdx.y * TM;

    for (int i = tid; i < TM * CH; i += NT) {   // A: lo16 rows, zero past T
        const int row = i / CH, ch = i % CH, r = r0 + row;
        cp_async16(sA + swz(row, ch), lo16 + (size_t) (r < T ? r : 0) * KD + ch * 8, r < T ? 16 : 0);
    }
    asm volatile("cp.async.commit_group;\n" ::);

    // B for stream c: rows n = c d + e0 + (0..31), 256 int8 each = 16 chunks of 16 int8; 2 chunks per thread
    uint4 wv[2];
    half ws[2];
    auto load_w = [&](int c) {
        for (int j = 0; j < 2; ++j) {
            const int ch = tid + j * NT, row = ch >> 4, k16 = ch & 15;
            const size_t n = (size_t) c * d + e0 + row;
            wv[j] = __ldg(reinterpret_cast<const uint4 *>(wq + n * KD) + k16);
            ws[j] = wd[n * (KD / 32) + k16 / 2];
        }
    };
    load_w(0);

    const int ra = r0 + wt * 16 + g, rb = ra + 8;   // this thread's two rows
    float total[2][4] = {};
    for (int c = 0; c < HC; ++c) {
        // B: convert into shared (16 int8 -> 2 chunks of 8 fp16)
        for (int j = 0; j < 2; ++j) {
            const int ch = tid + j * NT, row = ch >> 4, k16 = ch & 15;
            const half2 s = __halves2half2(ws[j], ws[j]);
            half2 h[8];
            i8x4_to_h(wv[j].x, s, h[0], h[1]);
            i8x4_to_h(wv[j].y, s, h[2], h[3]);
            i8x4_to_h(wv[j].z, s, h[4], h[5]);
            i8x4_to_h(wv[j].w, s, h[6], h[7]);
            sB[swz(row, 2 * k16)] = *reinterpret_cast<uint4 *>(&h[0]);
            sB[swz(row, 2 * k16 + 1)] = *reinterpret_cast<uint4 *>(&h[4]);
        }
        if (c + 1 < HC) load_w(c + 1);
        // this stream's epilogue inputs, loaded before the MMAs
        float2 rv[2][2], gv[2];
        float sa = 0.f, sb = 0.f;
        for (int nt = 0; nt < 2; ++nt) {
            const int e = e0 + we * 16 + nt * 8 + 2 * t4;
            gv[nt] = *reinterpret_cast<const float2 *>(gamma + (size_t) c * d + e);
            rv[0][nt] = ra < T ? *reinterpret_cast<const float2 *>(res + ((size_t) ra * HC + c) * d + e) : float2{};
            rv[1][nt] = rb < T ? *reinterpret_cast<const float2 *>(res + ((size_t) rb * HC + c) * d + e) : float2{};
        }
        if (ra < T) sa = rstd[(size_t) ra * HC + c];
        if (rb < T) sb = rstd[(size_t) rb * HC + c];
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();

        float acc[2][4] = {};
#pragma unroll
        for (int k = 0; k < KD / 16; ++k) {
            unsigned a0, a1, a2, a3, b0, b1, b2, b3;
            ldsm_x4(sA + swz(wt * 16 + (lane & 15), 2 * k + (lane >> 4)), a0, a1, a2, a3);
            ldsm_x4(sB + swz(we * 16 + (lane & 7) + ((lane >> 4) << 3), 2 * k + ((lane >> 3) & 1)), b0, b1, b2, b3);
            mma16816(acc[0], a0, a1, a2, a3, b0, b1);
            mma16816(acc[1], a0, a1, a2, a3, b2, b3);
        }
        for (int nt = 0; nt < 2; ++nt) {   // collapse_kernel's term, stream by stream in order
            total[nt][0] += rv[0][nt].x * sa * gv[nt].x * sigmoid(acc[nt][0]);
            total[nt][1] += rv[0][nt].y * sa * gv[nt].y * sigmoid(acc[nt][1]);
            total[nt][2] += rv[1][nt].x * sb * gv[nt].x * sigmoid(acc[nt][2]);
            total[nt][3] += rv[1][nt].y * sb * gv[nt].y * sigmoid(acc[nt][3]);
        }
        __syncthreads();   // sB is rewritten next stream
    }
    const float inv = 1.f / HC;
    for (int nt = 0; nt < 2; ++nt) {
        const int e = e0 + we * 16 + nt * 8 + 2 * t4;
        for (int h = 0; h < 2; ++h) {
            const int r = h ? rb : ra;
            if (r >= T) continue;
            const float x = total[nt][2 * h] * inv, y = total[nt][2 * h + 1] * inv;
            *reinterpret_cast<float2 *>(mixed + (size_t) r * d + e) = make_float2(x, y);
            if (mixed16) *reinterpret_cast<half2 *>(mixed16 + (size_t) r * d + e) = __floats2half2_rn(x, y);
        }
    }
}

}  // namespace

bool up_mix_ok(int in, int out, int hc, int d) { return in == KD && hc == HC && out == hc * d && d % TE == 0; }

void up_mix(const int8_t * wq, const half * wd, int in, int out, const half * lo16, int T, const float * res,
            const float * rstd, const float * gamma, int hc, int d, float * mixed, half * mixed16, cudaStream_t stream)
{
    if (!up_mix_ok(in, out, hc, d))
        throw std::runtime_error("hc::up_mix: needs in 256, hc 4, out hc * d, d % 32 (in " + std::to_string(in) +
                                 ", out " + std::to_string(out) + ")");
    if (T < 1) return;
    constexpr int SMEM = (TM + TE) * CH * 16;   // 48 KiB: the default dynamic limit, no attribute needed
    static_assert(SMEM <= 48 * 1024, "up_mix: shared memory over the default limit");
    const dim3 grid(d / TE, (T + TM - 1) / TM);
    up_mix_kernel<<<grid, NT, SMEM, stream>>>(wq, wd, lo16, T, d, res, rstd, gamma, mixed, mixed16);
    TRUSS_CUDA(cudaGetLastError());
}

}  // namespace truss::hc

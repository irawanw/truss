// Dense Q8 GEMM (see q8_gemm.cuh): prompt-sized projections, the repack / quantize / dequant / row-gather helpers.
//
// Block tile: 128 weight rows (outputs) x 128 activation rows (tokens), k chunks of 64 (two Q8 blocks), double
// buffered with cp.async. 8 warps as 2 (outputs) x 4 (tokens): a warp computes 64 outputs x 32 tokens = 4 x 4 mma
// tiles, weights as the A operand (m16 x k32), activations as B (k32 x n8). Per Q8 block the int32 tile results are
// scaled and folded into fp32 accumulators: acc += float(c) * d_w * d_x. The decode GEMVs are in q8_gemv.cu.
#include <cstdlib>
#include "q8_gemm.cuh"

#include "core/cublas_check.h"
#include "core/cuda_check.h"

#include <cublas_v2.h>

#include <algorithm>
#include <cstdlib>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>


namespace truss::dense {

namespace {

constexpr int THREADS = 256;
constexpr int BM = 128, BN = 128, KC = 64;     // outputs, tokens, k per stage
constexpr int WM = 64, WN = 32;                // warp tile
constexpr int SK = KC + 16;                    // shared row stride (bytes): rows g = 0..7 x k words q hit 32 banks
constexpr int STAGE = (BM + BN) * SK;          // bytes of int8 per stage
static_assert((BM / WM) * (BN / WN) * 32 == THREADS, "8 warps");

struct BlockQ8_0 {
    half d;
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_0) == 34);

__global__ void repack_kernel(const BlockQ8_0 * __restrict__ b, int nb, int8_t * __restrict__ q, half * __restrict__ d)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;   // block index (row-major over [out][in / 32])
    if (i >= nb) return;
    d[i] = b[i].d;
    for (int j = 0; j < 32; ++j) q[(size_t) i * 32 + j] = b[i].qs[j];
}

__device__ __forceinline__ float to_f32(float v) { return v; }
__device__ __forceinline__ float to_f32(half v) { return __half2float(v); }

// one warp per 32-block of a row
template <class X>
__global__ void quantize_kernel(const X * __restrict__ x, int n_blocks, int8_t * __restrict__ q, half * __restrict__ d)
{
    const int blk = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (blk >= n_blocks) return;
    const float v = to_f32(x[(size_t) blk * 32 + lane]);
    float amax = fabsf(v);
    for (int m = 16; m; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
    const float s = amax / 127.f;
    q[(size_t) blk * 32 + lane] = (int8_t) (amax == 0.f ? 0 : (int) roundf(v / s));
    if (lane == 0) d[blk] = __float2half(s);
}

__device__ __forceinline__ void cp16(void * dst, const void * src, bool valid)
{
    const unsigned s = (unsigned) __cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(src), "r"(valid ? 16 : 0));
}

__device__ __forceinline__ void mma_s8(const uint32_t (&a)[4], const uint32_t (&b)[2], int (&c)[4])
{
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(0), "r"(0), "r"(0), "r"(0));
}

template <bool GROUPED>
__global__ __launch_bounds__(THREADS) void gemm_kernel(Q8Matrix W, const int8_t * __restrict__ xq,
                                                       const half * __restrict__ xd, int rows, float * __restrict__ y,
                                                       int sw, int G, int R)
{
    // grouped raster (sw > 0): sw token tiles run each weight tile back to back while it is in L2 (a weight matrix of
    // 26-31 MB was re-read from DRAM by every one of the 64 token tiles at 8K rows). Tile order only: bit-identical.
    int bx = blockIdx.x, by = blockIdx.y;
    if (!GROUPED && sw > 0) {
        const int pid = blockIdx.y * gridDim.x + blockIdx.x, per = sw * gridDim.x;
        const int first = pid / per * sw, gs = min((int) gridDim.y - first, sw);
        by = first + (pid % per) % gs, bx = (pid % per) / gs;
    }
    // the grouped mode (DeepSeek-V4.1's output LoRA): block grp of the weights, the stacked activation row
    // (t * G + grp) of the group's slice, the output at y[t][grp * R ..). The int32 block dots and their fp32 folding
    // are per output element: the same values as the dense product of the stacked rows with all of W.
    const int grp = GROUPED ? (int) blockIdx.z : 0;
    __shared__ __align__(16) int8_t sq[2][STAGE];            // [stage][W rows | x rows][SK]
    __shared__ float sd[2][BM + BN][KC / 32];                 // scales of the stage's two blocks

    const int o0 = bx * BM, t0 = by * BN;
    const int K = W.in, KB = K / 32;
    const int n_out = GROUPED ? R : W.out;
    const int wid = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int wm = (wid / (BN / WN)) * WM, wn = (wid % (BN / WN)) * WN;
    const int g = lane >> 2, q = lane & 3;

    auto issue = [&](int kc, int s) {
        // 16-byte vectors: (BM + BN) rows x KC / 16
        for (int i = threadIdx.x; i < (BM + BN) * (KC / 16); i += THREADS) {
            const int r = i / (KC / 16), v = i % (KC / 16);
            const bool is_w = r < BM;
            const int row = is_w ? o0 + r : t0 + r - BM;
            const bool ok = row < (is_w ? n_out : rows);
            const int64_t srow = GROUPED ? (is_w ? (int64_t) grp * R + row : (int64_t) row * G + grp) : row;
            const int8_t * src = (is_w ? W.q : xq) + (size_t) srow * K + kc * KC + v * 16;
            cp16(&sq[s][r * SK + v * 16], src, ok);
        }
        for (int i = threadIdx.x; i < (BM + BN) * (KC / 32); i += THREADS) {
            const int r = i / (KC / 32), b = i % (KC / 32);
            const bool is_w = r < BM;
            const int row = is_w ? o0 + r : t0 + r - BM;
            const bool ok = row < (is_w ? n_out : rows);
            const int64_t srow = GROUPED ? (is_w ? (int64_t) grp * R + row : (int64_t) row * G + grp) : row;
            sd[s][r][b] = ok ? __half2float((is_w ? W.d : xd)[(size_t) srow * KB + kc * (KC / 32) + b]) : 0.f;
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    float acc[WM / 16][WN / 8][4] = {};
    const int NK = K / KC;
    issue(0, 0);
    for (int kc = 0; kc < NK; ++kc) {
        const int s = kc & 1;
        if (kc + 1 < NK) {
            issue(kc + 1, s ^ 1);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
        const int8_t * A = sq[s] + wm * SK;          // this warp's weight rows
        const int8_t * B = sq[s] + (BM + wn) * SK;   // this warp's token rows
#pragma unroll
        for (int kb = 0; kb < KC / 32; ++kb) {
            uint32_t a[WM / 16][4], b[WN / 8][2];
#pragma unroll
            for (int m = 0; m < WM / 16; ++m) {
                const int8_t * p = A + (m * 16 + g) * SK + kb * 32 + 4 * q;
                a[m][0] = *(const uint32_t *) p;
                a[m][1] = *(const uint32_t *) (p + 8 * SK);
                a[m][2] = *(const uint32_t *) (p + 16);
                a[m][3] = *(const uint32_t *) (p + 8 * SK + 16);
            }
#pragma unroll
            for (int n = 0; n < WN / 8; ++n) {
                const int8_t * p = B + (n * 8 + g) * SK + kb * 32 + 4 * q;
                b[n][0] = *(const uint32_t *) p;
                b[n][1] = *(const uint32_t *) (p + 16);
            }
            float dw[WM / 16][2], dx[WN / 8][2];
#pragma unroll
            for (int m = 0; m < WM / 16; ++m) {
                dw[m][0] = sd[s][wm + m * 16 + g][kb];
                dw[m][1] = sd[s][wm + m * 16 + g + 8][kb];
            }
#pragma unroll
            for (int n = 0; n < WN / 8; ++n) {
                dx[n][0] = sd[s][BM + wn + n * 8 + 2 * q][kb];
                dx[n][1] = sd[s][BM + wn + n * 8 + 2 * q + 1][kb];
            }
#pragma unroll
            for (int m = 0; m < WM / 16; ++m)
#pragma unroll
                for (int n = 0; n < WN / 8; ++n) {
                    int c[4];
                    mma_s8(a[m], b[n], c);
                    // c: (output g, tokens 2q, 2q+1), (output g + 8, same tokens)
                    acc[m][n][0] += (float) c[0] * (dw[m][0] * dx[n][0]);
                    acc[m][n][1] += (float) c[1] * (dw[m][0] * dx[n][1]);
                    acc[m][n][2] += (float) c[2] * (dw[m][1] * dx[n][0]);
                    acc[m][n][3] += (float) c[3] * (dw[m][1] * dx[n][1]);
                }
        }
        __syncthreads();
    }

#pragma unroll
    for (int m = 0; m < WM / 16; ++m)
#pragma unroll
        for (int n = 0; n < WN / 8; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int o = o0 + wm + m * 16 + g + (i >> 1) * 8, t = t0 + wn + n * 8 + 2 * q + (i & 1);
                if (o < n_out && t < rows) {
                    if (GROUPED) y[(size_t) t * G * R + (size_t) grp * R + o] = acc[m][n][i];
                    else y[(size_t) t * W.out + o] = acc[m][n][i];
                }
            }
}

// X3.2 AR11/E4.1 V2 (opt-in TRUSS_Q8GEMM_V2: 1 = 2-stage, 2 = 3-stage): same tile/math/order as gemm_kernel
// (per-32-block int32 dots folded acc += c*dw*dx in kb order), but A/B fragments come from ldmatrix and the
// next kb's fragments are loaded while the current kb's mma runs. Non-grouped path only; dynamic smem.
__device__ __forceinline__ void ldmat_a(uint32_t (&a)[4], const int8_t * A, int lane)
{
    const int row = ((lane >> 3) & 1) * 8 + (lane & 7);
    const int col = ((lane >> 3) >= 2) ? 16 : 0;
    const unsigned addr = (unsigned) __cvta_generic_to_shared(A + row * SK + col);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr));
}
__device__ __forceinline__ void ldmat_b(uint32_t (&b)[2], const int8_t * B, int lane)
{
    const int row = lane & 7;
    const int col = ((lane >> 3) & 1) * 16;
    const unsigned addr = (unsigned) __cvta_generic_to_shared(B + row * SK + col);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(b[0]), "=r"(b[1]) : "r"(addr));
}
__device__ __forceinline__ void cpwait(int n)
{
    if (n <= 0) asm volatile("cp.async.wait_group 0;\n" ::);
    else if (n == 1) asm volatile("cp.async.wait_group 1;\n" ::);
    else asm volatile("cp.async.wait_group 2;\n" ::);
}

template <int STAGES>
__global__ __launch_bounds__(THREADS) void gemm_kernel_v2(Q8Matrix W, const int8_t * __restrict__ xq,
                                                          const half * __restrict__ xd, int rows,
                                                          float * __restrict__ y, int sw)
{
    extern __shared__ __align__(16) int8_t smem[];
    int8_t * sq = smem;                                            // [STAGES][STAGE]
    float * sd = (float *) (smem + (size_t) STAGES * STAGE);       // [STAGES][BM+BN][KC/32]
    int bx = blockIdx.x, by = blockIdx.y;
    if (sw > 0) {
        const int pid = blockIdx.y * gridDim.x + blockIdx.x, per = sw * gridDim.x;
        const int first = pid / per * sw, gs = min((int) gridDim.y - first, sw);
        by = first + (pid % per) % gs, bx = (pid % per) / gs;
    }
    const int o0 = bx * BM, t0 = by * BN;
    const int K = W.in, KB = K / 32;
    const int wid = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int wm = (wid / (BN / WN)) * WM, wn = (wid % (BN / WN)) * WN;
    const int g = lane >> 2, q = lane & 3;

    auto issue = [&](int kc, int s) {
        for (int i = threadIdx.x; i < (BM + BN) * (KC / 16); i += THREADS) {
            const int r = i / (KC / 16), v = i % (KC / 16);
            const bool is_w = r < BM;
            const int row = is_w ? o0 + r : t0 + r - BM;
            const bool ok = row < (is_w ? W.out : rows);
            const int8_t * src = (is_w ? W.q : xq) + (size_t) (ok ? row : 0) * K + kc * KC + v * 16;
            cp16(&sq[(size_t) s * STAGE + r * SK + v * 16], src, ok);
        }
        for (int i = threadIdx.x; i < (BM + BN) * (KC / 32); i += THREADS) {
            const int r = i / (KC / 32), b = i % (KC / 32);
            const bool is_w = r < BM;
            const int row = is_w ? o0 + r : t0 + r - BM;
            const bool ok = row < (is_w ? W.out : rows);
            sd[((size_t) s * (BM + BN) + r) * (KC / 32) + b] =
                ok ? __half2float((is_w ? W.d : xd)[(size_t) (ok ? row : 0) * KB + kc * (KC / 32) + b]) : 0.f;
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    float acc[WM / 16][WN / 8][4] = {};
    const int NK = K / KC;
    int committed = 0;
    for (int s0 = 0; s0 < STAGES && s0 < NK; ++s0) { issue(s0, s0); ++committed; }
    for (int kc = 0; kc < NK; ++kc) {
        const int s = kc % STAGES;
        const int waitn = min(STAGES - 1, committed - kc - 1);
        cpwait(waitn);
        __syncthreads();
        const int8_t * A = sq + (size_t) s * STAGE + wm * SK;
        const int8_t * B = sq + (size_t) s * STAGE + (BM + wn) * SK;
        const float * SDS = sd + (size_t) s * (BM + BN) * (KC / 32);
        uint32_t fa[2][WM / 16][4], fb[2][WN / 8][2];
        auto load_frag = [&](int kb, int buf) {
#pragma unroll
            for (int m = 0; m < WM / 16; ++m) ldmat_a(fa[buf][m], A + (m * 16) * SK + kb * 32, lane);
#pragma unroll
            for (int n = 0; n < WN / 8; ++n) ldmat_b(fb[buf][n], B + (n * 8) * SK + kb * 32, lane);
        };
        load_frag(0, 0);
#pragma unroll
        for (int kb = 0; kb < KC / 32; ++kb) {
            if (kb + 1 < KC / 32) load_frag(kb + 1, (kb + 1) & 1);
            float dw[WM / 16][2], dx[WN / 8][2];
#pragma unroll
            for (int m = 0; m < WM / 16; ++m) {
                dw[m][0] = SDS[(wm + m * 16 + g) * (KC / 32) + kb];
                dw[m][1] = SDS[(wm + m * 16 + g + 8) * (KC / 32) + kb];
            }
#pragma unroll
            for (int n = 0; n < WN / 8; ++n) {
                dx[n][0] = SDS[(BM + wn + n * 8 + 2 * q) * (KC / 32) + kb];
                dx[n][1] = SDS[(BM + wn + n * 8 + 2 * q + 1) * (KC / 32) + kb];
            }
            const int buf = kb & 1;
#pragma unroll
            for (int m = 0; m < WM / 16; ++m)
#pragma unroll
                for (int n = 0; n < WN / 8; ++n) {
                    int c[4];
                    mma_s8(fa[buf][m], fb[buf][n], c);
                    acc[m][n][0] += (float) c[0] * (dw[m][0] * dx[n][0]);
                    acc[m][n][1] += (float) c[1] * (dw[m][0] * dx[n][1]);
                    acc[m][n][2] += (float) c[2] * (dw[m][1] * dx[n][0]);
                    acc[m][n][3] += (float) c[3] * (dw[m][1] * dx[n][1]);
                }
        }
        __syncthreads();
        if (kc + STAGES < NK) { issue(kc + STAGES, s); ++committed; }
    }
#pragma unroll
    for (int m = 0; m < WM / 16; ++m)
#pragma unroll
        for (int n = 0; n < WN / 8; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int o = o0 + wm + m * 16 + g + (i >> 1) * 8, t = t0 + wn + n * 8 + 2 * q + (i & 1);
                if (o < W.out && t < rows) y[(size_t) t * W.out + o] = acc[m][n][i];
            }
}

// ---------------------------------------------------------------------------------------------------------
// W8A16: dequantize to fp16 scratch, then cuBLAS (fp16 in, fp32 accumulate). An own fused kernel (int8 staged,
// converted in shared memory, per-block fp32 fold) reached 38-42 TFLOPS vs cuBLAS 57-66 (TRACKER #44); the dequant
// pass is ~1.5% of a layer's dense time at 8K tokens.

__global__ void dequant_kernel(const int8_t * __restrict__ q, const half * __restrict__ d, size_t n, half * __restrict__ w)
{
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;   // 4 weights per thread
    if (i * 4 >= n) return;
    const char4 v = *(const char4 *) (q + i * 4);
    const float s = __half2float(d[i * 4 / 32]);
    half2 * o = (half2 *) (w + i * 4);
    o[0] = __floats2half2_rn(v.x * s, v.y * s);
    o[1] = __floats2half2_rn(v.z * s, v.w * s);
}

// one block per row
__global__ void rows_kernel(const int8_t * __restrict__ q, const half * __restrict__ d, const int * ids, int in,
                            float * out)
{
    const size_t r = (size_t) ids[blockIdx.x];
    for (int i = threadIdx.x; i < in; i += blockDim.x)
        out[(size_t) blockIdx.x * in + i] = q[r * in + i] * __half2float(d[r * (in / 32) + i / 32]);
}

__global__ void gather_kernel(const int8_t * __restrict__ q, const half * __restrict__ d, const int * ids, int in,
                              int8_t * __restrict__ oq, half * __restrict__ od)
{
    const size_t r = (size_t) ids[blockIdx.x], o = blockIdx.x;
    for (int i = threadIdx.x; i < in; i += blockDim.x) oq[o * in + i] = q[r * in + i];
    for (int i = threadIdx.x; i < in / 32; i += blockDim.x) od[o * (in / 32) + i] = d[r * (in / 32) + i];
}

}  // namespace

void q8_gather(const Q8Matrix & W, const int * ids, int n, int8_t * q, half * d, cudaStream_t stream)
{
    gather_kernel<<<n, 256, 0, stream>>>(W.q, W.d, ids, W.in, q, d);
    TRUSS_CUDA(cudaGetLastError());
}

void q8_rows(const Q8Matrix & W, const int * ids, int n, float * out, cudaStream_t stream)
{
    rows_kernel<<<n, 256, 0, stream>>>(W.q, W.d, ids, W.in, out);
    TRUSS_CUDA(cudaGetLastError());
}

void q8_gemm_a16(const Q8Matrix & W, const half * x, int rows, float * y, half * w16, cublasHandle_t cublas,
                 cudaStream_t stream)
{
    if (W.in % 64) throw std::runtime_error("q8_gemm_a16: in must be a multiple of 64, got " + std::to_string(W.in));
    const size_t n = (size_t) W.in * W.out;
    dequant_kernel<<<(unsigned) ((n / 4 + 255) / 256), 256, 0, stream>>>(W.q, W.d, n, w16);
    TRUSS_CUDA(cudaGetLastError());
    // column-major view: W^T is (in x out, ld in), x^T (in x rows, ld in), y^T (out x rows, ld out)
    const float one = 1.f, zero = 0.f;
    TRUSS_CUBLAS(cublasSetStream(cublas, stream));
    TRUSS_CUBLAS(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, W.out, rows, W.in, &one, w16, CUDA_R_16F, W.in, x,
                              CUDA_R_16F, W.in, &zero, y, CUDA_R_32F, W.out, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

void q8_gemm_a16_grouped(const Q8Matrix & W, int G, const half * x, int rows, float * y, half * w16,
                         cublasHandle_t cublas, cudaStream_t stream)
{
    if (W.in % 64 || G < 1 || W.out % G) throw std::runtime_error("q8_gemm_a16_grouped: in % 64, out % G");
    const size_t n = (size_t) W.in * W.out;
    dequant_kernel<<<(unsigned) ((n / 4 + 255) / 256), 256, 0, stream>>>(W.q, W.d, n, w16);
    TRUSS_CUDA(cudaGetLastError());
    // per group g, column-major: W_g^T (K x R, ld K) at w16 + g R K, x_g^T (K x rows, ld G K) at x + g K,
    // y_g^T (R x rows, ld G R) at y + g R
    const int K = W.in, R = W.out / G;
    const float one = 1.f, zero = 0.f;
    TRUSS_CUBLAS(cublasSetStream(cublas, stream));
    TRUSS_CUBLAS(cublasGemmStridedBatchedEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, R, rows, K, &one, w16, CUDA_R_16F, K,
                                            (long long) R * K, x, CUDA_R_16F, G * K, (long long) K, &zero, y,
                                            CUDA_R_32F, G * R, (long long) R, G, CUBLAS_COMPUTE_32F,
                                            CUBLAS_GEMM_DEFAULT));
}

void q8_repack(const void * blocks, int in, int out, int8_t * q, half * d, cudaStream_t stream)
{
    if (in % 64) throw std::runtime_error("q8_repack: in must be a multiple of 64, got " + std::to_string(in));
    const int nb = in / 32 * out;
    repack_kernel<<<(nb + 255) / 256, 256, 0, stream>>>((const BlockQ8_0 *) blocks, nb, q, d);
    TRUSS_CUDA(cudaGetLastError());
}

template <class X> static void quantize_act(const X * x, int rows, int in, int8_t * xq, half * xd, cudaStream_t stream)
{
    if (in % 32) throw std::runtime_error("q8_quantize_act: in must be a multiple of 32");
    const int nb = rows * (in / 32);
    quantize_kernel<X><<<(nb * 32 + 255) / 256, 256, 0, stream>>>(x, nb, xq, xd);
    TRUSS_CUDA(cudaGetLastError());
}

void q8_quantize_act(const float * x, int rows, int in, int8_t * xq, half * xd, cudaStream_t stream)
{
    quantize_act(x, rows, in, xq, xd, stream);
}

void q8_quantize_act(const half * x, int rows, int in, int8_t * xq, half * xd, cudaStream_t stream)
{
    quantize_act(x, rows, in, xq, xd, stream);
}

void q8_gemm(const Q8Matrix & W, const int8_t * xq, const half * xd, int rows, float * y, cudaStream_t stream)
{
    if (W.in % KC) throw std::runtime_error("q8_gemm: in must be a multiple of 64, got " + std::to_string(W.in));
    const dim3 grid((W.out + BM - 1) / BM, (rows + BN - 1) / BN);
    // X3.2 AR11: TRUSS_Q8GEMM_V2=1 -> ldmatrix 2-stage, =2 -> ldmatrix 3-stage (default: old kernel)
    static const int q8v2 = [] { const char * e = std::getenv("TRUSS_Q8GEMM_V2"); return e ? std::atoi(e) : 0; }();
    if (q8v2) {
        const int sw = W.out >= 8192 ? 8 : W.out >= 4096 ? 16 : 0;
        const int swv = (int) grid.y > sw ? sw : 0;
        if (q8v2 >= 2) {
            constexpr size_t smem3 = 3 * STAGE + 3 * (BM + BN) * (KC / 32) * sizeof(float);
            static const bool init3 = [] {
                cudaFuncSetAttribute(gemm_kernel_v2<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem3);
                return true;
            }();
            (void) init3;
            gemm_kernel_v2<3><<<grid, THREADS, smem3, stream>>>(W, xq, xd, rows, y, swv);
        } else {
            constexpr size_t smem2 = 2 * STAGE + 2 * (BM + BN) * (KC / 32) * sizeof(float);
            static const bool init2 = [] {
                cudaFuncSetAttribute(gemm_kernel_v2<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem2);
                return true;
            }();
            (void) init2;
            gemm_kernel_v2<2><<<grid, THREADS, smem2, stream>>>(W, xq, xd, rows, y, swv);
        }
        TRUSS_CUDA(cudaGetLastError());
        return;
    }
    // measured on the 8K-row shapes (tools/tk-bench/g128_gemm_bench): 10-12K outputs x1.25 at 8, 6K x1.06 at 16, a
    // 2.5K output with a 6K input slower grouped
    const int sw = W.out >= 8192 ? 8 : W.out >= 4096 ? 16 : 0;
    gemm_kernel<false><<<grid, THREADS, 0, stream>>>(W, xq, xd, rows, y, (int) grid.y > sw ? sw : 0, 1, 0);
    TRUSS_CUDA(cudaGetLastError());
}

void q8_gemm_grouped(const Q8Matrix & W, int G, const int8_t * xq, const half * xd, int rows, float * y,
                     cudaStream_t stream)
{
    if (W.in % KC) throw std::invalid_argument("q8_gemm_grouped: W.in must be a multiple of 64");
    if (G < 1 || W.out % G) throw std::invalid_argument("q8_gemm_grouped: W.out % G");
    const int R = W.out / G;
    const dim3 grid((R + BM - 1) / BM, (rows + BN - 1) / BN, G);
    gemm_kernel<true><<<grid, THREADS, 0, stream>>>(W, xq, xd, rows, y, 0, G, R);
    TRUSS_CUDA(cudaGetLastError());
}

}  // namespace truss::dense

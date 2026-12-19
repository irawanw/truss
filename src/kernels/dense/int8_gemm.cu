#include "kernels/dense/int8_gemm.cuh"

#include "core/cuda_check.h"

#include <algorithm>
#include <stdexcept>
#include <string>

// Ported from tqLLM (Apache-2.0) src/core/int8_gemm.cu (release 3.5.0); see the header for the differences.
namespace truss::dense {

namespace {

void cl(cublasStatus_t e, const char * what)
{
    if (e != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string("int8 gemm: ") + what + ": cublas status " + std::to_string((int) e));
}

__global__ void __launch_bounds__(256) quant_rows_k(const __half * in, int cols, int ld_in, int8_t * out, float * scale) {
    const int r = blockIdx.x;
    const __half * row = in + size_t(r) * ld_in;
    float m = 0.f;
    for (int c = threadIdx.x; c < cols; c += 256) m = fmaxf(m, fabsf(__half2float(row[c])));
    __shared__ float red[8];
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = m;
    __syncthreads();
    if (threadIdx.x < 32) {
        m = threadIdx.x < 8 ? red[threadIdx.x] : 0.f;
        for (int o = 4; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
        if (threadIdx.x == 0) red[0] = m;
    }
    __syncthreads();
    const float sc = red[0] > 0.f ? red[0] / 127.f : 1.f, inv = 1.f / sc;
    if (threadIdx.x == 0) scale[r] = sc;
    int8_t * o = out + size_t(r) * cols;
    for (int c = threadIdx.x; c < cols; c += 256) o[c] = int8_t(__float2int_rn(fminf(fmaxf(__half2float(row[c]) * inv, -127.f), 127.f)));
}

// quant_rows_k with column factors: row r of in * cm, quantised with its own amax/127
__global__ void __launch_bounds__(256) quant_rows_cm_k(const __half * in, int cols, int ld_in, int8_t * out, float * scale, const float * cm) {
    const int r = blockIdx.x;
    const __half * row = in + size_t(r) * ld_in;
    auto val = [&](int c) { const float v = __half2float(row[c]); return v * cm[c]; };
    float m = 0.f;
    for (int c = threadIdx.x; c < cols; c += 256) m = fmaxf(m, fabsf(val(c)));
    __shared__ float red[8];
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = m;
    __syncthreads();
    m = red[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) m = fmaxf(m, red[i]);
    const float sc = m > 0.f ? m / 127.f : 1.f, inv = 1.f / sc;
    if (threadIdx.x == 0) scale[r] = sc;
    int8_t * o = out + size_t(r) * cols;
    for (int c = threadIdx.x; c < cols; c += 256) o[c] = int8_t(__float2int_rn(fminf(fmaxf(val(c) * inv, -127.f), 127.f)));
}

// out[c] = max(out[c], max_r |a[r][c]|), 8 columns per thread (16-byte loads); grid.y splits the rows (non-negative
// floats order as their int bits, so atomicMax on the bits is a float max)
__global__ void colmax_k(const __half * a, int rows, int cols, int ld, float * out) {
    const int c0 = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (c0 >= cols) return;
    float m[8] = {};
    for (int r = blockIdx.y; r < rows; r += gridDim.y) {
        const uint4 u = *reinterpret_cast<const uint4 *>(a + size_t(r) * ld + c0);
        const __half * h = reinterpret_cast<const __half *>(&u);
#pragma unroll
        for (int e = 0; e < 8; ++e) m[e] = fmaxf(m[e], fabsf(__half2float(h[e])));
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) atomicMax(reinterpret_cast<int *>(out + c0 + e), __float_as_int(m[e]));
}

// One block: the channels of largest ax, whole bins of a histogram over the float's top bits, at most max_k, ascending.
__global__ void outliers_k(const float * ax, int cols, int max_k, int * idx, float * keep)
{
    constexpr int BINS = 2048, SHIFT = 20;   // 8 bins per power of two
    __shared__ int hist[BINS], first[513], floor_bin;
    const int t = threadIdx.x, n = blockDim.x;
    for (int b = t; b < BINS; b += n) hist[b] = 0;
    __syncthreads();
    for (int c = t; c < cols; c += n) atomicAdd(&hist[__float_as_uint(ax[c]) >> SHIFT], 1);
    __syncthreads();
    if (t == 0) {
        int b = BINS, sum = 0;
        while (b > 1 && sum + hist[b - 1] <= max_k) sum += hist[--b];
        floor_bin = b;
    }
    __syncthreads();
    // a thread lists a contiguous run of channels, so the order (and the float sums) never depends on thread timing
    const int per = (cols + n - 1) / n, c0 = min(cols, t * per), c1 = min(cols, c0 + per);
    int mine = 0;
    for (int c = c0; c < c1; ++c) {
        const bool out = (int) (__float_as_uint(ax[c]) >> SHIFT) >= floor_bin;
        keep[c] = out ? 0.f : 1.f;
        mine += out;
    }
    first[t + 1] = mine;
    __syncthreads();
    if (t == 0) {
        first[0] = 0;
        for (int i = 1; i <= n; ++i) first[i] += first[i - 1];
    }
    __syncthreads();
    int at = first[t];
    for (int c = c0; c < c1; ++c)
        if (keep[c] == 0.f) idx[at++] = c;
    for (int i = t; i < max_k; i += n)
        if (i >= first[n]) idx[i] = -1;
}

// out[r][k] = in[r][idx[k]] * scale[r] (scale null: 1)
template <class T, class O>
__global__ void gather_k(const T * in, int rows, int cols, const int * idx, int nk, const float * scale, O * out)
{
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int r = (int) (i / nk), k = (int) (i % nk);
    if (r >= rows) return;
    const int c = idx[k];
    if constexpr (sizeof(O) == 1) out[i] = c < 0 ? (O) 0 : in[(size_t) r * cols + c];
    else {
        const float v = c < 0 ? 0.f : (float) in[(size_t) r * cols + c] * (scale ? scale[r] : 1.f);
        if constexpr (sizeof(O) == 2) out[i] = __float2half(v);
        else out[i] = v;
    }
}

constexpr int SO_OUT = 256, SO_TOK = 32;   // outputs and tokens of one block

__global__ void scale_k(int32_t * y, int out, const float * __restrict__ sw, const float * __restrict__ sx)
{
    const int o = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (o >= out) return;
    const size_t i = (size_t) t * out + o;
    reinterpret_cast<float *>(y)[i] = (float) y[i] * sw[o] * sx[t];
}

// y int32 -> fp32: (y * sx + outlier channels) * sw. A thread keeps its output's outlier weights in registers.
__global__ __launch_bounds__(SO_OUT)
void scale_outliers_k(int32_t * y, int tok, int out, const float * __restrict__ sw, const float * __restrict__ sx,
                      const int8_t * __restrict__ wo, const float * __restrict__ xo)
{
    __shared__ float x[SO_TOK][INT8_OUTLIERS];
    const int o = blockIdx.x * SO_OUT + threadIdx.x, t0 = blockIdx.y * SO_TOK, nt = min(SO_TOK, tok - t0);
    for (int i = threadIdx.x; i < nt * INT8_OUTLIERS; i += SO_OUT) x[0][i] = xo[(size_t) t0 * INT8_OUTLIERS + i];
    __syncthreads();
    if (o >= out) return;
    float w[INT8_OUTLIERS];
#pragma unroll
    for (int q = 0; q < INT8_OUTLIERS / 16; ++q) {
        const uint4 u = reinterpret_cast<const uint4 *>(wo + (size_t) o * INT8_OUTLIERS)[q];
        const uint32_t v[4] = { u.x, u.y, u.z, u.w };
#pragma unroll
        for (int e = 0; e < 16; ++e) w[16 * q + e] = (float) (int8_t) (v[e / 4] >> (8 * (e % 4)));
    }
    const float so = sw[o];
    for (int t = 0; t < nt; ++t) {
        const size_t i = (size_t) (t0 + t) * out + o;
        float v = (float) y[i] * sx[t0 + t];
#pragma unroll
        for (int k = 0; k < INT8_OUTLIERS; ++k) v = fmaf(w[k], x[t][k], v);
        reinterpret_cast<float *>(y)[i] = v * so;
    }
}

}  // namespace

void int8_quant_rows(const half * in, int rows, int cols, int8_t * out, float * scale, cudaStream_t s)
{
    if (rows > 0) quant_rows_k<<<rows, 256, 0, s>>>(in, cols, cols, out, scale);
    TRUSS_CUDA(cudaGetLastError());
}

void int8_quant_rows_mul(const half * in, int rows, int cols, const float * col, int8_t * out, float * scale,
                         cudaStream_t s)
{
    if (rows > 0) quant_rows_cm_k<<<rows, 256, 0, s>>>(in, cols, cols, out, scale, col);
    TRUSS_CUDA(cudaGetLastError());
}

void int8_colmax(const half * a, int rows, int cols, float * out, cudaStream_t s)
{
    if (cols % 8) throw std::invalid_argument("int8 colmax: columns must be a multiple of 8");
    if (rows > 0) colmax_k<<<dim3((cols / 8 + 127) / 128, std::min(128, rows)), 128, 0, s>>>(a, rows, cols, cols, out);
    TRUSS_CUDA(cudaGetLastError());
}

void int8_outliers(const float * ax, int cols, int max_k, int * idx, float * keep, cudaStream_t s)
{
    outliers_k<<<1, 512, 0, s>>>(ax, cols, max_k, idx, keep);
    TRUSS_CUDA(cudaGetLastError());
}

void int8_gather(const half * in, int rows, int cols, const int * idx, int nk, float * out, cudaStream_t s)
{
    if (rows > 0) gather_k<<<((size_t) rows * nk + 255) / 256, 256, 0, s>>>(in, rows, cols, idx, nk, (const float *) nullptr, out);
    TRUSS_CUDA(cudaGetLastError());
}

void int8_gather(const half * in, int rows, int cols, const int * idx, int nk, half * out, cudaStream_t s)
{
    if (rows > 0) gather_k<<<((size_t) rows * nk + 255) / 256, 256, 0, s>>>(in, rows, cols, idx, nk, (const float *) nullptr, out);
    TRUSS_CUDA(cudaGetLastError());
}

void int8_gather(const int8_t * in, int rows, int cols, const int * idx, int nk, int8_t * out, cudaStream_t s)
{
    if (rows > 0) gather_k<<<((size_t) rows * nk + 255) / 256, 256, 0, s>>>(in, rows, cols, idx, nk, (const float *) nullptr, out);
    TRUSS_CUDA(cudaGetLastError());
}

void int8_gather(const int8_t * in, int rows, int cols, const int * idx, int nk, const float * scale, half * out, cudaStream_t s)
{
    if (rows > 0) gather_k<<<((size_t) rows * nk + 255) / 256, 256, 0, s>>>(in, rows, cols, idx, nk, scale, out);
    TRUSS_CUDA(cudaGetLastError());
}

void int8_scale(int32_t * y, int tok, int out, const float * sw, const float * sx, cudaStream_t s)
{
    if (tok > 0 && out > 0) scale_k<<<dim3((out + 255) / 256, tok), 256, 0, s>>>(y, out, sw, sx);
    TRUSS_CUDA(cudaGetLastError());
}

void int8_scale(int32_t * y, int tok, int out, const float * sw, const float * sx, const int8_t * wo, const float * xo,
                cudaStream_t s)
{
    if (tok > 0 && out > 0)
        scale_outliers_k<<<dim3((out + SO_OUT - 1) / SO_OUT, (tok + SO_TOK - 1) / SO_TOK), SO_OUT, 0, s>>>(y, tok, out, sw, sx,
                                                                                                          wo, xo);
    TRUSS_CUDA(cudaGetLastError());
}

Int8Gemm::Int8Gemm()
{
    cl(cublasLtCreate(&lt_), "create");
    TRUSS_CUDA(cudaMalloc(&ws_, ws_bytes_));
}

Int8Gemm::~Int8Gemm()
{
    if (ws_) cudaFree(ws_);
    if (lt_) cublasLtDestroy(lt_);
}

void Int8Gemm::matmul(const int8_t * w8, int rows, int k, const int8_t * x8, int tok, int32_t * y, int ldo,
                      cudaStream_t s)
{
    if (k % 4 || ldo % 4) throw std::invalid_argument("int8 gemm: k and ldo must be multiples of 4");
    cublasLtMatmulDesc_t op;
    cl(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32I, CUDA_R_32I), "desc");
    const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    cl(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)), "transa");
    cl(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)), "transb");
    cublasLtMatrixLayout_t la, lb, lc;
    cl(cublasLtMatrixLayoutCreate(&la, CUDA_R_8I, k, rows, k), "la");
    cl(cublasLtMatrixLayoutCreate(&lb, CUDA_R_8I, k, tok, k), "lb");
    cl(cublasLtMatrixLayoutCreate(&lc, CUDA_R_32I, rows, tok, ldo), "lc");
    const int32_t alpha = 1, beta = 0;
    const auto key = std::make_tuple(rows, k, tok, ldo);
    auto it = algos_.find(key);
    if (it == algos_.end()) {  // time each heuristic candidate once per shape (first picks are not always fastest)
        cublasLtMatmulPreference_t pref;
        cl(cublasLtMatmulPreferenceCreate(&pref), "pref");
        cl(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes_, sizeof(ws_bytes_)), "pref ws");
        cublasLtMatmulHeuristicResult_t h[8]{};
        int nh = 0;
        cl(cublasLtMatmulAlgoGetHeuristic(lt_, op, la, lb, lc, lc, pref, 8, h, &nh), "heuristic");
        cublasLtMatmulPreferenceDestroy(pref);
        if (!nh) throw std::runtime_error("int8 gemm: no cuBLASLt algorithm for this shape");
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        int best = 0;
        float best_ms = 1e30f;
        // inside a CUDA graph capture (verify steps) nothing may synchronise: keep the heuristic's first pick for this shape
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(s, &cap);
        for (int i = 0; i < nh && cap == cudaStreamCaptureStatusNone; ++i) {
            if (cublasLtMatmul(lt_, op, &alpha, w8, la, x8, lb, &beta, y, lc, y, lc, &h[i].algo, ws_, ws_bytes_, s) != CUBLAS_STATUS_SUCCESS) continue;
            cudaEventRecord(e0, s);
            const bool ok = cublasLtMatmul(lt_, op, &alpha, w8, la, x8, lb, &beta, y, lc, y, lc, &h[i].algo, ws_, ws_bytes_, s) == CUBLAS_STATUS_SUCCESS;
            cudaEventRecord(e1, s);
            cudaEventSynchronize(e1);
            float ms = 0.f;
            cudaEventElapsedTime(&ms, e0, e1);
            if (ok && ms < best_ms) best_ms = ms, best = i;
        }
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        it = algos_.emplace(key, h[best].algo).first;
    }
    cl(cublasLtMatmul(lt_, op, &alpha, w8, la, x8, lb, &beta, y, lc, y, lc, &it->second, ws_, ws_bytes_, s), "matmul");
    cublasLtMatrixLayoutDestroy(la);
    cublasLtMatrixLayoutDestroy(lb);
    cublasLtMatrixLayoutDestroy(lc);
    cublasLtMatmulDescDestroy(op);
}

}  // namespace truss::dense

#include "hc_prefill.cuh"

#include "core/cuda_check.h"

namespace truss::hc {
namespace {

constexpr int THREADS = 256;

__device__ __forceinline__ float sigmoid(float v) { return 1.f / (1.f + __expf(-v)); }

// fixed-order block sum
__device__ float block_sum(float v, float * part)
{
    for (int o = 16; o; o /= 2) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (threadIdx.x % 32 == 0) part[threadIdx.x / 32] = v;
    __syncthreads();
    float s = 0.f;
    for (int w = 0; w < THREADS / 32; ++w) s += part[w];
    __syncthreads();
    return s;
}

// one block per (token, stream)
__global__ void __launch_bounds__(THREADS) norm_kernel(const float * res, const float * gamma, int hc, int d, float eps,
                                                       half * xn16, float * rstd)
{
    __shared__ float part[THREADS / 32];
    const size_t r = blockIdx.x;
    const float * x = res + r * d;
    float acc = 0.f;
    for (int i = threadIdx.x; i < d; i += THREADS) acc += x[i] * x[i];
    const float inv = rsqrtf(block_sum(acc, part) / d + eps);
    const float * g = gamma + (size_t) (r % hc) * d;
    for (int i = threadIdx.x; i < d; i += THREADS) xn16[r * d + i] = __float2half(x[i] * inv * g[i]);
    if (threadIdx.x == 0) rstd[r] = inv;
}

__global__ void silu_kernel(const float * lo, int n, float inv_hc, half * lo16)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float a = lo[i] * inv_hc;
    lo16[i] = __float2half(a * sigmoid(a));
}
// One warp quantizes its 32 consecutive values exactly as dense::quantize_kernel<__half> does: same shfl_xor
// amax tree (16..1), same scale and rounding, same lane -> element map. g is the FLAT element index.
__device__ __forceinline__ void q8_warp(float v, size_t g, int8_t * q, half * dsc)
{
    float amax = fabsf(v);
    for (int m = 16; m; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
    const float s = amax / 127.f;
    q[g] = (int8_t) (amax == 0.f ? 0 : (int) roundf(v / s));
    if (threadIdx.x % 32 == 0) dsc[g / 32] = __float2half(s);
}

// The second norm loop gives warp w, stride iteration k the elements w*32 + k*THREADS + lane: 32 consecutive,
// so the Q8_1 quantization below is bit-identical to quantize_kernel<__half> over xn16. xn16 itself is dead
// (only the quantized form feeds the GEMMs), so it is not written.
__global__ void __launch_bounds__(THREADS) norm_q8_kernel(const float * res, const float * gamma, int hc, int d,
                                                          float eps, float * rstd, int8_t * q, half * dsc)
{
    __shared__ float part[THREADS / 32];
    const size_t r = blockIdx.x;
    const float * x = res + r * d;
    float acc = 0.f;
    for (int i = threadIdx.x; i < d; i += THREADS) acc += x[i] * x[i];
    const float inv = rsqrtf(block_sum(acc, part) / d + eps);
    if (threadIdx.x == 0) rstd[r] = inv;
    const float * g = gamma + (size_t) (r % hc) * d;
    for (int i = threadIdx.x; i < d; i += THREADS)
        q8_warp(__half2float(__float2half(x[i] * inv * g[i])), r * (size_t) d + i, q, dsc);
}

// combine + norm + quant in one launch: res is updated first (the expression matches combine_kernel exactly,
// (o * 2.f) * sig), then the norm reduction runs on the updated values, exactly as the two-kernel sequence does.
__global__ void __launch_bounds__(THREADS) combine_norm_q8_kernel(float * res, const float * out, const float * inject,
                                                                  const float * gamma, int hc, int d, float eps,
                                                                  float * rstd, int8_t * q, half * dsc)
{
    __shared__ float part[THREADS / 32];
    const size_t r = blockIdx.x;
    const size_t t = r / hc;
    const float sig = sigmoid(inject[t * hc + (r % hc)] / hc);
    float * xr = res + r * d;
    const float * o = out + t * d;
    float acc = 0.f;
    for (int i = threadIdx.x; i < d; i += THREADS) {
        const float v = xr[i] + (o[i] * 2.f) * sig;
        xr[i] = v;
        acc += v * v;
    }
    const float inv = rsqrtf(block_sum(acc, part) / d + eps);
    if (threadIdx.x == 0) rstd[r] = inv;
    const float * g = gamma + (size_t) (r % hc) * d;
    for (int i = threadIdx.x; i < d; i += THREADS)
        q8_warp(__half2float(__float2half(xr[i] * inv * g[i])), r * (size_t) d + i, q, dsc);
}

// combine + norm, fp16 output (the decode path's W8A16 activations): res updated exactly as combine_kernel, then the
// norm of norm_kernel on the updated values: bit-identical to the two launches
__global__ void __launch_bounds__(THREADS) combine_norm_kernel(float * res, const float * out, const float * inject,
                                                               const float * gamma, int hc, int d, float eps,
                                                               half * xn16, float * rstd)
{
    __shared__ float part[THREADS / 32];
    const size_t r = blockIdx.x;
    const size_t t = r / hc;
    const float sig = sigmoid(inject[t * hc + (r % hc)] / hc);
    float * xr = res + r * d;
    const float * o = out + t * d;
    float acc = 0.f;
    for (int i = threadIdx.x; i < d; i += THREADS) {
        const float v = xr[i] + (o[i] * 2.f) * sig;
        xr[i] = v;
        acc += v * v;
    }
    const float inv = rsqrtf(block_sum(acc, part) / d + eps);
    const float * g = gamma + (size_t) (r % hc) * d;
    for (int i = threadIdx.x; i < d; i += THREADS) xn16[r * d + i] = __float2half(xr[i] * inv * g[i]);
    if (threadIdx.x == 0) rstd[r] = inv;
}

// combine_norm_kernel + per-stream inject partials (hc = 4): each block's xn16 row (one stream of one token)
// contributes sum_i xn16[i] * Winj[co][c*d + i] to partials[t][co][c], Winj dequantized with dequant_kernel's
// single fp16 rounding. res/xn16/rstd writes are identical to combine_norm_kernel.
__global__ void __launch_bounds__(THREADS) combine_norm_inject_kernel(float * __restrict__ res,
                                                                     const float * __restrict__ out,
                                                                     const float * __restrict__ inject,
                                                                     const float * __restrict__ gamma, int hc, int d,
                                                                     float eps, half * __restrict__ xn16,
                                                                     float * __restrict__ rstd,
                                                                     const int8_t * __restrict__ wq,
                                                                     const half * __restrict__ wd,
                                                                     float * __restrict__ partials)
{
    __shared__ float part[THREADS / 32];
    const size_t r = blockIdx.x;
    const size_t t = r / hc;
    const int c = (int) (r % hc);
    const float sig = sigmoid(inject[t * hc + c] / hc);
    float * xr = res + r * d;
    const float * o = out + t * d;
    float acc = 0.f;
    for (int i = threadIdx.x; i < d; i += THREADS) {
        const float v = xr[i] + (o[i] * 2.f) * sig;
        xr[i] = v;
        acc += v * v;
    }
    const float inv = rsqrtf(block_sum(acc, part) / d + eps);
    const float * g = gamma + (size_t) c * d;
    float p[4] = {};
    const int in_dim = hc * d;
    for (int i = threadIdx.x; i < d; i += THREADS) {
        const half hv = __float2half(xr[i] * inv * g[i]);
        xn16[r * d + i] = hv;
        const float xv = __half2float(hv);
        const int gi = c * d + i;
#pragma unroll
        for (int co = 0; co < 4; ++co) {
            const float w = __half2float(__float2half((float) wq[(size_t) co * in_dim + gi] *
                                                      __half2float(wd[(size_t) co * (in_dim / 32) + gi / 32])));
            p[co] += xv * w;
        }
    }
#pragma unroll
    for (int co = 0; co < 4; ++co) {
        const float s = block_sum(p[co], part);
        if (threadIdx.x == 0) partials[(t * hc + co) * hc + c] = s;
    }
    if (threadIdx.x == 0) rstd[r] = inv;
}

// fixed-order sum over the hc input-stream splits: ((p0 + p1) + p2) + p3 for hc = 4
__global__ void inject_reduce_kernel(const float * __restrict__ partials, float * __restrict__ inject, int T, int hc)
{
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) T * hc) return;
    const float * p = partials + (size_t) i * hc;
    float s = p[0];
    for (int c = 1; c < hc; ++c) s += p[c];
    inject[i] = s;
}

__global__ void collapse_kernel(const float * res, const float * rstd, const float * gamma, const float * gate, int T,
                                int hc, int d, float * mixed, half * mixed16)
{
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) T * d) return;
    const int64_t t = i / d, e = i % d;
    float acc = 0.f;
    for (int c = 0; c < hc; ++c) {
        const int64_t j = (t * hc + c) * d + e;
        acc += res[j] * rstd[t * hc + c] * gamma[(int64_t) c * d + e] * sigmoid(gate[j]);
    }
    acc *= 1.f / hc;
    mixed[i] = acc;
    if (mixed16) mixed16[i] = __float2half(acc);
}

__global__ void combine_kernel(float * res, const float * out, const float * inject, int T, int hc, int d)
{
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) T * hc * d) return;
    const int64_t t = i / ((int64_t) hc * d), c = i / d % hc, e = i % d;
    res[i] += out[t * d + e] * 2.f * sigmoid(inject[t * hc + c] / hc);
}

__global__ void expand_kernel(const float * emb, int T, int hc, int d, float * res)
{
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (int64_t) T * hc * d) res[i] = emb[i / ((int64_t) hc * d) * d + i % d];
}

unsigned grid(int64_t n) { return (unsigned) ((n + THREADS - 1) / THREADS); }

}  // namespace

void expand(const float * emb, int T, int hc, int d, float * res, cudaStream_t stream)
{
    expand_kernel<<<grid((int64_t) T * hc * d), THREADS, 0, stream>>>(emb, T, hc, d, res);
    TRUSS_CUDA(cudaGetLastError());
}

void norm(const float * res, const float * gamma, int T, int hc, int d, float eps, half * xn16, float * rstd,
          cudaStream_t stream)
{
    norm_kernel<<<T * hc, THREADS, 0, stream>>>(res, gamma, hc, d, eps, xn16, rstd);
    TRUSS_CUDA(cudaGetLastError());
}

void silu(const float * lo, int n, float inv_hc, half * lo16, cudaStream_t stream)
{
    silu_kernel<<<grid(n), THREADS, 0, stream>>>(lo, n, inv_hc, lo16);
    TRUSS_CUDA(cudaGetLastError());
}

void collapse(const float * res, const float * rstd, const float * gamma, const float * gate, int T, int hc, int d,
              float * mixed, half * mixed16, cudaStream_t stream)
{
    collapse_kernel<<<grid((int64_t) T * d), THREADS, 0, stream>>>(res, rstd, gamma, gate, T, hc, d, mixed, mixed16);
    TRUSS_CUDA(cudaGetLastError());
}

void combine(float * res, const float * out, const float * inject, int T, int hc, int d, cudaStream_t stream)
{
    combine_kernel<<<grid((int64_t) T * hc * d), THREADS, 0, stream>>>(res, out, inject, T, hc, d);
    TRUSS_CUDA(cudaGetLastError());
}
void norm_q8(const float * res, const float * gamma, int T, int hc, int d, float eps, float * rstd,
             int8_t * q, half * dsc, cudaStream_t stream)
{
    norm_q8_kernel<<<T * hc, THREADS, 0, stream>>>(res, gamma, hc, d, eps, rstd, q, dsc);
    TRUSS_CUDA(cudaGetLastError());
}

void combine_norm_q8(float * res, const float * out, const float * inject, const float * gamma, int T, int hc, int d,
                     float eps, float * rstd, int8_t * q, half * dsc, cudaStream_t stream)
{
    combine_norm_q8_kernel<<<T * hc, THREADS, 0, stream>>>(res, out, inject, gamma, hc, d, eps, rstd, q, dsc);
    TRUSS_CUDA(cudaGetLastError());
}

void combine_norm(float * res, const float * out, const float * inject, const float * gamma, int T, int hc, int d,
                  float eps, half * xn16, float * rstd, cudaStream_t stream)
{
    combine_norm_kernel<<<T * hc, THREADS, 0, stream>>>(res, out, inject, gamma, hc, d, eps, xn16, rstd);
    TRUSS_CUDA(cudaGetLastError());
}

void combine_norm_inject(float * res, const float * out, const float * inject, const float * gamma, int T, int hc,
                         int d, float eps, half * xn16, float * rstd, const int8_t * wq, const half * wd,
                         float * partials, cudaStream_t stream)
{
    combine_norm_inject_kernel<<<T * hc, THREADS, 0, stream>>>(res, out, inject, gamma, hc, d, eps, xn16, rstd, wq,
                                                              wd, partials);
    TRUSS_CUDA(cudaGetLastError());
}

void inject_reduce(const float * partials, float * inject, int T, int hc, cudaStream_t stream)
{
    inject_reduce_kernel<<<grid((int64_t) T * hc), THREADS, 0, stream>>>(partials, inject, T, hc);
    TRUSS_CUDA(cudaGetLastError());
}

}  // namespace truss::hc

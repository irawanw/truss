#include "model/dflash2/kernels.h"

#include <cstdint>

namespace truss::dflash2 {
namespace {

__device__ __forceinline__ void rope_pair(float & a, float & b, float c, float s)
{
    const float x = a, y = b;
    a = x * c - y * s;
    b = x * s + y * c;
}

__device__ __forceinline__ float head_rms(const float * x, int D, float eps)
{
    __shared__ float red[256];
    const int t = threadIdx.x;
    red[t] = t < D ? x[t] * x[t] : 0.f;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (t < s) red[t] += red[t + s];
        __syncthreads();
    }
    return rsqrtf(red[0] / (float) D + eps);
}

__global__ void q_prepare_kernel(const float * __restrict__ q, const float * __restrict__ w,
                                 half * __restrict__ q16, int T, int H, int D, int rd, float base, int pos0,
                                 float eps)
{
    const int row = blockIdx.x / H, h = blockIdx.x % H;
    const int t = threadIdx.x;
    const float * src = q + (size_t) row * H * D + (size_t) h * D;
    float v = t < D ? src[t] * head_rms(src, D, eps) * w[t] : 0.f;
    // NEOX on the first rd dims: pairs (p, p + rd/2); one thread per dim needs the value from the other half
    if (t < rd) {
        const int half = rd / 2;
        float a = v, b = 0.f;
        const int other = t < half ? t + half : t - half;
        __shared__ float vals[256];
        vals[t] = v;
        __syncthreads();
        b = vals[other];
        const int p = t < half ? t : t - half;
        const float theta = (float) (pos0 + row) * powf(base, -2.f * (float) p / (float) rd);
        float c, s;
        sincosf(theta, &s, &c);
        if (t < half) rope_pair(a, b, c, s);
        else {   // the pair's partner: write the second component
            float a2 = vals[other], b2 = v;
            rope_pair(a2, b2, c, s);
            a = b2;
        }
        v = a;
    }
    if (t < D) q16[(size_t) row * H * D + (size_t) h * D + t] = __float2half_rn(v);
}

__global__ void kv_prepare_kernel(const float * __restrict__ k, const float * __restrict__ v,
                                  const float * __restrict__ w, half * __restrict__ k16, half * __restrict__ v16,
                                  half * __restrict__ k_cache, half * __restrict__ v_cache, int cap, int T,
                                  int HKV, int D, int rd, float base, int pos0, float eps)
{
    const int row = blockIdx.x / HKV, h = blockIdx.x % HKV;
    const int t = threadIdx.x;
    const float * src = k + (size_t) row * HKV * D + (size_t) h * D;
    float kv = t < D ? src[t] * head_rms(src, D, eps) * w[t] : 0.f;
    if (t < rd) {
        const int half = rd / 2, other = t < half ? t + half : t - half;
        __shared__ float vals[256];
        vals[t] = kv;
        __syncthreads();
        const float b = vals[other];
        const int p = t < half ? t : t - half;
        const float theta = (float) (pos0 + row) * powf(base, -2.f * (float) p / (float) rd);
        float c, s;
        sincosf(theta, &s, &c);
        if (t < half) {
            float a = kv, bb = b;
            rope_pair(a, bb, c, s);
            kv = a;
        } else {
            float a2 = vals[other], b2 = kv;
            rope_pair(a2, b2, c, s);
            kv = b2;
        }
    }
    if (t < D) {
        const size_t off = (size_t) row * HKV * D + (size_t) h * D + t;
        const size_t at = ((size_t) ((pos0 + row) % cap) * HKV + h) * D + t;
        if (k16) k16[off] = __float2half_rn(kv);
        if (k_cache) k_cache[at] = __float2half_rn(kv);
        const float vv = v[off];
        if (v16) v16[off] = __float2half_rn(vv);
        if (v_cache) v_cache[at] = __float2half_rn(vv);
    }
}

template <class In>
__global__ void conv_kernel(const In * __restrict__ x, const float * __restrict__ dyn, const float * __restrict__ b,
                            int side, int T, int D, int K, int G, float * __restrict__ out)
{
    const int t = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    const int g = c / (D / G);
    float acc = 0.f;
    for (int k = 0; k < K; ++k) {
        const int row = t - k;
        if (row < 0) continue;
        const float w = dyn[(size_t) t * (2 * K * G) + side * K * G + k * G + g] +
                        b[(size_t) c + (size_t) D * k + (size_t) D * K * side];
        acc += w * (float) x[(size_t) row * D + c];
    }
    out[(size_t) t * D + c] = acc;
}

template <class In>
__global__ void conv_kernel_h(const In * __restrict__ x, const float * __restrict__ dyn, const float * __restrict__ b,
                              int side, int T, int D, int K, int G, half * __restrict__ out)
{
    const int t = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    const int g = c / (D / G);
    float acc = 0.f;
    for (int k = 0; k < K; ++k) {
        const int row = t - k;
        if (row < 0) continue;
        const float w = dyn[(size_t) t * (2 * K * G) + side * K * G + k * G + g] +
                        b[(size_t) c + (size_t) D * k + (size_t) D * K * side];
        acc += w * (float) x[(size_t) row * D + c];
    }
    out[(size_t) t * D + c] = __float2half_rn(acc);
}

}  // namespace

void qkv_prepare(const float * q, const float * k, const float * v, const float * q_norm, const float * k_norm,
                 half * q16, half * k16, half * v16, half * k_cache, half * v_cache, int cap, int T, int H,
                 int HKV, int D, int rope_dims, float base, int pos0, float eps, cudaStream_t s)
{
    if (q) q_prepare_kernel<<<T * H, D, 0, s>>>(q, q_norm, q16, T, H, D, rope_dims, base, pos0, eps);
    kv_prepare_kernel<<<T * HKV, D, 0, s>>>(k, v, k_norm, k16, v16, k_cache, v_cache, cap, T, HKV, D,
                                            rope_dims, base, pos0, eps);
}

void conv_apply_h(const half * x, const float * dyn, const float * base, int side, int T, int D, int K, int G,
                  half * out, cudaStream_t s)
{
    conv_kernel_h<half><<<dim3((D + 255) / 256, T), 256, 0, s>>>(x, dyn, base, side, T, D, K, G, out);
}

void conv_apply_f(const float * x, const float * dyn, const float * base, int side, int T, int D, int K, int G,
                  float * out, cudaStream_t s)
{
    conv_kernel<float><<<dim3((D + 255) / 256, T), 256, 0, s>>>(x, dyn, base, side, T, D, K, G, out);
}

__global__ void add_kernel(float * x, const float * y, size_t n)
{
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}

void add_inplace(float * x, const float * y, size_t n, cudaStream_t s)
{
    add_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(x, y, n);
}

}  // namespace truss::dflash2

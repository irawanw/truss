#include "model/dflash2/kernels.h"

#include <cstdint>

namespace truss::dflash2 {
namespace {

__device__ __forceinline__ float warp_sum(float v)
{
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    return v;
}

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
                                  half * __restrict__ k_cache, half * __restrict__ v_cache, int cache_pos, int ring,
                                  int T, int HKV, int D, int rd, float base, int pos0, float eps)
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
        // the ring wraps: position p lives at slot p % ring
        const size_t slot = ring > 0 ? ((size_t) cache_pos + row) % (size_t) ring : (size_t) cache_pos + row;
        if (k16) k16[off] = __float2half_rn(kv);
        if (k_cache) k_cache[slot * HKV * D + (size_t) h * D + t] = __float2half_rn(kv);
        const float vv = v[off];
        if (v16) v16[off] = __float2half_rn(vv);
        if (v_cache) v_cache[slot * HKV * D + (size_t) h * D + t] = __float2half_rn(vv);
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
                 half * q16, half * k16, half * v16, half * k_cache, half * v_cache, int cache_pos, int ring, int T,
                 int H, int HKV, int D, int rope_dims, float base, int pos0, float eps, cudaStream_t s)
{
    if (q) q_prepare_kernel<<<T * H, D, 0, s>>>(q, q_norm, q16, T, H, D, rope_dims, base, pos0, eps);
    kv_prepare_kernel<<<T * HKV, D, 0, s>>>(k, v, k_norm, k16, v16, k_cache, v_cache, cache_pos, ring, T, HKV, D,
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

__global__ void attention_kernel(const half * __restrict__ q, const half * __restrict__ k_cache,
                                 const half * __restrict__ v_cache, int np, int ring, const half * __restrict__ k_blk,
                                 const half * __restrict__ v_blk, int nb, int H, int HKV, int D, int window,
                                 float * __restrict__ out)
{
    const int row = blockIdx.x / H, h = blockIdx.x % H;   // one warp per (row, query head)
    const int lane = threadIdx.x, hkv = h / (H / HKV);
    const int qpos = np + row;
    float qv[4];
    const half * qp = q + ((size_t) row * H + h) * D;
    for (int j = 0; j < 4; ++j) qv[j] = __half2float(qp[lane * 4 + j]);

    float m = -INFINITY, l = 0.f, acc[4] = { 0.f, 0.f, 0.f, 0.f };
    auto attend = [&](const half * kp, const half * vp) {
        float dot = 0.f;
        for (int j = 0; j < 4; ++j) dot += qv[j] * __half2float(kp[lane * 4 + j]);
        dot = warp_sum(dot) * rsqrtf((float) D);
        if (dot > m) {
            const float e = expf(m - dot);
            l = l * e + 1.f;
            for (int j = 0; j < 4; ++j) acc[j] *= e;
            m = dot;
        } else {
            l += expf(dot - m);
        }
        const float e = expf(dot - m);
        for (int j = 0; j < 4; ++j) acc[j] += e * __half2float(vp[lane * 4 + j]);
    };
    // the ring: slot i holds the largest committed position p < np with p % ring == i; the window drops the rest
    const int nring = np < ring ? np : ring;
    for (int i = 0; i < nring; ++i) {
        const int kpos = i + ring * ((np - 1 - i) / ring);
        if (window > 0 && kpos < qpos - window + 1) continue;
        attend(k_cache + ((size_t) i * HKV + hkv) * D, v_cache + ((size_t) i * HKV + hkv) * D);
    }
    // the block: causal — this row attends the block rows up to and including its own
    for (int i = 0; i <= row; ++i)
        attend(k_blk + ((size_t) i * HKV + hkv) * D, v_blk + ((size_t) i * HKV + hkv) * D);
    const float inv = l > 0.f ? 1.f / l : 0.f;
    for (int j = 0; j < 4; ++j) out[((size_t) row * H + h) * D + lane * 4 + j] = acc[j] * inv;
}

void attention_block(const half * q, const half * k_cache, const half * v_cache, int np, int ring, const half * k_blk,
                     const half * v_blk, int nb, int H, int HKV, int D, int window, float * out, cudaStream_t s)
{
    attention_kernel<<<nb * H, 32, 0, s>>>(q, k_cache, v_cache, np, ring, k_blk, v_blk, nb, H, HKV, D, window, out);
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

__global__ void cast_kernel(const float * x, half * y, size_t n)
{
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half_rn(x[i]);
}

void cast_h(const float * x, half * y, size_t n, cudaStream_t s)
{
    cast_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(x, y, n);
}

}  // namespace truss::dflash2
#include "kernels/wide/wide_residual.cuh"

#include "core/cuda_check.h"

#include <stdexcept>

namespace truss::wide {

namespace {

constexpr int THREADS = 256;
constexpr int HOLD = 8;   // float4 per thread: d <= 4 * HOLD * THREADS

__global__ void init_kernel(const float * __restrict__ emb, int d, float * __restrict__ st)
{
    const size_t row = blockIdx.x;
    for (int i = threadIdx.x; i < d / 4; i += THREADS) {
        const float4 v = reinterpret_cast<const float4 *>(emb + row * d)[i];
        for (int s = 0; s < STREAMS; ++s) reinterpret_cast<float4 *>(st + (row * STREAMS + s) * d)[i] = v;
    }
}

__device__ __forceinline__ float4 mix(float a, float4 x, float b, float4 y)
{
    return { a * x.x + b * y.x, a * x.y + b * y.y, a * x.z + b * y.z, a * x.w + b * y.w };
}

// the sum over the CTA in a fixed order; every thread gets it
__device__ __forceinline__ float block_sum(float s, float * part)
{
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x / 32] = s;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < THREADS / 32; ++i) tot += part[i];
    return tot;
}

__global__ void __launch_bounds__(THREADS) step_kernel(float * __restrict__ st, int d, Write w, Read a, Read b, float eps)
{
    const size_t row = blockIdx.x;
    const Read rd[2] = { a, b };
    const bool on[2] = { a.y32 || a.y16, b.y32 || b.y16 };
    float4 x[2][HOLD];
    float ss[2] = { 0.f, 0.f };
#pragma unroll
    for (int j = 0; j < HOLD; ++j) {
        const int i = threadIdx.x + j * THREADS;
        if (i >= d / 4) break;
        float4 v[STREAMS];
#pragma unroll
        for (int s = 0; s < STREAMS; ++s) v[s] = reinterpret_cast<float4 *>(st + (row * STREAMS + s) * d)[i];
        if (w.u) {
            const float4 u = reinterpret_cast<const float4 *>(w.u + row * d)[i];
#pragma unroll
            for (int s = 0; s < STREAMS; ++s) {
                v[s] = mix(w.factors[STREAMS + s], v[s], w.factors[2 * STREAMS + s], u);
                reinterpret_cast<float4 *>(st + (row * STREAMS + s) * d)[i] = v[s];
            }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (!on[r]) continue;
            const float * f = rd[r].factors;
            float4 q = mix(f[0], v[0], f[1], v[1]);
#pragma unroll
            for (int s = 2; s < STREAMS; ++s) q = mix(1.f, q, f[s], v[s]);
            x[r][j] = q;
            ss[r] += q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
        }
    }
    __shared__ float part[2][THREADS / 32];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        if (!on[r]) continue;
        const float inv = rsqrtf(block_sum(ss[r], part[r]) / d + eps);
#pragma unroll
        for (int j = 0; j < HOLD; ++j) {
            const int i = threadIdx.x + j * THREADS;
            if (i >= d / 4) break;
            const float4 n = reinterpret_cast<const float4 *>(rd[r].norm)[i], q = x[r][j];
            const float4 y = { q.x * inv * n.x, q.y * inv * n.y, q.z * inv * n.z, q.w * inv * n.w };
            if (rd[r].y32) reinterpret_cast<float4 *>(rd[r].y32 + row * d)[i] = y;
            if (rd[r].y16) {
                half2 * h = reinterpret_cast<half2 *>(rd[r].y16 + row * d) + 2 * i;
                h[0] = __floats2half2_rn(y.x, y.y), h[1] = __floats2half2_rn(y.z, y.w);
            }
        }
    }
}

void check(int d)
{
    if (d % 4 || d > 4 * HOLD * THREADS) throw std::invalid_argument("wide: d must be a multiple of 4, at most 8192");
}

}  // namespace

void init(const float * emb, int T, int d, float * st, cudaStream_t stream)
{
    check(d);
    if (T <= 0) return;
    init_kernel<<<T, THREADS, 0, stream>>>(emb, d, st);
    TRUSS_CUDA(cudaGetLastError());
}

void step(float * st, int T, int d, const Write & w, const Read & a, const Read & b, float eps, cudaStream_t stream)
{
    check(d);
    if (T <= 0) return;
    step_kernel<<<T, THREADS, 0, stream>>>(st, d, w, a, b, eps);
    TRUSS_CUDA(cudaGetLastError());
}

}  // namespace truss::wide

#include "kernels/gdp/gdp.cuh"

#include "core/cuda_check.h"

#include <stdexcept>

namespace truss::gdp {

namespace {

constexpr int MAX_CONV = 8;
constexpr int THREADS = 2 * DV;   // two threads per value column: each holds half of the column's DK rows in registers
constexpr int ROWS = DK / 2;
constexpr float L2_EPS = 1e-6f;

__device__ __forceinline__ float silu(float x) { return x / (1.f + expf(-x)); }
__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float softplus(float x) { return x > 20.f ? x : x < -20.f ? expf(x) : log1pf(expf(x)); }

// one thread per channel, over the chunk's rows
__global__ void conv_kernel(float * q, float * k, float * v, int nq, int nk, int nv, const float * __restrict__ w,
                            float * __restrict__ hist, int conv, int T)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nq + nk + nv) return;
    float * x = c < nq ? q + c : c < nq + nk ? k + (c - nq) : v + (c - nq - nk);
    const int stride = c < nq ? nq : c < nq + nk ? nk : nv;
    float wc[MAX_CONV], h[MAX_CONV];
    for (int j = 0; j < conv; ++j) wc[j] = w[(size_t) c * conv + j];
    for (int j = 0; j + 1 < conv; ++j) h[j] = hist[(size_t) c * (conv - 1) + j];
    for (int t = 0; t < T; ++t) {
        h[conv - 1] = x[(size_t) t * stride];
        float acc = 0.f;
        for (int j = 0; j < conv; ++j) acc += h[j] * wc[j];
        for (int j = 0; j + 1 < conv; ++j) h[j] = h[j + 1];
        x[(size_t) t * stride] = silu(acc);
    }
    for (int j = 0; j + 1 < conv; ++j) hist[(size_t) c * (conv - 1) + j] = h[j];
}

__device__ __forceinline__ float block_sum(float s, float * part)
{
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x / 32] = s;
    __syncthreads();
    return part[0] + part[1] + part[2] + part[3];
}

struct Rows { const float * q, * k, * v, * ab, * gate; };
struct Consts { const float * a, * dt_bias, * norm; };

// one CTA per head; the head's state stays in registers over the chunk
__global__ void __launch_bounds__(THREADS) recurrence_kernel(int H, int R, Rows in, Consts c, float eps,
                                                             const float * state_in, float * state_out, half * out16, int T)
{
    __shared__ float key[DK], val[DV], mem[THREADS], part[THREADS / 32];
    const int h = blockIdx.x, tx = threadIdx.x, col = tx % DV, r0 = tx / DV * ROWS;
    const size_t at = (size_t) h * DK * DV;
    float s[ROWS];
#pragma unroll
    for (int m = 0; m < ROWS; ++m) s[m] = state_in[at + (r0 + m) * DV + col];
    const auto read = [&]() {   // mem[col] + mem[DV + col] = key^T S
        float acc = 0.f;
#pragma unroll
        for (int m = 0; m < ROWS; ++m) acc += s[m] * key[r0 + m];
        mem[tx] = acc;
        __syncthreads();
    };
    for (int t = 0; t < T; ++t) {
        const float * ab = in.ab + (size_t) t * H * (1 + R);
        const float decay = expf(c.a[h] * softplus(ab[h] + c.dt_bias[h]));
#pragma unroll
        for (int m = 0; m < ROWS; ++m) s[m] *= decay;
        for (int r = 0; r < R; ++r) {
            const size_t row = ((size_t) t * H + h) * R + r;
            const float k = in.k[row * DK + tx];
            key[tx] = k * rsqrtf(block_sum(k * k, part) + L2_EPS);
            if (tx < DV) val[tx] = in.v[row * DV + tx];
            __syncthreads();
            read();
            const float delta = sigmoid(ab[H + h * R + r]) * (val[col] - (mem[col] + mem[DV + col]));
#pragma unroll
            for (int m = 0; m < ROWS; ++m) s[m] += key[r0 + m] * delta;
            __syncthreads();
        }
        if (!out16) continue;
        const size_t row = (size_t) t * H + h;
        const float q = in.q[row * DK + tx];
        key[tx] = q * rsqrtf(block_sum(q * q, part) + L2_EPS) * rsqrtf((float) DK);
        __syncthreads();
        read();
        const float o = tx < DV ? (mem[tx] + mem[DV + tx]) * silu(in.gate[row * DV + tx]) : 0.f;
        const float inv = rsqrtf(block_sum(o * o, part) / DV + eps);
        if (tx < DV) out16[row * DV + tx] = __float2half(o * inv * c.norm[h * DV + tx]);
        __syncthreads();
    }
#pragma unroll
    for (int m = 0; m < ROWS; ++m) state_out[at + (r0 + m) * DV + col] = s[m];
}

}  // namespace

void conv_silu(const Dims & d, float * q, float * k, float * v, const float * w, float * hist, int T, cudaStream_t stream)
{
    if (d.conv < 1 || d.conv > MAX_CONV) throw std::invalid_argument("gdp::conv_silu: conv length must be 1..8");
    if (T <= 0) return;
    conv_kernel<<<(d.channels() + 255) / 256, 256, 0, stream>>>(q, k, v, d.q_dim(), d.k_dim(), d.v_dim(), w, hist, d.conv, T);
    TRUSS_CUDA(cudaGetLastError());
}

void recurrence(const Dims & d, const float * q, const float * k, const float * v, const float * ab, const float * gate,
                const float * a, const float * dt_bias, const float * norm, float eps, const float * state_in,
                float * state_out, half * out16, int T, cudaStream_t stream)
{
    if (T <= 0) return;
    recurrence_kernel<<<d.H, THREADS, 0, stream>>>(d.H, d.R, Rows{ q, k, v, ab, gate }, Consts{ a, dt_bias, norm }, eps,
                                                   state_in, state_out, out16, T);
    TRUSS_CUDA(cudaGetLastError());
}

}  // namespace truss::gdp

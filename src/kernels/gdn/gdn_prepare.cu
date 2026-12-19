#include "gdn_prepare.cuh"

#include "core/cuda_check.h"

#include <cstdlib>
#include <stdexcept>

namespace truss::gdn {
namespace {

constexpr int THREADS = 256;

__device__ __forceinline__ float sigmoid(float v) { return 1.f / (1.f + __expf(-v)); }

unsigned grid(int64_t n) { return (unsigned) ((n + THREADS - 1) / THREADS); }

// conv + silu per (token, channel), scattered to q, k, v
__global__ void conv_kernel(Dims d, const float * qkv, const float * w, const float * state, int T, float * q,
                            float * k, float * v)
{
    const int C = d.channels(), kd = d.Hk * d.S;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) T * C) return;
    const int t = (int) (i / C), c = (int) (i % C);
    float acc = 0.f;
    for (int j = 0; j < d.K; ++j) {
        const int src = t - (d.K - 1) + j;
        acc += w[(size_t) c * d.K + j] * (src >= 0 ? qkv[(size_t) src * C + c] : state[(size_t) (d.K - 1 + src) * C + c]);
    }
    const float y = acc * sigmoid(acc);
    if (c < kd) q[(size_t) t * kd + c] = y;
    else if (c < 2 * kd) k[(size_t) t * kd + c - kd] = y;
    else v[(size_t) t * (C - 2 * kd) + c - 2 * kd] = y;
}

// state <- the last K - 1 rows of [state; qkv]
__global__ void state_kernel(Dims d, const float * qkv, float * state, int T)
{
    const int C = d.channels(), R = d.K - 1;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= C) return;
    float row[8];
    for (int r = 0; r < R; ++r) {
        const int src = T - R + r;   // index into [state; qkv] minus R
        row[r] = src >= 0 ? qkv[(size_t) src * C + i] : state[(size_t) (R + src) * C + i];
    }
    for (int r = 0; r < R; ++r) state[(size_t) r * C + i] = row[r];
}

// l2 norm of q and k rows (one warp per (token, key head, q|k)), as llama: rms_norm(eps / n) / sqrt(n)
__global__ void l2_kernel(float * q, float * k, int rows, int S, float eps)
{
    const int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (r >= 2 * rows) return;
    float * x = (r < rows ? q : k) + (size_t) (r % rows) * S;
    float acc = 0.f;
    for (int i = lane; i < S; i += 32) acc += x[i] * x[i];
    for (int o = 16; o; o /= 2) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    const float inv = rsqrtf(acc / S + eps / S) * rsqrtf((float) S);
    for (int i = lane; i < S; i += 32) x[i] *= inv;
}

__global__ void gates_kernel(const float * alpha, const float * beta_raw, const float * dt_bias, const float * a,
                             int n, int H, float * g, float * beta)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int h = i % H;
    const float x = alpha[i] + dt_bias[h];
    g[i] = (x > 20.f ? x : log1pf(expf(x))) * a[h];
    beta[i] = sigmoid(beta_raw[i]);
}

// one warp per (token, value head). The gate is sigmoid(z), times z itself when silu_gate: which of the two a model
// wants is a property of the family, not of this kernel (PAW / Qwen3-Next uses silu).
__global__ void output_norm_kernel(const float * core, const float * z, const float * gamma, int rows, int S,
                                   float eps, bool silu_gate, half * out16)
{
    const int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (r >= rows) return;
    const float * x = core + (size_t) r * S;
    float acc = 0.f;
    for (int i = lane; i < S; i += 32) acc += x[i] * x[i];
    for (int o = 16; o; o /= 2) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    const float inv = rsqrtf(acc / S + eps);
    for (int i = lane; i < S; i += 32) {
        const float zv = z[(size_t) r * S + i];
        out16[(size_t) r * S + i] = __float2half(x[i] * inv * gamma[i] * sigmoid(zv) * (silu_gate ? zv : 1.f));
    }
}

// I5 (Options::xslot + xslot_mixer): the same conv for a cross-slot decode pass. Row t is the ONLY new row of slot
// row_slot[t], so its history is states[row_slot[t]][0 .. K-2] (oldest first) and its new row is qkv row t - the same
// K taps, in the same order, as conv_kernel gives a single-row chunk of that slot.
__global__ void conv_rows_kernel(Dims d, const float * qkv, const float * w, float * const * states,
                                 const int * row_slot, int T, float * q, float * k, float * v)
{
    const int C = d.channels(), kd = d.Hk * d.S;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) T * C) return;
    const int t = (int) (i / C), c = (int) (i % C);
    const float * st = states[row_slot[t]];
    float acc = 0.f;
    for (int j = 0; j < d.K; ++j)
        acc += w[(size_t) c * d.K + j] * (j == d.K - 1 ? qkv[(size_t) t * C + c] : st[(size_t) j * C + c]);
    const float y = acc * sigmoid(acc);
    if (c < kd) q[(size_t) t * kd + c] = y;
    else if (c < 2 * kd) k[(size_t) t * kd + c - kd] = y;
    else v[(size_t) t * (C - 2 * kd) + c - 2 * kd] = y;
}

// every row's own state <- [its old state without the oldest row; its qkv row] (state_kernel with T = 1)
__global__ void state_rows_kernel(Dims d, const float * qkv, float * const * states, const int * row_slot, int T)
{
    const int C = d.channels(), R = d.K - 1;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * C) return;
    const int t = i / C, c = i % C;
    float * st = states[row_slot[t]];
    float row[8];
    for (int r = 0; r < R; ++r) row[r] = r < R - 1 ? st[(size_t) (r + 1) * C + c] : qkv[(size_t) t * C + c];
    for (int r = 0; r < R; ++r) st[(size_t) r * C + c] = row[r];
}

}  // namespace

// X3.2 S12: TensorFold fn_gdn_front structure (flashnext_batch.cu:86-132) merged conv+l2+gates at T=1.
// Adaptations: fp32 throughout (their bf16 conv_act round dropped), our l2 inv formula kept for q and k
// (their q-only extra 1/sqrt(DK) is folded into our delta_rule out scale instead), gates in our log-decay
// format. conv_act sums taps in the same order as conv_kernel; the norm uses l2_kernel's exact strided
// grouping (S12b) so every output is byte-identical to prepare's separate launches.
__device__ __forceinline__ float conv_act1(const float * qkv, const float * w, const float * state, int C, int K,
                                           int c)
{
    float acc = 0.f;
#pragma unroll
    for (int j = 0; j < K; ++j) {
        const int src = j - (K - 1);   // T == 1: row src of [state (K-1 rows); qkv row]
        acc += w[(size_t) c * K + j] * (src < 0 ? state[(size_t) (K - 1 + src) * C + c] : qkv[(size_t) src * C + c]);
    }
    return acc * sigmoid(acc);
}

__global__ void __launch_bounds__(256) front_fused_kernel(Dims d, const float * qkv, const float * w,
                                                          const float * state, const float * alpha,
                                                          const float * beta_raw, const float * dt_bias,
                                                          const float * a, float eps, float * q, float * k,
                                                          float * v, float * g, float * beta)
{
    const int C = d.channels(), S = d.S;
    const int u = blockIdx.y, t = threadIdx.x, warp = t >> 5, lane = t & 31;
    if (u < d.Hk) {
        __shared__ float x[2][128];
        if (t < S) x[0][t] = conv_act1(qkv, w, state, C, d.K, u * S + t);
        else x[1][t - S] = conv_act1(qkv, w, state, C, d.K, d.Hk * S + u * S + (t - S));
        __syncthreads();
        if (warp < 2) {   // X3.2 S12b: l2_kernel's exact grouping (strided lanes, same shfl order) -> byte-identical
            float v4[4], ss = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                v4[i] = x[warp][lane + 32 * i];
                ss += v4[i] * v4[i];
            }
            for (int o = 16; o; o /= 2) ss += __shfl_xor_sync(0xffffffffu, ss, o);
            const float inv = rsqrtf(ss / S + eps / S) * rsqrtf((float) S);
            float * dst = (warp == 0 ? q : k) + (size_t) u * S;
#pragma unroll
            for (int i = 0; i < 4; ++i) dst[lane + 32 * i] = v4[i] * inv;
        }
    } else {
        const int hv = u - d.Hk;
        if (t < S) v[(size_t) hv * S + t] = conv_act1(qkv, w, state, C, d.K, 2 * d.Hk * S + hv * S + t);
        else if (t == S) {
            const float xv = alpha[hv] + dt_bias[hv];
            g[hv] = (xv > 20.f ? xv : log1pf(expf(xv))) * a[hv];
            beta[hv] = sigmoid(beta_raw[hv]);
        }
    }
}

void prepare_front1(const Dims & d, const float * qkv, const float * conv_w, float * conv_state,
                    const float * alpha, const float * beta_raw, const float * dt_bias, const float * a, float eps,
                    float * q, float * k, float * v, float * g, float * beta, cudaStream_t stream)
{
    front_fused_kernel<<<dim3(1, d.Hk + d.Hv), THREADS, 0, stream>>>(d, qkv, conv_w, conv_state, alpha, beta_raw,
                                                                       dt_bias, a, eps, q, k, v, g, beta);
    state_kernel<<<grid(d.channels()), THREADS, 0, stream>>>(d, qkv, conv_state, 1);
    TRUSS_CUDA(cudaGetLastError());
}

void prepare(const Dims & d, const float * qkv, const float * conv_w, float * conv_state, const float * alpha,
             const float * beta_raw, const float * dt_bias, const float * a, int T, float eps, float * q, float * k,
             float * v, float * g, float * beta, cudaStream_t stream)
{
    if (d.K < 2 || d.K > 9) throw std::invalid_argument("gdn::prepare: conv kernel size out of range");
    // X3.2 S12: merged front at T==1 (TRUSS_TF_GDN_FRONT1=1; S=128/K=4 geometry only)
    static const bool front1 = [] { const char * e = std::getenv("TRUSS_TF_GDN_FRONT1"); return e && std::atoi(e); }();
    if (front1 && T == 1 && d.S == 128 && d.K == 4) {
        prepare_front1(d, qkv, conv_w, conv_state, alpha, beta_raw, dt_bias, a, eps, q, k, v, g, beta, stream);
        return;
    }
    conv_kernel<<<grid((int64_t) T * d.channels()), THREADS, 0, stream>>>(d, qkv, conv_w, conv_state, T, q, k, v);
    state_kernel<<<grid(d.channels()), THREADS, 0, stream>>>(d, qkv, conv_state, T);
    l2_kernel<<<grid((int64_t) 2 * T * d.Hk * 32), THREADS, 0, stream>>>(q, k, T * d.Hk, d.S, eps);
    gates_kernel<<<grid((int64_t) T * d.Hv), THREADS, 0, stream>>>(alpha, beta_raw, dt_bias, a, T * d.Hv, d.Hv, g, beta);
    TRUSS_CUDA(cudaGetLastError());
}

// I5: the cross-slot prepare, one launch per kernel for the whole chunk. l2-norm and the gates are row-independent,
// so they run batched over all T rows exactly as in prepare().
void prepare_rows(const Dims & d, const float * qkv, const float * conv_w, float * const * conv_state_by_slot,
                  const int * row_slot, const float * alpha, const float * beta_raw, const float * dt_bias,
                  const float * a, int T, float eps, float * q, float * k, float * v, float * g, float * beta,
                  cudaStream_t stream)
{
    if (d.K < 2 || d.K > 9) throw std::invalid_argument("gdn::prepare_rows: conv kernel size out of range");
    conv_rows_kernel<<<grid((int64_t) T * d.channels()), THREADS, 0, stream>>>(d, qkv, conv_w, conv_state_by_slot,
                                                                              row_slot, T, q, k, v);
    state_rows_kernel<<<grid((int64_t) T * d.channels()), THREADS, 0, stream>>>(d, qkv, conv_state_by_slot, row_slot, T);
    l2_kernel<<<grid((int64_t) 2 * T * d.Hk * 32), THREADS, 0, stream>>>(q, k, T * d.Hk, d.S, eps);
    gates_kernel<<<grid((int64_t) T * d.Hv), THREADS, 0, stream>>>(alpha, beta_raw, dt_bias, a, T * d.Hv, d.Hv, g, beta);
    TRUSS_CUDA(cudaGetLastError());
}

void output_norm(const Dims & d, const float * core, const float * z, const float * gamma, int T, float eps,
                 half * out16, cudaStream_t stream)
{
    output_norm_kernel<<<grid((int64_t) T * d.Hv * 32), THREADS, 0, stream>>>(core, z, gamma, T * d.Hv, d.S, eps,
                                                                              d.silu_gate, out16);
    TRUSS_CUDA(cudaGetLastError());
}

// X3.2 S2: the state half of prepare(), exposed so the TF front path shifts the conv window exactly as before.
void conv_shift(const Dims & d, const float * qkv, float * conv_state, int T, cudaStream_t stream)
{
    state_kernel<<<grid(d.channels()), THREADS, 0, stream>>>(d, qkv, conv_state, T);
    TRUSS_CUDA(cudaGetLastError());
}

}  // namespace truss::gdn

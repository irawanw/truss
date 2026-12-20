// Gated delta product: a linear-attention recurrence whose transition is a product of R Householder-like updates.
// Per head h, with the state S [DK][DV]:
//   conv      q, k, v rows = silu(causal depthwise conv over the last `conv` rows)
//   per row   S *= exp(a[h] softplus(decay[h] + dt_bias[h]))
//             R times: k' = k / |k|, S += sigmoid(beta) k' (v - k'^T S)
//             o = S^T (q / |q| / sqrt(DK)) * silu(gate), RMSNorm per head over DV, * norm
// Row layouts: q [H][DK], k [H][R][DK], v [H][R][DV], ab [H decay, then H x R beta], gate and out [H][DV].
// Port of tqLLM's gdp_conv1d_silu / gdp_recurrence_128x64 kernels (Apache-2.0, THIRD_PARTY_NOTICES.md), with the head
// axis before the Householder axis as the checkpoint stores it.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace truss::gdp {

constexpr int DK = 128, DV = 64;

struct Dims {
    int H, R, conv;
    int q_dim() const { return H * DK; }
    int k_dim() const { return H * R * DK; }
    int v_dim() const { return H * R * DV; }
    int channels() const { return q_dim() + k_dim() + v_dim(); }
    int ab_dim() const { return H * (1 + R); }
    int out_dim() const { return H * DV; }
    size_t state_floats() const { return (size_t) H * DK * DV; }
    size_t conv_floats() const { return (size_t) channels() * (conv - 1); }
};

// q, k, v [T][...] raw projections, replaced by the activated rows; w [channels][conv] (the last weight is the current
// row's); hist [channels][conv - 1] the raw rows before the chunk (oldest first), updated.
void conv_silu(const Dims & d, float * q, float * k, float * v, const float * w, float * hist, int T, cudaStream_t stream);

// state_in -> state_out (may be the same) over T rows; out16 [T][H][DV], nullptr: only the state. A row's result does
// not depend on T.
void recurrence(const Dims & d, const float * q, const float * k, const float * v, const float * ab, const float * gate,
                const float * a, const float * dt_bias, const float * norm, float eps, const float * state_in,
                float * state_out, half * out16, int T, cudaStream_t stream);

}  // namespace truss::gdp

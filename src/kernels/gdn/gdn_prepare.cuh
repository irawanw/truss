// GDN mixer ops around the delta rule, for prefill (the math of qwen4exp::reference::gdn; the projections are
// dense GEMMs run by the caller):
//   prepare      qkv (raw projection) -> causal depthwise conv + silu, carried across chunks by conv_state ->
//                q, k l2-normed per key head, v; alpha, beta (raw) -> g = softplus(alpha + dt_bias) a, beta = sigmoid
//   output_norm  core -> RMSNorm per value head * gamma * gate(z) -> fp16 (the out projection's input). gate is
//                silu when Dims::silu_gate is set (PAW / Qwen3-Next hybrid) and bare sigmoid otherwise.
// Channel order of qkv: q [Hk][S], k [Hk][S], v [Hv][S].
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace truss::gdn {

struct Dims {
    int Hk, Hv, S, K;   // key heads, value heads, head size, conv kernel
    bool silu_gate = false;   // the output gate multiplies by z as well as by sigmoid(z)
    __host__ __device__ int channels() const { return (2 * Hk + Hv) * S; }
};

// conv_w [channels][K] fp32; conv_state [K - 1][channels]: the previous K - 1 raw qkv rows, oldest first (zeros at
// the sequence start), replaced by this chunk's last K - 1 rows. dt_bias, a [Hv].
// -> q, k [T][Hk][S], v [T][Hv][S], g, beta [T][Hv]
void prepare(const Dims & d, const float * qkv, const float * conv_w, float * conv_state, const float * alpha,
             const float * beta_raw, const float * dt_bias, const float * a, int T, float eps, float * q, float * k,
             float * v, float * g, float * beta, cudaStream_t stream);

// X3.2 S12: merged front at T==1 (TensorFold fn_gdn_front structure; replaces conv+l2+gates, keeps
// the state shift). Requires S == 128, K == 4.
void prepare_front1(const Dims & d, const float * qkv, const float * conv_w, float * conv_state, const float * alpha,
                    const float * beta_raw, const float * dt_bias, const float * a, float eps, float * q, float * k,
                    float * v, float * g, float * beta, cudaStream_t stream);

// core [T][Hv][S], z [T][Hv][S], gamma [S] -> out16 [T][Hv][S]
void output_norm(const Dims & d, const float * core, const float * z, const float * gamma, int T, float eps,
                 half * out16, cudaStream_t stream);

// I5 (Options::xslot + xslot_mixer): the cross-slot prepare. T rows, row t is ONE step of sequence slot row_slot[t],
// so the conv history it reads and rewrites is conv_state_by_slot[row_slot[t]] ([K-1][channels], oldest first). The
// l2-norm of q, k and the gates are row-independent and run batched over the chunk, exactly as in prepare().
void prepare_rows(const Dims & d, const float * qkv, const float * conv_w, float * const * conv_state_by_slot,
                  const int * row_slot, const float * alpha, const float * beta_raw, const float * dt_bias,
                  const float * a, int T, float eps, float * q, float * k, float * v, float * g, float * beta,
                  cudaStream_t stream);
// X3.2 S2 (PLAYBOOK 11.3): TensorFold GDN front + gated norm port (flashnext_gdn_opt_front.cuh
// fn_gdn_front_q4_bf16v / fn_gdn_norm_q4_bf16, Apache-2.0; adaptations in gdn_front.cu). Only (16,32,128,k4).
// front_tf replaces prepare's conv+l2+gates and writes gb [T][Hv][2] = {expf(g), beta} directly for
// delta_rule_gb; the conv-state shift stays conv_shift (prepare's state_kernel, exposed for the TF path).
void conv_shift(const Dims & d, const float * qkv, float * conv_state, int T, cudaStream_t stream);
void front_tf(const Dims & d, const float * qkv, const float * conv_state, const float * conv_w, const float * alpha,
              const float * beta_raw, const float * dt_bias, const float * a, int T, float eps, float * q, float * k,
              float * v, float * gb, cudaStream_t stream);
void output_norm_tf(const Dims & d, const float * core, const float * z, const float * gamma, int T, float eps,
                    half * out16, cudaStream_t stream);

}  // namespace truss::gdn

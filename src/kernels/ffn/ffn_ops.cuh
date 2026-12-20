// FFN elementwise ops for prefill (the math of qwen4exp::reference::route / shared / ffn; the router logits and the
// shared expert's projections are GEMMs run by the caller):
//   route       logits -> softmax -> top k (ties: the lower expert id), weights renormalized over the k (sum clamped
//               to >= 2^-14), ids in descending probability as the reference's partial_sort
//   route_publish  the same top k plus the doorbell publish of a decode FFN, in one launch (Phase 2)
//   swiglu      silu(g) * u -> fp16 (the down projection's input)
//   shared_add  out = routed + y * sigmoid(gate)
//   count       counts[ids[i]] += 1 (routing profile for the expert hot set)
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace truss::ffn {

// logits [T][E] -> ids, wts [T][k]. E % 32 == 0, E <= 1024, k <= 32.
void route(const float * logits, int T, int E, int k, int * ids, float * wts, cudaStream_t stream);
// X3.2 S3: TensorFold tf_route_topk_warp port (route_tf.cu; fp32 weights, no shared slot). E <= 512, k <= 32.
void route_tf(const float * logits, int T, int E, int k, int * ids, float * wts, cudaStream_t stream);
// X3.2 S3b: TF tf_route_logits_wide tiling with tf32x3 f32-exact adaptation (route_logits_tf.cu).
// OUT [M][E] = X [M][D] . W [E][D]^T, row-major; requires D % 64 == 0.
void route_logits_tf32x3(const float * X, const float * W, float * OUT, int M, int D, int E, cudaStream_t stream);

// biased router (route_sigmoid.cu): s = score(logit); top k of s + bias (nullptr: none) choose, the chosen s weigh,
// / (sum + eps) when renorm, x scale. Sigmoid: LFM2-MoE / DeepSeek-V3; SqrtSoftplus: DeepSeek-V4 (eps 1e-20, x1.5).
enum class Score { Sigmoid, SqrtSoftplus };
void route_biased(const float * logits, const float * bias, int T, int E, int k, Score score, bool renorm, float eps,
                  float scale, int * ids, float * wts, cudaStream_t stream);
// route_biased with Score::Sigmoid, eps 1e-6 (LFM2-MoE)
void route_sigmoid(const float * logits, const float * bias, int T, int E, int k, bool renorm, float scale, int * ids,
                   float * wts, cudaStream_t stream);

// The lone-router fast path (route_sigmoid.cu): W [E][in] fp32 router x row x [in] plus the route_sigmoid tail in
// one launch (T == 1, in >= 2048 and a multiple of 128, same E / k gate as route_sigmoid). Logits, ids, wts are
// bit-identical to f32_gemv + route_sigmoid(true, 1). arrive is a zeroed device word, one per caller, reset by the
// kernel (route_publish's pattern); shared across same-stream launches by ordering.
void route_sigmoid_gemv(const float * W, int in, const float * bias, const float * x, int E, int k, float * logits,
                        int * ids, float * wts, unsigned * arrive, cudaStream_t stream);

// The publish of a doorbell decode FFN folded into its routing (runtime/doorbell.cuh's publish, three launches
// today): one kernel computes this layer's top-k into ids/wts (device) and the next layer's predicted top-k
// (pred_logits, null without the pre-gating hint), writes ids/weights/prediction to the mapped host buffers
// dst_ids/dst_wts/dst_pred, streams x [n_x] into dst_x, and rings the doorbell once every CTA has fenced. n_x = 0
// publishes no rows (no CPU tier reads them). arrive is a device word, zero before the first launch; the kernel
// resets it, so it counts one launch at a time. T <= 8 (cpu::MAX_ROWS).
// doorbell = arrive = nullptr: write and fence only, no ring - for a caller that ships the rows with the copy
// engine and rings behind that copy, so the compute stream never waits for the rows to cross the link.
void route_publish(const float * logits, const float * pred_logits, int T, int E, int k, int * ids, float * wts,
                   const float * x, int n_x, int * dst_ids, int * dst_pred, float * dst_wts, float * dst_x,
                   volatile int * doorbell, int seq, unsigned * arrive, int copy_ctas, cudaStream_t stream);

// The engine's choice of copy CTAs for n_x floats of FFN input (0: nothing to publish). One, measured: the link,
// not the CTA count, is the ceiling, and extra CTAs each pay a system fence.
int publish_ctas(int n_x);

// g, u [n] -> mid16 [n]; limit > 0: gate clamped to <= limit and up to [-limit, limit] first (DeepSeek-V4)
void swiglu(const float * g, const float * u, int n, half * mid16, cudaStream_t stream, float limit = 0.f);

// x [n] -> y16 [n] = (clamp tanh(max(x, 0) / clamp))^2, the squared ReLU with a soft ceiling (clamp > 0)
void relu_squared(const float * x, int64_t n, float clamp, half * y16, cudaStream_t stream);

// out [T][d] = routed + y * sigmoid(gate [T])
void shared_add(const float * routed, const float * y, const float * gate, int T, int d, float * out,
                cudaStream_t stream);

// out [T][d] = scale * routed (+ y when y != nullptr): an ungated shared expert, a routed scale (DeepSeek-V4 x1.5)
void scaled_add(const float * routed, float scale, const float * y, int T, int d, float * out, cudaStream_t stream);

// y [n] += x [n]
void add(float * y, const float * x, int n, cudaStream_t stream);

// counts [E] += how often each id appears in ids [n] (float: a profile of many tokens stays exact up to 2^24 per id)
void count(const int * ids, int n, float * counts, cudaStream_t stream);

}  // namespace truss::ffn

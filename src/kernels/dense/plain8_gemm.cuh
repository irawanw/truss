// X3.2 E4c.3 (12-10): plain8 trunk route (TensorFold plain8 prompt GEMM + rot producer, Apache-2.0 --
// attribution and the copied bodies are in plain8_gemm.cu). Weights: int8 codes (u8 = q + 128, centre 128)
// in kernel-order tiles [blk][h][128 rows][64 k], per-output-row fp16 scales; activations are rotated by
// the seeded-sign block Hadamard (sign bits uploaded by the loader) and quantized int8 per row (producer),
// or kept fp16-rotated for the decode gemv. y fp32 [rows][out] = W x.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace truss::dense {

struct Plain8Matrix {            // w [nblk][kt][128][64] u8 kernel-order tiles, srow fp16 [out]
    const uint8_t * w;
    const half * srow;
    int in, out;
};

// Producer: signs + unnormalized FWHT (block = largest pow2 <= 4096 dividing in) + per-row amax int8 quant.
// x fp16 [rows][in] -> xq int8 [rows][in], xamax [rows], xsum [rows] (int32 sums of the codes).
// isign: ceil(block/8) bytes of sign bits for this in (bit 1 = negate), or nullptr for all-plus signs.
void plain8_produce(const half * x, int rows, int in, const uint32_t * isign, int8_t * xq, float * xamax,
                    int * xsum, cudaStream_t stream);

// Rotated fp16 activations for decode (same signs/FWHT, unnormalized; the gemv folds 1/sqrt(block)).
void plain8_rot16(const half * x, int rows, int in, const uint32_t * isign, half * xrot, cudaStream_t stream);

// Prefill GEMM from produced codes: direct w3 or split-K w3 by TF's preSkSplits dispatch (tiles vs SMs).
void plain8_gemm(const Plain8Matrix & W, const int8_t * xq, const float * xamax, const int * xsum, int rows,
                 float * y, cudaStream_t stream);

// Decode gemv from rotated fp16 activations: y = srow * sum_k (code-128) * xrot[k] / sqrt(block).
void plain8_gemv(const Plain8Matrix & W, const half * xrot, int rows, float * y, cudaStream_t stream);

// X3.2 S4b.1: TF plain8 1-row decode body (t8_u1_body, NW=6) from int8-produced activations.
// rows == 1 only; same value as plain8_gemm at rows=1 (int64-exact pre-epilogue), epilogue fp32.
void plain8_gemv_u1(const Plain8Matrix & W, const int8_t * xq, const float * xamax, const int * xsum, float * y,
                    cudaStream_t stream);

// X3.2 S4b.2: fused plain8 hc_up GEMM (in=256, out=8192) + stream collapse (TF
// gpre_plain8_hc_up_mix_d2048_body port). res [rows][4][2048] fp32, rstd [rows][4], gamma [4][2048];
// mixed [rows][2048] fp32 and mixed16 fp16 (may be nullptr) as hc::collapse writes them.
void plain8_hc_up_mix(const Plain8Matrix & W, const int8_t * xq, const float * xamax, const int * xsum, int rows,
                      const float * res, const float * rstd, const float * gamma, float * mixed, half * mixed16,
                      cudaStream_t stream);

// X3.2 S4c: producer-fused preceding ops (bit-identical to standalone op + plain8_produce; see plain8_gemm.cu).
void plain8_silu_produce(const float * lo, float inv_hc, int rows, const uint32_t * isign, half * lo16, int8_t * xq,
                         float * xamax, int * xsum, cudaStream_t stream);
void plain8_swiglu_produce(const float * g, const float * u, int rows, const uint32_t * isign, half * mid16, int8_t * xq,
                           float * xamax, int * xsum, cudaStream_t stream);
void plain8_norm_produce(const float * core, const float * z, const float * gamma, float eps, int rows,
                         const uint32_t * isign, half * out16, int8_t * xq, float * xamax, int * xsum,
                         cudaStream_t stream);
void plain8_tohalf_produce(const float * yo, int rows, const uint32_t * isign, half * yo16, int8_t * xq, float * xamax,
                           int * xsum, cudaStream_t stream);

// X3.2 S4d: decode-row producer fusions (bit-identical vs hc::collapse / dsa combine + plain8_produce).
// collapse_produce: T==1, in==2048 (d), res [hc][d], rstd [hc], gamma/gate [hc][d]; writes mixed/mixed16
// exactly as hc::collapse, then the rot producer's codes for mixed16 into xq/xamax/xsum (one row).
void plain8_collapse_produce(const float * res, const float * rstd, const float * gamma, const float * gate, int hc,
                             int d, float * mixed, half * mixed16, const uint32_t * isign, int8_t * xq,
                             float * xamax, int * xsum, cudaStream_t stream);
// attn_combine_produce: T==1 dsa split combine (part [HKV][splits][floats], floats = G*D + 2G) + rot
// producer for in = H*D == 4096; out fp16 [H*D] exactly as dsa combine_kernel writes it.
void plain8_attn_combine_produce(const float * part, int splits, const float * gate, half * out, int H, int HKV,
                                 int D, int floats, const uint32_t * isign, int8_t * xq, float * xamax, int * xsum,
                                 cudaStream_t stream);

}  // namespace truss::dense

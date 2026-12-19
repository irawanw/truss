// INT8 GEMM for prompt rows on cards with int8 tensor cores (Ampere: int8 x int8 -> int32 runs at twice the fp16 rate).
// y[t][o] = sum_k W[o][k] x[t][k] with W's rows and x's rows quantized to int8 by their own scales (max |.| / 127);
// cuBLASLt multiplies, then the int32 result is scaled to fp32 in place.
// Ported from tqLLM (https://github.com/turbo-tan/tqllm, Copyright 2026 David Y. Tan, Apache-2.0; its NOTICE asks ports to
// keep this credit) src/core/int8_gemm.{cuh,cu}, release 3.5.0. Differences: fp32 output in the int32
// buffer, caller-owned buffers.
#pragma once
#include <cublasLt.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <tuple>

namespace truss::dense {

// out[r][c] = round(in[r][c] / scale[r]), scale[r] = max_c |in[r][c]| / 127 (1 for an all-zero row)
void int8_quant_rows(const half * in, int rows, int cols, int8_t * out, float * scale, cudaStream_t s);
// the same with column c of `in` multiplied by col[c] first
void int8_quant_rows_mul(const half * in, int rows, int cols, const float * col, int8_t * out, float * scale, cudaStream_t s);
void int8_colmax(const half * a, int rows, int cols, float * out, cudaStream_t s);   // accumulates into out[cols]
// A few activation channels are far larger than the rest and would set every row's int8 step. LLM.int8() (Dettmers et al.
// 2022): those channels leave the int8 input (keep[c] = 0, else 1) and are multiplied in fp32, with the int8 weights.
constexpr int INT8_OUTLIERS = 32;   // channels int8_scale adds itself; more go through an fp16 GEMM (blocks/linear.cu)
// idx[max_k] = up to max_k channels of largest ax = int8_colmax of x, ascending, then -1
void int8_outliers(const float * ax, int cols, int max_k, int * idx, float * keep, cudaStream_t s);
// out[r][k] = in[r][idx[k]], 0 where idx is -1; with a scale, * scale[r]
void int8_gather(const half * in, int rows, int cols, const int * idx, int nk, float * out, cudaStream_t s);
void int8_gather(const half * in, int rows, int cols, const int * idx, int nk, half * out, cudaStream_t s);
void int8_gather(const int8_t * in, int rows, int cols, const int * idx, int nk, int8_t * out, cudaStream_t s);
void int8_gather(const int8_t * in, int rows, int cols, const int * idx, int nk, const float * scale, half * out, cudaStream_t s);
// y[t][o] as int32 becomes fp32: y * sx[t] * sw[o]
void int8_scale(int32_t * y, int tok, int out, const float * sw, const float * sx, cudaStream_t s);
// the same with INT8_OUTLIERS channels: (y * sx[t] + sum_k wo[o][k] xo[t][k]) * sw[o]
void int8_scale(int32_t * y, int tok, int out, const float * sw, const float * sx, const int8_t * wo, const float * xo,
                cudaStream_t s);

class Int8Gemm {
public:
    Int8Gemm();
    ~Int8Gemm();
    Int8Gemm(const Int8Gemm &) = delete;
    Int8Gemm & operator=(const Int8Gemm &) = delete;
    // y int32 [tok][ldo] (unscaled; the first `rows` of each row) = w8 [rows][k] . x8 [tok][k]; k, ldo multiples of 4.
    // The first call of a shape times cuBLASLt's candidates (it synchronizes) and keeps the fastest.
    void matmul(const int8_t * w8, int rows, int k, const int8_t * x8, int tok, int32_t * y, int ldo, cudaStream_t s);

private:
    cublasLtHandle_t lt_ = nullptr;
    void * ws_ = nullptr;
    size_t ws_bytes_ = (size_t) 32 << 20;
    std::map<std::tuple<int, int, int, int>, cublasLtMatmulAlgo_t> algos_;
};

}  // namespace truss::dense

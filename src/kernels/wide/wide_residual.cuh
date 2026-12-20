// The wide residual: every row keeps STREAMS parallel residual rows of width d, mixed by scalars per sub-block.
//   init   every stream = the embedding row
//   read   x = sum_s read[s] stream[s], then RMSNorm: y = w x / sqrt(mean(x^2) + eps)
//   write  stream[s] = keep[s] stream[s] + write[s] u
// A sub-block's factors are one device table [3][STREAMS]: read, keep, write. step() is one launch for the write of one
// sub-block's output and the reads that follow it, so the streams cross the memory bus once.
// Port of tqLLM's hc_read_rmsnorm / hc_write_inplace kernels (Apache-2.0, THIRD_PARTY_NOTICES.md).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace truss::wide {

constexpr int STREAMS = 3;

struct Write {                        // off when u is nullptr
    const float * u = nullptr;        // [T][d]
    const float * factors = nullptr;  // [3][STREAMS]
};
struct Read {                         // off when both outputs are nullptr
    const float * factors = nullptr;  // [STREAMS] (the first row of a factor table)
    const float * norm = nullptr;     // [d]
    float * y32 = nullptr;            // [T][d]
    half * y16 = nullptr;             // [T][d]
};

// emb [T][d] -> st [T][STREAMS][d]
void init(const float * emb, int T, int d, float * st, cudaStream_t stream);
// st updated in place by w, then read by a and b. d % 4 == 0, d <= 8192. A row's result does not depend on T.
void step(float * st, int T, int d, const Write & w, const Read & a, const Read & b, float eps, cudaStream_t stream);

}  // namespace truss::wide

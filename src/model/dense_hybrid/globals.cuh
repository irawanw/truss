#pragma once
// The two global tables of a dense_hybrid model - the token embedding and the output head - in the engine's own
// Q8Matrix storage (see kernels/dense/q8_gemm.cuh). The blocks::Linear upload path only knows three kinds of tensor:
// a trellis-coded group, a Q8_0 matrix, and an fp32/fp16 vector; a family file whose embedding and head are stored
// as another quant (PAW-27B-X3.1: Q4_K and Q5_K) therefore cannot go through it. Decoding those blocks to the Q8
// codes the GEMMs already read keeps both tables on the card at ~1.06 B per weight and reuses q8_rows / the
// W8A16 head GEMV unchanged - the same calls qwen4exp makes for its Q8_0 globals.
//
// Cost: one extra rounding, the per-32 fp16 scale of the Q8 code instead of the source quant's own scale. The
// source is 4.5 and 5.5 bits per weight, the target 8.5, so the table's own information is kept; it is not the
// same bits the reference engine multiplies with, which is worth remembering when comparing greedy tokens.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "formats/gguf.h"

namespace truss::dense_hybrid {

// Decoded tables live in their own device allocations (not the arena): StageModel frees them.
struct Q8Table {
    const int8_t * q = nullptr;        // [out][in]
    const half * d = nullptr;          // [out][in / 32]
    int in = 0, out = 0;
    void clear();                      // cudaFree both, reset to empty
};

// t is a [in, out] quantized matrix of a type this decoder knows (Q4_K, Q5_K; anything else throws naming it).
// One pass: the file's blocks to the device, decode, quantize to Q8 codes. Synchronous (it runs once, at load).
Q8Table build_q8_table(const gguf::Tensor * t, cudaStream_t s);

// A per-layer matrix in a form blocks::Linear cannot upload as it stands - PAW-27B-X3.1 stores ssm_alpha and
// ssm_beta as fp32 matrices, and Linear takes a dense matrix as either a trellis group or a Q8_0 tensor. bind()
// hands the blocks this instead: the same weights as Q8_0 in the engine's own layout (one 34-byte
// {fp16 scale, 32 int8 codes} block per 32 weights, what dense::q8_repack reads), behind a Tensor the blocks'
// add_tensors() adds to Linear unchanged. So an fp32 matrix in a family file costs one requantization, nothing else.
//
// The buffer is mmap'd rather than malloc'd: Linear::upload() calls release_tensor() on every tensor it copies,
// which madvises MADV_DONTNEED over the page range around its data - a no-op on the file mappings it was written
// for, and destructive on heap pages it happens to share with live allocations. A whole-page mapping is only ever
// this buffer's own memory.
class Q8HostTensor {
public:
    Q8HostTensor() = default;
    Q8HostTensor(const Q8HostTensor &) = delete;
    Q8HostTensor & operator=(const Q8HostTensor &) = delete;
    ~Q8HostTensor();
    void build(const gguf::Tensor * src);   // F32 or F16, [in, out] with in % 32 == 0; anything else throws
    const gguf::Tensor * tensor() const { return &t_; }

private:
    gguf::Tensor t_;
    void * buf_ = nullptr;
    size_t bytes_ = 0;
};

}  // namespace truss::dense_hybrid

// The output head of a dense family: x16 [n][O.in] -> logits [n][O.out] over a Q8_0 matrix. Up to `decode_rows` rows go
// through the fused gemv (the int8 matrix is read once); more rows multiply fp16 tiles of the matrix through cuBLAS.
#pragma once
#include "engine/gpu.h"
#include "kernels/dense/q8_gemm.cuh"
#include "core/scratch.h"

#include <algorithm>

namespace truss::blocks {

constexpr int Q8_HEAD_TILE = 4096;   // output rows per tile

// w16: [Q8_HEAD_TILE][O.in] for the dequantized tile. Takes n * Q8_HEAD_TILE floats of the stage's scratch.
inline void q8_head(engine::Gpu & g, const dense::Q8Matrix & O, const half * x16, int n, int decode_rows, float * logits,
                    half * w16)
{
    if (n <= decode_rows) {
        dense::q8_gemv_a16(O, x16, n, logits, g.s);
        return;
    }
    const size_t m = g.sc->mark();
    float * part = g.sc->alloc((size_t) n * Q8_HEAD_TILE);
    for (int v0 = 0; v0 < O.out; v0 += Q8_HEAD_TILE) {
        const int nv = std::min(Q8_HEAD_TILE, O.out - v0);
        const dense::Q8Matrix sub{ O.q + (size_t) v0 * O.in, O.d + (size_t) v0 * (O.in / 32), O.in, nv };
        dense::q8_gemm_a16(sub, x16, n, part, w16, g.blas, g.s);
        TRUSS_CUDA(cudaMemcpy2DAsync(logits + v0, (size_t) O.out * 4, part, (size_t) nv * 4, (size_t) nv * 4, n,
                                     cudaMemcpyDeviceToDevice, g.s));
    }
    g.sc->release(m);
}

}  // namespace truss::blocks

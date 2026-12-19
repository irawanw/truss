#include "kernels/head/softcap.cuh"

#include "core/cuda_check.h"

namespace truss::head {

namespace {
__global__ void softcap_kernel(float * __restrict__ x, size_t n, float in, float cap)
{
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        x[i] = cap * tanhf(x[i] * in);
}
}  // namespace

void softcap(float * x, size_t n, float mult, float cap, cudaStream_t stream)
{
    if (!n) return;
    const size_t ctas = (n + 255) / 256;
    softcap_kernel<<<(unsigned) (ctas < 2048 ? ctas : 2048), 256, 0, stream>>>(x, n, mult / cap, cap);
    TRUSS_CUDA(cudaGetLastError());
}

}  // namespace truss::head

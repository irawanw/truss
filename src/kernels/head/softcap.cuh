// Scaled tanh softcap of a logit buffer, in place: x = cap * tanh(x * mult / cap) (Gemma / Muse Glimmer heads).
#pragma once
#include <cuda_runtime.h>

#include <cstddef>

namespace truss::head {

void softcap(float * x, size_t n, float mult, float cap, cudaStream_t stream);

}  // namespace truss::head

// One shape pair per served Qwen4 model. The family is a template on this pair (model.h), so a second
// geometry is a new pair plus its explicit instantiation, not a second copy of the family.
#pragma once
#include "kernels/dsa/dsa_prefill.cuh"
#include "kernels/moe/moe_weights.cuh"

namespace truss::qwen4exp {

template <class D, class M> struct Shapes {
    using DsaShape = D;
    using MoeShape = M;
};

using FlashNextShapes = Shapes<dsa::FlashNext, moe::FlashNext>;   // Qwen3.8-Flash-Next (served: 24 heads, top-10)
using Q4LiteShapes = Shapes<dsa::Q4Lite, moe::Q4Lite>;             // Qwen4-35B-A3B (16 heads, top-8, 2048/512)

}  // namespace truss::qwen4exp

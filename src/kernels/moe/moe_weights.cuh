// Routed-expert weights and model shapes, shared by the MoE ops (moe_window: verify windows; moe_prefill: prompt
// chunks).
#pragma once
#include <cuda_fp16.h>
#include <cstdint>

namespace truss::moe {

// Routed-expert shape of a model. A new model is a new struct plus explicit instantiations in the ops' .cu files.
// GATED: out = down(silu(gate(x)) * up(x)), three matrices; SWIGLU_LIMIT > 0 clamps the gate from above and the up
// branch on both sides first. Not GATED: out = down(f(up(x))), two matrices (Weights::proj[0] = up, [1] unused,
// [2] = down), f(v) = (c tanh(max(v, 0) / c))^2 with c = RELU_CLAMP.
struct FlashNext {                         // Qwen3.8 Flash-Next: 512 experts, top-10
    static constexpr int D_MODEL = 2560, D_FF = 640, TOPK = 10;
    static constexpr const char * NAME = "FlashNext";
    static constexpr bool GATED = true;
    static constexpr float SWIGLU_LIMIT = 0.0f;
};
struct Lfm2 {                              // LFM2.5-24B-A2B: 64 experts, top-4
    static constexpr int D_MODEL = 2048, D_FF = 1536, TOPK = 4;
    static constexpr const char * NAME = "Lfm2";
    static constexpr bool GATED = true;
    static constexpr float SWIGLU_LIMIT = 0.0f;
};

struct Q4Lite {                            // Qwen4-35B-A3B: 256 experts, top-8
    static constexpr int D_MODEL = 2048, D_FF = 512, TOPK = 8;
    static constexpr const char * NAME = "Q4Lite";
    static constexpr bool GATED = true;
    static constexpr float SWIGLU_LIMIT = 0.0f;   // config has no swiglu_limit
};
struct DsV41 {                             // DeepSeek-V4.1-Flash-1017: 384 experts (256 kept by the pack), top-6
    static constexpr int D_MODEL = 5120, D_FF = 2304, TOPK = 6;
    static constexpr const char * NAME = "DsV41";
    static constexpr bool GATED = true;
    static constexpr float SWIGLU_LIMIT = 10.0f;   // config swiglu_limit (routed and shared experts)
};
struct DSpark {                            // DeepSeek-V4.1-Flash DSpark drafter: 128 experts, top-3
    static constexpr int D_MODEL = 5120, D_FF = 2304, TOPK = 3;
    static constexpr const char * NAME = "DSpark";
    static constexpr bool GATED = true;
    static constexpr float SWIGLU_LIMIT = 10.0f;   // config swiglu_limit (routed and shared experts)
};

struct Latent768 {                         // NemoChonk Nano: 512 experts, top-10, on a 768-wide latent of the residual
    static constexpr int D_MODEL = 768, D_FF = 4096, TOPK = 10;
    static constexpr const char * NAME = "Latent768";
    static constexpr bool GATED = false;
    static constexpr float SWIGLU_LIMIT = 0.0f, RELU_CLAMP = 16.0f;
};

// matrices between the input and the hidden row: gate and up, or up alone
template <class Shape> inline constexpr int IN_PROJS = Shape::GATED ? 2 : 1;

#ifdef __CUDACC__
// silu(g) * u with the shape's SwiGLU clamp (none at SWIGLU_LIMIT 0; folded away at compile time), as both MoE ops
// compute their mid
template <class Shape> __device__ __forceinline__ float swiglu(float g, float u)
{
    constexpr float L = Shape::SWIGLU_LIMIT;
    if constexpr (L > 0.0f) {
        g = fminf(g, L);
        u = fminf(fmaxf(u, -L), L);
    }
    return g / (1.0f + __expf(-g)) * u;
}
// the ungated shapes' hidden activation
template <class Shape> __device__ __forceinline__ float clamped_relu_sq(float v)
{
    const float r = Shape::RELU_CLAMP * tanhf(fmaxf(v, 0.0f) * (1.0f / Shape::RELU_CLAMP));
    return r * r;
}
#endif

struct ProjView {                          // one projection (gate, up or down) of all experts of a layer
    const uint16_t * trellis;              // base of the tiles
    const int32_t * meta;                  // [n_expert][2] = (K, offset): expert e at trellis + (offset << shift) words
    const half * suh;                      // [n_expert][in]
    const half * svh;                      // [n_expert][out]
    int shift = 0;                         // 0: GGUF word offsets; runtime::ExpertStore uses 4 (32-byte units, so an
                                           // int32 offset reaches +-64 GiB of the base)
};

struct Weights {
    ProjView proj[3];                      // gate, up, down; ungated shapes: up, -, down
    int n_expert;
};

}  // namespace truss::moe

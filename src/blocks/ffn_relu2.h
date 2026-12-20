// Dense two-matrix FFN: out = down(f(up x)), f the squared ReLU with a soft ceiling (ffn::relu_squared). Stateless.
#pragma once
#include "blocks/linear.h"
#include "kernels/ffn/ffn_ops.cuh"

namespace truss::blocks {

struct Relu2FfnWeights {
    T up = nullptr, down = nullptr;
};

class Relu2Ffn {
public:
    Relu2Ffn(Linear & lin, const Relu2FfnWeights & w, int d_ff, float clamp) : lin_(lin), w_(w), f_(d_ff), clamp_(clamp) {}
    static void add_tensors(Linear & lin, const Relu2FfnWeights & w) { lin.add(w.up), lin.add(w.down); }
    static size_t scratch_per_row(int f) { return (size_t) f * 6; }
    void forward(engine::Gpu & g, const half * in16, int T, float * out) const   // in16 normed
    {
        Scratch & sc = *g.sc;
        const size_t m = sc.mark(), n = (size_t) T * f_;
        float * up = sc.alloc(n);
        half * mid = sc.alloc<half>(n);
        lin_.lin(w_.up, in16, T, up);
        ffn::relu_squared(up, n, clamp_, mid, g.s);
        lin_.lin(w_.down, mid, T, out);
        sc.release(m);
    }

private:
    Linear & lin_;
    const Relu2FfnWeights w_;
    const int f_;
    const float clamp_;
};

}  // namespace truss::blocks

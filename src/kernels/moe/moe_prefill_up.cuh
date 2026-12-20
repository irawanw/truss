// moe_prefill.cu's first GEMM for ungated experts (Shape::GATED false); included there, after down_kernel, inside its
// unnamed namespace (it uses that file's staging, GEMM and item helpers).
//   up   item (expert, 64-row block, 256 D_FF columns): A_d = H128(f(H128(A_u . W_up) * svh_up) * suh_down)
// The block layout is down_kernel's (4 column quarters of one matrix); the epilogue is gate_up_kernel's with
// f = clamped_relu_sq in place of the SwiGLU.

template <class Shape>
__global__ __launch_bounds__(THREADS) void up_kernel(Weights W, const half * __restrict__ A_u,
                                                     const int * __restrict__ e_off, const int * __restrict__ rb_off,
                                                     half * __restrict__ A_d)
{
    constexpr int D = Shape::D_MODEL, F = Shape::D_FF, BN = 4 * WNT * 16, CB = F / BN, CS = BN + 4;
    static_assert(D % KC == 0 && F % BN == 0 && BN % 128 == 0, "k chunks; Hadamard blocks");
    constexpr int STAGE = BM * AS;
    constexpr int SMEM_A = 2 * STAGE * 2, SMEM_C = 32 * CS * 4;
    __shared__ __align__(16) char smem[SMEM_A > SMEM_C ? SMEM_A : SMEM_C];
    half * As = (half *) smem;     // [buffer][64 rows][AS]
    float * Cs = (float *) smem;   // epilogue: [32 rows][CS]

    ItemRows it;
    const int cb = blockIdx.x % CB;
    if (!item_rows(blockIdx.x / CB, W.n_expert, e_off, rb_off, it)) return;
    const int wid = threadIdx.x / 32, lane = threadIdx.x % 32;
    const ProjView & P = W.proj[0];
    const int K = P.meta[2 * it.e];
    const uint32_t * B32 = (const uint32_t *) (P.trellis + ((int64_t) P.meta[2 * it.e + 1] << P.shift));
    const int n_rg = (it.rows + 7) / 8;

    const half * src = A_u + (size_t) it.pair0 * D;
    float acc[WNT][RG][4] = {};
    constexpr int NK = D / KC;
    stage_async(As, src, D, it.rows);
    for (int kc = 0; kc < NK; ++kc) {
        if (kc + 1 < NK) {
            stage_async(As + ((kc + 1) & 1) * STAGE, src + (kc + 1) * KC, D, it.rows);
            stage_wait<1>();
        } else {
            stage_wait<0>();
        }
        __syncthreads();
        mma_chunk_k(K, As + (kc & 1) * STAGE, n_rg, B32, kc, cb * (BN / 16) + wid * WNT, F / 16, acc);
        __syncthreads();
    }

    for (int rh = 0; rh < 2; ++rh) {
        store_acc(acc, rh, Cs, CS, wid * WNT * 16);
        __syncthreads();
        for (int task = wid; task < 32 * (BN / 128); task += WARPS) {
            const int r = task / (BN / 128), hb = task % (BN / 128), row = rh * 32 + r;
            if (row >= it.rows) continue;
            const int c = hb * 128 + lane * 4, col = cb * BN + c;
            float4 v = *(const float4 *) (Cs + r * CS + c);
            had4x32(v.x, v.y, v.z, v.w, lane);
            const float4 f = h4_to_f4(*(const uint2 *) (P.svh + (size_t) it.e * F + col));
            const uint2 sd = *(const uint2 *) (W.proj[2].suh + (size_t) it.e * F + col);
            const half2 p01 = __hmul2(__floats2half2_rn(clamped_relu_sq<Shape>(v.x * f.x), clamped_relu_sq<Shape>(v.y * f.y)),
                                      *(const half2 *) &sd.x);
            const half2 p23 = __hmul2(__floats2half2_rn(clamped_relu_sq<Shape>(v.z * f.z), clamped_relu_sq<Shape>(v.w * f.w)),
                                      *(const half2 *) &sd.y);
            float h0 = __low2float(p01), h1 = __high2float(p01), h2 = __low2float(p23), h3 = __high2float(p23);
            had4x32(h0, h1, h2, h3, lane);
            half2 * o = (half2 *) (A_d + (size_t) (it.pair0 + row) * F + col);
            o[0] = __floats2half2_rn(h0, h1);
            o[1] = __floats2half2_rn(h2, h3);
        }
        __syncthreads();
    }
}

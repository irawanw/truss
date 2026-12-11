// X3.2 S3b: TensorFold tf_route_logits_wide tiling (router_mma.cuh logits<8,2,64,8,true>,
// zig/kernels/cuda/route_rows.cu:60-64 + route_rows.zig launcher) with an f32-exact tf32x3
// adaptation (Apache-2.0):
//  - inputs/output fp32 (TF: bf16 X/W, fp32 OUT): X [M][D], W [E][D], OUT [M][E] row-major.
//  - TF bf16 MMA (m16n8k16) replaced by tf32x3: each fp32 operand split into tf32 hi + tf32 lo
//    (cvt.rna.tf32.f32; lo = x - hi), 3 MMAs per m16n8k8 tf32 tile (hi*hi + hi*lo + lo*hi,
//    lo*lo dropped ~2^-22 relative), f32 accumulate, K-ascending order like TF.
//  - block tile 64 rows x 64 experts (TF: 128x64 bf16): fp32 smem tiles are 2x bytes, so XR halves
//    to fit the sm86 99 KiB cap (2 stages x 128 rows x 72 floats x 4 B = 72 KiB). Warps: 2 row
//    halves (RT=2 m16 tiles) x 4 expert quarters (ET=2 n8 tiles), acc[2][2] per warp.
//  - frag loads are direct smem scalar loads in the probed m16n8k8 tf32 layout (TF uses ldmatrix
//    on bf16 data; verified by one-hot probe 2026-12-11: A a0=(g,t) a1=(g+8,t) a2=(g,t+4)
//    a3=(g+8,t+4); B b0=(k=t,n=g) b1=(k=t+4,n=g); C c0=(g,2t) c1=(g,2t+1) c2=(g+8,2t) c3=(g+8,2t+1)).
//  - requires D % 64 == 0 (KC divides D; engine router D=2048). EFAST block order kept (x = expert
//    block of 64, y = row block of 64). Rows past M zero-filled once (TF pattern); expert rows past
//    E are cp.async-skipped and never stored.
#include "ffn_ops.cuh"

#include "core/cuda_check.h"

#include <cstdint>

namespace truss::ffn {
namespace {

constexpr int RL_XR = 64, RL_EB = 64, RL_KC = 64, RL_STAGES = 2;
constexpr int RL_LD = RL_KC + 8, RL_ROWS = RL_XR + RL_EB;
constexpr int RL_SMEM = RL_STAGES * RL_ROWS * RL_LD * 4;
static_assert(RL_SMEM <= 99 * 1024, "route_logits_tf smem must fit the sm86 opt-in cap");

__device__ __forceinline__ unsigned tf32_hi(float v, float & lo)
{
    // S3b variant: truncate-split hi via AND mask (1 LOP instead of cvt.rna), lo = RN tf32 of the
    // exact fp32 residual. (Measured against the cvt.rna hi version; see PINGPONG S3b.)
    const unsigned h = __float_as_uint(v) & 0xffffe000u;
    const float hf = __uint_as_float(h);
    unsigned l;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(l) : "f"(v - hf));
    lo = __uint_as_float(l);
    return h;
}

__device__ __forceinline__ void mma_tf32x3(float (&c)[4], const unsigned (&a)[4], const float (&alo)[4],
                                           const unsigned (&b)[2], const float (&blo)[2])
{
    const unsigned alo_b[4] = { __float_as_uint(alo[0]), __float_as_uint(alo[1]), __float_as_uint(alo[2]),
                                __float_as_uint(alo[3]) };
    const unsigned blo_b[2] = { __float_as_uint(blo[0]), __float_as_uint(blo[1]) };
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(blo_b[0]), "r"(blo_b[1]));
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(alo_b[0]), "r"(alo_b[1]), "r"(alo_b[2]), "r"(alo_b[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void cp16z_f32(void * sd, const void * sg, bool read)
{
    const unsigned d = (unsigned) __cvta_generic_to_shared(sd);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(d), "l"(sg), "r"(read ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }

__global__ void __launch_bounds__(256) route_logits_wide_tf32x3(const float * __restrict__ X,
                                                                const float * __restrict__ W,
                                                                float * __restrict__ OUT, int M, int D, int E)
{
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto tile = reinterpret_cast<float (*)[RL_ROWS][RL_LD]>(smem_raw);  // [STAGES][XR rows; EB expert rows]
    const int m0 = blockIdx.y * RL_XR, e0 = blockIdx.x * RL_EB;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wm = warp >> 2, we = warp & 3;  // 2 row halves x 4 expert quarters
    const int stages = D / RL_KC;
    const int xr = min(RL_XR, M - m0);
    // input rows past M stay zero in every stage (TF pattern)
    for (int v = tid; v < RL_STAGES * (RL_XR - xr) * (RL_KC / 4); v += 256) {
        const int per = (RL_XR - xr) * (RL_KC / 4);
        *reinterpret_cast<float4 *>(&tile[v / per][xr + (v % per) / (RL_KC / 4)][4 * (v % (RL_KC / 4))]) =
            make_float4(0.f, 0.f, 0.f, 0.f);
    }
    auto stage = [&](int st) {
        const int k0 = st * RL_KC, buf = st % RL_STAGES;
        for (int v = tid; v < (xr + RL_EB) * (RL_KC / 4); v += 256) {
            const int i = v / (RL_KC / 4), k = k0 + 4 * (v % (RL_KC / 4));
            const bool x_row = i < xr;
            const int row = x_row ? i : RL_XR + i - xr;
            const int r = x_row ? m0 + i : e0 + i - xr;
            const bool read = x_row || r < E;
            const float * src = (x_row ? X + (size_t) (read ? r : 0) * D : W + (size_t) (read ? r : 0) * D) + k;
            cp16z_f32(&tile[buf][row][4 * (v % (RL_KC / 4))], src, read);
        }
    };
    float acc[2][2][4] = {};
    for (int st = 0; st < RL_STAGES - 1; ++st) {
        if (st < stages) stage(st);
        cp_commit();
    }
    for (int st = 0; st < stages; ++st) {
        if (st + RL_STAGES - 1 < stages) stage(st + RL_STAGES - 1);
        cp_commit();
        cp_wait<RL_STAGES - 1>();
        __syncthreads();
        const int buf = st % RL_STAGES;
        if (stages > 0) {
            #pragma unroll
            for (int kk = 0; kk < RL_KC / 8; ++kk) {
                unsigned ahi[2][4], bhi[2][2];
                float alo[2][4], blo[2][2];
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int rb = wm * 32 + i * 16;
                    const float v0 = tile[buf][rb + g][kk * 8 + t];
                    const float v1 = tile[buf][rb + g + 8][kk * 8 + t];
                    const float v2 = tile[buf][rb + g][kk * 8 + 4 + t];
                    const float v3 = tile[buf][rb + g + 8][kk * 8 + 4 + t];
                    ahi[i][0] = tf32_hi(v0, alo[i][0]);
                    ahi[i][1] = tf32_hi(v1, alo[i][1]);
                    ahi[i][2] = tf32_hi(v2, alo[i][2]);
                    ahi[i][3] = tf32_hi(v3, alo[i][3]);
                }
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int eb = RL_XR + we * 16 + j * 8;
                    const float v0 = tile[buf][eb + g][kk * 8 + t];
                    const float v1 = tile[buf][eb + g][kk * 8 + 4 + t];
                    bhi[j][0] = tf32_hi(v0, blo[j][0]);
                    bhi[j][1] = tf32_hi(v1, blo[j][1]);
                }
                #pragma unroll
                for (int i = 0; i < 2; ++i)
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) mma_tf32x3(acc[i][j], ahi[i], alo[i], bhi[j], blo[j]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = m0 + wm * 32 + i * 16 + g + 8 * h;
                const int e = e0 + we * 16 + j * 8 + 2 * t;
                if (r >= M) continue;
                if (e < E) OUT[(size_t) r * E + e] = acc[i][j][2 * h];
                if (e + 1 < E) OUT[(size_t) r * E + e + 1] = acc[i][j][2 * h + 1];
            }
}

}  // namespace

void route_logits_tf32x3(const float * X, const float * W, float * OUT, int M, int D, int E, cudaStream_t s)
{
    if (M <= 0 || E <= 0) return;
    static const bool init = [] {
        TRUSS_CUDA(cudaFuncSetAttribute(route_logits_wide_tf32x3, cudaFuncAttributeMaxDynamicSharedMemorySize, RL_SMEM));
        return true;
    }();
    (void) init;
    const dim3 grid((E + RL_EB - 1) / RL_EB, (M + RL_XR - 1) / RL_XR);
    route_logits_wide_tf32x3<<<grid, 256, RL_SMEM, s>>>(X, W, OUT, M, D, E);
}

}  // namespace truss::ffn

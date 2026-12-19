// X3.2 S4b.1 (12-11): TensorFold plain8 1-row decode body ported for measurement.
// Body: tf_fitq::t8_u1_body (zig/kernels/cuda/fitq_t8_u1.cuh:9-132) + helpers from fitq_gemv.cuh /
// fitq_common.cuh (mma_u8, ldg_stream16, ldg_b16, red_add, arrive_acq_rel, epi_z, REG), Apache-2.0.
// Adaptations for bench/engine integration:
//  - single segment (TF batches segments in one launch via SegTab; bench launches one matrix per kernel,
//    grid = 128-row blocks x k-splits units, no unit loop over a segment table).
//  - epilogue stores fp32 (TF epi_store_sb stores bf16; our y is fp32) - values identical, store widened.
//  - bo=1 (no output rotation): fwht_out/epi_signs are identity/zero and dropped.
//  - PDL calls dropped (sm_86 no-ops in TF anyway).
//  - activations are int8 from dense::plain8_produce (same producer math as TF rot); centre 128, gfac as in GEMM.
// usage: plain8_dec_bench [iters]
#include "core/cuda_check.h"
#include "kernels/dense/plain8_gemm.cuh"
#include "kernels/dense/q8_gemm.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace truss;

namespace {

__device__ __forceinline__ float fmul_(float a, float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ float fsub_(float a, float b) { return __fsub_rn(a, b); }
__device__ __forceinline__ float i2f_(int a) { return __int2float_rn(a); }
__device__ __forceinline__ float h2f_bits_(uint16_t h)
{
    const uint32_t s = uint32_t(h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
    if (e == 0) {
        if (m == 0) return __uint_as_float(s);
        const float v = float(m) * (1.0f / 16777216.0f);
        return s ? -v : v;
    }
    if (e == 31) return __uint_as_float(s | 0x7F800000u | (m << 13));
    return __uint_as_float(s | ((e + 112) << 23) | (m << 13));
}
__device__ __forceinline__ void mma_u8_(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint4 ldg_stream16_(const void * p)
{
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ uint4 ldg_b16_(const void * p)
{
    uint4 r;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ void red_add_(int * p, int v)
{
    asm volatile("red.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ unsigned arrive_acq_rel_(unsigned * p, unsigned v)
{
    unsigned old;
    asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}
__device__ __forceinline__ int4 ld_cg4_(const int * p)
{
    int4 r;
    asm volatile("ld.global.cg.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory");
    return r;
}
__device__ __forceinline__ void st_cg4_(int * p, int4 v)
{
    asm volatile("st.global.cg.v4.s32 [%0], {%1,%2,%3,%4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ constexpr int REG_(int j, int f, int i) { return (2 * j + (i & 1)) * 4 + 2 * f + (i >> 1); }
__device__ __forceinline__ float epi_z_(int acc, float cx, float mg, uint16_t srow)
{
    return fmul_(fsub_(i2f_(acc), cx), fmul_(mg, h2f_bits_(srow)));
}

// t8_u1_body (fitq_t8_u1.cuh), single segment, one token row. Grid = nblk*nks units of 192 threads (NW=6).
__global__ void __launch_bounds__(192, 2) dec_plain8_u1_kernel(const uint4 * wtiles, const int8_t * xq,
                                                               const float * xamax, const int * xsum,
                                                               const half * srow, float * y, int * accbuf,
                                                               unsigned * cntbuf, int kt, int nblk, int nks, int kts,
                                                               float gfac)
{
    constexpr int NW = 6, FJ = 8;
    __shared__ int sm[NW][128];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int u = blockIdx.x;
    const int blk = u / nks, split = u - blk * nks;
    const int k_start = split * kts, kt1 = min(kt, k_start + kts), kt0 = k_start + w;
    if (k_start >= kt) return;

    int acc[FJ][4];
#pragma unroll
    for (int j = 0; j < FJ; ++j)
#pragma unroll
        for (int r = 0; r < 4; ++r) acc[j][r] = 0;

    const uint4 * wp = wtiles + size_t(blk) * kt * 512 + lane;
    auto load_h = [&](int kt_, int half, uint32_t (&wh)[32]) {
        const uint4 * p = wp + (size_t(kt_) * 16 + half * 8) * 32;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const uint4 v = ldg_stream16_(p + c * 32);
            wh[4 * c] = v.x;
            wh[4 * c + 1] = v.y;
            wh[4 * c + 2] = v.z;
            wh[4 * c + 3] = v.w;
        }
    };
    uint32_t wh[2][32];
    uint4 bq[2];
    if (kt0 < kt1) load_h(kt0, 0, wh[0]);
    const int8_t * xp = xq + 16 * t;
    auto load_x = [&](int kt_) -> uint4 { return (g == 0) ? ldg_b16_(xp + kt_ * 64) : make_uint4(0u, 0u, 0u, 0u); };
    auto comp_h = [&](int j0, const uint32_t (&wh)[32], uint4 b) {
#pragma unroll
        for (int f = 0; f < 2; ++f)
#pragma unroll
            for (int dj = 0; dj < 4; ++dj) {
                uint32_t a[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) a[i] = wh[REG_(dj, f, i)];
                mma_u8_(acc[j0 + dj], a, f ? b.z : b.x, f ? b.w : b.y);
            }
    };

    if (kt0 < kt1) {
        bq[0] = load_x(kt0);
#pragma unroll 1
        for (int kt_ = kt0; kt_ < kt1; kt_ += NW) {
            load_h(kt_, 1, wh[1]);
            comp_h(0, wh[0], bq[0]);
            const int kn = kt_ + NW;
            if (kn < kt1) {
                load_h(kn, 0, wh[0]);
                bq[1] = load_x(kn);
            }
            comp_h(4, wh[1], bq[0]);
            if (kn < kt1) bq[0] = bq[1];
        }
    }
    if (t == 0) {
#pragma unroll
        for (int q = 0; q < 4; ++q)
            *reinterpret_cast<int4 *>(sm[w] + 16 * g + 4 * q) =
                make_int4(acc[2 * q][0], acc[2 * q][2], acc[2 * q + 1][0], acc[2 * q + 1][2]);
    }
    __syncthreads();

    if (w == 0) {
        int4 v = *reinterpret_cast<const int4 *>(sm[0] + 4 * lane);
#pragma unroll
        for (int k = 1; k < NW; ++k) {
            const int4 q = *reinterpret_cast<const int4 *>(sm[k] + 4 * lane);
            v.x += q.x;
            v.y += q.y;
            v.z += q.z;
            v.w += q.w;
        }
        const int row0 = blk * 128 + 4 * lane;
        const float cx = fmul_(128.0f, i2f_(xsum[0])), mg = fmul_(xamax[0], gfac);
        auto store4 = [&](int4 tot) {
            const uint2 sv = *reinterpret_cast<const uint2 *>(srow + row0);
            *reinterpret_cast<float4 *>(y + row0) =
                make_float4(epi_z_(tot.x, cx, mg, uint16_t(sv.x)), epi_z_(tot.y, cx, mg, uint16_t(sv.x >> 16)),
                            epi_z_(tot.z, cx, mg, uint16_t(sv.y)), epi_z_(tot.w, cx, mg, uint16_t(sv.y >> 16)));
        };
        if (nks == 1) {
            store4(v);
        } else {
            int * pa = accbuf + blk * 128 + 4 * lane;
            red_add_(pa, v.x);
            red_add_(pa + 1, v.y);
            red_add_(pa + 2, v.z);
            red_add_(pa + 3, v.w);
            __syncwarp();
            int done = 0;
            if (lane == 0) {
                const unsigned add = kt1 > k_start ? unsigned(kt1 - k_start) : 0u;
                done = (arrive_acq_rel_(cntbuf + blk, add) + add == unsigned(kt)) ? 1 : 0;
            }
            if (__shfl_sync(0xffffffffu, done, 0)) {
                const int4 tot = ld_cg4_(pa);
                st_cg4_(pa, make_int4(0, 0, 0, 0));
                if (lane == 0) cntbuf[blk] = 0u;
                store4(tot);
            }
        }
    }
    __syncthreads();
}

template <class F> double bench_us(F && f, int iters)
{
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    f();
    TRUSS_CUDA(cudaDeviceSynchronize());
    TRUSS_CUDA(cudaEventRecord(a));
    for (int i = 0; i < iters; ++i) f();
    TRUSS_CUDA(cudaEventRecord(b));
    TRUSS_CUDA(cudaEventSynchronize(b));
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    return ms * 1e3 / iters;
}

size_t pack_off_(int blk, int kt, int h, int ch, int k)
{
    const int wr = (ch >> 3) & 1, i = (ch >> 1) & 3, half = ch & 1, g = ch >> 4, t = k >> 4;
    const int p = 256 * wr + 64 * i + 32 * half + 4 * g + t;
    return (((size_t) blk * kt + h) * 512 + p) * 16 + ((k >> 2) & 3) * 4 + (k & 3);
}

int block_of_(int n)
{
    int b = 1;
    while (n % (b * 2) == 0 && b * 2 <= 4096) b *= 2;
    return b;
}

struct Shape {
    int in, out;
};

int run(const Shape & s, int iters, std::mt19937 & rng, const uint32_t * dsgn)
{
    const int K = s.in, N = s.out, kt = K / 64, nblk = N / 128, bs = block_of_(K);
    std::uniform_int_distribution<int> bd(0, 255);
    std::uniform_real_distribution<float> sd(0.001f, 0.01f), xd(-1.f, 1.f);
    std::vector<uint8_t> packed((size_t) nblk * kt * 8192);
    std::vector<uint8_t> codes((size_t) N * K);
    for (int blk = 0; blk < nblk; ++blk)
        for (int h = 0; h < kt; ++h)
            for (int ch = 0; ch < 128; ++ch)
                for (int k = 0; k < 64; ++k) {
                    const uint8_t v = (uint8_t) bd(rng);
                    packed[pack_off_(blk, kt, h, ch, k)] = v;
                    codes[(size_t) (blk * 128 + ch) * K + h * 64 + k] = v;
                }
    std::vector<half> srow(N), x(K);
    for (auto & v : srow) v = __float2half(sd(rng));
    for (auto & v : x) v = __float2half(xd(rng));
    std::vector<int8_t> qq((size_t) N * K);
    for (auto & v : qq) v = (int8_t) bd(rng);
    std::vector<half> dd((size_t) N * K / 32);
    for (auto & v : dd) v = __float2half(sd(rng));
    uint8_t * dw;
    half * dsr, * dx, * dxr;
    int8_t * dqq, * dxq;
    half * ddd;
    float * dy, * dxamax;
    int * dxsum, * dacc;
    unsigned * dcnt;
    TRUSS_CUDA(cudaMalloc(&dw, packed.size()));
    TRUSS_CUDA(cudaMalloc(&dsr, (size_t) N * 2));
    TRUSS_CUDA(cudaMalloc(&dx, (size_t) K * 2));
    TRUSS_CUDA(cudaMalloc(&dxr, (size_t) K * 2));
    TRUSS_CUDA(cudaMalloc(&dxq, K));
    TRUSS_CUDA(cudaMalloc(&dqq, qq.size()));
    TRUSS_CUDA(cudaMalloc(&ddd, dd.size() * 2));
    TRUSS_CUDA(cudaMalloc(&dy, (size_t) N * 4));
    TRUSS_CUDA(cudaMalloc(&dxamax, 4));
    TRUSS_CUDA(cudaMalloc(&dxsum, 4));
    TRUSS_CUDA(cudaMalloc(&dacc, (size_t) N * 4));
    TRUSS_CUDA(cudaMalloc(&dcnt, (size_t) nblk * 4));
    TRUSS_CUDA(cudaMemcpy(dw, packed.data(), packed.size(), cudaMemcpyHostToDevice));
    TRUSS_CUDA(cudaMemcpy(dsr, srow.data(), (size_t) N * 2, cudaMemcpyHostToDevice));
    TRUSS_CUDA(cudaMemcpy(dx, x.data(), (size_t) K * 2, cudaMemcpyHostToDevice));
    TRUSS_CUDA(cudaMemcpy(dqq, qq.data(), qq.size(), cudaMemcpyHostToDevice));
    TRUSS_CUDA(cudaMemcpy(ddd, dd.data(), dd.size() * 2, cudaMemcpyHostToDevice));
    TRUSS_CUDA(cudaMemset(dacc, 0, (size_t) N * 4));
    TRUSS_CUDA(cudaMemset(dcnt, 0, (size_t) nblk * 4));
    const dense::Plain8Matrix M{ dw, dsr, K, N };
    const dense::Q8Matrix Q{ dqq, ddd, K, N };
    const float gfac = 1.0f / (127.0f * sqrtf((float) bs));

    // correctness of the u1 body vs host int64 from produced codes (nks=1 and auto-split)
    dense::plain8_produce(dx, 1, K, dsgn, dxq, dxamax, dxsum, nullptr);
    TRUSS_CUDA(cudaDeviceSynchronize());
    std::vector<int8_t> xq(K);
    std::vector<float> amax(1);
    std::vector<int> xsum(1);
    TRUSS_CUDA(cudaMemcpy(xq.data(), dxq, K, cudaMemcpyDeviceToHost));
    TRUSS_CUDA(cudaMemcpy(amax.data(), dxamax, 4, cudaMemcpyDeviceToHost));
    TRUSS_CUDA(cudaMemcpy(xsum.data(), dxsum, 4, cudaMemcpyDeviceToHost));
    int fails = 0;
    for (int variant = 0; variant < 2; ++variant) {
        const int nks = variant == 0 ? 1 : std::min(16, std::max(1, (80 + nblk - 1) / nblk));
        const int kts = (kt + nks - 1) / nks;
        TRUSS_CUDA(cudaMemset(dacc, 0, (size_t) N * 4));
        TRUSS_CUDA(cudaMemset(dcnt, 0, (size_t) nblk * 4));
        dec_plain8_u1_kernel<<<nblk * nks, 192>>>(reinterpret_cast<const uint4 *>(dw), dxq, dxamax, dxsum, dsr, dy, dacc,
                                                   dcnt, kt, nblk, nks, kts, gfac);
        TRUSS_CUDA(cudaDeviceSynchronize());
        std::vector<float> y(N);
        TRUSS_CUDA(cudaMemcpy(y.data(), dy, (size_t) N * 4, cudaMemcpyDeviceToHost));
        const float cx = 128.0f * (float) xsum[0], mg = amax[0] * gfac;
        int64_t exact = 0;
        for (int c = 0; c < N; ++c) {
            int64_t acc = 0;
            for (int k = 0; k < K; ++k) acc += (int64_t) codes[(size_t) c * K + k] * (int64_t) xq[k];
            const float z = (float(acc) - cx) * (mg * __half2float(srow[c]));
            exact += z == y[c];
        }
        std::printf("in %-5d out %-5d nks %-3d exact %lld/%d %s\n", K, N, nks, (long long) exact, N,
                    exact == N ? "PASS" : "FAIL");
        fails += exact != N;
    }

    const int nks = std::min(16, std::max(1, (80 + nblk - 1) / nblk));
    const int kts = (kt + nks - 1) / nks;
    auto prod = [&] { dense::plain8_produce(dx, 1, K, dsgn, dxq, dxamax, dxsum, nullptr); };
    auto u1 = [&] {
        dec_plain8_u1_kernel<<<nblk * nks, 192>>>(reinterpret_cast<const uint4 *>(dw), dxq, dxamax, dxsum, dsr, dy, dacc,
                                                  dcnt, kt, nblk, nks, kts, gfac);
    };
    const double us_prod = bench_us(prod, iters);
    const double us_u1 = bench_us(u1, iters);
    const double us_rot16 = bench_us([&] { dense::plain8_rot16(dx, 1, K, dsgn, dxr, nullptr); }, iters);
    const double us_ours = bench_us([&] { dense::plain8_gemv(M, dxr, 1, dy, nullptr); }, iters);
    const double us_q8 = bench_us([&] { dense::q8_gemv_a16(Q, dx, 1, dy, nullptr); }, iters);
    TRUSS_CUDA(cudaDeviceSynchronize());
    std::printf("in %-5d out %-5d TF producer+u1 %.2f+%.2f=%.2fus | ours rot16+gemv %.2f+%.2f=%.2fus | q8_gemv %.2fus | TF/q8 %.2f ours/q8 %.2f\n",
                K, N, us_prod, us_u1, us_prod + us_u1, us_rot16, us_ours, us_rot16 + us_ours, us_q8,
                (us_prod + us_u1) / us_q8, (us_rot16 + us_ours) / us_q8);
    for (void * p : { (void *) dw, (void *) dsr, (void *) dx, (void *) dxr, (void *) dxq, (void *) dqq, (void *) ddd,
                     (void *) dy, (void *) dxamax, (void *) dxsum, (void *) dacc, (void *) dcnt })
        cudaFree(p);
    return fails;
}

}  // namespace

int main(int argc, char ** argv)
{
    const int iters = argc > 1 ? std::atoi(argv[1]) : 300;
    try {
        std::mt19937 rng(11);
        std::vector<uint32_t> signs(4096 / 32);
        for (auto & s : signs) s = (uint32_t) rng();
        uint32_t * dsgn;
        TRUSS_CUDA(cudaMalloc(&dsgn, signs.size() * 4));
        TRUSS_CUDA(cudaMemcpy(dsgn, signs.data(), signs.size() * 4, cudaMemcpyHostToDevice));
        int fails = 0;
        for (const Shape & s : { Shape{ 2048, 8192 }, Shape{ 2048, 4096 }, Shape{ 4096, 2048 }, Shape{ 256, 8192 },
                                 Shape{ 512, 2048 }, Shape{ 2048, 2048 }, Shape{ 2048, 128 } })
            fails += run(s, iters, rng, dsgn);
        cudaFree(dsgn);
        std::printf("%s\n", fails ? "FAIL" : "PASS");
        return fails ? 1 : 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}

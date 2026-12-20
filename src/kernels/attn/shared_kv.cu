#include "kernels/attn/shared_kv.cuh"

#include "core/cuda_check.h"

#include <algorithm>

namespace truss::attn {

namespace {

constexpr int H = SharedKv::HEADS, D = SharedKv::D, IH = SharedKv::IH, ID = SharedKv::ID;
constexpr int WARPS = 8, THREADS = WARPS * 32;   // a warp owns 2 query heads, a lane 8 dims
constexpr int TILE = WARPS;                      // key rows per tile, one loaded by each warp
constexpr int LANE = D / 32;
constexpr int SPLITS = 8;
constexpr int PART = D + 4;                      // a partial: D sums, max, weight sum, 2 unused (float4 rows)
constexpr int INDEX_ROWS = 8;                    // query rows per CTA of the indexer

__device__ __forceinline__ float warp_sum(float x)
{
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}

__device__ __forceinline__ void unpack(const uint4 & u, float (&f)[LANE])
{
    const half2 * h = reinterpret_cast<const half2 *>(&u);
#pragma unroll
    for (int i = 0; i < LANE / 2; ++i) f[2 * i] = __low2float(h[i]), f[2 * i + 1] = __high2float(h[i]);
}

__global__ void __launch_bounds__(128) index_kernel(const float * __restrict__ q, const float * __restrict__ w,
                                                    const half * __restrict__ keys, int pos0, int T, int n,
                                                    float * __restrict__ s)
{
    __shared__ __align__(16) float sq[INDEX_ROWS * IH * ID];
    __shared__ float sw[INDEX_ROWS * IH];
    const int t0 = blockIdx.y * INDEX_ROWS, rows = min(INDEX_ROWS, T - t0), lane = threadIdx.x & 31;
    const int key = blockIdx.x * 4 + threadIdx.x / 32;
    for (int i = threadIdx.x; i < rows * IH * ID; i += 128) sq[i] = q[(size_t) t0 * IH * ID + i];
    const float scale = rsqrtf((float) (IH * ID));
    if (threadIdx.x < rows * IH) sw[threadIdx.x] = w[(size_t) t0 * IH + threadIdx.x] * scale;
    __syncthreads();
    if (key >= n) return;
    const uint2 raw = __ldg(reinterpret_cast<const uint2 *>(keys + (size_t) key * ID) + lane);
    const half2 * h2 = reinterpret_cast<const half2 *>(&raw);
    const float k0 = __low2float(h2[0]), k1 = __high2float(h2[0]), k2 = __low2float(h2[1]), k3 = __high2float(h2[1]);
    for (int t = 0; t < rows; ++t) {
        float total = -INFINITY;
        if (key <= pos0 + t0 + t) {
            total = 0.f;
#pragma unroll
            for (int h = 0; h < IH; ++h) {
                const float4 v = reinterpret_cast<const float4 *>(sq + (t * IH + h) * ID)[lane];
                total += fmaxf(warp_sum(v.x * k0 + v.y * k1 + v.z * k2 + v.w * k3), 0.f) * sw[t * IH + h];
            }
        }
        if (lane == 0) s[(size_t) (t0 + t) * n + key] = total;
    }
}

// CTA = one query row (x one of `splits` pieces of its keys). Online softmax over tiles of TILE keys.
__global__ void __launch_bounds__(THREADS) attn_kernel(const float * __restrict__ q, const half * __restrict__ kc,
                                                       const half * __restrict__ vc, const int * __restrict__ idx,
                                                       int top_k, int pos0, int splits, half * __restrict__ out16,
                                                       float * __restrict__ part)
{
    __shared__ __align__(16) uint4 sk[TILE][32], sv[TILE][32];
    __shared__ bool live[TILE];
    const int split = blockIdx.y, t = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    const bool sparse = idx && pos0 + t + 1 > top_k;
    const int n = sparse ? top_k : pos0 + t + 1, per = (n + splits - 1) / splits;
    const int lo = split * per, hi = min(n, lo + per);
    const float scale = rsqrtf((float) D);
    float qr[2][LANE], o[2][LANE], m[2] = { -INFINITY, -INFINITY }, l[2] = { 0.f, 0.f };
#pragma unroll
    for (int g = 0; g < 2; ++g)
#pragma unroll
        for (int i = 0; i < LANE; ++i)
            qr[g][i] = q[((size_t) t * H + 2 * warp + g) * D + lane * LANE + i] * scale, o[g][i] = 0.f;
    for (int c0 = lo; c0 < hi; c0 += TILE) {
        const int c = c0 + warp;
        const int row = c >= hi ? -1 : sparse ? idx[(size_t) t * top_k + c] : c;
        if (row >= 0) {
            sk[warp][lane] = reinterpret_cast<const uint4 *>(kc + (size_t) row * D)[lane];
            sv[warp][lane] = reinterpret_cast<const uint4 *>(vc + (size_t) row * D)[lane];
        }
        if (lane == 0) live[warp] = row >= 0;
        __syncthreads();
#pragma unroll
        for (int r = 0; r < TILE; ++r) {
            if (!live[r]) continue;
            float k[LANE], v[LANE];
            unpack(sk[r][lane], k), unpack(sv[r][lane], v);
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                float dot = 0.f;
#pragma unroll
                for (int i = 0; i < LANE; ++i) dot += qr[g][i] * k[i];
                dot = warp_sum(dot);
                const float top = fmaxf(m[g], dot), a = l[g] > 0.f ? expf(m[g] - top) : 0.f, p = expf(dot - top);
                m[g] = top, l[g] = l[g] * a + p;
#pragma unroll
                for (int i = 0; i < LANE; ++i) o[g][i] = o[g][i] * a + p * v[i];
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const size_t row = (size_t) t * H + 2 * warp + g;
        if (splits == 1) {
            const float inv = 1.f / l[g];
            half2 * y = reinterpret_cast<half2 *>(out16 + row * D + lane * LANE);
#pragma unroll
            for (int i = 0; i < LANE / 2; ++i) y[i] = __floats2half2_rn(o[g][2 * i] * inv, o[g][2 * i + 1] * inv);
            continue;
        }
        float * y = part + (row * splits + split) * PART;
        for (int i = 0; i < LANE; i += 4)
            *reinterpret_cast<float4 *>(y + lane * LANE + i) = { o[g][i], o[g][i + 1], o[g][i + 2], o[g][i + 3] };
        if (lane == 0) y[D] = m[g], y[D + 1] = l[g];
    }
}

// one CTA per (query row, head): the splits in order
__global__ void __launch_bounds__(D) merge_kernel(const float * __restrict__ part, int splits, half * __restrict__ out16)
{
    const size_t row = blockIdx.x;
    const float * p = part + row * splits * PART;
    float top = -INFINITY, l = 0.f, o = 0.f;
    for (int i = 0; i < splits; ++i) top = fmaxf(top, p[i * PART + D]);
    for (int i = 0; i < splits; ++i) {
        const float w = p[i * PART + D + 1] > 0.f ? expf(p[i * PART + D] - top) : 0.f;   // an empty split weighs nothing
        l += p[i * PART + D + 1] * w, o += p[i * PART + threadIdx.x] * w;
    }
    out16[row * D + threadIdx.x] = __float2half(o / l);
}

}  // namespace

void index_scores(const float * q, const float * w, const half * keys, int pos0, int T, float * s, cudaStream_t stream)
{
    if (T <= 0) return;
    const int n = pos0 + T;
    index_kernel<<<dim3((n + 3) / 4, (T + INDEX_ROWS - 1) / INDEX_ROWS), 128, 0, stream>>>(q, w, keys, pos0, T, n, s);
    TRUSS_CUDA(cudaGetLastError());
}

size_t shared_kv_workspace_bytes(int max_rows)
{
    return (size_t) std::min(max_rows, SharedKv::EXACT_ROWS) * H * SPLITS * PART * sizeof(float);
}

void shared_kv_attention(const float * q, const half * k, const half * v, const int * idx, int top_k, int pos0, int T,
                         half * out16, void * ws, cudaStream_t stream)
{
    if (T <= 0) return;
    const int splits = T <= SharedKv::EXACT_ROWS ? SPLITS : 1;
    float * part = static_cast<float *>(ws);
    attn_kernel<<<dim3(T, splits), THREADS, 0, stream>>>(q, k, v, idx, top_k, pos0, splits, out16, part);
    TRUSS_CUDA(cudaGetLastError());
    if (splits == 1) return;
    merge_kernel<<<T * H, D, 0, stream>>>(part, splits, out16);
    TRUSS_CUDA(cudaGetLastError());
}

}  // namespace truss::attn

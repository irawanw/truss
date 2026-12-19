// X3.2 S3 (12-10): TensorFold expert-plan kernels, ported from zig/kernels/cuda/experts.cu (Apache-2.0):
//   rank_pairs (:257-280, launched as plan_rank :282), plan_offsets + place_items (:149-197),
//   plan_scatter (:309-317). PLAN_THREADS=1024 pairs per block.
// Adaptations (our prefill consumers read e_off/rb_off + pair_tok/pair_w/pair_pos, not TF items/members):
//  - place_items' items/counts outputs dropped (no consumer; prep tasks derive from rb_off as before);
//    its offset scan is kept verbatim as place_off.
//  - plan_offsets additionally saves per-expert counts and finalizes e_off/rb_off (64-row prep blocks, BM=64
//    as in moe_prefill's route_scan) on thread 0.
//  - plan_scatter writes our dest-indexed arrays (pair_tok[dest], pair_w[dest], pair_pos[p]=dest) instead of
//    TF's members[dest]=p; skipped pairs (e<0) get pair_pos=-1 as route_place does.
#include "moe_prefill.cuh"

#include "core/cuda_check.h"

#include <stdexcept>

namespace truss::moe {
namespace {

constexpr int PLAN_THREADS = 1024;
constexpr int EMAX = 1024;   // experts.cuh EMAX (shared hist scratch bound)

// rank_pairs (experts.cu:257-280, verbatim): per-block rank of each pair within its expert + per-block hist.
__device__ __forceinline__ void rank_pairs_tf(const int * __restrict__ picks, int P, int E, int * __restrict__ rank,
                                              int * __restrict__ hist)
{
    __shared__ int cnt[EMAX];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    for (int e = tid; e < E; e += PLAN_THREADS) cnt[e] = 0;
    __syncthreads();
    const int p = blockIdx.x * PLAN_THREADS + tid;
    const bool ok = p < P;
    const int e = ok ? picks[p] : -1 - lane;
    const bool valid = ok && e >= 0 && e < E;
    const unsigned same = __match_any_sync(0xffffffffu, e);
    const int below = __popc(same & ((1u << lane) - 1u));
    for (int w = 0; w < PLAN_THREADS / 32; ++w) {
        if (warp == w) {
            const int base = valid ? cnt[e] : 0;
            __syncwarp();
            if (valid && below == 0) cnt[e] = base + __popc(same);
            if (valid) rank[p] = base + below;
        }
        __syncthreads();
    }
    for (int x = tid; x < E; x += PLAN_THREADS) hist[(size_t) blockIdx.x * E + x] = cnt[x];
}

__global__ void __launch_bounds__(PLAN_THREADS)
    plan_rank_kernel(const int * __restrict__ picks, int P, int E, int * __restrict__ rank, int * __restrict__ hist)
{
    rank_pairs_tf(picks, P, E, rank, hist);
}

// place_items' offset scan (experts.cu:149-197), items/counts stores dropped: returns the expert's global offset.
__device__ __forceinline__ int place_off_tf(int c)
{
    __shared__ int wsum[32];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int a = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int ua = __shfl_up_sync(0xffffffffu, a, o);
        if (lane >= o) a += ua;
    }
    if (lane == 31) wsum[warp] = a;
    __syncthreads();
    if (warp == 0) {
        int v = wsum[lane];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int w = __shfl_up_sync(0xffffffffu, v, o);
            if (lane >= o) v += w;
        }
        wsum[lane] = v;
    }
    __syncthreads();
    return (warp ? wsum[warp - 1] : 0) + a - c;
}

// plan_offsets (experts.cu:184-197) adapted: hist -> per-block offsets + global expert offset; then e_off/rb_off.
__global__ void __launch_bounds__(PLAN_THREADS)
    plan_offsets_tf_kernel(int nblk, int E, int * __restrict__ hist, int * __restrict__ e_off, int * __restrict__ rb_off)
{
    const int tid = threadIdx.x;
    int c = 0;
    if (tid < E)
        for (int b = 0; b < nblk; ++b) {
            int * h = hist + (size_t) b * E + tid;
            const int v = *h;
            *h = c;
            c += v;
        }
    if (tid < E) e_off[tid] = c;   // save counts; finalized below
    const int off = place_off_tf(tid < E ? c : 0);
    if (tid < E)
        for (int b = 0; b < nblk; ++b) hist[(size_t) b * E + tid] += off;
    if (tid == 0) {   // e_off[e] = first sorted index of e; rb_off[e] = first 64-row prep block of e (BM=64)
        int run = 0, rb = 0;
        for (int e = 0; e < E; ++e) {
            const int cnt = e_off[e];
            e_off[e] = run;
            rb_off[e] = rb;
            run += cnt;
            rb += (cnt + 63) / 64;
        }
        e_off[E] = run;
        rb_off[E] = rb;
    }
}

// plan_scatter (experts.cu:309-317) adapted to dest-indexed stores (see header).
__global__ void __launch_bounds__(PLAN_THREADS)
    plan_scatter_tf_kernel(const int * __restrict__ picks, const float * __restrict__ wts, int P, int E, int topk,
                           const int * __restrict__ rank, const int * __restrict__ hist, int * __restrict__ pair_tok,
                           float * __restrict__ pair_w, int * __restrict__ pair_pos)
{
    const int p = blockIdx.x * PLAN_THREADS + threadIdx.x;
    if (p >= P) return;
    const int e = picks[p];
    if (e >= 0 && e < E) {
        const int dest = hist[(size_t) (p / PLAN_THREADS) * E + e] + rank[p];
        pair_tok[dest] = p / topk;
        pair_w[dest] = wts[p];
        pair_pos[p] = dest;
    } else
        pair_pos[p] = -1;   // skipped pair, as route_place
}

}  // namespace

void route_plan_tf(const int * ids, const float * wts, int pairs, int E, int topk, int * hist, int * rank,
                   int * e_off, int * rb_off, int * pair_tok, float * pair_w, int * pair_pos, cudaStream_t stream)
{
    if (E < 1 || E > EMAX) throw std::runtime_error("moe::route_plan_tf: bad expert count");
    const int nblk = (pairs + PLAN_THREADS - 1) / PLAN_THREADS;
    plan_rank_kernel<<<nblk, PLAN_THREADS, 0, stream>>>(ids, pairs, E, rank, hist);
    plan_offsets_tf_kernel<<<1, PLAN_THREADS, 0, stream>>>(nblk, E, hist, e_off, rb_off);
    plan_scatter_tf_kernel<<<nblk, PLAN_THREADS, 0, stream>>>(ids, wts, pairs, E, topk, rank, hist, pair_tok, pair_w,
                                                              pair_pos);
    TRUSS_CUDA(cudaGetLastError());
}

}  // namespace truss::moe

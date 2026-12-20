#include "model/dflash2/kernels.h"

#include <algorithm>

#include <cstdint>

namespace truss::dflash2 {
namespace {

__device__ __forceinline__ float warp_sum(float v)
{
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    return v;
}

__device__ __forceinline__ void rope_pair(float & a, float & b, float c, float s)
{
    const float x = a, y = b;
    a = x * c - y * s;
    b = x * s + y * c;
}

__device__ __forceinline__ float head_rms(const float * x, int D, float eps)
{
    __shared__ float red[256];
    const int t = threadIdx.x;
    red[t] = t < D ? x[t] * x[t] : 0.f;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (t < s) red[t] += red[t + s];
        __syncthreads();
    }
    return rsqrtf(red[0] / (float) D + eps);
}

__global__ void q_prepare_kernel(const float * __restrict__ q, const float * __restrict__ w,
                                 half * __restrict__ q16, int T, int H, int D, int rd, float base, int pos0,
                                 float eps)
{
    const int row = blockIdx.x / H, h = blockIdx.x % H;
    const int t = threadIdx.x;
    const float * src = q + (size_t) row * H * D + (size_t) h * D;
    float v = t < D ? src[t] * head_rms(src, D, eps) * w[t] : 0.f;
    // NEOX on the first rd dims: pairs (p, p + rd/2); one thread per dim needs the value from the other half
    if (t < rd) {
        const int half = rd / 2;
        float a = v, b = 0.f;
        const int other = t < half ? t + half : t - half;
        __shared__ float vals[256];
        vals[t] = v;
        __syncthreads();
        b = vals[other];
        const int p = t < half ? t : t - half;
        const float theta = (float) (pos0 + row) * powf(base, -2.f * (float) p / (float) rd);
        float c, s;
        sincosf(theta, &s, &c);
        if (t < half) rope_pair(a, b, c, s);
        else {   // the pair's partner: write the second component
            float a2 = vals[other], b2 = v;
            rope_pair(a2, b2, c, s);
            a = b2;
        }
        v = a;
    }
    if (t < D) q16[(size_t) row * H * D + (size_t) h * D + t] = __float2half_rn(v);
}

__global__ void kv_prepare_kernel(const float * __restrict__ k, const float * __restrict__ v,
                                  const float * __restrict__ w, half * __restrict__ k16, half * __restrict__ v16,
                                  half * __restrict__ k_cache, half * __restrict__ v_cache, int cache_pos, int ring,
                                  int T, int HKV, int D, int rd, float base, int pos0, float eps)
{
    const int row = blockIdx.x / HKV, h = blockIdx.x % HKV;
    const int t = threadIdx.x;
    const float * src = k + (size_t) row * HKV * D + (size_t) h * D;
    float kv = t < D ? src[t] * head_rms(src, D, eps) * w[t] : 0.f;
    if (t < rd) {
        const int half = rd / 2, other = t < half ? t + half : t - half;
        __shared__ float vals[256];
        vals[t] = kv;
        __syncthreads();
        const float b = vals[other];
        const int p = t < half ? t : t - half;
        const float theta = (float) (pos0 + row) * powf(base, -2.f * (float) p / (float) rd);
        float c, s;
        sincosf(theta, &s, &c);
        if (t < half) {
            float a = kv, bb = b;
            rope_pair(a, bb, c, s);
            kv = a;
        } else {
            float a2 = vals[other], b2 = kv;
            rope_pair(a2, b2, c, s);
            kv = b2;
        }
    }
    if (t < D) {
        const size_t off = (size_t) row * HKV * D + (size_t) h * D + t;
        // the ring wraps: position p lives at slot p % ring
        const size_t slot = ring > 0 ? ((size_t) cache_pos + row) % (size_t) ring : (size_t) cache_pos + row;
        if (k16) k16[off] = __float2half_rn(kv);
        if (k_cache) k_cache[slot * HKV * D + (size_t) h * D + t] = __float2half_rn(kv);
        const float vv = v[off];
        if (v16) v16[off] = __float2half_rn(vv);
        if (v_cache) v_cache[slot * HKV * D + (size_t) h * D + t] = __float2half_rn(vv);
    }
}

template <class In>
__global__ void conv_kernel(const In * __restrict__ x, const float * __restrict__ dyn, const float * __restrict__ b,
                            int side, int T, int D, int K, int G, float * __restrict__ out)
{
    const int t = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    const int g = c / (D / G);
    float acc = 0.f;
    for (int k = 0; k < K; ++k) {
        const int row = t - k;
        if (row < 0) continue;
        const float w = dyn[(size_t) t * (2 * K * G) + side * K * G + k * G + g] +
                        b[(size_t) c + (size_t) D * k + (size_t) D * K * side];
        acc += w * (float) x[(size_t) row * D + c];
    }
    out[(size_t) t * D + c] = acc;
}

template <class In>
__global__ void conv_kernel_h(const In * __restrict__ x, const float * __restrict__ dyn, const float * __restrict__ b,
                              int side, int T, int D, int K, int G, half * __restrict__ out)
{
    const int t = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    const int g = c / (D / G);
    float acc = 0.f;
    for (int k = 0; k < K; ++k) {
        const int row = t - k;
        if (row < 0) continue;
        const float w = dyn[(size_t) t * (2 * K * G) + side * K * G + k * G + g] +
                        b[(size_t) c + (size_t) D * k + (size_t) D * K * side];
        acc += w * (float) x[(size_t) row * D + c];
    }
    out[(size_t) t * D + c] = __float2half_rn(acc);
}

}  // namespace

void qkv_prepare(const float * q, const float * k, const float * v, const float * q_norm, const float * k_norm,
                 half * q16, half * k16, half * v16, half * k_cache, half * v_cache, int cache_pos, int ring, int T,
                 int H, int HKV, int D, int rope_dims, float base, int pos0, float eps, cudaStream_t s)
{
    if (q) q_prepare_kernel<<<T * H, D, 0, s>>>(q, q_norm, q16, T, H, D, rope_dims, base, pos0, eps);
    kv_prepare_kernel<<<T * HKV, D, 0, s>>>(k, v, k_norm, k16, v16, k_cache, v_cache, cache_pos, ring, T, HKV, D,
                                            rope_dims, base, pos0, eps);
}

void conv_apply_h(const half * x, const float * dyn, const float * base, int side, int T, int D, int K, int G,
                  half * out, cudaStream_t s)
{
    conv_kernel_h<half><<<dim3((D + 255) / 256, T), 256, 0, s>>>(x, dyn, base, side, T, D, K, G, out);
}

void conv_apply_f(const float * x, const float * dyn, const float * base, int side, int T, int D, int K, int G,
                  float * out, cudaStream_t s)
{
    conv_kernel<float><<<dim3((D + 255) / 256, T), 256, 0, s>>>(x, dyn, base, side, T, D, K, G, out);
}

// The block attention runs split-K over the ring keys: each CTA is one warp = one (row, query head, key chunk),
// reduces its chunk to an online-softmax partial (acc[D], max, sum), and a combine kernel merges the chunks in order
// (each rescaled by exp(max_chunk - max_all), summed, divided by the summed weights). The old serial per-warp loop
// over up to `ring` keys cost 1.6 ms/call at 31K; the chunks are independent CTAs. Online softmax is associative, so
// the merge equals the serial ring-then-block order up to float rounding — the causal block rows ride the LAST chunk
// to keep that order. docs/reference/model-dflash2.md.
__global__ void attention_split_kernel(const half * __restrict__ q, const half * __restrict__ k_cache,
                                       const half * __restrict__ v_cache, int np, int ring,
                                       const half * __restrict__ k_blk, const half * __restrict__ v_blk, int H, int HKV,
                                       int D, int window, int per, float * __restrict__ part)
{
    const int bx = blockIdx.x, split = blockIdx.y;
    const int row = bx / H, h = bx % H;   // one warp per (row, query head, chunk)
    const int lane = threadIdx.x, hkv = h / (H / HKV);
    const int qpos = np + row;
    float qv[4];
    const half * qp = q + ((size_t) row * H + h) * D;
    for (int j = 0; j < 4; ++j) qv[j] = __half2float(qp[lane * 4 + j]);

    float m = -INFINITY, l = 0.f, acc[4] = { 0.f, 0.f, 0.f, 0.f };
    auto attend = [&](const half * kp, const half * vp) {
        float dot = 0.f;
        for (int j = 0; j < 4; ++j) dot += qv[j] * __half2float(kp[lane * 4 + j]);
        dot = warp_sum(dot) * rsqrtf((float) D);
        if (dot > m) {
            const float e = expf(m - dot);
            l = l * e + 1.f;
            for (int j = 0; j < 4; ++j) acc[j] *= e;
            m = dot;
        } else {
            l += expf(dot - m);
        }
        const float e = expf(dot - m);
        for (int j = 0; j < 4; ++j) acc[j] += e * __half2float(vp[lane * 4 + j]);
    };

    // this chunk's ring range: slot i holds the largest committed position p < np with p % ring == i; the window drops
    // the rest. A chunk is a range of slot indices (the ring wraps), not of positions.
    const int nring = np < ring ? np : ring;
    const int lo = split * per, hi = lo + per < nring ? lo + per : nring;
    for (int i = lo; i < hi; ++i) {
        const int kpos = i + ring * ((np - 1 - i) / ring);
        if (window > 0 && kpos < qpos - window + 1) continue;
        attend(k_cache + ((size_t) i * HKV + hkv) * D, v_cache + ((size_t) i * HKV + hkv) * D);
    }
    // the block: causal — this row attends the block rows up to and including its own (last chunk only)
    if (split == gridDim.y - 1) {
        for (int i = 0; i <= row; ++i)
            attend(k_blk + ((size_t) i * HKV + hkv) * D, v_blk + ((size_t) i * HKV + hkv) * D);
    }

    float * p = part + ((size_t) bx * gridDim.y + split) * (D + 2);
    for (int j = 0; j < 4; ++j) p[lane * 4 + j] = acc[j];
    if (lane == 0) { p[D] = m; p[D + 1] = l; }
}

// out[row][h][d] = the chunks' partials merged in chunk order, each rescaled by exp(max_chunk - max_all)
__global__ void attention_combine_kernel(const float * __restrict__ part, int H, int D, int splits,
                                         float * __restrict__ out)
{
    const int bx = blockIdx.x;
    const int row = bx / H, h = bx % H;
    const float * P0 = part + (size_t) bx * splits * (D + 2);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float mm = -INFINITY;
        for (int z = 0; z < splits; ++z) mm = fmaxf(mm, P0[(size_t) z * (D + 2) + D]);
        float num = 0.f, den = 0.f;
        for (int z = 0; z < splits; ++z) {
            const float * P = P0 + (size_t) z * (D + 2);
            const float mz = P[D];
            if (mz == -INFINITY) continue;
            const float w = expf(mz - mm);
            num += P[d] * w;
            den += P[D + 1] * w;
        }
        out[((size_t) row * H + h) * D + d] = den > 0.f ? num / den : 0.f;
    }
}

void attention_block(const half * q, const half * k_cache, const half * v_cache, int np, int ring, const half * k_blk,
                     const half * v_blk, int nb, int H, int HKV, int D, int window, float * out, float * part,
                     cudaStream_t s)
{
    if (nb <= 0 || H <= 0) return;
    const int nring = np < ring ? np : ring;
    int splits = nring / kDfAttnChunk;
    if (splits < 1) splits = 1;
    if (splits > kDfAttnSplits) splits = kDfAttnSplits;
    const int per = (nring + splits - 1) / splits;
    attention_split_kernel<<<dim3((unsigned) (nb * H), (unsigned) splits), 32, 0, s>>>(
        q, k_cache, v_cache, np, ring, k_blk, v_blk, H, HKV, D, window, per, part);
    attention_combine_kernel<<<(unsigned) (nb * H), 128, 0, s>>>(part, H, D, splits, out);
}

__global__ void add_kernel(float * x, const float * y, size_t n)
{
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}

void add_inplace(float * x, const float * y, size_t n, cudaStream_t s)
{
    add_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(x, y, n);
}

__global__ void cast_kernel(const float * x, half * y, size_t n)
{
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half_rn(x[i]);
}

void cast_h(const float * x, half * y, size_t n, cudaStream_t s)
{
    cast_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(x, y, n);
}

// Element r of vocabulary row `row` of a [n_vocab][rank] Q8_0 selector table: 34-byte blocks of 32 weights (a 2-byte
// half scale then 32 int8), decoded as scale * weight exactly as the host's q8_row did.
__device__ __forceinline__ float sel_at_q8(const uint8_t * t, uint32_t row, int rank, int r)
{
    const int row_bytes = (rank / 32) * 34;
    const uint8_t * b = t + (int64_t) row * row_bytes + (r / 32) * 34;
    const float d = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t *>(b)));
    const int8_t q = *reinterpret_cast<const int8_t *>(b + 2 + (r % 32));
    return d * (float) q;
}

// One block per row; 16 selection rounds, each an argmax over the values after the previous pick in (value desc,
// index asc) order, so the result matches the host's partial_sort with ties to the smaller index.
__global__ void topk16_big_kernel(const float * __restrict__ x, int len, float * __restrict__ vals,
                                  uint32_t * __restrict__ idx)
{
    __shared__ float sv[8];
    __shared__ uint32_t si[8];
    __shared__ float last_v;
    __shared__ uint32_t last_i;
    const float * xr = x + (int64_t) blockIdx.x * len;
    if (threadIdx.x == 0) {
        last_v = INFINITY;
        last_i = 0xffffffffu;
    }
    __syncthreads();
    for (int r = 0; r < 16; ++r) {
        float bv = -INFINITY;
        uint32_t bi = 0xffffffffu;
        const float lv = last_v;
        const uint32_t li = last_i;
        for (int i = threadIdx.x; i < len; i += blockDim.x) {
            const float v = xr[i];
            const bool below = v < lv || (v == lv && (uint32_t) i > li);
            if (below && (v > bv || (v == bv && (uint32_t) i < bi))) {
                bv = v;
                bi = i;
            }
        }
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (threadIdx.x % 32 == 0) {
            sv[threadIdx.x / 32] = bv;
            si[threadIdx.x / 32] = bi;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            for (int w = 1; w < 8; ++w)
                if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) {
                    bv = sv[w];
                    bi = si[w];
                }
            vals[blockIdx.x * 16 + r] = bv;
            idx[blockIdx.x * 16 + r] = bi;
            last_v = bv;
            last_i = bi;
        }
        __syncthreads();
    }
}

void topk16_big(const float * x, int len, int rows, float * vals, uint32_t * idx, cudaStream_t s)
{
    if (rows > 0) topk16_big_kernel<<<(unsigned) rows, 256, 0, s>>>(x, len, vals, idx);
}

__global__ void map_ids_kernel(uint32_t * idx, const uint32_t * ids, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) idx[i] = ids[idx[i]];
}

void map_ids(uint32_t * idx, const uint32_t * ids, int n, cudaStream_t s)
{
    if (n > 0) map_ids_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(idx, ids, n);
}

// grid (n-1 positions, 16 predecessors), block = rank threads. score[i][j][k] is the successor row of candidate k at
// position i dotted with the gated predecessor row of candidate j at position i-1, plus the candidate's logit.
__global__ void dflash_lattice_kernel(const uint32_t * __restrict__ cand, const float * __restrict__ unary,
                                      const float * __restrict__ gate, int gs, const uint8_t * __restrict__ next,
                                      const uint8_t * __restrict__ prev, uint32_t anchor, int rank,
                                      float * __restrict__ score)
{
    __shared__ float red[32];
    const int i = blockIdx.x + 1, j = blockIdx.y, r = threadIdx.x;
    const uint32_t p = i == 1 ? anchor : cand[(i - 1) * 16 + j];
    const float cond = sel_at_q8(prev, p, rank, r) * gate[(int64_t) i * gs + r];
    for (int k = 0; k < 16; ++k) {
        float v = sel_at_q8(next, cand[i * 16 + k], rank, r) * cond;
        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (r % 32 == 0) red[r / 32] = v;
        __syncthreads();
        if (r == 0) {
            float t = 0.f;
            for (int w = 0; w < rank / 32; ++w) t += red[w];
            score[((int64_t) i * 16 + j) * 16 + k] = t + unary[i * 16 + k];
        }
        __syncthreads();
    }
}

void dflash_lattice(const uint32_t * cand, const float * unary, const float * gate, int gs, const uint8_t * next,
                    const uint8_t * prev, uint32_t anchor, int n, int rank, float * score, cudaStream_t s)
{
    if (n > 1)
        dflash_lattice_kernel<<<dim3((unsigned) (n - 1), 16), (unsigned) rank, 0, s>>>(cand, unary, gate, gs, next,
                                                                                        prev, anchor, rank, score);
}

// Greedy chain through the lattice (thread 0): tok[i-1], i = 1..want, is the first highest-scoring candidate in the
// row of the previous pick, stopping early on the min-p rule.
__global__ void dflash_chain_kernel(const uint32_t * __restrict__ idx, const float * __restrict__ score, int want,
                                    int32_t * __restrict__ tok, int * __restrict__ made, float min_p)
{
    if (threadIdx.x || blockIdx.x) return;
    int pred = 0, n = 0;
    for (int i = 1; i <= want; ++i) {
        const float * row = score + ((int64_t) i * 16 + pred) * 16;
        int b = 0;
        for (int k = 1; k < 16; ++k)
            if (row[b] < row[k]) b = k;
        if (min_p > 0.f) {
            const float best = row[b];
            float sum = 0.f;
            for (int k = 0; k < 16; ++k) sum += expf(row[k] - best);
            if (1.f / sum < min_p) break;
        }
        pred = b;
        tok[n++] = (int32_t) idx[(int64_t) i * 16 + b];
    }
    *made = n;
}

void dflash_chain(const uint32_t * idx, const float * score, int want, int32_t * tok, int * made, float min_p,
                  cudaStream_t s)
{
    if (want > 0) dflash_chain_kernel<<<1, 32, 0, s>>>(idx, score, want, tok, made, min_p);
}

// The best-first token tree over the lattice (one thread): a node is (depth d, candidate c, parent row); a child's
// cumulative log-prob is its parent's plus the log-softmax of the parent's score row over the 16 candidates (depth 1
// reads the anchor's row 0 — every row of position 1 shares the anchor as predecessor). The frontier takes the highest
// cumulative log-prob first, so the tree covers the branching hypotheses the greedy chain misses. Writes the verify
// block: tok[0] = anchor (par -1, dep 0), then up to budget nodes parent-before-child; a node whose cumulative
// log-prob falls below log(min_prob) ends the tree (at least one draft is always written). `made` receives the node
// count (the anchor counts). inv_temp scales the score row's softmax (1: the scores are already log-scale).
__global__ void dflash_tree_kernel(const uint32_t * __restrict__ idx, const float * __restrict__ score, uint32_t anchor,
                                   int B, int budget, int32_t * __restrict__ tok, int * __restrict__ par,
                                   int * __restrict__ dep, int * __restrict__ made, float inv_temp, float min_prob)
{
    if (threadIdx.x || blockIdx.x) return;
    constexpr int MAXN = 16, POOL = 256;
    float nlp[MAXN], plp[POOL];
    int ncand[MAXN], ndep[MAXN], pd[POOL], pc[POOL], pp[POOL], np = 0, n = 1;
    tok[0] = (int32_t) anchor, par[0] = -1, dep[0] = 0, nlp[0] = 0.f, ncand[0] = 0, ndep[0] = 0;
    for (int i = 1; i <= budget && i < MAXN; ++i) dep[i] = -1;
    auto push = [&](int node) {
        const int d = ndep[node] + 1;
        if (d >= B) return;   // the tree is at most B deep (the block's rows)
        const float * row = score + ((int64_t) d * 16 + (d == 1 ? 0 : ncand[node])) * 16;
        float mx = row[0];
        for (int k = 1; k < 16; ++k) mx = fmaxf(mx, row[k]);
        float z = 0.f;
        for (int k = 0; k < 16; ++k) z += expf((row[k] - mx) * inv_temp);
        const float lz = logf(z);
        for (int k = 0; k < 16 && np < POOL; ++k, ++np) {
            plp[np] = nlp[node] + (row[k] - mx) * inv_temp - lz;
            pd[np] = d, pc[np] = k, pp[np] = node;
        }
    };
    push(0);
    const float log_min = min_prob > 0.f ? logf(min_prob) : -1e30f;
    while (n < budget + 1 && n < MAXN && np > 0) {
        int b = -1;
        for (int i = 0; i < np; ++i)
            if (b < 0 || plp[i] > plp[b]) b = i;
        if (n >= 2 && plp[b] < log_min) break;
        tok[n] = (int32_t) idx[(int64_t) pd[b] * 16 + pc[b]], par[n] = pp[b], dep[n] = pd[b];
        nlp[n] = plp[b], ncand[n] = pc[b], ndep[n] = pd[b];
        --np, plp[b] = plp[np], pd[b] = pd[np], pc[b] = pc[np], pp[b] = pp[np];
        push(n++);
    }
    *made = n;
}

void dflash_tree(const uint32_t * idx, const float * score, uint32_t anchor, int B, int budget, int32_t * tok, int * par,
                 int * dep, int * made, float inv_temp, float min_prob, cudaStream_t s)
{
    dflash_tree_kernel<<<1, 32, 0, s>>>(idx, score, anchor, B, budget, tok, par, dep, made, inv_temp, min_prob);
}

// out[t][tap*d + c] = half(taps[tap][r0 + t][c])
__global__ void gather_taps_kernel(const float * __restrict__ taps, half * __restrict__ out, int r0, int T, int nt,
                                   int d, int tap_rows)
{
    const int tap = blockIdx.y, row = blockIdx.x, c = threadIdx.x;
    const float * src = taps + ((size_t) tap * tap_rows + r0 + row) * d;
    half * dst = out + ((size_t) row * nt + tap) * d;
    for (int i = c; i < d; i += blockDim.x) dst[i] = __float2half_rn(src[i]);
}

namespace {
constexpr int PIECE = 128, HD = 128;   // cells of a piece, head dim (4 values per lane)
struct WideBlock { int T, pos0, H, HKV, first, pieces, window, ring; };

__global__ void wide_attend_kernel(const half * __restrict__ q, const half * __restrict__ kc, const half * __restrict__ vc,
                                   WideBlock a, float * __restrict__ pm, float * __restrict__ pl, float * __restrict__ po)
{
    const int kv = blockIdx.x, row = blockIdx.y, z = blockIdx.z, lane = threadIdx.x, head = kv * blockDim.y + threadIdx.y;
    const size_t slot = ((size_t) head * a.T + row) * a.pieces + z;
    const int at = (a.first + z) * PIECE, lo = a.window ? max(0, a.pos0 + row + 1 - a.window) : 0;
    const int from = max(lo, at), to = min(a.pos0 + a.T, at + PIECE);
    if (from >= to) {
        if (lane == 0) pm[slot] = -INFINITY, pl[slot] = 0.f;
        return;
    }
    const float scale = 1.f / sqrtf((float) HD);
    float qv[4], acc[4] = {}, top = -INFINITY, mass = 0.f;
    const half * qp = q + ((size_t) row * a.H + head) * HD + 4 * lane;
#pragma unroll
    for (int j = 0; j < 4; ++j) qv[j] = __half2float(qp[j]) * scale;
    for (int c = from; c < to; c += 4) {
        float score[4], val[4][4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const bool live = c + u < to;
            const size_t cell = ((size_t) ((live ? c + u : from) % a.ring) * a.HKV + kv) * HD + 4 * lane;
            float dot = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) dot = fmaf(qv[j], __half2float(kc[cell + j]), dot), val[u][j] = __half2float(vc[cell + j]);
            dot = warp_sum(dot);
            score[u] = live ? dot : -INFINITY;
        }
        const float peak = fmaxf(fmaxf(top, fmaxf(score[0], score[1])), fmaxf(score[2], score[3]));
        const float keep = top == -INFINITY ? 0.f : __expf(top - peak);
        mass *= keep;
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[j] *= keep;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const float w = score[u] == -INFINITY ? 0.f : __expf(score[u] - peak);
            mass += w;
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[j] = fmaf(w, val[u][j], acc[j]);
        }
        top = peak;
    }
    if (lane == 0) pm[slot] = top, pl[slot] = mass;
#pragma unroll
    for (int j = 0; j < 4; ++j) po[slot * HD + 4 * lane + j] = acc[j];
}

__global__ void wide_merge_kernel(const float * __restrict__ pm, const float * __restrict__ pl, const float * __restrict__ po,
                                  WideBlock a, half * __restrict__ out)
{
    const int head = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    const size_t base = ((size_t) head * a.T + row) * a.pieces;
    float top = -INFINITY, acc[4] = {}, mass = 0.f;
    for (int z = 0; z < a.pieces; ++z) top = fmaxf(top, pm[base + z]);
    for (int z = 0; z < a.pieces; ++z) {
        if (pm[base + z] == -INFINITY) continue;
        const float w = expf(pm[base + z] - top);
        mass = fmaf(pl[base + z], w, mass);
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[j] = fmaf(po[(base + z) * HD + 4 * lane + j], w, acc[j]);
    }
    const float inv = mass == 0.f ? 0.f : 1.f / mass;
#pragma unroll
    for (int j = 0; j < 4; ++j) out[((size_t) row * a.H + head) * HD + 4 * lane + j] = __float2half_rn(acc[j] * inv);
}
}  // namespace

size_t wide_block_attention_bytes(int H, int T, int ring)
{
    return (size_t) H * T * (ring / PIECE + 2) * (HD + 2) * sizeof(float);
}

void wide_block_attention(const half * q16, const half * k_cache, const half * v_cache, int pos0, int T, int H, int HKV,
                          int window, int ring, half * out16, void * ws, cudaStream_t s)
{
    const int first = (window ? std::max(0, pos0 + 1 - window) : 0) / PIECE;
    const WideBlock a{ T, pos0, H, HKV, first, (pos0 + T - 1) / PIECE - first + 1, window, ring };
    const size_t n = (size_t) H * T * a.pieces;
    float * pm = static_cast<float *>(ws), * pl = pm + n, * po = pl + n;
    wide_attend_kernel<<<dim3(HKV, T, a.pieces), dim3(32, H / HKV), 0, s>>>(q16, k_cache, v_cache, a, pm, pl, po);
    wide_merge_kernel<<<dim3(H, T), 32, 0, s>>>(pm, pl, po, a, out16);
}

void gather_taps(const float * taps, half * out, int r0, int T, int nt, int d, int tap_rows, cudaStream_t s)
{
    gather_taps_kernel<<<dim3((unsigned) T, (unsigned) nt), 256, 0, s>>>(taps, out, r0, T, nt, d, tap_rows);
}

}  // namespace truss::dflash2

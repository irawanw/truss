// Gated delta rule (see gdn_prefill.cuh). Block = (value head, 32 state columns) = 4 warps x 8 columns; a column
// is held by 4 lanes (lane = 4 c + qd), lane qd holding rows {16 m + 4 qd + e : m < 8, e < 4} (32 registers), so a
// column's reductions take 2 shuffle levels and its k, q rows load as 8 conflict-free LDS.128 each. Per token, with
// the column s (pre-update) and decay a = exp(g):
//   s' = a s + k delta,  delta = beta (v - a s.k)
//   o  = s'.q = a (s.q) + (k.q) delta
// so s.k and s.q reduce together, and k.q (the same for every column) is computed once per token at staging.
// k, q, v, g, beta come through shared memory in chunks of TC tokens (cp.async, double buffered).
// History (TRACKER #46): warp per column with k, q from global 2.5 us/token/layer; staged k, q with 4 columns per
// warp (32 rows per lane, 5 shuffle levels) 1.83.
#include "gdn_prefill.cuh"

#include "core/cuda_check.h"

#include <stdexcept>

namespace truss::gdn {
namespace {

constexpr int S = 128;
constexpr int WARPS = 4, CW = 8, COLS = WARPS * CW;   // columns per warp, per block
constexpr int RL = S / 4;                             // rows per lane
constexpr int TC = 8;                                 // tokens per staged chunk

struct Chunk {
    float k[TC][S], q[TC][S], v[TC][COLS], g[TC], b[TC], kq[TC];
};

__device__ __forceinline__ void cp4(void * dst, const void * src)
{
    const unsigned d = (unsigned) __cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(d), "l"(src));
}
__device__ __forceinline__ void cp16(void * dst, const void * src)
{
    const unsigned d = (unsigned) __cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(src));
}

__device__ __forceinline__ int row_of(int qd, int m, int e) { return 16 * m + 4 * qd + e; }

__global__ __launch_bounds__(WARPS * 32) void delta_rule_kernel(const float * __restrict__ q, const float * __restrict__ k,
                                                               const float * __restrict__ v, const float * __restrict__ g,
                                                               const float * __restrict__ beta, const float * state_in,
                                                               float * state_out, float * __restrict__ out, int T, int Hk,
                                                               int Hv)
{
    __shared__ __align__(16) Chunk ch[2];
    const int h = blockIdx.x, hk = h % Hk, lane = threadIdx.x % 32, wid = threadIdx.x / 32;
    const int qd = lane & 3, cl = wid * CW + (lane >> 2);   // row quarter; column inside the block
    const int col = blockIdx.y * COLS + cl;
    float s[RL];
#pragma unroll
    for (int m = 0; m < 8; ++m)
#pragma unroll
        for (int e = 0; e < 4; ++e)
            s[4 * m + e] = state_in ? state_in[((size_t) h * S + row_of(qd, m, e)) * S + col] : 0.f;
    const float scale = rsqrtf((float) S);

    // tokens [t0, t0 + n) -> ch[b]; rows past T are not loaded (never read)
    auto issue = [&](int t0, int b) {
        const int n = min(TC, T - t0);
        for (int i = threadIdx.x; i < n * (S / 4); i += WARPS * 32) {
            const int t = i / (S / 4), e = (i % (S / 4)) * 4;
            cp16(&ch[b].k[t][e], k + ((size_t) (t0 + t) * Hk + hk) * S + e);
            cp16(&ch[b].q[t][e], q + ((size_t) (t0 + t) * Hk + hk) * S + e);
        }
        for (int i = threadIdx.x; i < n * (COLS / 4); i += WARPS * 32) {
            const int t = i / (COLS / 4), e = (i % (COLS / 4)) * 4;
            cp16(&ch[b].v[t][e], v + ((size_t) (t0 + t) * Hv + h) * S + blockIdx.y * COLS + e);
        }
        for (int t = threadIdx.x; t < n; t += WARPS * 32) {
            cp4(&ch[b].g[t], g + (size_t) (t0 + t) * Hv + h);
            cp4(&ch[b].b[t], beta + (size_t) (t0 + t) * Hv + h);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    const int n_chunks = (T + TC - 1) / TC;
    if (n_chunks > 0) issue(0, 0);
    for (int ci = 0; ci < n_chunks; ++ci) {
        const int b = ci & 1;
        if (ci + 1 < n_chunks) {
            issue((ci + 1) * TC, b ^ 1);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
        Chunk & C = ch[b];
        const int n = min(TC, T - ci * TC);
        for (int t = wid; t < n; t += WARPS) {   // k.q per token, one warp each
            float a = 0.f;
#pragma unroll
            for (int r = 0; r < S / 32; ++r) a += C.k[t][lane + 32 * r] * C.q[t][lane + 32 * r];
#pragma unroll
            for (int m = 16; m; m >>= 1) a += __shfl_xor_sync(0xffffffffu, a, m);
            if (lane == 0) C.kq[t] = a;
        }
        __syncthreads();
        for (int tt = 0; tt < n; ++tt) {
            float kr[RL];
            float sk = 0.f, sq = 0.f;
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const float4 k4 = *(const float4 *) &C.k[tt][row_of(qd, m, 0)];
                const float4 q4 = *(const float4 *) &C.q[tt][row_of(qd, m, 0)];
                kr[4 * m] = k4.x; kr[4 * m + 1] = k4.y; kr[4 * m + 2] = k4.z; kr[4 * m + 3] = k4.w;
                sk += s[4 * m] * k4.x + s[4 * m + 1] * k4.y + s[4 * m + 2] * k4.z + s[4 * m + 3] * k4.w;
                sq += s[4 * m] * q4.x + s[4 * m + 1] * q4.y + s[4 * m + 2] * q4.z + s[4 * m + 3] * q4.w;
            }
            sk += __shfl_xor_sync(0xffffffffu, sk, 1);
            sq += __shfl_xor_sync(0xffffffffu, sq, 1);
            sk += __shfl_xor_sync(0xffffffffu, sk, 2);
            sq += __shfl_xor_sync(0xffffffffu, sq, 2);
            const float a = expf(C.g[tt]);
            const float delta = C.b[tt] * (C.v[tt][cl] - a * sk);
#pragma unroll
            for (int r = 0; r < RL; ++r) s[r] = a * s[r] + kr[r] * delta;
            if (qd == 0) out[((size_t) (ci * TC + tt) * Hv + h) * S + col] = (a * sq + C.kq[tt] * delta) * scale;
        }
        __syncthreads();
    }
    if (state_out)
#pragma unroll
        for (int m = 0; m < 8; ++m)
#pragma unroll
            for (int e = 0; e < 4; ++e) state_out[((size_t) h * S + row_of(qd, m, e)) * S + col] = s[4 * m + e];
}

// I5 cross-slot decode pass (Options::xslot + xslot_mixer): grid (Hv, S / COLS, T), block z = chunk row t = ONE
// decode step of slot row_slot[t], whose state is state_by_slot[row_slot[t]] (read and written in place). The math
// below is delta_rule_kernel's, token for token, so row t gets what delta_rule(T = 1) on that slot gives.
__global__ __launch_bounds__(WARPS * 32) void delta_rule_rows_kernel(const float * __restrict__ q,
                                                                    const float * __restrict__ k,
                                                                    const float * __restrict__ v,
                                                                    const float * __restrict__ g,
                                                                    const float * __restrict__ beta,
                                                                    float * const * state_by_slot, const int * row_slot,
                                                                    float * __restrict__ out, int Hk, int Hv)
{
    __shared__ __align__(16) Chunk ch[2];
    const int t = blockIdx.z, h = blockIdx.x, hk = h % Hk, lane = threadIdx.x % 32, wid = threadIdx.x / 32;
    const int qd = lane & 3, cl = wid * CW + (lane >> 2);
    const int col = blockIdx.y * COLS + cl;
    float * st = state_by_slot[row_slot[t]];
    float s[RL];
#pragma unroll
    for (int m = 0; m < 8; ++m)
#pragma unroll
        for (int e = 0; e < 4; ++e)
            s[4 * m + e] = st ? st[((size_t) h * S + row_of(qd, m, e)) * S + col] : 0.f;
    const float scale = rsqrtf((float) S);

    if (threadIdx.x < S / 4) {   // the row's k, q (32 float4)
        const int e = threadIdx.x * 4;
        cp16(&ch[0].k[0][e], k + ((size_t) t * Hk + hk) * S + e);
        cp16(&ch[0].q[0][e], q + ((size_t) t * Hk + hk) * S + e);
    }
    if (threadIdx.x < COLS / 4)   // the block's columns of the row's v
        cp16(&ch[0].v[0][threadIdx.x * 4], v + ((size_t) t * Hv + h) * S + blockIdx.y * COLS + threadIdx.x * 4);
    if (threadIdx.x == 0) {
        cp4(&ch[0].g[0], g + (size_t) t * Hv + h);
        cp4(&ch[0].b[0], beta + (size_t) t * Hv + h);
    }
    asm volatile("cp.async.commit_group;\n" ::);
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();
    Chunk & C = ch[0];
    if (wid == 0) {   // k.q once per token, one warp (delta_rule_kernel: token 0 goes to warp 0)
        float a = 0.f;
#pragma unroll
        for (int r = 0; r < S / 32; ++r) a += C.k[0][lane + 32 * r] * C.q[0][lane + 32 * r];
#pragma unroll
        for (int m = 16; m; m >>= 1) a += __shfl_xor_sync(0xffffffffu, a, m);
        if (lane == 0) C.kq[0] = a;
    }
    __syncthreads();
    float kr[RL];
    float sk = 0.f, sq = 0.f;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        const float4 k4 = *(const float4 *) &C.k[0][row_of(qd, m, 0)];
        const float4 q4 = *(const float4 *) &C.q[0][row_of(qd, m, 0)];
        kr[4 * m] = k4.x; kr[4 * m + 1] = k4.y; kr[4 * m + 2] = k4.z; kr[4 * m + 3] = k4.w;
        sk += s[4 * m] * k4.x + s[4 * m + 1] * k4.y + s[4 * m + 2] * k4.z + s[4 * m + 3] * k4.w;
        sq += s[4 * m] * q4.x + s[4 * m + 1] * q4.y + s[4 * m + 2] * q4.z + s[4 * m + 3] * q4.w;
    }
    sk += __shfl_xor_sync(0xffffffffu, sk, 1);
    sq += __shfl_xor_sync(0xffffffffu, sq, 1);
    sk += __shfl_xor_sync(0xffffffffu, sk, 2);
    sq += __shfl_xor_sync(0xffffffffu, sq, 2);
    const float a = expf(C.g[0]);
    const float delta = C.b[0] * (C.v[0][cl] - a * sk);
#pragma unroll
    for (int r = 0; r < RL; ++r) s[r] = a * s[r] + kr[r] * delta;
    if (qd == 0) out[((size_t) t * Hv + h) * S + col] = (a * sq + C.kq[0] * delta) * scale;
    if (st)
#pragma unroll
        for (int m = 0; m < 8; ++m)
#pragma unroll
            for (int e = 0; e < 4; ++e) st[((size_t) h * S + row_of(qd, m, e)) * S + col] = s[4 * m + e];
}

// X3.2 port of TensorFold's fn_gdn_chain_tpr (zig/kernels/cuda/flashnext_gdn_tpr.cuh, gdn_tpr::chain, Apache-2.0;
// attribution: TensorFold authors). Adaptations for TRUSS: head dim fixed S=128 (ours), fp32 state fmt only,
// output bf16 rounding dropped (fp32 out, 1/sqrt(S) applied here instead of in their front kernel), ST16=true
// store path kept. Decay arrives exponentiated in gb pairs (see make_gb).
template <int TPR>
__device__ __forceinline__ float tpr_tree(float (&x)[32 / TPR])
{
#pragma unroll
    for (int h = 16 / TPR; h >= 1; h >>= 1)
#pragma unroll
        for (int i = 0; i < h; ++i) x[i] = x[i] + x[i + h];
    float r = x[0];
#pragma unroll
    for (int m = TPR / 2; m >= 1; m >>= 1) r = r + __shfl_xor_sync(0xffffffffu, r, m);
    return r;
}

// X3.2 S12 port of TensorFold's rows8 chain core (flashnext_gdn_rows8.cuh gdn_r8::chain, non-LATE,
// one row; Apache-2.0, attribution in file header): 8 threads per state row, register state, tree<8>
// reductions (tpr_tree above). Adaptations for TRUSS: T==1 only (rows=1), fp32 state in OUR layout
// [value head][key][value] (TF transposes at its boundary; scalar strided accesses here, no ldcs),
// g/beta separate arrays (TF: gb pairs, already expf'd decay), hk = hv % Hk (TRUSS contract), out
// fp32 scaled by rsqrt(S) as delta_rule does (TF folds the scale into qn in its front and rounds bf16).
__global__ void __launch_bounds__(128) delta_rule_rows8_kernel(const float * __restrict__ q,
                                                               const float * __restrict__ k,
                                                               const float * __restrict__ v,
                                                               const float * __restrict__ g,
                                                               const float * __restrict__ beta,
                                                               const float * __restrict__ state_in,
                                                               float * __restrict__ state_out,
                                                               float * __restrict__ out, int Hk, int Hv)
{
    constexpr int T8 = 8, L8 = 32 / T8;
    const int hv = blockIdx.x, hk = hv % Hk;
    const int row = blockIdx.y * 16 + threadIdx.x / T8, t = threadIdx.x % T8;   // row = value dim
    const size_t sb = (size_t) hv * S * S + (size_t) row;   // state [hv][key][value]: key stride S, value = row
    float s[L8][4];
#pragma unroll
    for (int l = 0; l < L8; ++l)
#pragma unroll
        for (int i = 0; i < 4; ++i) s[l][i] = state_in[sb + (size_t) ((l * T8 + t) * 4 + i) * S];
    float4 k4[L8], q4[L8];
#pragma unroll
    for (int l = 0; l < L8; ++l) {
        k4[l] = *reinterpret_cast<const float4 *>(k + ((size_t) hk) * S + (l * T8 + t) * 4);
        q4[l] = *reinterpret_cast<const float4 *>(q + ((size_t) hk) * S + (l * T8 + t) * 4);
    }
    const float a = expf(g[hv]);
    float x[L8];
#pragma unroll
    for (int l = 0; l < L8; ++l) {
        const float kk[4] = { k4[l].x, k4[l].y, k4[l].z, k4[l].w };
        float kv;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            s[l][i] *= a;
            const float p = s[l][i] * kk[i];
            kv = i == 0 ? p : kv + p;
        }
        x[l] = kv;
    }
    const float delta = (v[(size_t) hv * S + row] - (tpr_tree<T8>(x) + 0.0f)) * beta[hv];
#pragma unroll
    for (int l = 0; l < L8; ++l) {
        const float kk[4] = { k4[l].x, k4[l].y, k4[l].z, k4[l].w };
        const float qq[4] = { q4[l].x, q4[l].y, q4[l].z, q4[l].w };
        float o;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            s[l][i] += kk[i] * delta;
            const float p = s[l][i] * qq[i];
            o = i == 0 ? p : o + p;
        }
        x[l] = o;
    }
    const float o_all = (tpr_tree<T8>(x) + 0.0f) * rsqrtf((float) S);
    if (t == 0) out[(size_t) hv * S + row] = o_all;
#pragma unroll
    for (int l = 0; l < L8; ++l)
#pragma unroll
        for (int i = 0; i < 4; ++i) state_out[sb + (size_t) ((l * T8 + t) * 4 + i) * S] = s[l][i];
}

template <int NK, int NV, int TPR, int STEPS>
__global__ void __launch_bounds__(4 * S) delta_rule_tpr_kernel(const float * __restrict__ qn,
                                                               const float * __restrict__ kn,
                                                               const float * __restrict__ v,
                                                               const float * __restrict__ gb,
                                                               const float * state_in, float * state_out, int rows,
                                                               float * __restrict__ ys_out, int range)
{
    constexpr int L = 32 / TPR;
    constexpr int UN = S + S / 4 + 2;
    constexpr int ROWB = 4 * S * 4 + S * 4 + 16;
    extern __shared__ __align__(16) unsigned char smem[];
    const int vu = range / 4;
    const int fr0 = blockIdx.x * range, fr1 = min(fr0 + range, NV * S), hv0 = fr0 / S, hv1 = (fr1 - 1) / S;
    const int lrow = threadIdx.x / TPR, t = threadIdx.x % TPR;
    const bool live = lrow < range && fr0 + lrow < fr1;
    const int frow = live ? fr0 + lrow : fr1 - 1, j = frow / S - hv0;
    const size_t sbase = (size_t) frow * S;
    float s[L][4];
    if (state_in) {
        // TF state rows are [value][key]; TRUSS state is [key][value] per head: transpose at the boundary (once).
        const int hv = frow / S, vcol = frow % S;
#pragma unroll
        for (int l = 0; l < L; ++l)
#pragma unroll
            for (int i = 0; i < 4; ++i) s[l][i] = state_in[((size_t) hv * S + (l * TPR + t) * 4 + i) * S + vcol];
    } else {
#pragma unroll
        for (int l = 0; l < L; ++l)
            for (int i = 0; i < 4; ++i) s[l][i] = 0.f;
    }
    const float scale = rsqrtf((float) S);
    auto load = [&](int buf, int r0) {
        unsigned char * base = smem + buf * STEPS * ROWB;
        const int n = min(STEPS, rows - r0);
        for (int c = threadIdx.x; c < n * UN; c += 4 * S) {
            const int r = c / UN, u = c % UN, rr = r0 + r;
            unsigned char * d = base + r * ROWB;
            if (u < S) {   // k slot 0, k slot 1, q slot 0, q slot 1
                const int which = u >> 5, hk = ((which & 1) ? hv1 : hv0) % NK;   // TRUSS contract h%Hk (TF groups hv/(NV/NK))
                cp16(d + which * S * 4 + (u & 31) * 16, (which < 2 ? kn : qn) + ((size_t) rr * NK + hk) * S + (u & 31) * 4);
            } else if (u < S + S / 4) {
                if (u - S < vu)
                    cp16(d + 4 * S * 4 + (u - S) * 16, v + (size_t) rr * NV * S + min(fr0 + (u - S) * 4, NV * S - 4));
            } else {
                const int slot = u - S - S / 4;
                cp4(d + 4 * S * 4 + S * 4 + slot * 8, gb + ((size_t) rr * NV + (slot ? hv1 : hv0)) * 2);
                cp4(d + 4 * S * 4 + S * 4 + slot * 8 + 4, gb + ((size_t) rr * NV + (slot ? hv1 : hv0)) * 2 + 1);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    const int batches = (rows + STEPS - 1) / STEPS;
    if (batches > 0) load(0, 0);
    for (int bi = 0; bi < batches; ++bi) {
        if (bi + 1 < batches) {
            load((bi + 1) & 1, (bi + 1) * STEPS);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
        const unsigned char * base = smem + (bi & 1) * STEPS * ROWB;
        const int r0 = bi * STEPS, n = min(STEPS, rows - r0);
        for (int rr = 0; rr < n; ++rr) {
            const unsigned char * d = base + rr * ROWB;
            const unsigned char * kd = d + j * S * 4;
            const unsigned char * qd = d + (2 + j) * S * 4;
            const float vv = reinterpret_cast<const float *>(d + 4 * S * 4)[frow - fr0];
            const float2 gbv = *reinterpret_cast<const float2 *>(d + 4 * S * 4 + S * 4 + j * 8);
            const float g = gbv.x, beta = gbv.y;
            float x[L];
#pragma unroll
            for (int l = 0; l < L; ++l) {
                const float4 k4 = *reinterpret_cast<const float4 *>(kd + (l * TPR + t) * 16);
                const float kk[4] = { k4.x, k4.y, k4.z, k4.w };
                float kv = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    s[l][i] = s[l][i] * g;
                    kv = kv + s[l][i] * kk[i];
                }
                x[l] = kv;
            }
            const float kv = tpr_tree<TPR>(x);
            const float delta = (vv - kv) * beta;
#pragma unroll
            for (int l = 0; l < L; ++l) {
                const float4 k4 = *reinterpret_cast<const float4 *>(kd + (l * TPR + t) * 16);
                const float4 q4 = *reinterpret_cast<const float4 *>(qd + (l * TPR + t) * 16);
                const float kk[4] = { k4.x, k4.y, k4.z, k4.w }, qq[4] = { q4.x, q4.y, q4.z, q4.w };
                float o = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    s[l][i] = s[l][i] + kk[i] * delta;
                    o = o + s[l][i] * qq[i];
                }
                x[l] = o;
            }
            const float o = tpr_tree<TPR>(x);
            if (live && t == 0) ys_out[(size_t) (r0 + rr) * NV * S + frow] = o * scale;
        }
        __syncthreads();
    }
    if (state_out && live) {
        const int hv = frow / S, vcol = frow % S;
#pragma unroll
        for (int l = 0; l < L; ++l)
#pragma unroll
            for (int i = 0; i < 4; ++i) state_out[((size_t) hv * S + (l * TPR + t) * 4 + i) * S + vcol] = s[l][i];
    }
}

// X3.2 port of TensorFold's chain_kh_bf16 geometry (flashnext_gdn_tpr.cuh:574, Apache-2.0), adapted to TRUSS:
// NK=16/NV=32, cpk CTAs per key head (5 -> 80 CTAs on the 3090), MAX_ROWS=64, STEPS=32, one k/q slot per key
// head, fp32 v (THEIR bf16 v segment is 2x smaller; ours costs ROWB 1296 B vs their 1168 B), direct fp32 ys stores
// (no bf16 staging flush), value heads hk and hk+16 share key head hk (TRUSS h%Hk contract; TF pairs 2hk/2hk+1),
// state transposed at the boundaries (TF state is [value][key], TRUSS [key][value]).
__device__ __forceinline__ void cp8(void * dst, const void * src)
{
    const unsigned d = (unsigned) __cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(d), "l"(src));
}

__device__ __forceinline__ float kh_step(float (&s)[8][4], const unsigned char * d, int lrow, int t, int slot)
{
    constexpr int TPR = 4, L = 8, MAX_ROWS = 64;
    const float4 * kd4 = reinterpret_cast<const float4 *>(d);
    const float4 * qd4 = reinterpret_cast<const float4 *>(d + S * 4);
    const float vv = reinterpret_cast<const float *>(d + 2 * S * 4)[lrow];
    const float2 gbv = *reinterpret_cast<const float2 *>(d + 2 * S * 4 + MAX_ROWS * 4 + slot * 8);
    float4 k4[L];
#pragma unroll
    for (int l = 0; l < L; ++l) k4[l] = kd4[l * TPR + t];
#pragma unroll
    for (int l = 0; l < L; ++l)
        for (int i = 0; i < 4; ++i) s[l][i] = s[l][i] * gbv.x;
    float x[L], p1[L];
#pragma unroll
    for (int l = 0; l < L; ++l) { x[l] = s[l][0] * k4[l].x; p1[l] = s[l][1] * k4[l].y; }
#pragma unroll
    for (int l = 0; l < L; ++l) x[l] = x[l] + p1[l];
#pragma unroll
    for (int l = 0; l < L; ++l) p1[l] = s[l][2] * k4[l].z;
#pragma unroll
    for (int l = 0; l < L; ++l) x[l] = x[l] + p1[l];
#pragma unroll
    for (int l = 0; l < L; ++l) p1[l] = s[l][3] * k4[l].w;
#pragma unroll
    for (int l = 0; l < L; ++l) x[l] = x[l] + p1[l];
    const float delta = (vv - tpr_tree<TPR>(x)) * gbv.y;
    float4 q4[L];
#pragma unroll
    for (int l = 0; l < L; ++l) q4[l] = qd4[l * TPR + t];
#pragma unroll
    for (int l = 0; l < L; ++l) {
        s[l][0] = s[l][0] + k4[l].x * delta;
        s[l][1] = s[l][1] + k4[l].y * delta;
        s[l][2] = s[l][2] + k4[l].z * delta;
        s[l][3] = s[l][3] + k4[l].w * delta;
    }
#pragma unroll
    for (int l = 0; l < L; ++l) { x[l] = s[l][0] * q4[l].x; p1[l] = s[l][1] * q4[l].y; }
#pragma unroll
    for (int l = 0; l < L; ++l) x[l] = x[l] + p1[l];
#pragma unroll
    for (int l = 0; l < L; ++l) p1[l] = s[l][2] * q4[l].z;
#pragma unroll
    for (int l = 0; l < L; ++l) x[l] = x[l] + p1[l];
#pragma unroll
    for (int l = 0; l < L; ++l) p1[l] = s[l][3] * q4[l].w;
#pragma unroll
    for (int l = 0; l < L; ++l) x[l] = x[l] + p1[l];
    return tpr_tree<TPR>(x);
}

__maxnreg__(192) __global__ void delta_rule_kh_kernel(const float * __restrict__ qn,
                                                               const float * __restrict__ kn,
                                                               const float * __restrict__ v,
                                                               const float * __restrict__ gb, const float * state_in,
                                                               float * state_out, int rows, float * __restrict__ ys_out,
                                                               int cpk)
{
    constexpr int NK = 16, NV = 32, MAX_ROWS = 64, STEPS = 32, TPR = 4, L = 8, UNROLL = 16;
    constexpr int ROWB = 2 * S * 4 + MAX_ROWS * 4 + 16;
    extern __shared__ __align__(16) unsigned char smem[];
    const int hk = blockIdx.x / cpk;
    const int sub = blockIdx.x - hk * cpk;
    const int hv0 = hk, hv1 = hk + NK;
    const int base_u = 32 / cpk;
    const int rem_u = 32 - base_u * cpk;
    const int u0 = sub * base_u + (sub < rem_u ? sub : rem_u);
    const int nq = base_u + (sub < rem_u ? 1 : 0);
    const int lrow = threadIdx.x >> 2;
    const int t = threadIdx.x & 3;
    const int warp = threadIdx.x >> 5;
    const bool warp_live = warp < nq;
    const int u_warp = u0 + warp;
    const int slot = (u_warp >= 16) ? 1 : 0;
    const int hv_w = slot ? hv1 : hv0;
    const int frow = hv_w * S + (slot ? (u_warp - 16) * 8 : u_warp * 8) + (lrow & 7);
    const float scale = rsqrtf((float) S);
    float s[L][4];
    if (warp_live && state_in) {
        const int hv = frow / S, vcol = frow % S;
#pragma unroll
        for (int l = 0; l < L; ++l)
#pragma unroll
            for (int i = 0; i < 4; ++i) s[l][i] = state_in[((size_t) hv * S + (l * TPR + t) * 4 + i) * S + vcol];
    } else if (warp_live) {
#pragma unroll
        for (int l = 0; l < L; ++l)
            for (int i = 0; i < 4; ++i) s[l][i] = 0.f;
    }
    auto load = [&](int buf, int r0) {
        unsigned char * base = smem + buf * STEPS * ROWB;
        const int n = min(STEPS, rows - r0);
        for (int c = threadIdx.x; c < (n << 6); c += blockDim.x) {
            const int r = c >> 6;
            const int u = c & 63;
            const int rr = r0 + r;
            cp16(base + r * ROWB + u * 16, (u < 32 ? kn : qn) + ((size_t) rr * NK + hk) * S + (u & 31) * 4);
        }
        for (int c = threadIdx.x; c < n * (2 * nq + 2); c += blockDim.x) {
            const int r = c / (2 * nq + 2);
            const int u = c % (2 * nq + 2);
            const int rr = r0 + r;
            if (u < 2 * nq) {
                const int w = u >> 1, half = u & 1, uu = u0 + w;
                const int hv = (uu >= 16) ? hv1 : hv0;
                const int row0 = (uu >= 16 ? uu - 16 : uu) * 8 + half * 4;
                cp16(base + r * ROWB + 2 * S * 4 + u * 16, v + ((size_t) rr * NV + hv) * S + row0);
            } else {
                const int sl = u - 2 * nq;
                cp8(base + r * ROWB + 2 * S * 4 + MAX_ROWS * 4 + sl * 8, gb + ((size_t) rr * NV + (sl ? hv1 : hv0)) * 2);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    // S2b C4: TF chain_kh_bf16 ys staging (flashnext_gdn_tpr.cuh:583,647-653,661-699), fp32 adaptation:
    // ys staged in smem (2 stages x STEPS x MAX_ROWS fp32 after the double-buffered input tiles) and
    // flushed coalesced (2x float4/thread) overlapped with the next batch's load latency. Same values.
    float * ys_smem = reinterpret_cast<float *>(smem + 2 * STEPS * ROWB);
    const int flush_rr = threadIdx.x / nq;
    const int flush_u = threadIdx.x - flush_rr * nq;
    const int fuu = u0 + flush_u;
    const int fhv = (fuu >= 16) ? hv1 : hv0;
    const int fcol = fhv * S + (fuu >= 16 ? fuu - 16 : fuu) * 8;
    auto flush_ys = [&](int buf, int prev_r0, int prev_n) {
        if (flush_rr < prev_n) {
            const float4 * src = reinterpret_cast<const float4 *>(ys_smem + buf * STEPS * MAX_ROWS + flush_rr * MAX_ROWS + flush_u * 8);
            float4 * dst = reinterpret_cast<float4 *>(ys_out + (size_t) (prev_r0 + flush_rr) * NV * S + fcol);
            dst[0] = src[0];
            dst[1] = src[1];
        }
    };
    const int batches = (rows + STEPS - 1) / STEPS;
    if (batches > 0) load(0, 0);
    for (int bi = 0; bi < batches; ++bi) {
        if (bi + 1 < batches) {
            load((bi + 1) & 1, (bi + 1) * STEPS);
            if (bi > 0) flush_ys((bi - 1) & 1, (bi - 1) * STEPS, STEPS);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            if (bi > 0) flush_ys((bi - 1) & 1, (bi - 1) * STEPS, STEPS);
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
        const unsigned char * base = smem + (bi & 1) * STEPS * ROWB;
        float * ys_cur = ys_smem + (bi & 1) * STEPS * MAX_ROWS;
        const int r0 = bi * STEPS, n = min(STEPS, rows - r0);
        if (warp_live) {
            int rr = 0;
            for (; rr + UNROLL <= n; rr += UNROLL) {
                float ob[UNROLL];
#pragma unroll
                for (int u = 0; u < UNROLL; ++u) ob[u] = kh_step(s, base + (rr + u) * ROWB, lrow, t, slot);
                if (t == 0) {
#pragma unroll
                    for (int u = 0; u < UNROLL; ++u) ys_cur[(rr + u) * MAX_ROWS + lrow] = ob[u] * scale;
                }
            }
            for (; rr < n; ++rr) {
                const float o = kh_step(s, base + rr * ROWB, lrow, t, slot);
                if (t == 0) ys_cur[rr * MAX_ROWS + lrow] = o * scale;
            }
        }
        __syncthreads();
    }
    if (batches > 0) {
        const int last_r0 = (batches - 1) * STEPS;
        flush_ys((batches - 1) & 1, last_r0, rows - last_r0);
    }
    if (warp_live && state_out) {
        const int hv = frow / S, vcol = frow % S;
#pragma unroll
        for (int l = 0; l < L; ++l)
#pragma unroll
            for (int i = 0; i < 4; ++i) state_out[((size_t) hv * S + (l * TPR + t) * 4 + i) * S + vcol] = s[l][i];
    }
}

__global__ void make_gb_kernel(const float * __restrict__ g, const float * __restrict__ beta, float * __restrict__ gb,
                               int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    gb[2 * i] = expf(g[i]);
    gb[2 * i + 1] = beta[i];
}

}  // namespace

void delta_rule_rows(const float * q, const float * k, const float * v, const float * g, const float * beta,
                     float * const * state_by_slot, const int * row_slot, float * out, int T, int Hk, int Hv,
                     cudaStream_t stream)
{
    if (Hv % Hk) throw std::runtime_error("gdn::delta_rule_rows: value heads must be a multiple of key heads");
    delta_rule_rows_kernel<<<dim3(Hv, S / COLS, T), WARPS * 32, 0, stream>>>(q, k, v, g, beta, state_by_slot, row_slot,
                                                                            out, Hk, Hv);
    TRUSS_CUDA(cudaGetLastError());
}

void make_gb(const float * g, const float * beta, float * gb, int n, cudaStream_t stream)
{
    make_gb_kernel<<<(n + 255) / 256, 256, 0, stream>>>(g, beta, gb, n);
    TRUSS_CUDA(cudaGetLastError());
}

void delta_rule_gb(const float * q, const float * k, const float * v, const float * gb, const float * state_in,
                   float * state_out, float * out, int T, int Hk, int Hv, cudaStream_t stream)
{
    if (Hv % Hk) throw std::runtime_error("gdn::delta_rule_gb: value heads must be a multiple of key heads");
    constexpr int TPR = 4;
    constexpr int ROWB = 4 * S * 4 + S * 4 + 16;
    static const int range = [] { const char * e = std::getenv("TRUSS_GDN_TPR_RANGE"); return e ? std::atoi(e) : 64; }();
    constexpr int STEPS = 16;   // 2*32*ROWB would exceed the 99 KiB smem/block cap (their kh48 halves ROWB instead)
    constexpr int SMEM = 2 * STEPS * ROWB;
    auto launch = [&](auto kern) {
        static bool init = false;
        if (!init) {
            TRUSS_CUDA(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
            init = true;
        }
        kern<<<(Hv * S + range - 1) / range, 4 * S, SMEM, stream>>>(q, k, v, gb, state_in, state_out, T, out, range);
    };
    if (Hk == 16 && Hv == 32) {
        static const int cpk = [] { const char * e = std::getenv("TRUSS_GDN_TPR_CPK"); return e ? std::atoi(e) : 5; }();
        constexpr int KH_ROW = 2 * S * 4 + 64 * 4 + 16;
        constexpr int KH_SMEM = 2 * 32 * KH_ROW + 2 * 32 * 64 * (int) sizeof(float);  // + fp32 ys staging (S2b C4)
        static const bool init_kh = [] {
            TRUSS_CUDA(cudaFuncSetAttribute(delta_rule_kh_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, KH_SMEM));
            return true;
        }();
        (void) init_kh;
        // S2b C2: launch only live warps (TF zig launcher: 224 thr at cpk=5 = 7 warps; warp 7 was never
        // warp_live). Load loops step by blockDim.x so coverage is unchanged.
        const int kh_threads = 32 * ((32 + cpk - 1) / cpk);
        delta_rule_kh_kernel<<<16 * cpk, kh_threads, KH_SMEM, stream>>>(q, k, v, gb, state_in, state_out, T, out, cpk);
    }
    else if (Hk == 16 && Hv == 48) launch(delta_rule_tpr_kernel<16, 48, TPR, STEPS>);
    else throw std::runtime_error("gdn::delta_rule_gb: only (16,32) and (16,48) shapes ported");
    TRUSS_CUDA(cudaGetLastError());
}

void delta_rule(const float * q, const float * k, const float * v, const float * g, const float * beta,
                const float * state_in, float * state_out, float * out, int T, int Hk, int Hv, cudaStream_t stream)
{
    if (Hv % Hk) throw std::runtime_error("gdn::delta_rule: value heads must be a multiple of key heads");
    delta_rule_kernel<<<dim3(Hv, S / COLS), WARPS * 32, 0, stream>>>(q, k, v, g, beta, state_in, state_out, out, T, Hk,
                                                                     Hv);
    TRUSS_CUDA(cudaGetLastError());
}

void delta_rule(const float * q, const float * k, const float * v, const float * g, const float * beta, float * state,
                float * out, int T, int Hk, int Hv, cudaStream_t stream)
{
    delta_rule(q, k, v, g, beta, state, state, out, T, Hk, Hv, stream);
}

void delta_rule_rows8(const float * q, const float * k, const float * v, const float * g, const float * beta,
                      const float * state_in, float * state_out, float * out, int Hk, int Hv, cudaStream_t stream)
{
    delta_rule_rows8_kernel<<<dim3(Hv, S / 16), 128, 0, stream>>>(q, k, v, g, beta, state_in, state_out, out, Hk, Hv);
    TRUSS_CUDA(cudaGetLastError());
}

}  // namespace truss::gdn

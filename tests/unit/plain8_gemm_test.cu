// X3.2 E4c.3: plain8 producer + GEMM + gemv vs host references.
//  - producer: amax vs a host double FWHT (signs + butterfly stages), xq codes feed the GEMM check below.
//  - GEMM: bit-exact vs the int64 host form computed from the produced codes (acc = sum u8*xq over int64,
//    z = (acc - 128*xsum) * (xamax * g * srow) in fp32, g = 1/(127 sqrt(block))) -- the epi_z form of
//    TensorFold FORMAT 9.3 for plain8 centre 128.
//  - gemv: fp32 rotated activations vs host double reference (tol 1e-4 rel).
// usage: plain8_gemm_test [rows=128]
#include "core/cuda_check.h"
#include "kernels/dense/plain8_gemm.cuh"
#include "kernels/hc/hc_prefill.cuh"   // X3.2 S4b.2: collapse reference path
#include "kernels/ffn/ffn_ops.cuh"       // X3.2 S4c: swiglu reference
#include "kernels/gdn/gdn_prepare.cuh"   // X3.2 S4c: output_norm reference
#include "kernels/ds41/attn_ops.cuh"     // X3.2 S4c: to_half reference

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace truss;

namespace {

int block_of(int n)
{
    int b = 1;
    while (n % (b * 2) == 0 && b * 2 <= 4096) b *= 2;
    return b;
}

size_t pack_off(int blk, int kt, int h, int ch, int k)
{
    const int wr = (ch >> 3) & 1, i = (ch >> 1) & 3, half = ch & 1, g = ch >> 4, t = k >> 4;
    const int p = 256 * wr + 64 * i + 32 * half + 4 * g + t;
    return (((size_t) blk * kt + h) * 512 + p) * 16 + ((k >> 2) & 3) * 4 + (k & 3);
}

struct Case {
    int in, out;
};

int run_case(const Case & cs, int rows, std::mt19937 & rng, bool exact_gemm)
{
    const int K = cs.in, N = cs.out, kt = K / 64, nblk = N / 128, bs = block_of(K);
    std::uniform_int_distribution<int> bd(0, 255);
    std::vector<uint8_t> packed((size_t) nblk * kt * 8192);
    std::vector<uint8_t> codes((size_t) N * K);   // logical [out][in] u8 view for the host reference
    for (int blk = 0; blk < nblk; ++blk)
        for (int h = 0; h < kt; ++h)
            for (int ch = 0; ch < 128; ++ch)
                for (int k = 0; k < 64; ++k) {
                    const uint8_t v = (uint8_t) bd(rng);
                    packed[pack_off(blk, kt, h, ch, k)] = v;
                    codes[(size_t) (blk * 128 + ch) * K + h * 64 + k] = v;
                }
    std::uniform_real_distribution<float> sd(0.002f, 0.02f);
    std::vector<half> srow(N);
    for (auto & s : srow) s = __float2half(sd(rng));
    std::vector<float> xf((size_t) rows * K);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto & v : xf) v = nd(rng);
    std::vector<half> xh(xf.size());
    for (size_t i = 0; i < xf.size(); ++i) xh[i] = __float2half(xf[i]);
    for (size_t i = 0; i < xf.size(); ++i) xf[i] = __half2float(xh[i]);   // host ref sees fp16 values
    // random sign bits for block bs (bit 1 = negate), as the loader uploads
    std::vector<uint32_t> signs((bs + 31) / 32);
    for (auto & s : signs) s = (uint32_t) rng();

    uint8_t * dw;
    half * dsr, * dxh, * dxrot;
    int8_t * dxq;
    float * dxamax, * dy;
    int * dxsum;
    uint32_t * dsgn;
    TRUSS_CUDA(cudaMalloc(&dw, packed.size()));
    TRUSS_CUDA(cudaMalloc(&dsr, N * 2));
    TRUSS_CUDA(cudaMalloc(&dxh, xh.size() * 2));
    TRUSS_CUDA(cudaMalloc(&dxq, xh.size()));
    TRUSS_CUDA(cudaMalloc(&dxamax, (size_t) rows * 4));
    TRUSS_CUDA(cudaMalloc(&dxsum, (size_t) rows * 4));
    TRUSS_CUDA(cudaMalloc(&dxrot, xh.size() * 2));
    TRUSS_CUDA(cudaMalloc(&dy, (size_t) rows * N * 4));
    TRUSS_CUDA(cudaMalloc(&dsgn, signs.size() * 4));
    TRUSS_CUDA(cudaMemcpy(dw, packed.data(), packed.size(), cudaMemcpyHostToDevice));
    TRUSS_CUDA(cudaMemcpy(dsr, srow.data(), N * 2, cudaMemcpyHostToDevice));
    TRUSS_CUDA(cudaMemcpy(dxh, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice));
    TRUSS_CUDA(cudaMemcpy(dsgn, signs.data(), signs.size() * 4, cudaMemcpyHostToDevice));
    const dense::Plain8Matrix M{ dw, dsr, K, N };

    // host rotated activations (double FWHT with signs, unnormalized) + amax per row
    std::vector<double> xr(xf.size());
    std::vector<double> amax_ref(rows, 0.0);
    for (int r = 0; r < rows; ++r) {
        double * dst = &xr[(size_t) r * K];
        for (int i = 0; i < K; ++i) dst[i] = xf[(size_t) r * K + i];
        for (int base = 0; base < K; base += bs) {
            for (int j = 0; j < bs; ++j)
                if ((signs[(base + j) >> 5] >> ((base + j) & 31)) & 1u) dst[base + j] = -dst[base + j];
            for (int h = 1; h < bs; h <<= 1)
                for (int i = 0; i < bs; ++i)
                    if (!(i & h)) {
                        const double a = dst[base + i], b = dst[base + i + h];
                        dst[base + i] = a + b;
                        dst[base + i + h] = a - b;
                    }
        }
        for (int i = 0; i < K; ++i) amax_ref[r] = std::max(amax_ref[r], std::fabs(dst[i]));
    }

    int fails = 0;
    // producer + GEMM (exact vs int64 from produced codes)
    dense::plain8_produce(dxh, rows, K, dsgn, dxq, dxamax, dxsum, nullptr);
    dense::plain8_gemm(M, dxq, dxamax, dxsum, rows, dy, nullptr);
    TRUSS_CUDA(cudaDeviceSynchronize());
    {
        std::vector<int8_t> xq(xf.size());
        std::vector<float> amax(rows);
        std::vector<int> xsum(rows);
        std::vector<float> y((size_t) rows * N);
        TRUSS_CUDA(cudaMemcpy(xq.data(), dxq, xq.size(), cudaMemcpyDeviceToHost));
        TRUSS_CUDA(cudaMemcpy(amax.data(), dxamax, amax.size() * 4, cudaMemcpyDeviceToHost));
        TRUSS_CUDA(cudaMemcpy(xsum.data(), dxsum, xsum.size() * 4, cudaMemcpyDeviceToHost));
        TRUSS_CUDA(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
        double amax_rel = 0;
        for (int r = 0; r < rows; ++r) amax_rel = std::max(amax_rel, std::fabs(amax[r] - amax_ref[r]) / amax_ref[r]);
        {   // xq codes vs host quantizer (round(xr * 127/amax) from the double rotation): catches packing bugs
            size_t xq_diff = 0, xq_big = 0;
            int shown = 0;
            for (int r = 0; r < rows; ++r) {
                const double s = amax_ref[r] > 0 ? 127.0 / amax_ref[r] : 0.0;
                for (int i = 0; i < K; ++i) {
                    long want = lrint(xr[(size_t) r * K + i] * s);
                    want = want < -127 ? -127 : (want > 127 ? 127 : want);
                    const int got = xq[(size_t) r * K + i];
                    if (got != want) {
                        ++xq_diff;
                        if (std::labs((long) got - want) > 1) ++xq_big;
                        if (shown++ < 3)
                            std::printf("  xq mismatch r=%d i=%d got %d want %ld (xr %.6f amax %.6f)\n", r, i, got, want,
                                        xr[(size_t) r * K + i], amax_ref[r]);
                    }
                }
            }
            std::printf("in %d x out %d producer xq differ %zu/%zu (big %zu) %s\n", K, N, xq_diff, xf.size(), xq_big,
                        xq_big == 0 ? "PASS" : "FAIL");
            fails += xq_big != 0;
        }
        const float gfac = 1.0f / (127.0f * sqrtf((float) bs));
        int64_t exact = 0;
        const size_t tot = (size_t) rows * N;
        for (int r = 0; r < rows; ++r) {
            const float cx = 128.0f * (float) xsum[r];
            const float mg = amax[r] * gfac;
            for (int c = 0; c < N; ++c) {
                int64_t acc = 0;
                const uint8_t * wrow = &codes[(size_t) c * K];
                const int8_t * xrow = &xq[(size_t) r * K];
                for (int k = 0; k < K; ++k) acc += (int64_t) wrow[k] * (int64_t) xrow[k];
                const float z = (float(acc) - cx) * (mg * __half2float(srow[c]));
                exact += z == y[(size_t) r * N + c];
            }
        }
        const bool ok = exact_gemm ? (exact == (int64_t) tot) : true;
        std::printf("in %d x out %d rows %d producer amax rel %.2e | GEMM exact %lld/%zu %s\n", K, N, rows, amax_rel,
                    (long long) exact, tot, ok ? "PASS" : "FAIL");
        fails += !ok || amax_rel > 1e-4;
        if (!ok) {   // show the first mismatch for debugging
            for (int r = 0; r < rows; ++r)
                for (int c = 0; c < N; ++c) {
                    const float cx = 128.0f * (float) xsum[r];
                    const float mg = amax[r] * gfac;
                    int64_t acc = 0;
                    for (int k = 0; k < K; ++k) acc += (int64_t) codes[(size_t) c * K + k] * (int64_t) xq[(size_t) r * K + k];
                    const float z = (float(acc) - cx) * (mg * __half2float(srow[c]));
                    if (z != y[(size_t) r * N + c]) {
                        std::printf("  first mismatch r=%d c=%d host %.9g kernel %.9g (acc %lld)\n", r, c, z,
                                    y[(size_t) r * N + c], (long long) acc);
                        r = rows;
                        break;
                    }
                }
        }
    }
    // decode gemv (rot16 + gemv) vs host double reference
    {
        const int dr = rows < 4 ? rows : 4;
        dense::plain8_rot16(dxh, dr, K, dsgn, dxrot, nullptr);
        dense::plain8_gemv(M, dxrot, dr, dy, nullptr);
        TRUSS_CUDA(cudaDeviceSynchronize());
        std::vector<float> y((size_t) dr * N);
        TRUSS_CUDA(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
        // kernel xrot is unnormalized FWHT in fp16; host recomputes from xr (double) rounded to fp16
        std::vector<half> xrh(xr.begin(), xr.begin() + (size_t) dr * K);
        {   // check rot16 output itself vs host (fp32 kernel FWHT vs double: rel err, not bit-exactness)
            std::vector<half> xk((size_t) dr * K);
            TRUSS_CUDA(cudaMemcpy(xk.data(), dxrot, xk.size() * 2, cudaMemcpyDeviceToHost));
            double rn = 0, rd = 0;
            for (size_t i = 0; i < xk.size(); ++i) {
                const double d = (double) __half2float(xk[i]) - (double) __half2float(xrh[i]);
                rn += d * d;
                rd += (double) __half2float(xrh[i]) * (double) __half2float(xrh[i]);
            }
            const double rrel = std::sqrt(rn / rd);
            std::printf("in %d x out %d rot16 rel %.2e %s\n", K, N, rrel, rrel <= 1e-3 ? "PASS" : "FAIL");
            fails += rrel > 1e-3;
        }
        TRUSS_CUDA(cudaMemcpy(dxrot, xrh.data(), xrh.size() * 2, cudaMemcpyHostToDevice));
        // (dxrot now holds host-rounded xrot; recompute gemv only via a second launch)
        dense::plain8_gemv(M, dxrot, dr, dy, nullptr);
        TRUSS_CUDA(cudaDeviceSynchronize());
        TRUSS_CUDA(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
        double num = 0, den = 0;
        const double inv_sqrt = 1.0 / std::sqrt((double) bs);
        for (int r = 0; r < dr; ++r)
            for (int c = 0; c < N; ++c) {
                double acc = 0;
                for (int k = 0; k < K; ++k)
                    acc += (double) ((int) codes[(size_t) c * K + k] - 128) * (double) __half2float(xrh[(size_t) r * K + k]);
                const double ref = acc * (double) __half2float(srow[c]) * inv_sqrt;
                const double d = (double) y[(size_t) r * N + c] - ref;
                num += d * d;
                den += ref * ref;
            }
        const double rel = std::sqrt(num / den);
        std::printf("in %d x out %d gemv rel %.2e %s\n", K, N, rel, rel <= 1e-4 ? "PASS" : "FAIL");
        fails += rel > 1e-4;
    }
    // X3.2 S4b.1: TF t8_u1 decode (engine port) vs int64 from produced codes, rows==1, bit-exact.
    {
        dense::plain8_produce(dxh, 1, K, dsgn, dxq, dxamax, dxsum, nullptr);
        dense::plain8_gemv_u1(M, dxq, dxamax, dxsum, dy, nullptr);
        TRUSS_CUDA(cudaDeviceSynchronize());
        std::vector<int8_t> xq(K);
        std::vector<float> amax(1);
        std::vector<int> xsum(1);
        std::vector<float> y(N);
        TRUSS_CUDA(cudaMemcpy(xq.data(), dxq, (size_t) K * 1, cudaMemcpyDeviceToHost));
        TRUSS_CUDA(cudaMemcpy(amax.data(), dxamax, 4, cudaMemcpyDeviceToHost));
        TRUSS_CUDA(cudaMemcpy(xsum.data(), dxsum, 4, cudaMemcpyDeviceToHost));
        TRUSS_CUDA(cudaMemcpy(y.data(), dy, (size_t) N * 4, cudaMemcpyDeviceToHost));
        const float gfac = 1.0f / (127.0f * sqrtf((float) bs));
        const float cx = 128.0f * (float) xsum[0], mg = amax[0] * gfac;
        int64_t exact = 0;
        for (int c = 0; c < N; ++c) {
            int64_t acc = 0;
            const uint8_t * wrow = &codes[(size_t) c * K];
            for (int k = 0; k < K; ++k) acc += (int64_t) wrow[k] * (int64_t) xq[k];
            const float z = (float(acc) - cx) * (mg * __half2float(srow[c]));
            exact += z == y[c];
        }
        std::printf("in %d x out %d gemv_u1 exact %lld/%d %s\n", K, N, (long long) exact, N,
                    exact == N ? "PASS" : "FAIL");
        fails += exact != N;
    }
    for (void * p : { (void *) dw, (void *) dsr, (void *) dxh, (void *) dxq, (void *) dxamax, (void *) dxsum,
                     (void *) dxrot, (void *) dy, (void *) dsgn })
        cudaFree(p);
    return fails;
}

// X3.2 S4c: producer-fused ops are bit-identical to standalone op + plain8_produce (half out, xq, xamax, xsum).
int run_prod_fuse_tests(std::mt19937 & rng)
{
    int fails = 0;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<uint32_t> ud(0, 0xFFFFFFFFu);
    auto mk_signs = [&](int bs, uint32_t * & d) {
        std::vector<uint32_t> s((bs + 31) / 32);
        for (auto & v : s) v = ud(rng);
        TRUSS_CUDA(cudaMalloc(&d, s.size() * 4));
        TRUSS_CUDA(cudaMemcpy(d, s.data(), s.size() * 4, cudaMemcpyHostToDevice));
        return d;
    };
    // generic exact-compare of two device buffers (half/xq bytes, amax bits, xsum)
    auto exact_case = [&](const char * name, const void * hu, const void * hr, size_t hn, const void * xu,
                          const void * xr, size_t xn, const float * au, const float * ar, const int * su,
                          const int * sr, int rows) {
        std::vector<unsigned char> bu(hn), br(hn), bux(xn), brx(xn);
        std::vector<float> bau(rows), bar(rows);
        std::vector<int> bsu(rows), bsr(rows);
        TRUSS_CUDA(cudaMemcpy(bu.data(), hu, hn, cudaMemcpyDeviceToHost));
        TRUSS_CUDA(cudaMemcpy(br.data(), hr, hn, cudaMemcpyDeviceToHost));
        TRUSS_CUDA(cudaMemcpy(bux.data(), xu, xn, cudaMemcpyDeviceToHost));
        TRUSS_CUDA(cudaMemcpy(brx.data(), xr, xn, cudaMemcpyDeviceToHost));
        TRUSS_CUDA(cudaMemcpy(bau.data(), au, (size_t) rows * 4, cudaMemcpyDeviceToHost));
        TRUSS_CUDA(cudaMemcpy(bar.data(), ar, (size_t) rows * 4, cudaMemcpyDeviceToHost));
        TRUSS_CUDA(cudaMemcpy(bsu.data(), su, (size_t) rows * 4, cudaMemcpyDeviceToHost));
        TRUSS_CUDA(cudaMemcpy(bsr.data(), sr, (size_t) rows * 4, cudaMemcpyDeviceToHost));
        const bool ok = bu == br && bux == brx && bau == bar && bsu == bsr;
        std::printf("prod_fuse %-7s %s\n", name, ok ? "PASS" : "FAIL");
        fails += !ok;
    };
    // 1) silu_produce vs hc::silu + produce (bs 256)
    {
        const int rows = 13;
        std::vector<float> lo((size_t) rows * 256);
        for (auto & v : lo) v = nd(rng);
        uint32_t * dsg = mk_signs(256, dsg);
        float * dlo; half * d16u, * d16r; int8_t * dxqu, * dxqr; float * dau, * dar; int * dsu, * dsr;
        TRUSS_CUDA(cudaMalloc(&dlo, lo.size() * 4));
        TRUSS_CUDA(cudaMalloc(&d16u, lo.size() * 2));
        TRUSS_CUDA(cudaMalloc(&d16r, lo.size() * 2));
        TRUSS_CUDA(cudaMalloc(&dxqu, lo.size()));
        TRUSS_CUDA(cudaMalloc(&dxqr, lo.size()));
        TRUSS_CUDA(cudaMalloc(&dau, rows * 4));
        TRUSS_CUDA(cudaMalloc(&dar, rows * 4));
        TRUSS_CUDA(cudaMalloc(&dsu, rows * 4));
        TRUSS_CUDA(cudaMalloc(&dsr, rows * 4));
        TRUSS_CUDA(cudaMemcpy(dlo, lo.data(), lo.size() * 4, cudaMemcpyHostToDevice));
        dense::plain8_silu_produce(dlo, 0.25f, rows, dsg, d16u, dxqu, dau, dsu, nullptr);
        hc::silu(dlo, rows * 256, 0.25f, d16r, nullptr);
        dense::plain8_produce(d16r, rows, 256, dsg, dxqr, dar, dsr, nullptr);
        TRUSS_CUDA(cudaDeviceSynchronize());
        exact_case("silu", d16u, d16r, lo.size() * 2, dxqu, dxqr, lo.size(), dau, dar, dsu, dsr, rows);
        for (void * p : { (void *) dlo, (void *) d16u, (void *) d16r, (void *) dxqu, (void *) dxqr, (void *) dau,
                         (void *) dar, (void *) dsu, (void *) dsr, (void *) dsg })
            cudaFree(p);
    }
    // 2) swiglu_produce vs ffn::swiglu + produce (bs 512)
    {
        const int rows = 13, W = 512;
        std::vector<float> g((size_t) rows * W), u((size_t) rows * W);
        for (auto & v : g) v = nd(rng);
        for (auto & v : u) v = nd(rng);
        uint32_t * dsg = mk_signs(512, dsg);
        float * dg, * du; half * d16u, * d16r; int8_t * dxqu, * dxqr; float * dau, * dar; int * dsu, * dsr;
        TRUSS_CUDA(cudaMalloc(&dg, g.size() * 4));
        TRUSS_CUDA(cudaMalloc(&du, u.size() * 4));
        TRUSS_CUDA(cudaMalloc(&d16u, g.size() * 2));
        TRUSS_CUDA(cudaMalloc(&d16r, g.size() * 2));
        TRUSS_CUDA(cudaMalloc(&dxqu, g.size()));
        TRUSS_CUDA(cudaMalloc(&dxqr, g.size()));
        TRUSS_CUDA(cudaMalloc(&dau, rows * 4));
        TRUSS_CUDA(cudaMalloc(&dar, rows * 4));
        TRUSS_CUDA(cudaMalloc(&dsu, rows * 4));
        TRUSS_CUDA(cudaMalloc(&dsr, rows * 4));
        TRUSS_CUDA(cudaMemcpy(dg, g.data(), g.size() * 4, cudaMemcpyHostToDevice));
        TRUSS_CUDA(cudaMemcpy(du, u.data(), u.size() * 4, cudaMemcpyHostToDevice));
        dense::plain8_swiglu_produce(dg, du, rows, dsg, d16u, dxqu, dau, dsu, nullptr);
        ffn::swiglu(dg, du, rows * W, d16r, nullptr, 0.f);
        dense::plain8_produce(d16r, rows, W, dsg, dxqr, dar, dsr, nullptr);
        TRUSS_CUDA(cudaDeviceSynchronize());
        exact_case("swiglu", d16u, d16r, g.size() * 2, dxqu, dxqr, g.size(), dau, dar, dsu, dsr, rows);
        for (void * p : { (void *) dg, (void *) du, (void *) d16u, (void *) d16r, (void *) dxqu, (void *) dxqr,
                         (void *) dau, (void *) dar, (void *) dsu, (void *) dsr, (void *) dsg })
            cudaFree(p);
    }
    // 3) norm_produce vs gdn::output_norm + produce (bs 4096)
    {
        const int rows = 3;
        const gdn::Dims dm{ 16, 32, 128, 4 };
        std::vector<float> core((size_t) rows * 4096), z((size_t) rows * 4096), gamma(128);
        for (auto & v : core) v = nd(rng);
        for (auto & v : z) v = nd(rng) * 0.5f;
        for (auto & v : gamma) v = 1.f + nd(rng) * 0.1f;
        uint32_t * dsg = mk_signs(4096, dsg);
        float * dcore, * dz, * dgam; half * d16u, * d16r; int8_t * dxqu, * dxqr; float * dau, * dar; int * dsu, * dsr;
        TRUSS_CUDA(cudaMalloc(&dcore, core.size() * 4));
        TRUSS_CUDA(cudaMalloc(&dz, z.size() * 4));
        TRUSS_CUDA(cudaMalloc(&dgam, gamma.size() * 4));
        TRUSS_CUDA(cudaMalloc(&d16u, core.size() * 2));
        TRUSS_CUDA(cudaMalloc(&d16r, core.size() * 2));
        TRUSS_CUDA(cudaMalloc(&dxqu, core.size()));
        TRUSS_CUDA(cudaMalloc(&dxqr, core.size()));
        TRUSS_CUDA(cudaMalloc(&dau, rows * 4));
        TRUSS_CUDA(cudaMalloc(&dar, rows * 4));
        TRUSS_CUDA(cudaMalloc(&dsu, rows * 4));
        TRUSS_CUDA(cudaMalloc(&dsr, rows * 4));
        TRUSS_CUDA(cudaMemcpy(dcore, core.data(), core.size() * 4, cudaMemcpyHostToDevice));
        TRUSS_CUDA(cudaMemcpy(dz, z.data(), z.size() * 4, cudaMemcpyHostToDevice));
        TRUSS_CUDA(cudaMemcpy(dgam, gamma.data(), gamma.size() * 4, cudaMemcpyHostToDevice));
        dense::plain8_norm_produce(dcore, dz, dgam, 1e-6f, rows, dsg, d16u, dxqu, dau, dsu, nullptr);
        gdn::output_norm(dm, dcore, dz, dgam, rows, 1e-6f, d16r, nullptr);
        dense::plain8_produce(d16r, rows, 4096, dsg, dxqr, dar, dsr, nullptr);
        TRUSS_CUDA(cudaDeviceSynchronize());
        exact_case("gnorm", d16u, d16r, core.size() * 2, dxqu, dxqr, core.size(), dau, dar, dsu, dsr, rows);
        for (void * p : { (void *) dcore, (void *) dz, (void *) dgam, (void *) d16u, (void *) d16r, (void *) dxqu,
                         (void *) dxqr, (void *) dau, (void *) dar, (void *) dsu, (void *) dsr, (void *) dsg })
            cudaFree(p);
    }
    // 4) tohalf_produce vs ds41::to_half + produce (bs 4096)
    {
        const int rows = 2;
        std::vector<float> yo((size_t) rows * 4096);
        for (auto & v : yo) v = nd(rng);
        uint32_t * dsg = mk_signs(4096, dsg);
        float * dy; half * d16u, * d16r; int8_t * dxqu, * dxqr; float * dau, * dar; int * dsu, * dsr;
        TRUSS_CUDA(cudaMalloc(&dy, yo.size() * 4));
        TRUSS_CUDA(cudaMalloc(&d16u, yo.size() * 2));
        TRUSS_CUDA(cudaMalloc(&d16r, yo.size() * 2));
        TRUSS_CUDA(cudaMalloc(&dxqu, yo.size()));
        TRUSS_CUDA(cudaMalloc(&dxqr, yo.size()));
        TRUSS_CUDA(cudaMalloc(&dau, rows * 4));
        TRUSS_CUDA(cudaMalloc(&dar, rows * 4));
        TRUSS_CUDA(cudaMalloc(&dsu, rows * 4));
        TRUSS_CUDA(cudaMalloc(&dsr, rows * 4));
        TRUSS_CUDA(cudaMemcpy(dy, yo.data(), yo.size() * 4, cudaMemcpyHostToDevice));
        dense::plain8_tohalf_produce(dy, rows, dsg, d16u, dxqu, dau, dsu, nullptr);
        ds41::to_half(dy, yo.size(), d16r, nullptr);
        dense::plain8_produce(d16r, rows, 4096, dsg, dxqr, dar, dsr, nullptr);
        TRUSS_CUDA(cudaDeviceSynchronize());
        exact_case("tohalf", d16u, d16r, yo.size() * 2, dxqu, dxqr, yo.size(), dau, dar, dsu, dsr, rows);
        for (void * p : { (void *) dy, (void *) d16u, (void *) d16r, (void *) dxqu, (void *) dxqr, (void *) dau,
                         (void *) dar, (void *) dsu, (void *) dsr, (void *) dsg })
            cudaFree(p);
    }
    return fails;
}

// X3.2 S4b.2: fused plain8 hc_up + collapse vs plain8_gemm + hc::collapse and vs an fp64 host reference.
int run_hc_up_mix_case(std::mt19937 & rng, int rows)
{
    const int K = 256, N = 8192, kt = K / 64, nblk = N / 128, bs = 256, D = 2048, HC = 4;
    std::uniform_int_distribution<int> bd(0, 255);
    std::vector<uint8_t> packed((size_t) nblk * kt * 8192);
    std::vector<uint8_t> codes((size_t) N * K);
    for (int blk = 0; blk < nblk; ++blk)
        for (int h = 0; h < kt; ++h)
            for (int ch = 0; ch < 128; ++ch)
                for (int k = 0; k < 64; ++k) {
                    const uint8_t v = (uint8_t) bd(rng);
                    packed[pack_off(blk, kt, h, ch, k)] = v;
                    codes[(size_t) (blk * 128 + ch) * K + h * 64 + k] = v;
                }
    std::uniform_real_distribution<float> sd(0.002f, 0.02f), gd(0.8f, 1.2f), rd(0.3f, 1.7f);
    std::normal_distribution<float> nd(0.f, 0.5f);
    std::vector<half> srow(N);
    for (auto & s : srow) s = __float2half(sd(rng));
    std::vector<half> lo16((size_t) rows * K);
    for (auto & v : lo16) v = __float2half(nd(rng) * 2.f);
    std::vector<uint32_t> signs((bs + 31) / 32);
    for (auto & s : signs) s = (uint32_t) rng();
    std::vector<float> res((size_t) rows * HC * D), rstd((size_t) rows * HC), gamma((size_t) HC * D);
    for (auto & v : res) v = nd(rng);
    for (auto & v : rstd) v = rd(rng);
    for (auto & v : gamma) v = gd(rng);

    uint8_t * dw;
    half * dsr, * dlo, * dmix16, * dmix16b;
    int8_t * dxq;
    float * dxamax, * dgate, * dmix, * dmixb, * dres, * drstd, * dgamma;
    int * dxsum;
    uint32_t * dsgn;
    TRUSS_CUDA(cudaMalloc(&dw, packed.size()));
    TRUSS_CUDA(cudaMalloc(&dsr, N * 2));
    TRUSS_CUDA(cudaMalloc(&dlo, lo16.size() * 2));
    TRUSS_CUDA(cudaMalloc(&dxq, lo16.size()));
    TRUSS_CUDA(cudaMalloc(&dxamax, (size_t) rows * 4));
    TRUSS_CUDA(cudaMalloc(&dxsum, (size_t) rows * 4));
    TRUSS_CUDA(cudaMalloc(&dsgn, signs.size() * 4));
    TRUSS_CUDA(cudaMalloc(&dgate, (size_t) rows * N * 4));
    TRUSS_CUDA(cudaMalloc(&dmix, (size_t) rows * D * 4));
    TRUSS_CUDA(cudaMalloc(&dmixb, (size_t) rows * D * 4));
    TRUSS_CUDA(cudaMalloc(&dmix16, (size_t) rows * D * 2));
    TRUSS_CUDA(cudaMalloc(&dmix16b, (size_t) rows * D * 2));
    TRUSS_CUDA(cudaMalloc(&dres, res.size() * 4));
    TRUSS_CUDA(cudaMalloc(&drstd, rstd.size() * 4));
    TRUSS_CUDA(cudaMalloc(&dgamma, gamma.size() * 4));
    TRUSS_CUDA(cudaMemcpy(dw, packed.data(), packed.size(), cudaMemcpyHostToDevice));
    TRUSS_CUDA(cudaMemcpy(dsr, srow.data(), N * 2, cudaMemcpyHostToDevice));
    TRUSS_CUDA(cudaMemcpy(dlo, lo16.data(), lo16.size() * 2, cudaMemcpyHostToDevice));
    TRUSS_CUDA(cudaMemcpy(dsgn, signs.data(), signs.size() * 4, cudaMemcpyHostToDevice));
    TRUSS_CUDA(cudaMemcpy(dres, res.data(), res.size() * 4, cudaMemcpyHostToDevice));
    TRUSS_CUDA(cudaMemcpy(drstd, rstd.data(), rstd.size() * 4, cudaMemcpyHostToDevice));
    TRUSS_CUDA(cudaMemcpy(dgamma, gamma.data(), gamma.size() * 4, cudaMemcpyHostToDevice));
    const dense::Plain8Matrix M{ dw, dsr, K, N };

    dense::plain8_produce(dlo, rows, K, dsgn, dxq, dxamax, dxsum, nullptr);
    dense::plain8_hc_up_mix(M, dxq, dxamax, dxsum, rows, dres, drstd, dgamma, dmix, dmix16, nullptr);
    dense::plain8_gemm(M, dxq, dxamax, dxsum, rows, dgate, nullptr);
    hc::collapse(dres, drstd, dgamma, dgate, rows, HC, D, dmixb, dmix16b, nullptr);
    TRUSS_CUDA(cudaDeviceSynchronize());

    std::vector<int8_t> xq(lo16.size());
    std::vector<float> amax(rows), mixa((size_t) rows * D), mixb((size_t) rows * D);
    std::vector<int> xsum(rows);
    std::vector<half> mix16a((size_t) rows * D), mix16b((size_t) rows * D);
    TRUSS_CUDA(cudaMemcpy(xq.data(), dxq, xq.size(), cudaMemcpyDeviceToHost));
    TRUSS_CUDA(cudaMemcpy(amax.data(), dxamax, amax.size() * 4, cudaMemcpyDeviceToHost));
    TRUSS_CUDA(cudaMemcpy(xsum.data(), dxsum, xsum.size() * 4, cudaMemcpyDeviceToHost));
    TRUSS_CUDA(cudaMemcpy(mixa.data(), dmix, mixa.size() * 4, cudaMemcpyDeviceToHost));
    TRUSS_CUDA(cudaMemcpy(mixb.data(), dmixb, mixb.size() * 4, cudaMemcpyDeviceToHost));
    TRUSS_CUDA(cudaMemcpy(mix16a.data(), dmix16, mix16a.size() * 2, cudaMemcpyDeviceToHost));
    TRUSS_CUDA(cudaMemcpy(mix16b.data(), dmix16b, mix16b.size() * 2, cudaMemcpyDeviceToHost));

    const double gfac = 1.0 / (127.0 * std::sqrt((double) bs));
    double num = 0, den = 0, num16 = 0, den16 = 0;
    int64_t exact16 = 0;
    // fp64 reference (full pass)
    std::vector<double> ref((size_t) rows * D, 0.0);
    for (int r = 0; r < rows; ++r) {
        const double mg = (double) amax[r] * gfac, cx = 128.0 * (double) xsum[r];
        for (int c = 0; c < N; ++c) {
            int64_t acc = 0;
            const uint8_t * wrow = &codes[(size_t) c * K];
            const int8_t * xrow = &xq[(size_t) r * K];
            for (int k = 0; k < K; ++k) acc += (int64_t) wrow[k] * (int64_t) xrow[k];
            const double z = ((double) acc - cx) * (mg * (double) __half2float(srow[c]));
            const double sig = 1.0 / (1.0 + std::exp(-z));
            const int stream = c / D, col = c % D;
            ref[(size_t) r * D + col] +=
                (double) res[((size_t) r * HC + stream) * D + col] * (double) rstd[(size_t) r * HC + stream] *
                (double) gamma[(size_t) stream * D + col] * sig;
        }
        for (int e = 0; e < D; ++e) ref[(size_t) r * D + e] /= HC;
    }
    double numb = 0, denb = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = (double) mixa[i] - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
        const double db = (double) mixa[i] - (double) mixb[i];
        numb += db * db;
        denb += ref[i] * ref[i];
        exact16 += mix16a[i] == mix16b[i];
        const double d16 = (double) __half2float(mix16a[i]) - (double) __half2float(mix16b[i]);
        num16 += d16 * d16;
        den16 += ref[i] * ref[i];
    }
    const double rel = std::sqrt(num / den), rel16 = std::sqrt(num16 / den16), relb = std::sqrt(numb / denb);
    std::printf("hc_up_mix rows %d rel-vs-fp64 %.2e rel-vs-collapse %.2e rel16-vs-collapse %.2e half16 equal %lld/%zu %s\n",
                rows, rel, relb, rel16, (long long) exact16, ref.size(),
                (rel <= 1e-5 && relb <= 1e-5 && rel16 <= 1e-3) ? "PASS" : "FAIL");
    for (void * p : { (void *) dw, (void *) dsr, (void *) dlo, (void *) dxq, (void *) dxamax, (void *) dxsum,
                     (void *) dsgn, (void *) dgate, (void *) dmix, (void *) dmixb, (void *) dmix16, (void *) dmix16b,
                     (void *) dres, (void *) drstd, (void *) dgamma })
        cudaFree(p);
    return (rel <= 1e-5 && relb <= 1e-5 && rel16 <= 1e-3) ? 0 : 1;
}

// X3.2 S4d: collapse_produce vs hc::collapse + plain8_produce (byte-exact), attn_combine_produce vs
// combine math (host replication) + plain8_produce on its own att16 (byte-exact producer phase).
int run_dec_prod_fuse_tests(std::mt19937 & rng)
{
    int fails = 0;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<uint32_t> ud(0, 0xFFFFFFFFu);
    auto exact_buf = [&](const char * what, const void * a, const void * b, size_t n) {
        std::vector<unsigned char> ba(n), bb(n);
        TRUSS_CUDA(cudaMemcpy(ba.data(), a, n, cudaMemcpyDeviceToHost));
        TRUSS_CUDA(cudaMemcpy(bb.data(), b, n, cudaMemcpyDeviceToHost));
        const bool ok = ba == bb;
        std::printf("dec_prod_fuse %-22s %s\n", what, ok ? "PASS" : "FAIL");
        fails += !ok;
        return ok;
    };
    auto mk_signs = [&](int bs, uint32_t * & d) {
        std::vector<uint32_t> s((bs + 31) / 32);
        for (auto & v : s) v = ud(rng);
        TRUSS_CUDA(cudaMalloc(&d, s.size() * 4));
        TRUSS_CUDA(cudaMemcpy(d, s.data(), s.size() * 4, cudaMemcpyHostToDevice));
        return d;
    };
    // 1) collapse_produce (hc=4, d=2048, T=1) vs hc::collapse + produce
    {
        const int HC = 4, D = 2048;
        std::vector<float> res((size_t) HC * D), gamma((size_t) HC * D), gate((size_t) HC * D), rstd(HC);
        for (auto & v : res) v = nd(rng);
        for (auto & v : gamma) v = 1.f + nd(rng) * 0.1f;
        for (auto & v : gate) v = nd(rng);
        for (auto & v : rstd) v = 0.5f + std::fabs(nd(rng)) * 0.1f;
        uint32_t * dsg = mk_signs(D, dsg);
        float * dres, *drstd, *dgam, *dgate, *dmxu, *dmxr;
        half * dm16u, * dm16r;
        int8_t * dxqu, * dxqr;
        float * dau, * dar;
        int * dsu, * dsr;
        TRUSS_CUDA(cudaMalloc(&dres, res.size() * 4));
        TRUSS_CUDA(cudaMalloc(&drstd, rstd.size() * 4));
        TRUSS_CUDA(cudaMalloc(&dgam, gamma.size() * 4));
        TRUSS_CUDA(cudaMalloc(&dgate, gate.size() * 4));
        TRUSS_CUDA(cudaMalloc(&dmxu, D * 4));
        TRUSS_CUDA(cudaMalloc(&dmxr, D * 4));
        TRUSS_CUDA(cudaMalloc(&dm16u, D * 2));
        TRUSS_CUDA(cudaMalloc(&dm16r, D * 2));
        TRUSS_CUDA(cudaMalloc(&dxqu, D));
        TRUSS_CUDA(cudaMalloc(&dxqr, D));
        TRUSS_CUDA(cudaMalloc(&dau, 4));
        TRUSS_CUDA(cudaMalloc(&dar, 4));
        TRUSS_CUDA(cudaMalloc(&dsu, 4));
        TRUSS_CUDA(cudaMalloc(&dsr, 4));
        TRUSS_CUDA(cudaMemcpy(dres, res.data(), res.size() * 4, cudaMemcpyHostToDevice));
        TRUSS_CUDA(cudaMemcpy(drstd, rstd.data(), rstd.size() * 4, cudaMemcpyHostToDevice));
        TRUSS_CUDA(cudaMemcpy(dgam, gamma.data(), gamma.size() * 4, cudaMemcpyHostToDevice));
        TRUSS_CUDA(cudaMemcpy(dgate, gate.data(), gate.size() * 4, cudaMemcpyHostToDevice));
        dense::plain8_collapse_produce(dres, drstd, dgam, dgate, HC, D, dmxu, dm16u, dsg, dxqu, dau, dsu, nullptr);
        hc::collapse(dres, drstd, dgam, dgate, 1, HC, D, dmxr, dm16r, nullptr);
        dense::plain8_produce(dm16r, 1, D, dsg, dxqr, dar, dsr, nullptr);
        TRUSS_CUDA(cudaDeviceSynchronize());
        exact_buf("collapse mixed", dmxu, dmxr, D * 4);
        exact_buf("collapse mixed16", dm16u, dm16r, D * 2);
        exact_buf("collapse xq", dxqu, dxqr, D);
        exact_buf("collapse amax/xsum", dau, dar, 4);
        exact_buf("collapse xsum", dsu, dsr, 4);
        for (void * p : { (void *) dres, (void *) drstd, (void *) dgam, (void *) dgate, (void *) dmxu, (void *) dmxr,
                         (void *) dm16u, (void *) dm16r, (void *) dxqu, (void *) dxqr, (void *) dau, (void *) dar,
                         (void *) dsu, (void *) dsr, (void *) dsg })
            cudaFree(p);
    }
    // 2) attn combine_produce (H=16, HKV=2, D=256) splits=3,1: att16 vs host combine replication,
    //    producer codes vs plain8_produce(att16 fused) byte-exact.
    for (const int splits : { 3, 1 }) {
        const int H = 16, HKV = 2, D = 256, G = H / HKV, FL = G * D + 2 * G, IN = H * D;
        std::vector<float> part((size_t) HKV * splits * FL), gate(IN);
        for (auto & v : part) v = nd(rng);
        for (auto & v : gate) v = nd(rng);
        // a couple of -inf split maxima, as combine_kernel tolerates
        part[(size_t) 0 * FL + G * D + 0] = -INFINITY;
        uint32_t * dsg = mk_signs(IN, dsg);
        float * dpart, *dgate;
        half * dout, * doutr;
        int8_t * dxqu, * dxqr;
        float * dau, * dar;
        int * dsu, * dsr;
        TRUSS_CUDA(cudaMalloc(&dpart, part.size() * 4));
        TRUSS_CUDA(cudaMalloc(&dgate, gate.size() * 4));
        TRUSS_CUDA(cudaMalloc(&dout, IN * 2));
        TRUSS_CUDA(cudaMalloc(&doutr, IN * 2));
        TRUSS_CUDA(cudaMalloc(&dxqu, IN));
        TRUSS_CUDA(cudaMalloc(&dxqr, IN));
        TRUSS_CUDA(cudaMalloc(&dau, 4));
        TRUSS_CUDA(cudaMalloc(&dar, 4));
        TRUSS_CUDA(cudaMalloc(&dsu, 4));
        TRUSS_CUDA(cudaMalloc(&dsr, 4));
        TRUSS_CUDA(cudaMemcpy(dpart, part.data(), part.size() * 4, cudaMemcpyHostToDevice));
        TRUSS_CUDA(cudaMemcpy(dgate, gate.data(), gate.size() * 4, cudaMemcpyHostToDevice));
        dense::plain8_attn_combine_produce(dpart, splits, dgate, dout, H, HKV, D, FL, dsg, dxqu, dau, dsu, nullptr);
        TRUSS_CUDA(cudaDeviceSynchronize());
        dense::plain8_produce(dout, 1, IN, dsg, dxqr, dar, dsr, nullptr);
        TRUSS_CUDA(cudaDeviceSynchronize());
        exact_buf(splits == 3 ? "attncomb xq s3" : "attncomb xq s1", dxqu, dxqr, IN);
        exact_buf(splits == 3 ? "attncomb amax s3" : "attncomb amax s1", dau, dar, 4);
        exact_buf(splits == 3 ? "attncomb xsum s3" : "attncomb xsum s1", dsu, dsr, 4);
        // host combine replication (float; device __expf may differ by ulps -> count differing halves)
        std::vector<unsigned short> got(IN);
        TRUSS_CUDA(cudaMemcpy(got.data(), dout, IN * 2, cudaMemcpyDeviceToHost));
        int ndiff = 0;
        double maxrel = 0;
        for (int col = 0; col < IN; ++col) {
            const int head = col / D, r = head % G, kv = head / G, d = col % D;
            const float * P0 = &part[(size_t) kv * splits * FL];
            float mm = -INFINITY;
            for (int z = 0; z < splits; ++z) mm = std::fmax(mm, P0[z * FL + G * D + r]);
            float num = 0.f, den = 0.f;
            for (int z = 0; z < splits; ++z) {
                const float * P = P0 + z * FL;
                const float m = P[G * D + r];
                if (m == -INFINITY) continue;
                const float w = std::exp2(m - mm);
                num += P[r * D + d] * w;
                den += P[G * D + G + r] * w;
            }
            const float v = num / den / (1.f + std::exp(-gate[col]));
            const half hv = __float2half(v);
            const unsigned short href = *reinterpret_cast<const unsigned short *>(&hv);
            if (href != got[col]) {
                ++ndiff;
                const double a = __half2float(*reinterpret_cast<const half *>(&got[col])), b = v;
                maxrel = std::max(maxrel, std::fabs(a - b) / (1.0 + std::fabs(b)));
            }
        }
        std::printf("attncomb att16 splits=%d differing halves %d/%d maxrel %.2e\n", splits, ndiff, IN, maxrel);
        if (maxrel > 2e-3) ++fails;
        for (void * p : { (void *) dpart, (void *) dgate, (void *) dout, (void *) doutr, (void *) dxqu, (void *) dxqr,
                         (void *) dau, (void *) dar, (void *) dsu, (void *) dsr, (void *) dsg })
            cudaFree(p);
    }
    return fails;
}

}  // namespace

int main(int argc, char ** argv)
{
    const int rows = argc > 1 ? std::atoi(argv[1]) : 128;
    try {
        std::mt19937 rng(1234);
        int fails = 0;
        for (const Case & c : { Case{ 2048, 512 }, Case{ 256, 2048 }, Case{ 512, 2048 }, Case{ 4096, 256 } })
            fails += run_case(c, rows, rng, true);
        fails += run_hc_up_mix_case(rng, 101);   // X3.2 S4b.2 (odd row count: partial TT tile)
        fails += run_prod_fuse_tests(rng);       // X3.2 S4c: bit-exact producer fusions
        fails += run_dec_prod_fuse_tests(rng);   // X3.2 S4d: collapse/attn-combine producer fusions
        std::printf("%s\n", fails ? "FAIL" : "PASS");
        return fails ? 1 : 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}

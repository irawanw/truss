// gdn::delta_rule vs ref::gated_delta_rule (same math, token-sequential fp32; only summation order differs) on
// random inputs shaped like Flash-Next's GDN (16 key heads, 48 value heads, head 128): unit-norm q, k (as after
// the l2 norm), decays exp(g) in [0.1, 1], beta in (0, 1), a nonzero start state. Checks outputs and final state.
// usage: gdn_prefill_test [T ...]
#include "core/cuda_check.h"
#include "kernels/gdn/gdn_prefill.cuh"
#include "kernels/gdn/gdn_prepare.cuh"   // X3.2 S12: front merge check
#include "kernels/reference/ref.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace truss;

namespace {

constexpr int HK = 16, HV = 48, S = 128;

float * upload(const std::vector<float> & v)
{
    float * d;
    TRUSS_CUDA(cudaMalloc(&d, v.size() * 4));
    TRUSS_CUDA(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    return d;
}

double rel(const float * a, const float * b, size_t n)
{
    std::vector<float> x(n), y(n);
    TRUSS_CUDA(cudaMemcpy(x.data(), a, n * 4, cudaMemcpyDeviceToHost));
    TRUSS_CUDA(cudaMemcpy(y.data(), b, n * 4, cudaMemcpyDeviceToHost));
    double num = 0, den = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(x[i])) return INFINITY;
        num += (x[i] - (double) y[i]) * (x[i] - (double) y[i]);
        den += (double) y[i] * y[i];
    }
    return std::sqrt(num / den);
}

int run(int T, std::mt19937 & rng)
{
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(0.f, 1.f);
    std::vector<float> q((size_t) T * HK * S), k(q.size()), v((size_t) T * HV * S), g((size_t) T * HV), b(g.size()),
        st((size_t) HV * S * S);
    for (auto * a : { &q, &k }) {
        for (auto & x : *a) x = nd(rng);
        for (size_t r = 0; r < a->size() / S; ++r) {   // unit norm per head
            double n2 = 0;
            for (int i = 0; i < S; ++i) n2 += (*a)[r * S + i] * (*a)[r * S + i];
            for (int i = 0; i < S; ++i) (*a)[r * S + i] /= (float) std::sqrt(n2);
        }
    }
    for (auto & x : v) x = nd(rng);
    for (auto & x : g) x = std::log(0.1f + 0.9f * ud(rng));
    for (auto & x : b) x = ud(rng);
    for (auto & x : st) x = 0.1f * nd(rng);
    float * dq = upload(q), * dk = upload(k), * dv = upload(v), * dg = upload(g), * db = upload(b);
    float * s_ref = upload(st), * s_fast = upload(st), * o_ref, * o_fast;
    TRUSS_CUDA(cudaMalloc(&o_ref, v.size() * 4));
    TRUSS_CUDA(cudaMalloc(&o_fast, v.size() * 4));
    TRUSS_CUDA(cudaMemset(o_fast, 0xff, v.size() * 4));

    ref::gated_delta_rule(dq, dk, dv, dg, db, s_ref, o_ref, T, HK, HV, S, nullptr);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0);
    gdn::delta_rule(dq, dk, dv, dg, db, s_fast, o_fast, T, HK, HV, nullptr);
    cudaEventRecord(e1);
    TRUSS_CUDA(cudaEventSynchronize(e1));
    float ms;
    cudaEventElapsedTime(&ms, e0, e1);
    const double ro = rel(o_fast, o_ref, v.size()), rs = rel(s_fast, s_ref, st.size());
    bool ok = ro <= 1e-5 && rs <= 1e-5;
    std::printf("T=%-5d out rel %.1e state rel %.1e %s | %.3f ms, %.2f us/token/layer\n", T, ro, rs, ok ? "PASS" : "FAIL",
                ms, ms * 1e3 / T);
    {   // X3.2 P-A: TensorFold TPR chain (delta_rule_gb) vs the same reference; summation order differs (tree)
        float * s_tpr = upload(st), * o_tpr, * dgb;
        TRUSS_CUDA(cudaMalloc(&o_tpr, v.size() * 4));
        TRUSS_CUDA(cudaMalloc(&dgb, g.size() * 2 * 4));
        gdn::make_gb(dg, db, dgb, (int) g.size(), nullptr);
        gdn::delta_rule_gb(dq, dk, dv, dgb, s_tpr, s_tpr, o_tpr, T, HK, HV, nullptr);
        TRUSS_CUDA(cudaDeviceSynchronize());
        const double ro2 = rel(o_tpr, o_ref, v.size()), rs2 = rel(s_tpr, s_ref, st.size());
        if (std::getenv("GDN_DEBUG")) {
            std::vector<float> ot(v.size()), orf(v.size());
            TRUSS_CUDA(cudaMemcpy(ot.data(), o_tpr, v.size() * 4, cudaMemcpyDeviceToHost));
            TRUSS_CUDA(cudaMemcpy(orf.data(), o_ref, v.size() * 4, cudaMemcpyDeviceToHost));
            for (int base : { 0, 120, 128, 256, 1024 }) {
                std::printf("DBG T=%d out[%d..] tpr:", T, base);
                for (int i = 0; i < 8; ++i) std::printf(" %.4g", ot[base + i]);
                std::printf(" ref:");
                for (int i = 0; i < 8; ++i) std::printf(" %.4g", orf[base + i]);
                std::printf("\n");
            }
        }
        const bool ok2 = ro2 <= 1e-4 && rs2 <= 1e-4;
        std::printf("T=%-5d TPR out rel %.1e state rel %.1e %s\n", T, ro2, rs2, ok2 ? "PASS" : "FAIL");
        ok &= ok2;
        cudaFree(s_tpr); cudaFree(o_tpr); cudaFree(dgb);
    }
    for (float * p : { dq, dk, dv, dg, db, s_ref, s_fast, o_ref, o_fast }) cudaFree(p);
    return ok ? 0 : 1;
}

// X3.2 S12: rows8 chain (T=1) vs fp64 host sim (256-step drift) and vs delta_rule drift; timing printed.
int run_rows8(std::mt19937 & rng)
{
    constexpr int HK2 = 16, HV2 = 32, S2 = 128, STEPS = 256;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(0.f, 1.f);
    std::vector<float> q((size_t) STEPS * HK2 * S2), k(q.size()), v((size_t) STEPS * HV2 * S2), g((size_t) STEPS * HV2),
        b(g.size()), st0((size_t) HV2 * S2 * S2);
    for (auto * a : { &q, &k }) {
        for (auto & x : *a) x = nd(rng);
        for (size_t r = 0; r < a->size() / S2; ++r) {
            double n2 = 0;
            for (int i = 0; i < S2; ++i) n2 += (*a)[r * S2 + i] * (*a)[r * S2 + i];
            for (int i = 0; i < S2; ++i) (*a)[r * S2 + i] /= (float) std::sqrt(n2);
        }
    }
    for (auto & x : v) x = nd(rng);
    for (auto & x : g) x = std::log(0.1f + 0.9f * ud(rng));
    for (auto & x : b) x = ud(rng);
    for (auto & x : st0) x = 0.1f * nd(rng);
    std::vector<double> ss(st0.begin(), st0.end()), o64((size_t) STEPS * HV2 * S2);
    const double scale = 1.0 / std::sqrt((double) S2);
    for (int t = 0; t < STEPS; ++t) {
        for (int hv = 0; hv < HV2; ++hv) {
            const int hk = hv % HK2;
            const double a = std::exp((double) g[(size_t) t * HV2 + hv]);
            const double beta = b[(size_t) t * HV2 + hv];
            double delta[S2];
            for (int val = 0; val < S2; ++val) {
                double kv = 0;
                for (int key = 0; key < S2; ++key) kv += ss[((size_t) hv * S2 + key) * S2 + val] * k[((size_t) t * HK2 + hk) * S2 + key];
                delta[val] = beta * ((double) v[((size_t) t * HV2 + hv) * S2 + val] - a * kv);
            }
            for (int val = 0; val < S2; ++val) {
                double o = 0;
                for (int key = 0; key < S2; ++key) {
                    double & sv = ss[((size_t) hv * S2 + key) * S2 + val];
                    sv = a * sv + (double) k[((size_t) t * HK2 + hk) * S2 + key] * delta[val];
                    o += sv * q[((size_t) t * HK2 + hk) * S2 + key];
                }
                o64[((size_t) t * HV2 + hv) * S2 + val] = o * scale;
            }
        }
    }
    auto rel64 = [](const float * a, const double * b, size_t n) {
        std::vector<float> x(n);
        TRUSS_CUDA(cudaMemcpy(x.data(), a, n * 4, cudaMemcpyDeviceToHost));
        double num = 0, den = 0;
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(x[i])) return 1e300;
            num += (x[i] - b[i]) * (x[i] - b[i]);
            den += b[i] * b[i];
        }
        return std::sqrt(num / std::max(den, 1e-300));
    };
    float * dq = upload(q), * dk = upload(k), * dv = upload(v), * dg = upload(g), * db = upload(b);
    float * s_r8 = upload(st0), * s_dr = upload(st0);
    float * o_r8, * o_dr;
    TRUSS_CUDA(cudaMalloc(&o_r8, v.size() * 4));
    TRUSS_CUDA(cudaMalloc(&o_dr, v.size() * 4));
    for (int t = 0; t < STEPS; ++t) {
        gdn::delta_rule_rows8(dq + (size_t) t * HK2 * S2, dk + (size_t) t * HK2 * S2, dv + (size_t) t * HV2 * S2,
                              dg + (size_t) t * HV2, db + (size_t) t * HV2, s_r8, s_r8,
                              o_r8 + (size_t) t * HV2 * S2, HK2, HV2, nullptr);
        gdn::delta_rule(dq + (size_t) t * HK2 * S2, dk + (size_t) t * HK2 * S2, dv + (size_t) t * HV2 * S2,
                        dg + (size_t) t * HV2, db + (size_t) t * HV2, s_dr, s_dr, o_dr + (size_t) t * HV2 * S2, 1,
                        HK2, HV2, nullptr);
    }
    TRUSS_CUDA(cudaDeviceSynchronize());
    const double r8_out = rel64(o_r8, o64.data(), o64.size()), r8_st = rel64(s_r8, ss.data(), ss.size());
    const double dr_out = rel64(o_dr, o64.data(), o64.size()), dr_st = rel64(s_dr, ss.data(), ss.size());
    std::printf("rows8 256-step vs fp64: out rel %.2e state rel %.2e | delta_rule: out %.2e state %.2e\n", r8_out,
                r8_st, dr_out, dr_st);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0), cudaEventCreate(&e1);
    float * s_t = upload(st0);
    cudaEventRecord(e0);
    for (int i = 0; i < 200; ++i) gdn::delta_rule_rows8(dq, dk, dv, dg, db, s_t, s_t, o_r8, HK2, HV2, nullptr);
    cudaEventRecord(e1);
    TRUSS_CUDA(cudaEventSynchronize(e1));
    float ms_r8;
    cudaEventElapsedTime(&ms_r8, e0, e1);
    cudaEventRecord(e0);
    for (int i = 0; i < 200; ++i)
        gdn::delta_rule(dq, dk, dv, dg, db, s_t, s_t, o_dr, 1, HK2, HV2, nullptr);
    cudaEventRecord(e1);
    TRUSS_CUDA(cudaEventSynchronize(e1));
    float ms_dr;
    cudaEventElapsedTime(&ms_dr, e0, e1);
    std::printf("rows8 timing T=1: %.2f us/launch vs delta_rule %.2f us/launch\n", ms_r8 * 5.f, ms_dr * 5.f);
    for (float * p : { dq, dk, dv, dg, db, s_r8, s_dr, o_r8, o_dr, s_t }) cudaFree(p);
    const bool ok = r8_out <= 2 * dr_out + 1e-6 && r8_st <= 2 * dr_st + 1e-6;   // timing is printed only: rows8 is slower here and stays opt-in
    std::printf("rows8 %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

// X3.2 S12: merged front (prepare_front1) vs prepare's conv+l2+gates launches at T=1; timing printed.
int run_front1(std::mt19937 & rng)
{
    constexpr int HK2 = 16, HV2 = 32, S2 = 128, K2 = 4, C2 = (2 * 16 + 32) * 128;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> qkv(C2), w((size_t) C2 * K2), st((size_t) (K2 - 1) * C2), alpha(HV2), beta_raw(HV2),
        dtb(HV2), aa(HV2);
    for (auto & x : qkv) x = nd(rng);
    for (auto & x : w) x = 0.3f * nd(rng);
    for (auto & x : st) x = nd(rng);
    for (auto & x : alpha) x = nd(rng);
    for (auto & x : beta_raw) x = nd(rng);
    for (auto & x : dtb) x = nd(rng);
    for (auto & x : aa) x = std::fabs(nd(rng));
    const gdn::Dims dm{ HK2, HV2, S2, K2 };
    float * dq = upload(qkv), * dw = upload(w), * dst1 = upload(st), * dst2 = upload(st);
    float * da = upload(alpha), * dbr = upload(beta_raw), * ddt = upload(dtb), * daa = upload(aa);
    float * qa, * ka, * va, * ga, * ba, * qb, * kb, * vb, * gb2, * bb;
    for (float ** p : { &qa, &ka, &qb, &kb }) TRUSS_CUDA(cudaMalloc(p, (size_t) HK2 * S2 * 4));
    for (float ** p : { &va, &vb }) TRUSS_CUDA(cudaMalloc(p, (size_t) HV2 * S2 * 4));
    for (float ** p : { &ga, &ba, &gb2, &bb }) TRUSS_CUDA(cudaMalloc(p, (size_t) HV2 * 4));
    const float eps = 1e-6f;
    gdn::prepare(dm, dq, dw, dst1, da, dbr, ddt, daa, 1, eps, qa, ka, va, ga, ba, nullptr);
    gdn::prepare_front1(dm, dq, dw, dst2, da, dbr, ddt, daa, eps, qb, kb, vb, gb2, bb, nullptr);
    TRUSS_CUDA(cudaDeviceSynchronize());
    // X3.2 S12b: BYTE-identical (memcmp) vs prepare(), single step + 256 carried-state steps.
    auto diff_bytes = [](const float * x, const float * y, size_t n) {
        std::vector<float> a(n), b(n);
        TRUSS_CUDA(cudaMemcpy(a.data(), x, n * 4, cudaMemcpyDeviceToHost));
        TRUSS_CUDA(cudaMemcpy(b.data(), y, n * 4, cudaMemcpyDeviceToHost));
        size_t d = 0;
        const unsigned char * ca = reinterpret_cast<const unsigned char *>(a.data());
        const unsigned char * cb = reinterpret_cast<const unsigned char *>(b.data());
        for (size_t i = 0; i < n * 4; ++i) d += ca[i] != cb[i];
        return d;
    };
    size_t tot_diff = diff_bytes(qb, qa, (size_t) HK2 * S2) + diff_bytes(kb, ka, (size_t) HK2 * S2) +
                      diff_bytes(vb, va, (size_t) HV2 * S2) + diff_bytes(gb2, ga, HV2) +
                      diff_bytes(bb, ba, HV2) + diff_bytes(dst2, dst1, st.size());
    std::printf("front1 vs prepare step0 byte diffs: %zu\n", tot_diff);
    {
        std::vector<float> hqkv(qkv.size()), halpha(alpha.size()), hbeta(beta_raw.size());
        for (int step = 1; step <= 256; ++step) {
            for (auto & x : hqkv) x = nd(rng);
            for (auto & x : halpha) x = nd(rng);
            for (auto & x : hbeta) x = nd(rng);
            TRUSS_CUDA(cudaMemcpy(dq, hqkv.data(), hqkv.size() * 4, cudaMemcpyHostToDevice));
            TRUSS_CUDA(cudaMemcpy(da, halpha.data(), halpha.size() * 4, cudaMemcpyHostToDevice));
            TRUSS_CUDA(cudaMemcpy(dbr, hbeta.data(), hbeta.size() * 4, cudaMemcpyHostToDevice));
            gdn::prepare(dm, dq, dw, dst1, da, dbr, ddt, daa, 1, eps, qa, ka, va, ga, ba, nullptr);
            gdn::prepare_front1(dm, dq, dw, dst2, da, dbr, ddt, daa, eps, qb, kb, vb, gb2, bb, nullptr);
            TRUSS_CUDA(cudaDeviceSynchronize());
            const size_t dNow = diff_bytes(qb, qa, (size_t) HK2 * S2) + diff_bytes(kb, ka, (size_t) HK2 * S2) +
                                diff_bytes(vb, va, (size_t) HV2 * S2) + diff_bytes(gb2, ga, HV2) +
                                diff_bytes(bb, ba, HV2) + diff_bytes(dst2, dst1, st.size());
            if (dNow && tot_diff == 0) std::printf("front1 first byte diffs at step %d: %zu bytes\n", step, dNow);
            tot_diff += dNow;
        }
    }
    std::printf("front1 256-step (plus step0) total byte diffs: %zu\n", tot_diff);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0), cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int i = 0; i < 200; ++i)
        gdn::prepare(dm, dq, dw, dst1, da, dbr, ddt, daa, 1, eps, qa, ka, va, ga, ba, nullptr);
    cudaEventRecord(e1);
    TRUSS_CUDA(cudaEventSynchronize(e1));
    float ms_a;
    cudaEventElapsedTime(&ms_a, e0, e1);
    cudaEventRecord(e0);
    for (int i = 0; i < 200; ++i)
        gdn::prepare_front1(dm, dq, dw, dst2, da, dbr, ddt, daa, eps, qb, kb, vb, gb2, bb, nullptr);
    cudaEventRecord(e1);
    TRUSS_CUDA(cudaEventSynchronize(e1));
    float ms_b;
    cudaEventElapsedTime(&ms_b, e0, e1);
    std::printf("front1 timing T=1: %.2f us/call vs prepare %.2f us/call\n", ms_b * 5.f, ms_a * 5.f);
    for (float * p : { dq, dw, dst1, dst2, da, dbr, ddt, daa, qa, ka, va, ga, ba, qb, kb, vb, gb2, bb }) cudaFree(p);
    const bool ok = tot_diff == 0;
    std::printf("front1 %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

}  // namespace

// X3.2 P-A: kh-geometry TPR chain at the qwen4exp shape (HK=16, HV=32) vs the same reference.
int run_kh32(int T, std::mt19937 & rng)
{
    constexpr int HV2 = 32;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(0.f, 1.f);
    std::vector<float> q((size_t) T * HK * S), k(q.size()), v((size_t) T * HV2 * S), g((size_t) T * HV2), b(g.size()),
        st((size_t) HV2 * S * S);
    for (auto * a : { &q, &k }) {
        for (auto & x : *a) x = nd(rng);
        for (size_t r = 0; r < a->size() / S; ++r) {
            double n2 = 0;
            for (int i = 0; i < S; ++i) n2 += (*a)[r * S + i] * (*a)[r * S + i];
            for (int i = 0; i < S; ++i) (*a)[r * S + i] /= (float) std::sqrt(n2);
        }
    }
    for (auto & x : v) x = nd(rng);
    for (auto & x : g) x = std::log(0.1f + 0.9f * ud(rng));
    for (auto & x : b) x = ud(rng);
    for (auto & x : st) x = 0.1f * nd(rng);
    float * dq = upload(q), * dk = upload(k), * dv = upload(v), * dg = upload(g), * db = upload(b);
    float * s_ref = upload(st), * s_kh = upload(st), * o_ref, * o_kh, * dgb;
    TRUSS_CUDA(cudaMalloc(&o_ref, v.size() * 4));
    TRUSS_CUDA(cudaMalloc(&o_kh, v.size() * 4));
    TRUSS_CUDA(cudaMalloc(&dgb, g.size() * 2 * 4));
    ref::gated_delta_rule(dq, dk, dv, dg, db, s_ref, o_ref, T, HK, HV2, S, nullptr);
    gdn::make_gb(dg, db, dgb, (int) g.size(), nullptr);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    gdn::delta_rule_gb(dq, dk, dv, dgb, s_kh, s_kh, o_kh, T, HK, HV2, nullptr);
    cudaEventRecord(e1);
    TRUSS_CUDA(cudaEventSynchronize(e1));
    float ms;
    cudaEventElapsedTime(&ms, e0, e1);
    const double ro = rel(o_kh, o_ref, v.size()), rs = rel(s_kh, s_ref, st.size());
    const bool ok = ro <= 1e-4 && rs <= 1e-4;
    std::printf("T=%-5d KH32 out rel %.1e state rel %.1e %s | %.3f ms, %.2f us/token/layer (incl make_gb)\n", T, ro,
                rs, ok ? "PASS" : "FAIL", ms, ms * 1e3 / T);
    if (std::getenv("GDN_TIME")) {
        float best_old = 1e9f;
        for (int rep = 0; rep < 30; ++rep) {
            cudaEventRecord(e0);
            gdn::delta_rule(dq, dk, dv, dg, db, s_kh, o_kh, T, HK, HV2, nullptr);
            cudaEventRecord(e1);
            TRUSS_CUDA(cudaEventSynchronize(e1));
            float m2;
            cudaEventElapsedTime(&m2, e0, e1);
            best_old = std::min(best_old, m2);
        }
        std::printf("GDN_TIME OLD32 T=%d: %.3f ms best-of-30, %.3f us/token/layer\n", T, best_old,
                    best_old * 1e3 / T);
        float best = 1e9f;
        for (int rep = 0; rep < 30; ++rep) {
            cudaEventRecord(e0);
            gdn::make_gb(dg, db, dgb, (int) g.size(), nullptr);
            gdn::delta_rule_gb(dq, dk, dv, dgb, s_kh, s_kh, o_kh, T, HK, HV2, nullptr);
            cudaEventRecord(e1);
            TRUSS_CUDA(cudaEventSynchronize(e1));
            float m2;
            cudaEventElapsedTime(&m2, e0, e1);
            best = std::min(best, m2);
        }
        std::printf("GDN_TIME KH32 T=%d: %.3f ms best-of-30, %.3f us/token/layer\n", T, best, best * 1e3 / T);
    }
    for (float * p : { dq, dk, dv, dg, db, s_ref, s_kh, o_ref, o_kh, dgb }) cudaFree(p);
    return ok ? 0 : 1;
}

// X3.2 AR12/E5a timing (GDN_TIME=1): best-of-30 delta_rule at T 1024 and 4096, HK/HV/S as above.
void time_block(std::mt19937 & rng_)
{
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(0.f, 1.f);
    for (int T : { 1024, 4096 }) {
        std::vector<float> q((size_t) T * HK * S), k(q.size()), v((size_t) T * HV * S), g((size_t) T * HV), b(g.size()),
            st((size_t) HV * S * S, 0.f);
        for (auto * a : { &q, &k }) {
            for (auto & x : *a) x = nd(rng);
            for (size_t r = 0; r < a->size() / S; ++r) {
                double n2 = 0;
                for (int i = 0; i < S; ++i) n2 += (*a)[r * S + i] * (*a)[r * S + i];
                for (int i = 0; i < S; ++i) (*a)[r * S + i] /= (float) std::sqrt(n2);
            }
        }
        for (auto & x : v) x = nd(rng);
        for (auto & x : g) x = std::log(0.1f + 0.9f * ud(rng));
        for (auto & x : b) x = ud(rng);
        float * dq = upload(q), * dk = upload(k), * dv = upload(v), * dg = upload(g), * db = upload(b),
              * ds = upload(st), * o;
        TRUSS_CUDA(cudaMalloc(&o, v.size() * 4));
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        float best = 1e9f;
        for (int rep = 0; rep < 30; ++rep) {
            cudaEventRecord(e0);
            gdn::delta_rule(dq, dk, dv, dg, db, nullptr, ds, o, T, HK, HV, nullptr);
            cudaEventRecord(e1);
            TRUSS_CUDA(cudaEventSynchronize(e1));
            float ms;
            cudaEventElapsedTime(&ms, e0, e1);
            best = std::min(best, ms);
        }
        std::printf("GDN_TIME T=%d Hk=%d Hv=%d: %.3f ms best-of-30, %.3f us/token/layer\n", T, HK, HV, best,
                    best * 1e3 / T);
        float * dgb;
        TRUSS_CUDA(cudaMalloc(&dgb, g.size() * 2 * 4));
        float best2 = 1e9f;
        for (int rep = 0; rep < 30; ++rep) {
            cudaEventRecord(e0);
            gdn::make_gb(dg, db, dgb, (int) g.size(), nullptr);
            gdn::delta_rule_gb(dq, dk, dv, dgb, nullptr, ds, o, T, HK, HV, nullptr);
            cudaEventRecord(e1);
            TRUSS_CUDA(cudaEventSynchronize(e1));
            float ms;
            cudaEventElapsedTime(&ms, e0, e1);
            best2 = std::min(best2, ms);
        }
        std::printf("GDN_TIME TPR T=%d: %.3f ms best-of-30, %.3f us/token/layer (incl make_gb)\n", T, best2,
                    best2 * 1e3 / T);
        cudaFree(dgb);
        for (float * p : { dq, dk, dv, dg, db, ds, o }) cudaFree(p);
    }
    (void) rng_;
}

int main(int argc, char ** argv)
{
    std::vector<int> Ts;
    for (int i = 1; i < argc; ++i) Ts.push_back(std::atoi(argv[i]));
    if (Ts.empty()) Ts = { 1, 12, 512, 2048, 8192 };
    try {
        std::mt19937 rng(7);
        int fails = 0;
        for (int T : Ts) fails += run(T, rng);
        for (int T : { 1, 1024, 4096 }) fails += run_kh32(T, rng);
        fails += run_rows8(rng);   // X3.2 S12
        fails += run_front1(rng);   // X3.2 S12
        if (std::getenv("GDN_TIME")) time_block(rng);
        std::printf("%s\n", fails ? "FAIL" : "PASS");
        return fails ? 1 : 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}

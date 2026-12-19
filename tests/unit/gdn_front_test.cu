// X3.2 S2: TensorFold GDN front + gated norm port (gdn::front_tf / output_norm_tf) vs the old TRUSS path
// (gdn::prepare conv/l2/gates + make_gb, gdn::output_norm), and the full front->delta_rule_gb chain vs
// prepare->delta_rule. Dims (16,32,128,4) as in the served model. usage: gdn_front_test [T ...]
#include "core/cuda_check.h"
#include "kernels/gdn/gdn_prefill.cuh"
#include "kernels/gdn/gdn_prepare.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace truss;

namespace {

constexpr int HK = 16, HV = 32, S = 128, K = 4, C = (2 * HK + HV) * S;
constexpr float EPS = 1e-6f;

float * upload(const std::vector<float> & v)
{
    float * d;
    TRUSS_CUDA(cudaMalloc(&d, v.size() * 4));
    TRUSS_CUDA(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    return d;
}

float * allocf(size_t n)
{
    float * d;
    TRUSS_CUDA(cudaMalloc(&d, n * 4));
    return d;
}

struct Cmp {
    double rel;
    double maxdiff;
    size_t differ;
};

Cmp cmpf(const float * a, const float * b, size_t n)   // a = new, b = reference
{
    std::vector<float> x(n), y(n);
    TRUSS_CUDA(cudaMemcpy(x.data(), a, n * 4, cudaMemcpyDeviceToHost));
    TRUSS_CUDA(cudaMemcpy(y.data(), b, n * 4, cudaMemcpyDeviceToHost));
    double num = 0, den = 0;
    Cmp r{ 0, 0, 0 };
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(x[i]) || !std::isfinite(y[i])) return { INFINITY, INFINITY, n };
        const double d = (double) x[i] - (double) y[i];
        num += d * d;
        den += (double) y[i] * y[i];
        r.maxdiff = std::max(r.maxdiff, std::fabs(d));
        r.differ += x[i] != y[i];
    }
    r.rel = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
    return r;
}

int run(int T, std::mt19937 & rng)
{
    const gdn::Dims dm{ HK, HV, S, K };
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(0.f, 1.f);
    auto rnd = [&](size_t n, float scale) {
        std::vector<float> v(n);
        for (auto & x : v) x = scale * nd(rng);
        return v;
    };
    const std::vector<float> qkv = rnd((size_t) T * C, 0.7f);
    const std::vector<float> cw = rnd((size_t) C * K, 0.25f);
    const std::vector<float> cs0 = rnd((size_t) (K - 1) * C, 0.5f);
    const std::vector<float> alpha = rnd((size_t) T * HV, 1.f);
    const std::vector<float> beta_raw = rnd((size_t) T * HV, 1.f);
    const std::vector<float> dtb = rnd(HV, 0.5f);
    std::vector<float> aval(HV);
    for (auto & x : aval) x = -(0.05f + ud(rng));   // ssm_a holds -A (negative), as in the gguf
    const std::vector<float> z = rnd((size_t) T * HV * S, 1.f);
    const std::vector<float> core_in = rnd((size_t) T * HV * S, 1.f);
    std::vector<float> gamma(S);
    for (auto & x : gamma) x = 1.f + 0.1f * nd(rng);
    const std::vector<float> state0 = rnd((size_t) HV * S * S, 0.1f);

    float * d_qkv = upload(qkv), * d_cw = upload(cw), * d_alpha = upload(alpha), * d_beta = upload(beta_raw);
    float * d_dtb = upload(dtb), * d_a = upload(aval), * d_z = upload(z), * d_gamma = upload(gamma);
    float * d_corein = upload(core_in);
    float * cs_old = upload(cs0), * cs_new = upload(cs0);
    float * q0 = allocf((size_t) T * HK * S), * k0 = allocf((size_t) T * HK * S), * v0 = allocf((size_t) T * HV * S);
    float * g0 = allocf((size_t) T * HV), * b0 = allocf((size_t) T * HV), * gb0 = allocf((size_t) T * HV * 2);
    float * q1 = allocf((size_t) T * HK * S), * k1 = allocf((size_t) T * HK * S), * v1 = allocf((size_t) T * HV * S);
    float * gb1 = allocf((size_t) T * HV * 2);

    int fails = 0;
    auto report = [&](const char * what, const Cmp & c, double tol) {
        const bool ok = c.rel <= tol;
        std::printf("  %-18s rel %.3e max %.3e differ %zu %s\n", what, c.rel, c.maxdiff, c.differ, ok ? "PASS" : "FAIL");
        fails += !ok;
    };

    // old path: prepare (conv+l2+gates, shifts state) + make_gb
    gdn::prepare(dm, d_qkv, d_cw, cs_old, d_alpha, d_beta, d_dtb, d_a, T, EPS, q0, k0, v0, g0, b0, nullptr);
    gdn::make_gb(g0, b0, gb0, T * HV, nullptr);
    // new path: front_tf + conv_shift
    gdn::front_tf(dm, d_qkv, cs_new, d_cw, d_alpha, d_beta, d_dtb, d_a, T, EPS, q1, k1, v1, gb1, nullptr);
    gdn::conv_shift(dm, d_qkv, cs_new, T, nullptr);
    TRUSS_CUDA(cudaDeviceSynchronize());
    std::printf("T=%d front vs prepare:\n", T);
    report("q", cmpf(q1, q0, (size_t) T * HK * S), 1e-5);
    report("k", cmpf(k1, k0, (size_t) T * HK * S), 1e-5);
    report("v", cmpf(v1, v0, (size_t) T * HV * S), 1e-5);
    report("gb", cmpf(gb1, gb0, (size_t) T * HV * 2), 1e-5);
    report("conv_state", cmpf(cs_new, cs_old, (size_t) (K - 1) * C), 1e-6);

    // gated norm: old vs TF port on the same random core
    half * o0, * o1;
    TRUSS_CUDA(cudaMalloc(&o0, (size_t) T * HV * S * 2));
    TRUSS_CUDA(cudaMalloc(&o1, (size_t) T * HV * S * 2));
    gdn::output_norm(dm, d_corein, d_z, d_gamma, T, EPS, o0, nullptr);
    gdn::output_norm_tf(dm, d_corein, d_z, d_gamma, T, EPS, o1, nullptr);
    TRUSS_CUDA(cudaDeviceSynchronize());
    {
        const size_t n = (size_t) T * HV * S;
        std::vector<half> x(n), y(n);
        TRUSS_CUDA(cudaMemcpy(x.data(), o1, n * 2, cudaMemcpyDeviceToHost));
        TRUSS_CUDA(cudaMemcpy(y.data(), o0, n * 2, cudaMemcpyDeviceToHost));
        double num = 0, den = 0;
        size_t differ = 0;
        bool finite = true;
        for (size_t i = 0; i < n; ++i) {
            const float fx = __half2float(x[i]), fy = __half2float(y[i]);
            finite &= std::isfinite(fx) && std::isfinite(fy);
            const double d = (double) fx - (double) fy;
            num += d * d;
            den += (double) fy * fy;
            differ += x[i] != y[i];
        }
        const double rel = finite ? std::sqrt(num / den) : INFINITY;
        std::printf("  %-18s rel %.3e differ %zu/%zu %s\n", "output_norm", rel, differ, n, rel <= 1e-4 ? "PASS" : "FAIL");
        fails += rel > 1e-4;
    }

    // full chain: prepare+delta_rule vs front_tf+delta_rule_gb (fresh copies of the same start state)
    float * st0 = upload(state0), * st1 = upload(state0);
    float * core0 = allocf((size_t) T * HV * S), * core1 = allocf((size_t) T * HV * S);
    float * so0 = allocf((size_t) HV * S * S), * so1 = allocf((size_t) HV * S * S);
    gdn::delta_rule(q0, k0, v0, g0, b0, st0, so0, core0, T, HK, HV, nullptr);
    gdn::delta_rule_gb(q1, k1, v1, gb1, st1, so1, core1, T, HK, HV, nullptr);
    TRUSS_CUDA(cudaDeviceSynchronize());
    std::printf("T=%d full chain:\n", T);
    report("core", cmpf(core1, core0, (size_t) T * HV * S), 1e-4);
    report("state", cmpf(so1, so0, (size_t) HV * S * S), 1e-3);

    for (void * p : { (void *) d_qkv, (void *) d_cw, (void *) cs_old, (void *) cs_new, (void *) d_alpha,
                     (void *) d_beta, (void *) d_dtb, (void *) d_a, (void *) d_z, (void *) d_gamma,
                     (void *) d_corein, (void *) q0, (void *) k0, (void *) v0, (void *) g0, (void *) b0,
                     (void *) gb0, (void *) q1, (void *) k1, (void *) v1, (void *) gb1, (void *) o0, (void *) o1,
                     (void *) st0, (void *) st1, (void *) core0, (void *) core1, (void *) so0, (void *) so1 })
        cudaFree(p);
    std::printf("T=%d %s\n", T, fails ? "FAIL" : "PASS");
    return fails;
}

}  // namespace

int main(int argc, char ** argv)
{
    try {
        std::mt19937 rng(777);
        int fails = 0;
        if (argc > 1) {
            for (int i = 1; i < argc; ++i) fails += run(std::atoi(argv[i]), rng);
        } else {
            for (int T : { 1, 64, 1000, 2048, 4096 }) fails += run(T, rng);
        }
        std::printf("%s\n", fails ? "FAIL" : "PASS");
        return fails ? 1 : 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}

// tk-bench-cpu-vs-ref (I7f): does the CPU tier compute the SAME expert the GPU would? One question, CPU only.
//
// I6/I7/I7b/I7c measured: with TRUSS_CPU_DYNAMIC=1 two teacher-fed solo runs differ by max logit diff 7-20 (the
// served path), while CPU_TRELLIS=0 and the static split are EXACT. The plan bookkeeping (MOE_AUDIT=1) and the ring
// slot bytes (MOE_AUDIT=2) are clean, and HINT_K=0 / PCIE_FRAC=0 / ADMIT_IDLE=0 all still differ. The remaining
// hypothesis: the CPU tier's output for expert e is NOT the GPU's output for the same e - static mode always runs e
// on one device (self-consistent), dynamic mode moves e between CPU and GPU (on_device), so two solo runs diverge.
//
// This answers it without a GPU: for ~20 (layer, expert) pairs of the real X3.1 pack, random x (d_model), run
//   A = the CPU tier: cpu::ExpertPool (trellis path), one slot, w = 1 - the same call run_doorbell makes;
//   B = an fp32 reference: dequant the SAME trellis bytes with the GPU codec's host decode (cpu::trellis_weight_ref,
//       the bit-by-bit mul1 codebook value, verified against exllamav3 in cpu_trellis_test) and a plain fp64 gemv:
//       a = H128(suh*x) per 128-block, c = W a, y = svh * H128(c); h = silu(gate)*up; down the same.
// Print max abs diff and rel err per pair. Healthy is ~1e-3 (int16 activations + summation order; the same band as
// the GPU's fp16 activations, printed alongside as ref16). A wrong layout (row order, scale, a K-tile tail, an
// expert index offset) shows up as rel err ~1. Exit code is the verdict.
//
// The pair set covers every rate K present in the pack (rare experts get the low rates - exactly the ones the CPU
// tier computes) plus spread-out extra pairs; deterministic (fixed seed).
//
// usage: tk-bench-cpu-vs-ref [gguf=the served X3.1 pack] [pairs=20] [threads=8]
#include "cpu/expert_q4.h"
#include "cpu/expert_trellis.h"
#include "formats/gguf.h"
#include "formats/trellis_table.h"

#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using namespace truss;

namespace {

struct Pair {
    int layer, expert;
    bool operator<(const Pair & o) const { return layer != o.layer ? layer < o.layer : expert < o.expert; }
};

struct Tables {
    formats::ExpertTable gate, up, down;
};

// 128-point Walsh-Hadamard (Sylvester order) scaled 1/sqrt(128), in place, fp64 (the unit test's h128)
void h128(double * v)
{
    for (int h = 1; h < 128; h <<= 1)
        for (int i = 0; i < 128; i += 2 * h)
            for (int j = i; j < i + h; ++j) {
                const double a = v[j], b = v[j + h];
                v[j] = a + b, v[j + h] = a - b;
            }
    for (int j = 0; j < 128; ++j) v[j] /= std::sqrt(128.0);
}

inline float r16(float x) { return _cvtsh_ss(_cvtss_sh(x, _MM_FROUND_TO_NEAREST_INT)); }

// one expert's three matrices, viewed exactly as runtime's CPU tier loader views the pinned copy (cpu_tier.cc):
// tiles at the meta word offset, suh row e, svh row e. Here the bytes are the GGUF mapping, which the pinned copy
// is copied from - the same bytes the GPU's ring copies
cpu::TrellisMat view(const formats::ExpertTable & T, int e)
{
    return { reinterpret_cast<const uint32_t *>(T.trellis->data + (size_t) T.offset[e] * 2), T.k[e], (int) T.in,
             (int) T.out, reinterpret_cast<const uint16_t *>(T.suh->data) + (size_t) e * T.in,
             reinterpret_cast<const uint16_t *>(T.svh->data) + (size_t) e * T.out };
}

// dense fp32 decode of one matrix: W[o][i] = the trellis codebook value, bit-by-bit host decode of the GPU codec
void decode_dense(const cpu::TrellisMat & m, std::vector<float> & W)
{
    W.resize((size_t) m.out * m.in);
    for (int o = 0; o < m.out; ++o)
        for (int i = 0; i < m.in; ++i) W[(size_t) o * m.in + i] = cpu::trellis_weight_ref(m, o, i);
}

// y[o] = svh[o] * H128(W a)[o], a = H128(suh * x), fp64 gemv on the decoded W. act16 rounds the activations to
// fp16 after each Hadamard (what the GPU's window feeds its MMA)
void proj_ref(const cpu::TrellisMat & m, const std::vector<float> & W, const double * x, bool act16, double * y)
{
    std::vector<double> a(m.in), c(m.out);
    for (int i = 0; i < m.in; ++i) a[i] = x[i] * _cvtsh_ss(m.suh[i]);
    for (int b = 0; b < m.in; b += 128) h128(&a[b]);
    if (act16)
        for (auto & v : a) v = r16((float) v);
    for (int o = 0; o < m.out; ++o) {
        double s = 0;
        const float * wr = &W[(size_t) o * m.in];
        for (int i = 0; i < m.in; ++i) s += (double) wr[i] * a[i];
        c[o] = s;
    }
    for (int b = 0; b < m.out; b += 128) h128(&c[b]);
    for (int o = 0; o < m.out; ++o) y[o] = c[o] * _cvtsh_ss(m.svh[o]);
}

double ms_since(std::chrono::steady_clock::time_point t0)
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

int main(int argc, char ** argv)
{
    const std::string path = argc > 1
        ? argv[1]
        : std::string(std::getenv("HOME") ? std::getenv("HOME") : "/home/green-gpu") +
              "/ML_projects/flashnext/20261003_x31/data/flashnext-x31-00001-of-00002.gguf";
    const int n_pairs = argc > 2 ? std::atoi(argv[2]) : 20;
    const int threads = argc > 3 ? std::atoi(argv[3]) : 8;

    auto t_all = std::chrono::steady_clock::now();
    std::unique_ptr<gguf::File> f;
    try {
        f = gguf::File::open(path);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "open failed: %s\n", e.what());
        return 2;
    }
    auto I = [&](const char * k) { return (int) f->get_int("qwen4exp." + std::string(k)); };
    const int n_layer = (int) I("block_count"), d_model = (int) I("embedding_length"),
              n_expert = (int) I("expert_count"), d_ff = (int) I("expert_feed_forward_length");
    std::printf("%s: %d layers, d_model %d, d_ff_exp %d, %d experts\n", path.c_str(), n_layer, d_model, d_ff,
                n_expert);

    // the expert tables of every MoE layer (read_expert_table also checks the meta: offsets contiguous, in order,
    // total = the tensor - a layout error there throws per projection)
    std::map<int, Tables> tabs;
    for (int l = 0; l < n_layer; ++l) {
        const std::string pg = "blk." + std::to_string(l) + ".ffn_gate_exps";
        if (!f->find(pg + ".m3_trellis")) continue;
        try {
            Tables t{ formats::read_expert_table(*f, pg),
                      formats::read_expert_table(*f, "blk." + std::to_string(l) + ".ffn_up_exps"),
                      formats::read_expert_table(*f, "blk." + std::to_string(l) + ".ffn_down_exps") };
            if ((int) t.gate.k.size() != n_expert || t.gate.in != d_model || t.gate.out != d_ff ||
                t.down.in != d_ff || t.down.out != d_model)
                throw std::runtime_error("shapes disagree with the metadata");
            tabs[l] = std::move(t);
        } catch (const std::exception & e) {
            std::printf("layer %d: SKIP (%s)\n", l, e.what());
        }
    }
    if (tabs.empty()) {
        std::fprintf(stderr, "no ffn_gate_exps trellis tables found\n");
        return 2;
    }

    // the rate histogram over all (layer, expert, projection), and the first pair carrying each K
    std::map<int, int> k_count;
    std::map<int, Pair> k_first;
    for (const auto & [l, t] : tabs)
        for (int e = 0; e < n_expert; ++e)
            for (const formats::ExpertTable * T : { &t.gate, &t.up, &t.down }) {
                ++k_count[T->k[e]];
                if (!k_first.count(T->k[e])) k_first[T->k[e]] = { l, e };
            }
    std::printf("rates over %zu layers x %d experts x 3 projections: ", tabs.size(), n_expert);
    for (const auto & [k, n] : k_count)
        std::printf("K%.1f:%d ", formats::k_bits(k), n);
    std::printf("\n");

    // pairs: one per distinct K first, then deterministic spread to n_pairs
    std::set<Pair> chosen;
    std::vector<Pair> pairs;
    for (const auto & [k, pr] : k_first)
        if ((int) pairs.size() < n_pairs && chosen.insert(pr).second) pairs.push_back(pr);
    std::mt19937 g(7);
    std::vector<int> layers;
    for (const auto & [l, t] : tabs) layers.push_back(l);
    while ((int) pairs.size() < n_pairs) {
        const Pair pr{ layers[g() % layers.size()], (int) (g() % (unsigned) n_expert) };
        if (chosen.insert(pr).second) pairs.push_back(pr);
    }
    std::sort(pairs.begin(), pairs.end());

    cpu::ExpertPool pool(threads, d_model, d_ff, 0.f);   // FlashNext: SWIGLU_LIMIT 0
    std::vector<float> Wg, Wu, Wd, x(d_model), y((size_t) d_model);
    std::vector<double> xd(d_model), g64(d_ff), u64(d_ff), h64(d_ff), yref(d_model), yref16(d_model);
    std::normal_distribution<float> nd;
    const double rel_ok = 0.05;   // healthy ~1e-3; a layout/index bug is ~1
    double worst = 0, worst16 = 0;
    int fails = 0, skipped = 0;
    std::printf("\n%-12s %-14s %10s %12s %12s %14s %14s  %s\n", "pair", "K g/u/d", "pool ms", "max|diff|", "rel err",
                "rel vs fp16act", "ref16 vs exact", "verdict");
    for (const Pair & pr : pairs) {
        const Tables & t = tabs[pr.layer];
        const int kg = t.gate.k[pr.expert], ku = t.up.k[pr.expert], kd = t.down.k[pr.expert];
        auto k_ok = [](int k) { return (k >= 1 && k <= 6) || k == 25 || k == 35; };
        if (!(k_ok(kg) && k_ok(ku) && k_ok(kd))) {   // the CPU tier rejects these at load (cpu_tier.cc require)
            std::printf("L%-2d e%-3d  K %d/%d/%d SKIP (K outside the CPU tier's 1..6,25,35)\n", pr.layer, pr.expert,
                        kg, ku, kd);
            ++skipped;
            continue;
        }
        const cpu::TrellisExpert ex{ view(t.gate, pr.expert), view(t.up, pr.expert), view(t.down, pr.expert) };
        std::mt19937 gx(1000u + 31u * pr.layer + pr.expert);
        for (auto & v : x) v = nd(gx);
        std::fill(y.begin(), y.end(), std::numeric_limits<float>::quiet_NaN());   // NaN-fill: the pool must write every cell
        std::vector<cpu::Slot> slots{ { 0, nullptr, 1.f, &ex } };
        const auto t0 = std::chrono::steady_clock::now();
        pool.run(x.data(), 1, slots, y.data());
        const double pool_ms = ms_since(t0);
        bool bad = false;
        for (float v : y)
            if (!std::isfinite(v)) bad = true;
        if (bad) {
            std::printf("L%-2d e%-3d  FAIL: pool output has a non-finite value\n", pr.layer, pr.expert);
            ++fails;
            continue;
        }
        for (size_t i = 0; i < x.size(); ++i) xd[i] = x[i];
        decode_dense(ex.gate, Wg), decode_dense(ex.up, Wu), decode_dense(ex.down, Wd);
        // exact reference: fp64 activations, codebook weights
        proj_ref(ex.gate, Wg, xd.data(), false, g64.data());
        proj_ref(ex.up, Wu, xd.data(), false, u64.data());
        for (int j = 0; j < d_ff; ++j) h64[j] = g64[j] / (1.0 + std::exp(-g64[j])) * u64[j];
        proj_ref(ex.down, Wd, h64.data(), false, yref.data());
        // the GPU-equivalent reference: the same weights, fp16-rounded activations (its own distance to exact is
        // the floor this test's healthy band sits at)
        proj_ref(ex.gate, Wg, xd.data(), true, g64.data());
        proj_ref(ex.up, Wu, xd.data(), true, u64.data());
        for (int j = 0; j < d_ff; ++j) h64[j] = g64[j] / (1.0 + std::exp(-g64[j])) * u64[j];
        proj_ref(ex.down, Wd, h64.data(), true, yref16.data());
        {
            double max_abs = 0, num = 0, den = 0, num16 = 0, den16 = 0, fl = 0;
            for (int i = 0; i < d_model; ++i) {
                const double d = y[i] - yref[i], d16 = y[i] - yref16[i], e16 = yref16[i] - yref[i];
                max_abs = std::max(max_abs, std::fabs(d));
                num += d * d, den += yref[i] * yref[i];
                num16 += d16 * d16, den16 += yref16[i] * yref16[i];
                fl += e16 * e16;
            }
            const double rel = std::sqrt(num / std::max(den, 1e-300)), rel16 = std::sqrt(num16 / std::max(den16, 1e-300)),
                         floor16 = std::sqrt(fl / std::max(den, 1e-300));
            const bool ok = rel < rel_ok;
            worst = std::max(worst, rel), worst16 = std::max(worst16, rel16);
            fails += !ok;
            char kb[32];
            std::snprintf(kb, sizeof kb, "%.1f/%.1f/%.1f", formats::k_bits(kg), formats::k_bits(ku),
                          formats::k_bits(kd));
            char tag[16];
            std::snprintf(tag, sizeof tag, "L%-2d e%-3d", pr.layer, pr.expert);
            std::printf("%-12s %-14s %10.2f %12.3e %12.3e %14.3e %14.3e  %s\n", tag, kb, pool_ms, max_abs, rel,
                        rel16, floor16, ok ? "ok" : (rel > 0.5 ? "FAIL (layout?)" : "FAIL"));
        }
    }
    std::printf("\n%d pairs (%d skipped), %d thread(s): worst rel %.3e, worst rel vs fp16act-ref %.3e, "
                "healthy band ~1e-3, threshold %.2f -> %s in %.1f s\n",
                (int) pairs.size(), skipped, threads, worst, worst16, rel_ok,
                fails == 0 ? "PASS (the CPU tier's experts match the host-decoded reference)" : "FAIL",
                ms_since(t_all) / 1000.0);
    return fails == 0 ? 0 : 1;
}

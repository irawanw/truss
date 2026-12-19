// Catalog of a model GGUF as TRUSS reads it: bytes per tensor class (the budget sheet's rows, CP0 §e), a check of
// every trellis expert table, and, for a known architecture, the model binding (every tensor bound, every shape
// right).
// usage: tk-pack-inspect <model.gguf | any shard>          summary
//        tk-pack-inspect <model.gguf> list                 one line per tensor (tests/unit/gguf_reader_check.py)
//        tk-pack-inspect <model.gguf> meta                 every metadata key, sorted, one "key = value" line
// TRUSS_EXPERT_OVERLAY=<file>: read that overlay over the model first, as the C API does (deepseek41: the experts).
#include "formats/gguf.h"
#include "formats/trellis_table.h"
#include "model/deepseek41/config.h"
#include "model/deepseek41/weights.h"
#include "model/qwen4exp/config.h"
#include "model/qwen4exp/weights.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using truss::gguf::File;
using truss::gguf::Tensor;

namespace {

bool has(const std::string & s, const char * part) { return s.find(part) != std::string::npos; }

bool ends_with(const std::string & s, const std::string & sfx)
{
    return s.size() >= sfx.size() && s.compare(s.size() - sfx.size(), sfx.size(), sfx) == 0;
}

// Budget-sheet class of a tensor, by name (qwen4exp naming). Order matters: first match wins.
const char * tensor_class(const std::string & n)
{
    if (has(n, "_exps.")) return "routed experts";
    if (has(n, "_shexp")) return "shared expert";
    if (has(n, "ffn_gate_inp")) return "router";
    if (has(n, "hc_")) return "hyper-connections";
    if (has(n, "indexer.")) return "DSA indexer";
    if (has(n, "ple") || has(n, "per_layer_token_embd")) return "PLE";
    if (n.rfind("token_embd", 0) == 0) return "token_embd";
    if (n.rfind("output.", 0) == 0) return "lm_head";
    if (has(n, "nextn") || has(n, "mtp")) return "MTP";
    if (has(n, "attn_") || has(n, "ssm_")) return "mixer";
    return "other";
}

std::string shape_str(const Tensor & t)
{
    std::string s;
    for (size_t i = 0; i < t.shape.size(); ++i) s += (i ? "," : "") + std::to_string(t.shape[i]);
    return s;
}

void print_value(const truss::gguf::Value & v)
{
    if (const auto * p = std::get_if<int64_t>(&v)) {
        std::printf("%lld", (long long) *p);
    } else if (const auto * p = std::get_if<double>(&v)) {
        std::printf("%.17g", *p);
    } else if (const auto * p = std::get_if<bool>(&v)) {
        std::printf("%s", *p ? "true" : "false");
    } else if (const auto * p = std::get_if<std::string>(&v)) {
        std::printf("%s", p->c_str());
    } else if (const auto * p = std::get_if<std::vector<int64_t>>(&v)) {
        if (p->size() > 16) { std::printf("[%zu ints]", p->size()); return; }
        for (size_t i = 0; i < p->size(); ++i) std::printf("%s%lld", i ? ", " : "[", (long long) (*p)[i]);
        std::printf("]");
    } else if (const auto * p = std::get_if<std::vector<double>>(&v)) {
        if (p->size() > 16) { std::printf("[%zu floats]", p->size()); return; }
        for (size_t i = 0; i < p->size(); ++i) std::printf("%s%.17g", i ? ", " : "[", (*p)[i]);
        std::printf("]");
    } else if (const auto * p = std::get_if<std::vector<bool>>(&v)) {
        if (p->size() > 16) { std::printf("[%zu bools]", p->size()); return; }
        for (size_t i = 0; i < p->size(); ++i) std::printf("%s%s", i ? ", " : "[", (*p)[i] ? "true" : "false");
        std::printf("]");
    } else if (const auto * p = std::get_if<std::vector<std::string>>(&v)) {
        if (p->size() > 16) { std::printf("[%zu strings]", p->size()); return; }
        for (size_t i = 0; i < p->size(); ++i) std::printf("%s%s", i ? ", " : "[", (*p)[i].c_str());
        std::printf("]");
    }
}

// Every metadata key, sorted, one "key = value" line: the hparam sheet of a family whose family code does not exist
// yet (a drafter checkpoint) is read straight off the file this way.
void metadata(const File & f)
{
    std::vector<std::string> keys;
    keys.reserve(f.metadata().size());
    for (const auto & [k, v] : f.metadata()) keys.push_back(k);
    std::sort(keys.begin(), keys.end());
    for (const auto & k : keys) {
        std::printf("%s = ", k.c_str());
        print_value(*f.get(k));
        std::printf("\n");
    }
}

void list(const File & f)
{
    for (const Tensor & t : f.tensors())
        std::printf("%s\t%s\t%s\t%d\t%llu\t%llu\n", t.name.c_str(), truss::gguf::type_info(t.type)->name,
                    shape_str(t).c_str(), t.shard, (unsigned long long) t.file_offset, (unsigned long long) t.bytes);
}

void classes(const File & f)
{
    struct Row { uint64_t bytes = 0; long tensors = 0; std::map<std::string, uint64_t> by_type; };
    std::map<std::string, Row> rows;
    std::vector<std::string> others;
    uint64_t total = 0;
    for (const Tensor & t : f.tensors()) {
        const char * cls = tensor_class(t.name);
        Row & r = rows[cls];
        r.bytes += t.bytes;
        ++r.tensors;
        r.by_type[truss::gguf::type_info(t.type)->name] += t.bytes;
        total += t.bytes;
        if (std::strcmp(cls, "other") == 0 && others.size() < 12) others.push_back(t.name);
    }
    std::printf("\n%-18s %8s %10s %9s  by type (GiB)\n", "class", "tensors", "GiB", "GB");
    for (auto & [cls, r] : rows) {
        std::printf("%-18s %8ld %10.3f %9.3f ", cls.c_str(), r.tensors, r.bytes / 1073741824.0, r.bytes / 1e9);
        for (auto & [ty, b] : r.by_type) std::printf(" %s %.3f", ty.c_str(), b / 1073741824.0);
        std::printf("\n");
    }
    std::printf("%-18s %8zu %10.3f %9.3f\n", "total", f.tensors().size(), total / 1073741824.0, total / 1e9);
    if (!others.empty()) {
        std::printf("\nunclassified (first %zu):", others.size());
        for (auto & n : others) std::printf(" %s", n.c_str());
        std::printf("\n");
    }
}

void expert_tables(const File & f)
{
    long projections = 0;
    uint64_t words = 0, scales = 0, meta = 0;
    std::map<int, long> k_hist;
    const std::string sfx = ".m3_trellis";
    for (const Tensor & t : f.tensors()) {
        if (!ends_with(t.name, sfx)) continue;
        const std::string base = t.name.substr(0, t.name.size() - sfx.size());
        const Tensor * suh = f.find(base + ".m3_suh");
        if (suh && suh->shape.size() == 1) continue;   // a dense matrix's group, not an expert table
        const auto e = truss::formats::read_expert_table(f, base);
        projections += e.n_expert;
        words += e.trellis->bytes;
        scales += e.suh->bytes + e.svh->bytes;
        meta += e.meta->bytes;
        for (int k : e.k) ++k_hist[k];
    }
    if (!projections) return;
    std::printf("\ntrellis expert tables: %ld expert-projections, all consistent\n", projections);
    std::printf("  words %.3f GiB, suh+svh %.3f GiB, meta %.1f KiB; %.4f MB per expert (3 projections)\n  K:",
                words / 1073741824.0, scales / 1073741824.0, meta / 1024.0,
                (double) (words + scales + meta) / (projections / 3.0) / 1e6);
    for (auto & [k, n] : k_hist) std::printf(" K%d %ld", k, n);
    std::printf("\n");
}

void bind_model(const File & f)
{
    const std::string arch = f.get_string("general.architecture");
    if (arch == "deepseek41") {
        const auto c = truss::deepseek41::Config::from_gguf(f);
        const auto w = truss::deepseek41::bind(f, c);
        int cmp = 0, idx = 0;
        for (int l = 0; l < c.n_layer; ++l) cmp += c.is_kv_source(l), idx += c.is_index_source(l);
        std::printf("\ndeepseek41 binding: all %zu tensors bound; %d layers (%d KV sources, %d index sources), Engram at",
                    f.tensors().size(), c.n_layer, cmp, idx);
        for (auto l : c.engram.layers) std::printf(" %lld", (long long) l);
        std::printf("; d_model %d, vocab %d, experts %d top-%d (x%.2f, clamp %.0f), hc %d, window %d\n", c.d_model,
                    c.n_vocab, c.n_expert, c.n_expert_used, c.expert_scale, c.swiglu_limit, c.hc, c.window);
        return;
    }
    if (arch != "qwen4exp") {
        std::printf("\nno TRUSS model binding for architecture %s\n", arch.c_str());
        return;
    }
    const auto c = truss::qwen4exp::Config::from_gguf(f);
    const auto w = truss::qwen4exp::bind(f, c);
    int gdn = 0, dsa = 0;
    for (const auto & l : w.layers) (l.mixer == truss::qwen4exp::Mixer::GDN ? gdn : dsa)++;
    std::printf("\nqwen4exp binding: all %zu tensors bound; %d layers (%d GDN, %d DSA), PLE at", f.tensors().size(),
                c.n_layer, gdn, dsa);
    for (auto l : c.ple_layers) std::printf(" %lld", (long long) l);
    std::printf("; d_model %d, vocab %d, experts %d top-%d, hc %d x rank %d\n", c.d_model, c.n_vocab, c.n_expert,
                c.n_expert_used, c.hc, c.hc_rank);
}

}  // namespace

int main(int argc, char ** argv)
{
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <model.gguf> [list | meta]\n", argv[0]);
        return 2;
    }
    try {
        const auto f = File::open(argv[1]);
        if (const char * ov = std::getenv("TRUSS_EXPERT_OVERLAY")) {   // a comma list, as the C API reads it
            for (std::string rest = ov; !rest.empty();) {
                const size_t comma = rest.find(',');
                const std::string path = rest.substr(0, comma);
                rest = comma == std::string::npos ? "" : rest.substr(comma + 1);
                if (!path.empty()) f->overlay(path);
            }
            std::printf("overlays %s: %zu tensors replaced\n", ov, f->overlaid());
        }
        if (argc > 2 && std::strcmp(argv[2], "list") == 0) {
            list(*f);
            return 0;
        }
        if (argc > 2 && std::strcmp(argv[2], "meta") == 0) {
            metadata(*f);
            return 0;
        }
        std::printf("%s: %zu shards, %zu tensors, %zu metadata keys, arch %s\n", argv[1], f->shard_paths().size(),
                    f->tensors().size(), f->metadata().size(), f->get_string("general.architecture").c_str());
        classes(*f);
        expert_tables(*f);
        bind_model(*f);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}

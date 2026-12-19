#include "blocks/linear.h"

#include "engine/limits.h"

#include <algorithm>
#include <cstdlib>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>

namespace truss::blocks {

namespace {

// A tensor's file pages are dead weight once it has been copied to the device. MADV_DONTNEED only drops them: the
// mapping stays PROT_READ|MAP_SHARED, so a later touch re-faults from disk and nothing can break. Done per tensor to
// keep the peak RSS down (upload used to fault ~48 GB at once, TRACKER #72).
void release_tensor(const gguf::Tensor * t)
{
    long ps = sysconf(_SC_PAGESIZE);
    if (!t || !t->data || !t->bytes || ps <= 0) return;
    const uintptr_t a = (uintptr_t) t->data, m = (uintptr_t) ps - 1;
    const uintptr_t lo = a & ~m, hi = (a + (uintptr_t) t->bytes + m) & ~m;
    madvise((void *) lo, (size_t) (hi - lo), MADV_DONTNEED);
}

// The tensors' file pages, faulted in by 16 threads (MADV_POPULATE_READ, 64 MB pieces) before the uploads read them:
// the pageable copies otherwise fault every 4 KB page on one thread (~2.6 s for ~5 GB).
void prefault(const std::vector<T> & a, const std::vector<T> & b, const std::vector<T> & c)
{
#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22
#endif
    const long ps = sysconf(_SC_PAGESIZE);
    if (ps <= 0) return;
    constexpr size_t PIECE = 64u << 20;
    std::vector<std::pair<uintptr_t, size_t>> pieces;
    for (const auto * v : { &a, &b, &c })
        for (T t : *v) {
            if (!t || !t->data || !t->bytes) continue;
            const uintptr_t m = (uintptr_t) ps - 1, lo = (uintptr_t) t->data & ~m,
                            hi = ((uintptr_t) t->data + t->bytes + m) & ~m;
            for (uintptr_t x = lo; x < hi; x += PIECE) pieces.push_back({ x, std::min<size_t>(PIECE, hi - x) });
        }
    std::atomic<size_t> next{ 0 };
    std::vector<std::thread> th;
    for (int i = 0; i < 16; ++i)
        th.emplace_back([&] {
            for (size_t j; (j = next.fetch_add(1)) < pieces.size();)
                madvise((void *) pieces[j].first, pieces[j].second, MADV_POPULATE_READ);   // best effort
        });
    for (auto & t : th) t.join();
}

}  // namespace

Linear::~Linear()
{
    if (host_q_) cudaFreeHost(host_q_);
    if (host_d_) cudaFreeHost(host_d_);
    for (void * p : plain8_bufs_) cudaFree(p);
}

namespace {

int p8_block_of(int n)
{
    int b = 1;
    while (n % (b * 2) == 0 && b * 2 <= 4096) b *= 2;
    return b;
}

bool env_on(const char * n)
{
    const char * e = std::getenv(n);
    return e && e[0] == '1';
}

// X3.2 S4b.1: TF plain8 1-row decode (t8_u1_body port) behind TRUSS_TF_DEC_U1=1 (default: AR32 rot16+gemv).
bool tf_dec_u1_on()
{
    static const bool v = env_on("TRUSS_TF_DEC_U1");
    return v;
}


}  // namespace

// X3.2 E4c: parse TRUSS_PLAIN8_FILE (see scripts/qwen4_x32_trunk_plain8.py for the format) and upload the
// matrices the stage actually added, matched by gguf tensor name with shape checks. Plain8 tensors are
// skipped by the Q8_0 repack in upload() (their q8_ entry never exists; lin() routes them to plain8).
void Linear::upload_plain8()
{
    if (!env_on("TRUSS_TRUNK_PLAIN8")) return;
    const char * path = std::getenv("TRUSS_PLAIN8_FILE");
    if (!path || !*path) throw std::runtime_error("TRUSS_TRUNK_PLAIN8=1 but TRUSS_PLAIN8_FILE is unset");
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error(std::string("plain8: cannot open ") + path);
    char magic[4];
    in.read(magic, 4);
    if (!in || std::string(magic, 4) != "P8T1") throw std::runtime_error(std::string("plain8: bad magic in ") + path);
    uint32_t count = 0;
    in.read(reinterpret_cast<char *>(&count), 4);
    std::unordered_map<std::string, T> by_name;
    for (T t : q8_list_)
        if (t) by_name[t->name] = t;
    std::vector<std::pair<int, std::vector<uint8_t>>> signs_host;
    for (uint32_t i = 0; i < count; ++i) {
        uint16_t nl = 0;
        in.read(reinterpret_cast<char *>(&nl), 2);
        std::string name(nl, '\0');
        in.read(name.data(), nl);
        uint32_t inn = 0, out = 0;
        uint64_t plen = 0, slen = 0;
        in.read(reinterpret_cast<char *>(&inn), 4);
        in.read(reinterpret_cast<char *>(&out), 4);
        in.read(reinterpret_cast<char *>(&plen), 8);
        in.read(reinterpret_cast<char *>(&slen), 8);
        if (!in) throw std::runtime_error("plain8: truncated entry header");
        const auto it = by_name.find(name);
        const bool use = act_ == Activations::FP16 && it != by_name.end() && it->second->shape.size() >= 1 &&
                         (int) it->second->shape[0] == (int) inn &&
                         (int) (it->second->elements() / (uint64_t) inn) == (int) out;
        if (plen != (uint64_t) (out / 128) * (inn / 64) * 8192 || slen != (uint64_t) out * 2)
            throw std::runtime_error("plain8: entry sizes disagree with in/out for " + name);
        if (!use) {
            in.ignore((std::streamsize) (plen + slen));
            if (!in) throw std::runtime_error("plain8: truncated entry data");
            continue;
        }
        std::vector<uint8_t> packed(plen);
        in.read(reinterpret_cast<char *>(packed.data()), (std::streamsize) plen);
        std::vector<uint8_t> srow(slen);
        in.read(reinterpret_cast<char *>(srow.data()), (std::streamsize) slen);
        if (!in) throw std::runtime_error("plain8: truncated entry data");
        uint8_t * dw = g_.alloc<uint8_t>(packed.size());
        half * ds = g_.alloc<half>(srow.size() / 2);
        TRUSS_CUDA(cudaMemcpy(dw, packed.data(), packed.size(), cudaMemcpyHostToDevice));
        TRUSS_CUDA(cudaMemcpy(ds, srow.data(), srow.size(), cudaMemcpyHostToDevice));
        plain8_bufs_.push_back(dw);
        plain8_bufs_.push_back(ds);
        plain8_[it->second] = { { dw, ds, (int) inn, (int) out }, nullptr };
    }
    uint32_t nsigns = 0;
    in.read(reinterpret_cast<char *>(&nsigns), 4);
    for (uint32_t i = 0; i < nsigns; ++i) {
        uint32_t b = 0, len = 0;
        in.read(reinterpret_cast<char *>(&b), 4);
        in.read(reinterpret_cast<char *>(&len), 4);
        std::vector<uint8_t> by(len);
        in.read(reinterpret_cast<char *>(by.data()), (std::streamsize) len);
        if (!in) throw std::runtime_error("plain8: truncated signs");
        uint32_t * d = g_.alloc<uint32_t>((len + 3) / 4);
        TRUSS_CUDA(cudaMemset(d, 0, ((len + 3) / 4) * 4));
        TRUSS_CUDA(cudaMemcpy(d, by.data(), len, cudaMemcpyHostToDevice));
        plain8_bufs_.push_back(d);
        p8_signs_[(int) b] = d;
    }
    for (auto & kv : plain8_) {
        const int b = p8_block_of(kv.second.M.in);
        const auto it = p8_signs_.find(b);
        if (it == p8_signs_.end()) throw std::runtime_error("plain8: no sign vector for block size");
        kv.second.isign = it->second;
    }
    std::fprintf(stderr, "plain8: %zu matrices from %s\n", plain8_.size(), path);
    // X3.2 S4d: preallocate the armed producer buffers now (upload time), never inside a graph capture.
    {
        size_t mx = 0;
        for (auto & kv : plain8_) mx = std::max(mx, (size_t) kv.second.M.in);
        if (mx) {
            p8xq_ = g_.alloc<int8_t>(mx), plain8_bufs_.push_back(p8xq_);
            p8amax_ = g_.alloc<float>(1), plain8_bufs_.push_back(p8amax_);
            p8xsum_ = g_.alloc<int>(1), plain8_bufs_.push_back(p8xsum_);
            p8buf_cap_ = mx;
        }
    }
}

void Linear::lin_plain8(const Plain8Entry & e, const half * x, int rows, float * y, int8_t * xq, float * xamax,
                        int * xsum, half * xrot)
{
    if (rows > dense::GEMV_ROWS) {
        dense::plain8_produce(x, rows, e.M.in, e.isign, xq, xamax, xsum, g_.s);
        dense::plain8_gemm(e.M, xq, xamax, xsum, rows, y, g_.s);
    } else if (rows == 1 && tf_dec_u1_on()) {   // X3.2 S4b.1: TF t8_u1 decode from int8-produced activations
        int8_t * fxq;
        float * famax;
        int * fxsum;
        if (p8_prod_take(e.isign, e.M.in, fxq, famax, fxsum))   // X3.2 S4d: fused feeder already produced
            dense::plain8_gemv_u1(e.M, fxq, famax, fxsum, y, g_.s);
        else {
            dense::plain8_produce(x, rows, e.M.in, e.isign, xq, xamax, xsum, g_.s);
            dense::plain8_gemv_u1(e.M, xq, xamax, xsum, y, g_.s);
        }
    } else {
        dense::plain8_rot16(x, rows, e.M.in, e.isign, xrot, g_.s);
        dense::plain8_gemv(e.M, xrot, rows, y, g_.s);
    }
}

void Linear::lin_p8_preprod(T t, const int8_t * xq, const float * xamax, const int * xsum, float * y)
{
    dense::plain8_gemv_u1(plain8_.at(t).M, xq, xamax, xsum, y, g_.s);   // X3.2 S4c (rows==1; caller gates)
}

// X3.2 S4d: arm the persistent producer buffers for a fused feeder kernel about to fill them.
void Linear::p8_prod_arm(const uint32_t * isign, int in, int8_t *& xq, float *& amax, int *& xsum)
{
    if (in > (int) p8buf_cap_) {
        p8xq_ = g_.alloc<int8_t>((size_t) in), plain8_bufs_.push_back(p8xq_);
        p8amax_ = g_.alloc<float>(1), plain8_bufs_.push_back(p8amax_);
        p8xsum_ = g_.alloc<int>(1), plain8_bufs_.push_back(p8xsum_);
        p8buf_cap_ = (size_t) in;
    }
    p8_isign_ = isign, p8_in_ = in, p8_ready_ = true;
    xq = p8xq_, amax = p8amax_, xsum = p8xsum_;
}

bool Linear::p8_prod_take(const uint32_t * isign, int in, int8_t *& xq, float *& amax, int *& xsum)
{
    if (!p8_ready_) return false;
    p8_ready_ = false;
    if (p8_isign_ != isign || p8_in_ != in) return false;   // stale arm: never skip a producer on a mismatch
    xq = p8xq_, amax = p8amax_, xsum = p8xsum_;
    return true;
}

void Linear::add(T t)
{
    if (!t) return;
    if (t->trellis) { trellis_list_.push_back(t); return; }
    (t->type == gguf::Type::Q8_0 ? q8_list_ : plain_).push_back(t);
}

// The trellis-coded matrices: the words and the two scale vectors go to the device as they are (the window GEMV
// reads the tiles in place), the scratch is sized for the widest list the calls can build.
void Linear::upload_trellis()
{
    if (trellis_list_.empty()) return;
    int dev = g_.device >= 0 ? g_.device : 0;
    TRUSS_CUDA(cudaDeviceGetAttribute(&td_sms_, cudaDevAttrMultiProcessorCount, dev));
    TRUSS_CUDA(cudaSetDevice(dev));
    trellis_dense::prepare();   // the shared-memory opt-in must run outside a CUDA-graph capture

    size_t words = 0, suh = 0, svh = 0, max_in = 0, max_out = 0;
    for (T t : trellis_list_) {
        const gguf::TrellisGroup * gr = t->trellis;
        words += (size_t) gr->trellis->elements();
        suh += (size_t) gr->in;
        svh += (size_t) gr->out;
        max_in = std::max<size_t>(max_in, (size_t) gr->in);
        max_out = std::max<size_t>(max_out, (size_t) gr->out);
    }
    uint16_t * B = g_.alloc<uint16_t>(words);
    half * su = g_.alloc<half>(suh);
    half * sv = g_.alloc<half>(svh);
    size_t bw = 0, bsu = 0, bsv = 0;
    for (T t : trellis_list_) {
        const gguf::TrellisGroup * gr = t->trellis;
        TRUSS_CUDA(cudaMemcpy(B + bw, gr->trellis->data, gr->trellis->bytes, cudaMemcpyHostToDevice));
        TRUSS_CUDA(cudaMemcpy(su + bsu, gr->suh->data, gr->suh->bytes, cudaMemcpyHostToDevice));
        TRUSS_CUDA(cudaMemcpy(sv + bsv, gr->svh->data, gr->svh->bytes, cudaMemcpyHostToDevice));
        release_tensor(gr->trellis);
        release_tensor(gr->suh);
        release_tensor(gr->svh);
        trellis_[t] = { B + bw, su + bsu, sv + bsv, gr->k, (int) gr->in, (int) gr->out };
        bw += (size_t) gr->trellis->elements();
        bsu += (size_t) gr->in;
        bsv += (size_t) gr->out;
    }

    // the window GEMV scratch: the staged activations of a TD_MAX_PARTS list plus the partial sums of the
    // TD_MAX_PARTS largest matrices (a list never holds more)
    const size_t a_bytes = trellis_dense::align256((size_t) trellis_dense::TD_MAX_PARTS * trellis_dense::TD_MAX_N *
                                                     max_in * sizeof(half));
    std::vector<size_t> p;
    for (T t : trellis_list_) {
        const trellis_dense::Matrix & M = trellis_.at(t);
        p.push_back((size_t) trellis_dense::kparts(M.out, M.in, td_sms_) * trellis_dense::TD_MAX_N * M.out *
                   sizeof(float));
    }
    std::sort(p.begin(), p.end(), std::greater<size_t>());
    size_t p_bytes = 0;
    for (size_t i = 0; i < p.size() && i < trellis_dense::TD_MAX_PARTS; ++i) p_bytes += p[i];
    td_scratch_bytes_ = a_bytes + p_bytes;
    td_scratch_ = g_.alloc<char>(td_scratch_bytes_);

    // the prompt path: the matrix is reconstructed a row chunk at a time, so the buffer stays small
    const size_t chunk = std::min<size_t>(1024, max_out);
    td_recon_bytes_ = chunk * max_in * sizeof(half);
    td_recon_ = g_.alloc<half>(chunk * max_in);
}

void Linear::upload(T host_rows, const std::vector<T> & no_w16)
{
    upload_plain8();   // X3.2 E4c: plain8 matrices are claimed here and skipped by the Q8_0 repack below
    prefault(plain_, q8_list_, trellis_list_);
    engine::load_mark("dense weights: file pages faulted in");
    dev_ = std::make_unique<DeviceTensors>(plain_);
    for (T t : plain_) release_tensor(t);

    size_t biggest = 0, total_q = 0, total_d = 0;
    for (T t : q8_list_) {
        biggest = std::max<size_t>(biggest, t->bytes);
        if (t == host_rows || plain8_.count(t)) continue;   // X3.2 E4c: claimed tensors reserve no Q8_0 space
        total_q += (size_t) t->elements();
        total_d += (size_t) t->elements() / 32;
    }
    int8_t * qs = g_.alloc<int8_t>(total_q);
    half * ds = g_.alloc<half>(total_d);
    void * stage = engine::dmalloc<unsigned char>(biggest, false);
    size_t max_w = 0;
    for (T t : q8_list_) {
        if (q8_.count(t) || t == host_rows || plain8_.count(t)) continue;
        const int in = (int) t->shape[0], out = (int) t->elements() / in;
        TRUSS_CUDA(cudaMemcpy(stage, t->data, t->bytes, cudaMemcpyHostToDevice));
        release_tensor(t);
        dense::q8_repack(stage, in, out, qs, ds, g_.s);
        q8_[t] = { qs, ds, in, out };
        qs += (size_t) in * out;
        ds += (size_t) in * out / 32;
        if (std::find(no_w16.begin(), no_w16.end(), t) == no_w16.end()) max_w = std::max(max_w, (size_t) in * out);
    }
    if (host_rows) {   // repack on the device through temporaries, keep the result in pinned host memory
        const T t = host_rows;
        const int in = (int) t->shape[0], out = (int) t->elements() / in;
        const size_t nq = (size_t) in * out, nd = nq / 32;
        int8_t * tq = engine::dmalloc<int8_t>(nq, false);
        half * td = engine::dmalloc<half>(nd, false);
        TRUSS_CUDA(cudaMemcpy(stage, t->data, t->bytes, cudaMemcpyHostToDevice));
        release_tensor(t);
        dense::q8_repack(stage, in, out, tq, td, g_.s);
        TRUSS_CUDA(cudaStreamSynchronize(g_.s));
        TRUSS_CUDA(cudaHostAlloc(reinterpret_cast<void **>(&host_q_), nq, cudaHostAllocMapped));
        TRUSS_CUDA(cudaHostAlloc(reinterpret_cast<void **>(&host_d_), nd * sizeof(half), cudaHostAllocMapped));
        TRUSS_CUDA(cudaMemcpy(host_q_, tq, nq, cudaMemcpyDeviceToHost));
        TRUSS_CUDA(cudaMemcpy(host_d_, td, nd * sizeof(half), cudaMemcpyDeviceToHost));
        cudaFree(tq);
        cudaFree(td);
        q8_[t] = { host_q_, host_d_, in, out };   // unified addressing: the kernels read the host pointers directly
    }
    TRUSS_CUDA(cudaStreamSynchronize(g_.s));
    cudaFree(stage);
    w16_elems_ = max_w;
    w16_ = g_.alloc<half>(max_w);
    upload_trellis();
}

Linear::Act Linear::quant(const half * x, int rows, int in)
{
    Act a{ x };
    if (act_ == Activations::Q8_1 && rows > a16_rows_) {
        a.q = g_.sc->alloc<int8_t>((size_t) rows * in);
        a.d = g_.sc->alloc<half>((size_t) rows * in / 32);
        dense::q8_quantize_act(x, rows, in, a.q, a.d, g_.s);
    }
    return a;
}

Linear::Act Linear::quant_for(std::initializer_list<T> users, const half * x, int rows, int in)
{
    for (T t : users)
        if (!trellis_.count(t)) return quant(x, rows, in);
    return Act{ x };
}

void Linear::lin(T t, const half * x, int rows, float * y)
{
    const size_t m = g_.sc->mark();
    const int in = trellis_.count(t) ? trellis_.at(t).in : (plain8_.count(t) ? plain8_.at(t).M.in : q8_.at(t).in);
    lin(t, quant_for({ t }, x, rows, in), rows, y);
    g_.sc->release(m);
}

constexpr int INT8_WIDE = 1024;   // Muse 3.5 bpw: KL 0.0257 / 0.0247 / 0.0237 / 0.0237 at 256 / 512 / 1024 / 2048, fp16 0.0208

const float * Linear::int8_scales_of(const trellis_dense::Matrix & M)
{
    float *& sw = int8_sw_[M.B];
    if (sw) return sw;
    sw = g_.alloc<float>(M.out);
    const int chunk = (int) (td_recon_bytes_ / (sizeof(half) * (size_t) M.in)) / 128 * 128;
    const size_t m = g_.sc->mark();
    int8_t * w8 = g_.sc->alloc<int8_t>((size_t) std::min(chunk, M.out) * M.in);
    for (int r0 = 0; r0 < M.out; r0 += chunk) {
        const int nr = std::min(chunk, M.out - r0);
        trellis_dense::reconstruct(M, td_recon_, r0, nr, g_.s);
        dense::int8_quant_rows(td_recon_, nr, M.in, w8, sw + r0, g_.s);
    }
    g_.sc->release(m);
    return sw;
}

// The activations of an int8 pass, shared by the matrices of one input; from the pass's scratch.
Linear::Act8 Linear::quant8(const half * x, int rows, int in, int channels)
{
    Scratch & sc = *g_.sc;
    const bool wide = channels > dense::INT8_OUTLIERS;
    Act8 a{ sc.alloc<int8_t>((size_t) rows * in), sc.alloc(rows), wide ? nullptr : sc.alloc((size_t) rows * channels),
            wide ? sc.alloc<half>((size_t) rows * channels) : nullptr, sc.alloc<int>(channels), channels };
    float * ax = sc.alloc(in), * keep = sc.alloc(in);
    TRUSS_CUDA(cudaMemsetAsync(ax, 0, (size_t) in * sizeof(float), g_.s));
    dense::int8_colmax(x, rows, in, ax, g_.s);
    dense::int8_outliers(ax, in, channels, a.idx, keep, g_.s);
    if (wide) dense::int8_gather(x, rows, in, a.idx, channels, a.xo16, g_.s);
    else dense::int8_gather(x, rows, in, a.idx, channels, a.xo, g_.s);
    dense::int8_quant_rows_mul(x, rows, in, keep, a.x, a.sx, g_.s);
    return a;
}

// y = W x through int8 tensor cores: the trellis words decode straight to int8 (the row scales are fixed per matrix).
void Linear::lin_trellis8(const trellis_dense::Matrix & M, const Act8 & a, int rows, float * y)
{
    if (!int8_) int8_ = std::make_unique<dense::Int8Gemm>();
    const float * sw = int8_scales_of(M);
    const size_t m = g_.sc->mark(), nwo = (size_t) M.out * a.channels;
    int8_t * wo = a.xo ? g_.sc->alloc<int8_t>(nwo) : nullptr, * w8 = reinterpret_cast<int8_t *>(td_recon_);
    half * wo16 = a.xo16 ? g_.sc->alloc<half>(nwo) : nullptr;
    int32_t * yi = reinterpret_cast<int32_t *>(y);   // scaled to fp32 in place at the end
    const int chunk = (int) (td_recon_bytes_ / (size_t) M.in) / 128 * 128;
    for (int r0 = 0; r0 < M.out; r0 += chunk) {
        const int nr = std::min(chunk, M.out - r0);
        const size_t at = (size_t) r0 * a.channels;
        trellis_dense::reconstruct_i8(M, w8, r0, nr, sw + r0, g_.s);
        if (wo) dense::int8_gather(w8, nr, M.in, a.idx, a.channels, wo + at, g_.s);
        else dense::int8_gather(w8, nr, M.in, a.idx, a.channels, sw + r0, wo16 + at, g_.s);
        int8_->matmul(w8, nr, M.in, a.x, rows, yi + r0, M.out, g_.s);
    }
    if (wo) dense::int8_scale(yi, rows, M.out, sw, a.sx, wo, a.xo, g_.s);
    else {
        dense::int8_scale(yi, rows, M.out, sw, a.sx, g_.s);
        const float one = 1.f;
        TRUSS_CUBLAS(cublasSetStream(g_.blas, g_.s));
        TRUSS_CUBLAS(cublasGemmEx(g_.blas, CUBLAS_OP_T, CUBLAS_OP_N, M.out, rows, a.channels, &one, wo16, CUDA_R_16F, a.channels,
                                  a.xo16, CUDA_R_16F, a.channels, &one, y, CUDA_R_32F, M.out, CUBLAS_COMPUTE_32F,
                                  CUBLAS_GEMM_DEFAULT));
    }
    g_.sc->release(m);
}

// A trellis-coded matrix: the window GEMV at decode sizes (the weights are read in place, never converted), the
// reconstructed matrix and a plain GEMM for the prompt rows.
void Linear::lin_trellis(const trellis_dense::Matrix & M, const Act & a, int rows, float * y)
{
    if (rows <= trellis_dense::TD_MAX_N) {
        trellis_dense::List L;
        trellis_dense::list_begin(L, M.in, rows, M.out);
        trellis_dense::list_add(L, M.B, M.suh, M.svh, M.out, y, M.out, td_sms_);
        trellis_dense::list_bind_scratch(L, td_scratch_);
        trellis_dense::matvec(L, M.k, a.x, g_.s);
        return;
    }
    // reconstruct addresses whole 128-row blocks: a chunk that is not a multiple of 128 rows starts the next chunk
    // mid-block (misaligned scale reads, wrong tiles)
    const int chunk = (int) (td_recon_bytes_ / (sizeof(half) * (size_t) M.in)) / 128 * 128;
    if (int8_rows_ > 0 && rows >= int8_rows_) {
        const size_t m = g_.sc->mark();
        const bool wide = int8_wide_.count(M.B);
        lin_trellis8(M, quant8(a.x, rows, M.in, wide ? INT8_WIDE : dense::INT8_OUTLIERS), rows, y);
        g_.sc->release(m);
        return;
    }
    for (int r0 = 0; r0 < M.out; r0 += chunk) {
        const int nr = std::min(chunk, M.out - r0);
        trellis_dense::reconstruct(M, td_recon_, r0, nr, g_.s);
        const float one = 1.f, zero = 0.f;
        TRUSS_CUBLAS(cublasSetStream(g_.blas, g_.s));
        // column-major view: W^T is (in x nr, ld in), x^T (in x rows, ld in), y^T (nr x rows, ld out); the chunk
        // holds the output columns [r0, r0 + nr), so the output pointer moves by r0 (the row stride is out)
        TRUSS_CUBLAS(cublasGemmEx(g_.blas, CUBLAS_OP_T, CUBLAS_OP_N, nr, rows, M.in, &one, td_recon_, CUDA_R_16F, M.in,
                                  a.x, CUDA_R_16F, M.in, &zero, y + r0, CUDA_R_32F, M.out, CUBLAS_COMPUTE_32F,
                                  CUBLAS_GEMM_DEFAULT));
    }
}

// Several trellis matrices of one input in one window GEMV (the parts of a list write to their own outputs).
void Linear::lin_trellis_multi(const std::vector<Proj> & ps, const Act & a, int rows)
{
    std::vector<const trellis_dense::Matrix *> Ms;
    std::vector<float *> ys;
    for (const Proj & p : ps) {
        const auto it = trellis_.find(p.first);
        if (it == trellis_.end()) continue;
        Ms.push_back(&it->second);
        ys.push_back(p.second);
    }
    if (Ms.empty()) return;
    if (rows > trellis_dense::TD_MAX_N) {   // the prompt path: one matrix at a time
        if (int8_rows_ > 0 && rows >= int8_rows_) {
            const size_t m = g_.sc->mark();
            const Act8 a8 = quant8(a.x, rows, Ms[0]->in, dense::INT8_OUTLIERS);
            for (size_t i = 0; i < Ms.size(); ++i) lin_trellis8(*Ms[i], a8, rows, ys[i]);
            g_.sc->release(m);
            return;
        }
        for (size_t i = 0; i < Ms.size(); ++i) lin_trellis(*Ms[i], a, rows, ys[i]);
        return;
    }
    size_t i = 0;
    while (i < Ms.size()) {
        size_t j = i;   // the run with the same input size and rate
        while (j < Ms.size() && Ms[j]->in == Ms[i]->in && Ms[j]->k == Ms[i]->k) ++j;
        for (size_t s = i; s < j; s += trellis_dense::TD_MAX_PARTS) {
            const size_t e = std::min(j, s + trellis_dense::TD_MAX_PARTS);
            trellis_dense::List L;
            trellis_dense::list_begin(L, Ms[s]->in, rows, 0);
            for (size_t c = s; c < e; ++c)
                trellis_dense::list_add(L, Ms[c]->B, Ms[c]->suh, Ms[c]->svh, Ms[c]->out, ys[c], Ms[c]->out, td_sms_);
            trellis_dense::list_bind_scratch(L, td_scratch_);
            trellis_dense::matvec(L, Ms[s]->k, a.x, g_.s);
        }
        i = j;
    }
}

void Linear::lin(T t, const Act & a, int rows, float * y)
{
    if (act_ == Activations::FP16) {
        if (const auto it = plain8_.find(t); it != plain8_.end()) {
            const size_t m = g_.sc->mark();
            int8_t * xq = nullptr;
            float * xamax = nullptr;
            int * xsum = nullptr;
            half * xrot = nullptr;
            if (rows > dense::GEMV_ROWS || (rows == 1 && tf_dec_u1_on())) {
                xq = g_.sc->alloc<int8_t>((size_t) rows * it->second.M.in);
                xamax = g_.sc->alloc<float>(rows);
                xsum = g_.sc->alloc<int>(rows);
            } else {
                xrot = g_.sc->alloc<half>((size_t) rows * it->second.M.in);
            }
            lin_plain8(it->second, a.x, rows, y, xq, xamax, xsum, xrot);
            g_.sc->release(m);
            return;
        }
    }
    if (const auto it = trellis_.find(t); it != trellis_.end()) {
        lin_trellis(it->second, a, rows, y);
        return;
    }
    const dense::Q8Matrix & W = q8_.at(t);
    if (rows <= a16_rows_ || (act_ == Activations::FP16 && rows <= dense::GEMV_ROWS)) dense::q8_gemv_a16(W, a.x, rows, y, g_.s);
    else if (act_ == Activations::FP16) dense::q8_gemm_a16(W, a.x, rows, y, w16_, g_.blas, g_.s);
    else if (rows <= dense::GEMV_ROWS) dense::q8_gemv(W, a.q, a.d, rows, y, g_.s);
    else dense::q8_gemm(W, a.q, a.d, rows, y, g_.s);
}

void Linear::lin32(T t, const float * x, int rows, float * y)
{
    const DTensor & W = d(t);
    const int in = (int) W.ne[0], out = (int) W.ne[1];
    if (rows <= engine::FETCH_ROWS) {   // decode sizes: row-invariant (routing must not depend on the window size)
        dense::f32_gemv(W.as<float>(), in, out, x, rows, y, g_.s);
        return;
    }
    const float one = 1.f, zero = 0.f;
    TRUSS_CUBLAS(cublasSetStream(g_.blas, g_.s));
    TRUSS_CUBLAS(cublasSgemm(g_.blas, CUBLAS_OP_T, CUBLAS_OP_N, out, rows, in, &one, W.as<float>(), in, x, in, &zero,
                             y, out));
}

void Linear::lin_multi(const std::vector<Proj> & ps, const Act & a, int rows)
{
    lin_trellis_multi(ps, a, rows);
    // X3.2 E4c: plain8 projections of this input share one producer pass (the input is produced once).
    if (act_ == Activations::FP16 && !plain8_.empty()) {
        std::vector<Proj> p8ps;
        for (const Proj & p : ps)
            if (plain8_.count(p.first)) p8ps.push_back(p);
        if (!p8ps.empty()) {
            const Plain8Entry & e0 = plain8_.at(p8ps[0].first);
            const size_t m = g_.sc->mark();
            int8_t * xq = nullptr;
            float * xamax = nullptr;
            int * xsum = nullptr;
            half * xrot = nullptr;
            if (rows > dense::GEMV_ROWS || (rows == 1 && tf_dec_u1_on())) {
                int8_t * fxq;
                float * famax;
                int * fxsum;
                if (rows == 1 && p8_prod_take(e0.isign, e0.M.in, fxq, famax, fxsum)) {   // X3.2 S4d
                    xq = fxq, xamax = famax, xsum = fxsum;
                } else {
                    xq = g_.sc->alloc<int8_t>((size_t) rows * e0.M.in);
                    xamax = g_.sc->alloc<float>(rows);
                    xsum = g_.sc->alloc<int>(rows);
                    dense::plain8_produce(a.x, rows, e0.M.in, e0.isign, xq, xamax, xsum, g_.s);
                }
            } else {
                xrot = g_.sc->alloc<half>((size_t) rows * e0.M.in);
                dense::plain8_rot16(a.x, rows, e0.M.in, e0.isign, xrot, g_.s);
            }
            for (const Proj & p : p8ps) {
                const Plain8Entry & e = plain8_.at(p.first);
                if (rows > dense::GEMV_ROWS) dense::plain8_gemm(e.M, xq, xamax, xsum, rows, p.second, g_.s);
                else if (rows == 1 && tf_dec_u1_on()) dense::plain8_gemv_u1(e.M, xq, xamax, xsum, p.second, g_.s);
                else dense::plain8_gemv(e.M, xrot, rows, p.second, g_.s);
            }
            g_.sc->release(m);
        }
    }
    // the Q8 path: the projections that are not trellis-coded (nor plain8)
    std::vector<Proj> q8ps;
    for (const Proj & p : ps)
        if (!trellis_.count(p.first) && !(act_ == Activations::FP16 && plain8_.count(p.first))) q8ps.push_back(p);
    if (q8ps.empty()) return;
    if (rows <= std::max(dense::GEMV_ROWS, a16_rows_) && q8ps.size() > 1 && q8ps.size() <= (size_t) dense::MULTI_MAX) {
        const dense::Q8Matrix * W[dense::MULTI_MAX];
        float * y[dense::MULTI_MAX];
        for (size_t i = 0; i < q8ps.size(); ++i) W[i] = &q8_.at(q8ps[i].first), y[i] = q8ps[i].second;
        if (act_ == Activations::FP16 || rows <= a16_rows_) dense::q8_gemv_multi_a16(W, y, (int) q8ps.size(), a.x, rows, g_.s);
        else dense::q8_gemv_multi(W, y, (int) q8ps.size(), a.q, a.d, rows, g_.s);
        return;
    }
    for (const Proj & p : q8ps) lin(p.first, a, rows, p.second);
}

void Linear::lin_multi_silu(const std::vector<Proj> & ps, half * y16, float scale, const Act & a, int rows)
{
    const int n = (int) ps.size();
    const dense::Q8Matrix * W[dense::MULTI_MAX];
    float * y[dense::MULTI_MAX];
    half * o16[dense::MULTI_MAX];
    float s16[dense::MULTI_MAX];
    for (int i = 0; i < n; ++i) W[i] = &q8_.at(ps[i].first), y[i] = ps[i].second, o16[i] = nullptr, s16[i] = 0.f;
    o16[0] = y16, s16[0] = scale;
    dense::q8_gemv_multi_a16_silu(W, y, o16, s16, n, a.x, rows, g_.s);
}

void Linear::lin32_multi(const std::vector<Proj> & ps, const float * x, int rows)
{
    if (rows <= engine::FETCH_ROWS && ps.size() > 1 && ps.size() <= (size_t) dense::MULTI_MAX) {
        const float * W[dense::MULTI_MAX];
        float * y[dense::MULTI_MAX];
        int out[dense::MULTI_MAX];
        const int in = (int) d(ps[0].first).ne[0];
        for (size_t i = 0; i < ps.size(); ++i) {
            const DTensor & t = d(ps[i].first);
            if ((int) t.ne[0] != in) throw std::runtime_error("lin32_multi: inputs differ");
            W[i] = t.as<float>(), out[i] = (int) t.ne[1], y[i] = ps[i].second;
        }
        dense::f32_gemv_multi(W, out, y, (int) ps.size(), in, x, rows, g_.s);
        return;
    }
    for (const Proj & p : ps) lin32(p.first, x, rows, p.second);
}

}  // namespace truss::blocks

// Every dense projection of a stage, whatever the weight's format. Blocks call lin*() with a tensor; the tensor's
// type picks the kernel, so neither a block nor a model family ever names a weight format.
//
// Formats today: Q8_0 (repacked at upload into dense::Q8Matrix; dense::q8_gemv / gemm, int8 or fp16 activations),
// F32 (router-like projections, cuBLAS SGEMM, or a row-invariant gemv at decode sizes so routing does not depend on
// the window size) and trellis (PAW X3.1 mul1 tiles: the window GEMV reads the words in place at decode sizes, the
// matrix is reconstructed to fp16 for the prompt path). The weight's format picks the kernel: a block and a model
// family never name a format.
//
// Activations::Q8_1 quantizes each fp16 input once per call site (Act) and every projection reading it shares that
// (TRACKER #60); FP16 runs the a16 kernels. Moved unchanged from the old qwen4exp::Forward (bit-identical).
#pragma once
#include "blocks/weights.h"
#include "core/device_tensors.h"
#include "engine/gpu.h"
#include "formats/gguf.h"
#include "kernels/dense/int8_gemm.cuh"
#include "kernels/dense/q8_gemm.cuh"
#include "kernels/dense/plain8_gemm.cuh"
#include "kernels/trellis/dense/trellis_dense.h"

#include <cuda_fp16.h>

#include <initializer_list>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace truss::blocks {


// Activations into the dense Q8_0 GEMMs. Q8_1: llama-paw's rounding on the int8 GEMM (full-model KL to llama-paw's
// Q8 logits = its own run-to-run floor, TRACKER #53). FP16: closer to exact math per matmul (TRACKER #33), the
// served default (KL 0.040 vs 0.065).
enum class Activations { FP16, Q8_1 };

class Linear {
public:
    Linear(engine::Gpu & g, Activations act) : g_(g), act_(act) {}
    ~Linear();

    // Upload: add() every tensor this stage reads (nullptr ignored, duplicates fine), then upload() once.
    // host_rows: a Q8_0 table read one row per token (an untied token embedding) kept in pinned host memory and
    // gathered over PCIe, leaving its VRAM to the expert cache (TRACKER #60); nullptr: none. no_w16: matrices the
    // a16 GEMM scratch is not sized for (the embedding and the output head, which tiles itself to fit it).
    void add(T t);
    void upload(T host_rows, const std::vector<T> & no_w16);

    // An fp16 GEMM input and, with Q8_1 activations, its quantized form, in the caller's scratch scope
    struct Act {
        const half * x;
        int8_t * q = nullptr;
        half * d = nullptr;
    };
    Act quant(const half * x, int rows, int in);
    // quant, minus the 8-bit copy when every user is trellis-coded (those read the fp16 rows only)
    Act quant_for(std::initializer_list<T> users, const half * x, int rows, int in);

    void lin(T t, const half * x, int rows, float * y);    // y [rows][out] = W x
    void lin(T t, const Act & a, int rows, float * y);
    // X3.2 S4c: plain8 GEMV (TF u1) from activations a preceding producer-fused kernel already quantized
    // (rows == 1; the xq/xamax/xsum must be plain8_produce's output for this matrix's input)
    void lin_p8_preprod(T t, const int8_t * xq, const float * xamax, const int * xsum, float * y);
    // X3.2 S4d (TRUSS_TF_DEC_PROD_FUSE): persistent producer buffers a fused feeder kernel fills for the
    // next plain8 lin/lin_multi at rows==1 (same isign+in); that call skips its own producer launch.
    void p8_prod_arm(const uint32_t * isign, int in, int8_t *& xq, float *& amax, int *& xsum);
    bool p8_prod_take(const uint32_t * isign, int in, int8_t *& xq, float *& amax, int *& xsum);
    void lin32(T t, const float * x, int rows, float * y);   // fp32 weights and activations
    // several projections of the same input: one launch at decode rows (dense::q8_gemv_multi, TRACKER #83), each
    // result bit-identical to its own lin() at those rows
    using Proj = std::pair<T, float *>;
    void lin_multi(const std::vector<Proj> & ps, const Act & a, int rows);
    // lin_multi with the first matrix's output written as silu(row * scale) in fp16 by the gemv itself (TRUSS_HC_SILU)
    void lin_multi_silu(const std::vector<Proj> & ps, half * y16, float scale, const Act & a, int rows);
    void lin32_multi(const std::vector<Proj> & ps, const float * x, int rows);

    // A trellis-coded matrix (formats/gguf.h): the window GEMV at decode sizes, reconstruct + GEMM for prompt rows.
    bool has_trellis(T t) const { return trellis_.count(t) != 0; }
    const trellis_dense::Matrix & trellis(T t) const { return trellis_.at(t); }

    const DTensor & d(T t) const { return (*dev_)(t); }
    const float * f32(T t) const { return d(t).as<float>(); }
    const dense::Q8Matrix & q8(T t) const { return q8_.at(t); }
    bool has_q8(T t) const { return q8_.count(t) != 0; }

    // X3.2 E4c: plain8 trunk matrices (TRUSS_TRUNK_PLAIN8=1 + TRUSS_PLAIN8_FILE): prefill = rot producer +
    // plain8 IMMA GEMM, decode = rotated-fp16 plain8 gemv, in place of the Q8_0 a16 paths for these tensors.
    bool has_plain8(T t) const { return plain8_.count(t) != 0; }
    const dense::Plain8Matrix & plain8_mat(T t) const { return plain8_.at(t).M; }   // X3.2 S4b.2 (hc up-mix)
    const uint32_t * plain8_signs(T t) const { return plain8_.at(t).isign; }
    Activations act() const { return act_; }
    // Q8 matrices take the fp16-activation gemv for passes of up to `rows` (<= dense::GEMV_ROWS_A16) rows, whatever
    // act() says: one read of the weights and no 8-bit activations. 0 (default): act() and dense::GEMV_ROWS decide.
    void set_a16_rows(int rows) { a16_rows_ = dense::mma_on() ? rows : 0; }
    half * w16() const { return w16_; }        // q8_gemm_a16's dequantized-weight scratch
    size_t w16_elems() const { return w16_elems_; }

    // Trellis matrices: prompt passes of at least `min_rows` rows multiply in int8 (kernels/dense/int8_gemm.cuh), twice
    // the fp16 rate, with per-row int8 weights and activations, outlier channels in fp32: an approximation, so a family opts in after a KL
    // check. 0 (default): fp16.
    void set_int8_prefill(int min_rows) { int8_rows_ = min_rows; }
    // This matrix's int8 passes take many more outlier channels, through an fp16 GEMM: for inputs whose large values sit
    // in other channels on every row (an FFN's gated product). After upload().
    void set_int8_wide(T t) { if (const auto it = trellis_.find(t); it != trellis_.end()) int8_wide_.insert(it->second.B); }

private:
    engine::Gpu & g_;
    const Activations act_;
    int a16_rows_ = 0, int8_rows_ = 0;
    struct Act8 {   // activations as int8 rows * sx, plus `channels` outlier channels idx in fp32 or fp16 (int8_gemm.cuh)
        int8_t * x;
        float * sx, * xo;
        half * xo16;
        int * idx;
        int channels;
    };
    Act8 quant8(const half * x, int rows, int in, int channels);
    void lin_trellis8(const trellis_dense::Matrix & M, const Act8 & a, int rows, float * y);
    std::unordered_map<const void *, float *> int8_sw_;   // each matrix's int8 row scales, from its first int8 pass
    const float * int8_scales_of(const trellis_dense::Matrix & M);
    std::unordered_set<const void *> int8_wide_;   // by trellis words
    std::unique_ptr<dense::Int8Gemm> int8_;   // built by the first int8 pass
    std::vector<T> plain_, q8_list_, trellis_list_;
    std::unordered_map<T, trellis_dense::Matrix> trellis_;   // the trellis-coded matrices, on the device
    void * td_scratch_ = nullptr;          // the window GEMV scratch (the staged activations + the partial sums)
    size_t td_scratch_bytes_ = 0;
    half * td_recon_ = nullptr;            // the prompt path's reconstructed matrix (a row chunk)
    size_t td_recon_bytes_ = 0;
    int td_sms_ = 0;                       // the device's SM count (the k split of the window GEMV)
    void upload_trellis();
    void lin_trellis(const trellis_dense::Matrix & M, const Act & a, int rows, float * y);
    void lin_trellis_multi(const std::vector<Proj> & ps, const Act & a, int rows);
    std::unique_ptr<DeviceTensors> dev_;                 // every non-Q8_0 tensor, as stored
    std::unordered_map<T, dense::Q8Matrix> q8_;          // Q8_0 matrices, repacked
    struct Plain8Entry {
        dense::Plain8Matrix M;
        const uint32_t * isign = nullptr;   // sign bits for block_of(M.in), device
    };
    std::unordered_map<T, Plain8Entry> plain8_;
    std::unordered_map<int, const uint32_t *> p8_signs_;   // rotation block -> sign bits (device)
    std::vector<void *> plain8_bufs_;                    // owned device buffers (packed, srow, signs)
    void upload_plain8();                                // X3.2 E4c: parse TRUSS_PLAIN8_FILE if enabled
    void lin_plain8(const Plain8Entry & e, const half * x, int rows, float * y,
                    int8_t * xq, float * xamax, int * xsum, half * xrot);   // producer buffers pre-made (multi)
    half * w16_ = nullptr;
    size_t w16_elems_ = 0;
    int8_t * p8xq_ = nullptr;              // S4d: armed producer buffers (owned, grow-only)
    float * p8amax_ = nullptr;
    int * p8xsum_ = nullptr;
    size_t p8buf_cap_ = 0;
    bool p8_ready_ = false;
    const uint32_t * p8_isign_ = nullptr;
    int p8_in_ = 0;
    int8_t * host_q_ = nullptr;                          // pinned: the host-resident table (upload's host_rows)
    half * host_d_ = nullptr;
};

}  // namespace truss::blocks

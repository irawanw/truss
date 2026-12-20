# TRUSS / Loom trellis engine. Layout and rules: docs/04-architecture.md §8, docs/CODE.md.
cmake_minimum_required(VERSION 3.24)
set(CMAKE_CUDA_COMPILER /usr/local/cuda-12.6/bin/nvcc CACHE FILEPATH "box's pinned CUDA toolkit")
set(CMAKE_CUDA_ARCHITECTURES 86 CACHE STRING "sm_86: RTX 3090 / 3060")
project(truss LANGUAGES CXX CUDA)
find_package(CUDAToolkit REQUIRED)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 20)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CUDA_FLAGS_RELEASE "-O3 -lineinfo")
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)   # the static libraries also go into libtruss.so

# llama-paw's ggml, used by tests only, as the reference implementation
set(LLAMA_PAW_DIR $ENV{HOME}/llama-paw CACHE PATH "llama-paw checkout (reference for tests)")
# The three targets that link llama-paw's ggml (moe_window_test, tk-bench-cpu-quant, tk-parity-llama-dump) are built only
# when its libraries exist; llama-paw is no longer part of the workflow (10-20), so the default build does not need it.
if(EXISTS ${LLAMA_PAW_DIR}/build/bin/libggml-cuda.so AND EXISTS ${LLAMA_PAW_DIR}/build/bin/libllama.so)
    set(_truss_llama_ref ON)
else()
    set(_truss_llama_ref OFF)
endif()
option(TRUSS_LLAMA_REF "build the targets that link llama-paw's ggml" ${_truss_llama_ref})

# ---- formats: model file readers (host only)
add_library(truss_formats STATIC
  src/formats/gguf.cc
  src/formats/gguf_io.cc
  src/formats/trellis_table.cc)
target_include_directories(truss_formats PUBLIC src)
target_compile_options(truss_formats PRIVATE -Wall -Wextra)

# ---- core: device memory for model tensors, scratch
add_library(truss_core STATIC
  src/core/device_tensors.cc)
target_include_directories(truss_core PUBLIC src)
target_link_libraries(truss_core PUBLIC truss_formats CUDA::cudart)

# ---- reference ops: plain fp32, the definition the fast kernels are tested against
add_library(truss_reference STATIC
  src/kernels/reference/ref_linear.cu
  src/kernels/reference/ref_norm.cu
  src/kernels/reference/ref_ssm.cu
  src/kernels/reference/ref_attn.cu
  src/kernels/reference/ref_trellis.cu)
target_link_libraries(truss_reference PUBLIC truss_core)

# ---- models: hyperparameters, weight binding, reference forward per architecture
add_library(truss_models STATIC
  src/blocks/ple_hash.cc
  src/blocks/ple_reader.cc
  src/model/qwen4exp/config.cc
  src/model/qwen4exp/weights.cc
  src/model/qwen4exp/reference.cu
  src/model/dflash2/config.cc
  src/model/dflash2/weights.cc
  src/model/lfm2moe/config.cc
  src/model/lfm2moe/weights.cc
  src/model/deepseek41/config.cc
  src/model/deepseek41/weights.cc
  src/model/deepseek41/dspark_weights.cc
  src/model/dense_hybrid/config.cc
  src/model/dense_hybrid/weights.cc
  src/model/muse_glimmer/config.cc
  src/model/muse_glimmer/weights.cc
  src/model/nemochonk/config.cc
  src/model/nemochonk/weights.cc
  src/model/dflash2/config.cc
  src/model/dflash2/weights.cc)
target_link_libraries(truss_models PUBLIC truss_formats truss_reference)
target_compile_options(truss_models PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>)

# ---- engine: model steps on the fast kernels
# ---- src/cpu: host-side expert tier (AVX2 + FMA + F16C; the build machine is the run machine)
find_package(Threads REQUIRED)
find_package(OpenMP REQUIRED)
add_library(truss_cpu STATIC src/cpu/expert_q4.cc src/cpu/expert_trellis.cc src/cpu/placement.cc)
target_include_directories(truss_cpu PUBLIC src)
target_compile_options(truss_cpu PRIVATE -O3 -mavx2 -mfma -mf16c)
target_link_libraries(truss_cpu PUBLIC Threads::Threads)

# ---- engine (docs/ENGINE.md): model-agnostic runtime, blocks, the expert runtime, and the model families
add_library(truss_engine STATIC
  src/engine/util.cc
  src/engine/options.cc
  src/engine/profile.cc
  src/engine/stage.cu
  src/engine/stage_seq.cu
  src/engine/pipeline.cu
  src/engine/pipeline_slots.cu
  src/engine/pipeline_stats.cu
  src/engine/graph_step.cu
  src/blocks/linear.cu
  src/blocks/head.cu
  src/blocks/hc.cu
  src/blocks/gdn.cu
  src/blocks/attn_dsa.cu
  src/blocks/ple.cu
  src/blocks/moe.cu
  src/blocks/shortconv.cu
  src/blocks/attn_gqa.cu
  src/blocks/attn_gated_gqa.cu
  src/blocks/attn_shared_kv.cu
  src/blocks/gdp.cu
  src/blocks/moe_latent.cu
  src/blocks/attn_ds41.cu
  src/blocks/engram.cu
  src/runtime/cold_keep.cc
  src/runtime/expert_far.cc
  src/runtime/expert_store.cu
  src/runtime/expert_store_plan.cu
  src/runtime/expert_store_ring.cu
  src/runtime/expert_store_far.cu
  src/runtime/doorbell.cu
  src/runtime/moe_exec.cu
  src/runtime/moe_paths.cu
  src/runtime/moe_driver.cu
  src/runtime/moe_serve.cu
  src/runtime/cpu_tier.cc
  src/model/qwen4exp/model.cu
  src/model/qwen4exp/mtp.cu
  src/model/qwen4exp/mtp_draft.cu
  src/model/lfm2moe/model.cu
  src/model/deepseek41/model.cu
  src/model/deepseek41/dspark.cu
  src/model/deepseek41/dspark_attn.cu
  src/model/deepseek41/dspark_draft.cu
  src/model/dense_hybrid/attn.cu
  src/model/dense_hybrid/globals.cu
  src/model/dense_hybrid/model.cu
  src/model/dense_hybrid/mtp.cu
  src/model/muse_glimmer/model.cu
  src/model/nemochonk/model.cu
  src/model/nemochonk/mtp.cu
  src/model/dflash2/kernels.cu
  src/model/dflash2/drafter.cu
  src/model/dflash2/block_drafter.cu
  src/model/registry.cc)
target_link_libraries(truss_engine PUBLIC truss_models truss_kernels truss_cpu)

# ---- Flash-Next vision tower (docs/reference/model-qwen4exp.md "Vision")
add_library(truss_vision STATIC src/model/qwen4exp/vision/vit.cu src/model/deepseek41/vision/vit.cu)
target_include_directories(truss_vision PUBLIC src)
target_link_libraries(truss_vision PUBLIC truss_formats CUDA::cudart CUDA::cublas)
add_executable(vit_check tests/unit/vit_check.cu)
target_link_libraries(vit_check PRIVATE truss_vision)
add_executable(ds41_vit_check tests/unit/ds41_vit_check.cu)   # DS41 tower (docs/reference/model-deepseek41.md "Vision")
target_link_libraries(ds41_vit_check PRIVATE truss_vision)

# ---- public C API: libtruss.so (include/truss/truss.h), what server/ binds to
add_library(truss SHARED src/api/truss_c.cu src/api/truss_sampling.cu src/api/truss_vision.cu)
target_include_directories(truss PUBLIC include)
target_link_libraries(truss PRIVATE truss_engine truss_vision)
set_target_properties(truss PROPERTIES CUDA_RUNTIME_LIBRARY Shared)

# ---- pack-time encoders (Viterbi), used by the pack converter
add_library(truss_encode STATIC
  src/encode/v2one_encode.cu)
target_link_libraries(truss_encode PUBLIC truss_core)

# ---- engine kernels
add_library(truss_kernels STATIC
  src/kernels/moe/moe_window.cu
  src/kernels/trellis/dense/gemv_window.cu
  src/kernels/trellis/dense/reconstruct.cu
  src/kernels/moe/inst/moe_prefill_flashnext.cu
  src/kernels/moe/inst/moe_prefill_lfm2.cu
  src/kernels/moe/inst/moe_prefill_dsv41.cu
  src/kernels/moe/inst/moe_prefill_dspark.cu
  src/kernels/moe/inst/moe_prefill_latent768.cu
  src/kernels/moe/inst/moe_prefill_q4lite.cu   # X3.2 build split: one shape instantiation per TU (see moe_prefill.cu bottom)
  src/kernels/dense/int8_gemm.cu
  src/kernels/dense/q8_gemm.cu
  src/kernels/dense/plain8_gemm.cu   # X3.2 E4c: TF plain8 trunk GEMM + rot producer
  src/kernels/dense/q8_gemv.cu
  src/kernels/gdn/gdn_prefill.cu
  src/kernels/gdn/gdn_front.cu   # X3.2 S2: TF GDN front + gated norm port (TRUSS_TF_GDN_FRONT)
  src/kernels/dsa/dsa_prefill.cu
  src/kernels/dsa/dsa_select.cu
  src/kernels/dsa/dsa_prepare.cu
  src/kernels/gdn/gdn_prepare.cu
  src/kernels/hc/hc_prefill.cu
  src/kernels/hc/hc_upmix.cu
  src/kernels/hc/hc_sinkhorn.cu
  src/kernels/ds41/attn_ops.cu
  src/kernels/ds41/indexer.cu
  src/kernels/ds41/sparse_attn.cu
  src/kernels/ds41/sparse_attn_tc.cu
  src/kernels/ds41/sparse_attn_tc_async.cu
  src/kernels/ds41/sparse_attn_tc_h32.cu
  src/kernels/ds41/sparse_attn_tc_16w.cu
  src/kernels/ds41/engram.cu
  src/kernels/ffn/ffn_ops.cu
  src/kernels/ffn/route_tf.cu   # X3.2 S3: TF tf_route_topk_warp port (TRUSS_TF_ROUTE)
  src/kernels/ffn/route_logits_tf.cu   # X3.2 S3b: TF tf_route_logits_wide tiling, tf32x3 (TRUSS_TF_ROUTER)
  src/kernels/moe/route_plan.cu   # X3.2 S3: TF plan_rank/offsets/scatter port (TRUSS_TF_ROUTE)
  src/kernels/ffn/route_sigmoid.cu
  src/kernels/norm/rms_norm.cu
  src/kernels/conv/short_conv.cu
  src/kernels/attn/gqa.cu
  src/kernels/attn/gated_gqa.cu
  src/kernels/attn/shared_kv.cu
  src/kernels/gdp/gdp.cu
  src/kernels/wide/wide_residual.cu
  src/kernels/head/softcap.cu
  src/kernels/ple/ple_prefill.cu
  src/kernels/sampling/argmax.cu
  src/kernels/sampling/sample.cu
  src/kernels/sampling/penalty.cu
  src/kernels/sampling/spec.cu
  src/kernels/spec/rollback.cu
  src/kernels/mtp/mtp_ops.cu)
target_include_directories(truss_kernels PUBLIC src)
target_link_libraries(truss_kernels PUBLIC CUDA::cublas CUDA::cublasLt)

# ---- tests (tests/unit: one binary per op, exit code = pass/fail)
if(TRUSS_LLAMA_REF)
    add_executable(moe_window_test tests/unit/moe_window_test.cu)
    target_include_directories(moe_window_test PRIVATE ${LLAMA_PAW_DIR}/ggml/include)
    target_link_directories(moe_window_test PRIVATE ${LLAMA_PAW_DIR}/build/bin)
    target_link_libraries(moe_window_test PRIVATE truss_kernels ggml ggml-base ggml-cuda)
    set_target_properties(moe_window_test PROPERTIES BUILD_RPATH ${LLAMA_PAW_DIR}/build/bin)
endif()

add_executable(moe_prefill_test tests/unit/moe_prefill_test.cu)
target_link_libraries(moe_prefill_test PRIVATE truss_kernels)
add_executable(moe_prefill_latent_test tests/unit/moe_prefill_test.cu)
target_compile_definitions(moe_prefill_latent_test PRIVATE TRUSS_TEST_SHAPE=Latent768)
target_link_libraries(moe_prefill_latent_test PRIVATE truss_kernels)

add_executable(cpu_expert_test tests/unit/cpu_expert_test.cc)
target_compile_options(cpu_expert_test PRIVATE -O2 -mavx2 -mfma -mf16c)
target_link_libraries(cpu_expert_test PRIVATE truss_cpu)
add_executable(cpu_trellis_test tests/unit/cpu_trellis_test.cc)
target_compile_options(cpu_trellis_test PRIVATE -O2 -mavx2 -mfma -mf16c)
target_link_libraries(cpu_trellis_test PRIVATE truss_cpu)
add_executable(q8_gemm_test tests/unit/q8_gemm_test.cu)
target_link_libraries(q8_gemm_test PRIVATE truss_kernels truss_reference)
add_executable(q8_grouped_gemv_test tests/unit/q8_grouped_gemv_test.cu)
target_link_libraries(q8_grouped_gemv_test PRIVATE truss_kernels)
add_executable(gemm_piece_test tests/unit/gemm_piece_test.cu)
target_link_libraries(gemm_piece_test PRIVATE truss_kernels)
add_executable(sample_test tests/unit/sample_test.cu)
target_link_libraries(sample_test PRIVATE truss_kernels)
add_executable(spec_test tests/unit/spec_test.cu)
target_link_libraries(spec_test PRIVATE truss_kernels)
add_executable(penalty_rows_test tests/unit/penalty_rows_test.cc)
target_link_libraries(penalty_rows_test PRIVATE truss_kernels)
add_executable(ple_reader_test tests/unit/ple_reader_test.cc)
target_link_libraries(ple_reader_test PRIVATE truss_models)
add_executable(expert_far_test tests/unit/expert_far_test.cc src/runtime/expert_far.cc)   # host only, no CUDA
target_link_libraries(expert_far_test PRIVATE truss_formats Threads::Threads)
add_executable(read_direct_test tests/unit/read_direct_test.cc)
target_link_libraries(read_direct_test PRIVATE truss_models)
add_executable(dflash2_bind_test tests/unit/dflash2_bind_test.cc)   # runs on the host only
target_link_libraries(dflash2_bind_test PRIVATE truss_engine)
add_executable(gemv_multi_test tests/unit/gemv_multi_test.cu)
target_link_libraries(gemv_multi_test PRIVATE truss_kernels Threads::Threads)
add_executable(ds41_ops_test tests/unit/ds41_ops_test.cu)
target_link_libraries(ds41_ops_test PRIVATE truss_kernels)
add_executable(hc_fuse_test tests/unit/hc_fuse_test.cu)
target_link_libraries(hc_fuse_test PRIVATE truss_kernels)
add_executable(hc_upmix_test tests/unit/hc_upmix_test.cu)   # X3.2 TRUSS_HC_UPMIX
target_link_libraries(hc_upmix_test PRIVATE truss_kernels)
add_executable(hc_inject_test tests/unit/hc_inject_test.cu)   # X3.2 E5c TRUSS_HC_INJECT
target_link_libraries(hc_inject_test PRIVATE truss_kernels)
add_executable(plain8_gemm_test tests/unit/plain8_gemm_test.cu)   # X3.2 E4c.3 plain8 producer/GEMM/gemv
target_link_libraries(plain8_gemm_test PRIVATE truss_kernels)

add_executable(route_publish_test tests/unit/route_publish_test.cu)
target_link_libraries(route_publish_test PRIVATE truss_engine)

add_executable(gdn_prefill_test tests/unit/gdn_prefill_test.cu)
target_link_libraries(gdn_prefill_test PRIVATE truss_kernels truss_reference)
add_executable(gdn_front_test tests/unit/gdn_front_test.cu)   # X3.2 S2: TF GDN front/norm port vs old path
target_link_libraries(gdn_front_test PRIVATE truss_kernels)
add_executable(route_tf_test tests/unit/route_tf_test.cu)   # X3.2 S3: TF topk + plan ports vs old path
target_link_libraries(route_tf_test PRIVATE truss_kernels)
add_executable(route_logits_test tests/unit/route_logits_test.cu)   # X3.2 S3b: TF wide router logits, tf32x3 vs sgemm/fp64
target_link_libraries(route_logits_test PRIVATE truss_kernels)
add_executable(plain8_file_test tests/unit/plain8_file_test.cu)   # X3.2 S4: engine kernels on real .p8t data
target_link_libraries(plain8_file_test PRIVATE truss_kernels)
add_executable(dsa_prefill_test tests/unit/dsa_prefill_test.cu)
target_link_libraries(dsa_prefill_test PRIVATE truss_kernels truss_reference)

add_executable(frac_decode_test tests/unit/frac_decode_test.cu)
target_link_libraries(frac_decode_test PRIVATE truss_kernels truss_reference)
add_executable(wide_decode_test tests/unit/wide_decode_test.cu)
target_link_libraries(wide_decode_test PRIVATE truss_kernels truss_reference)
add_executable(trellis_dense_test tests/unit/trellis_dense_test.cu)
target_link_libraries(trellis_dense_test PRIVATE truss_engine truss_kernels truss_reference truss_core)

add_executable(codec_v2one_test tests/unit/codec_v2one_test.cu)
target_link_libraries(codec_v2one_test PRIVATE truss_encode)

# ---- tests/layer: model blocks vs llama-paw activations
add_executable(qwen4exp_parity tests/layer/qwen4exp_parity.cu)
target_include_directories(qwen4exp_parity PRIVATE .)
target_link_libraries(qwen4exp_parity PRIVATE truss_models truss_kernels)
add_executable(residual_parity tests/layer/residual_parity.cu)   # any family against saved residuals and logits
target_link_libraries(residual_parity PRIVATE truss_engine)
add_executable(ds41_stage_dump tests/layer/ds41_stage_dump.cu)
target_include_directories(ds41_stage_dump PRIVATE .)
target_link_libraries(ds41_stage_dump PRIVATE truss_engine)
add_executable(ds41_attn_parity tests/layer/ds41_attn_parity.cu)
target_include_directories(ds41_attn_parity PRIVATE .)
target_link_libraries(ds41_attn_parity PRIVATE truss_engine)
add_executable(ds41_kl tools/tk-parity/ds41_kl.cu)
target_link_libraries(ds41_kl PRIVATE truss_engine OpenMP::OpenMP_CXX)
target_compile_options(ds41_kl PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fopenmp>)
add_executable(ds41_engram_parity tests/layer/ds41_engram_parity.cu)
target_include_directories(ds41_engram_parity PRIVATE .)
target_link_libraries(ds41_engram_parity PRIVATE truss_engine)
add_executable(qwen4exp_dsa_long tests/layer/qwen4exp_dsa_long.cu)
target_include_directories(qwen4exp_dsa_long PRIVATE .)
target_link_libraries(qwen4exp_dsa_long PRIVATE truss_models truss_kernels)

# ---- tools/tk-bench: microbenchmarks
add_executable(tk-bench-ceiling tools/tk-bench/ceiling.cu)
target_include_directories(tk-bench-ceiling PRIVATE src)
add_executable(tk-bench-gemv-split tools/tk-bench/gemv_split_bench.cu)
target_link_libraries(tk-bench-gemv-split PRIVATE truss_kernels)
add_executable(tk-bench-q8-prefill tools/tk-bench/q8_prefill_bench.cu)   # X3.2 AR11/E4.1
target_link_libraries(tk-bench-q8-prefill PRIVATE truss_kernels truss_reference)
add_executable(tk-bench-hc tools/tk-bench/hc_bench.cu)
target_link_libraries(tk-bench-hc PRIVATE truss_kernels)
add_executable(tk-bench-hc-wbn tools/tk-bench/hc_wbn_bench.cu)   # X3.2 P-C: hc wbn prototype measurement
target_link_libraries(tk-bench-hc-wbn PRIVATE truss_kernels)
add_executable(tk-bench-plain8 tools/tk-bench/plain8_bench.cu)   # X3.2 E4c.1: TF plain8 prompt GEMM + producer vs a16
target_link_libraries(tk-bench-plain8 PRIVATE truss_kernels)
add_executable(tk-bench-plain8-gemv tools/tk-bench/plain8_gemv_bench.cu)   # X3.2 S4: decode gemv per shape vs q8_gemv_a16
target_link_libraries(tk-bench-plain8-gemv PRIVATE truss_kernels)
add_executable(tk-bench-plain8-dec tools/tk-bench/plain8_dec_bench.cu)   # X3.2 S4b.1: TF t8_u1 decode port bench
target_link_libraries(tk-bench-plain8-dec PRIVATE truss_kernels)
add_executable(tk-bench-mul1-i8 tools/tk-bench/mul1_i8_bench.cu)   # X3.2 S6.1: mul1 int8-MMA expert microbench (TF gpre8 port)
target_link_libraries(tk-bench-mul1-i8 PRIVATE truss_kernels)
add_executable(tk-bench-gemv-pattern tools/tk-bench/gemv_pattern_bench.cu)
target_link_libraries(tk-bench-gemv-pattern PRIVATE truss_kernels)
add_executable(tk-bench-router tools/tk-bench/router_bench.cu)
target_link_libraries(tk-bench-router PRIVATE truss_engine)
add_executable(tk-bench-moe-trace tools/tk-bench/moe_trace.cu)
add_executable(tk-bench-trellis-dense tools/tk-bench/trellis_dense_bench.cu)
target_link_libraries(tk-bench-trellis-dense PRIVATE truss_engine)
target_link_libraries(tk-bench-moe-trace PRIVATE truss_kernels)
# I7f: the CPU tier's expert vs an fp32 reference decoded from the same trellis bytes (host only, no GPU)
add_executable(tk-bench-cpu-vs-ref tools/tk-bench/cpu_vs_ref.cc)
target_link_libraries(tk-bench-cpu-vs-ref PRIVATE truss_cpu truss_formats Threads::Threads)
target_compile_options(tk-bench-cpu-vs-ref PRIVATE -O3 -mavx2 -mfma -mf16c)

# Lead Order-2 microbench: trellis K2.5/K3.5 (truss_cpu) vs ggml Q3_K/Q4_K/Q8_0 vec_dot (llama-paw's AVX2 build).
if(TRUSS_LLAMA_REF)
    add_executable(tk-bench-cpu-quant tools/tk-bench/cpu_quant.cc)
    target_include_directories(tk-bench-cpu-quant PRIVATE src ${LLAMA_PAW_DIR}/ggml/src)
    target_link_directories(tk-bench-cpu-quant PRIVATE ${LLAMA_PAW_DIR}/build/bin)
    target_link_libraries(tk-bench-cpu-quant PRIVATE truss_cpu ggml-cpu ggml-base Threads::Threads)
    set_target_properties(tk-bench-cpu-quant PROPERTIES BUILD_RPATH ${LLAMA_PAW_DIR}/build/bin)
    target_compile_options(tk-bench-cpu-quant PRIVATE -O3 -mavx2 -mfma -mf16c)
endif()

# ---- tools/tk-pack: model file catalog, pack converter
add_executable(tk-pack-inspect tools/tk-pack/inspect.cc)
target_link_libraries(tk-pack-inspect PRIVATE truss_models)

# ---- tools/tk-parity: reference activations from llama-paw (CP2 layer parity)
if(TRUSS_LLAMA_REF)
    add_executable(tk-parity-llama-dump tools/tk-parity/llama_dump.cpp)
    target_include_directories(tk-parity-llama-dump PRIVATE ${LLAMA_PAW_DIR}/include ${LLAMA_PAW_DIR}/ggml/include)
    target_link_directories(tk-parity-llama-dump PRIVATE ${LLAMA_PAW_DIR}/build/bin)
    target_link_libraries(tk-parity-llama-dump PRIVATE llama ggml ggml-base ggml-cpu)
    set_target_properties(tk-parity-llama-dump PROPERTIES BUILD_RPATH ${LLAMA_PAW_DIR}/build/bin)
endif()

# ---- tools/codec-lab: codebook studies (quantization MSE vs the Gaussian bound)
add_executable(tk-codec-lab tools/codec-lab/viterbi_mse.cu)
add_executable(qwen4exp_forward tests/layer/qwen4exp_forward.cu)
target_include_directories(qwen4exp_forward PRIVATE .)
target_link_libraries(qwen4exp_forward PRIVATE truss_engine)
add_executable(tk-bench-prefill tools/tk-bench/prefill.cu)
target_link_libraries(tk-bench-prefill PRIVATE truss_engine)
add_executable(tk-bench-decode tools/tk-bench/decode.cu)
add_executable(tk-bench-dense tools/tk-bench/dense_greedy.cu)   # I13: greedy ids of a dense_hybrid model (the M1 gate)
target_link_libraries(tk-bench-dense PRIVATE truss_engine)
add_executable(tk-qk-check tools/tk-bench/qk_decode_check.cu)   # I13 M1b: the Q4_K/Q5_K global tables vs a CPU dequant
target_link_libraries(tk-qk-check PRIVATE truss_engine)
add_executable(tk-bench-xslot tools/tk-bench/xslot.cu)   # Stage I3: one pass carrying rows of several slots
target_link_libraries(tk-bench-xslot PRIVATE truss_engine)
add_executable(tk-bench-ds41-slice tools/tk-bench/ds41_slice.cu)
target_link_libraries(tk-bench-ds41-slice PRIVATE truss_engine)
target_link_libraries(tk-bench-decode PRIVATE truss_engine)
add_executable(tk-bench-graph tools/tk-bench/graph_probe.cu)
target_link_libraries(tk-bench-graph PRIVATE truss_engine)
add_executable(tk-profile tools/tk-bench/profile.cu)
target_link_libraries(tk-profile PRIVATE truss_engine)
add_executable(tk-bench-spec tools/tk-bench/spec.cu)
target_link_libraries(tk-bench-spec PRIVATE truss_engine)
add_executable(tk-parity-kl tools/tk-parity/kl_vs_base.cu)
target_link_libraries(tk-parity-kl PRIVATE truss_engine)
add_executable(dsa_mq_bench tools/tk-bench/dsa_mq_bench.cu)
target_link_libraries(dsa_mq_bench PRIVATE truss_kernels)
# engine golden: the C API script whose output must not change across engine refactors (tests/golden/run.sh)
add_executable(engine_golden tests/golden/engine_golden.cc)
target_include_directories(engine_golden PRIVATE include)
target_link_libraries(engine_golden PRIVATE truss)
# LFM2 ops: dense GQA attention; RMSNorm, short conv, sigmoid router (fp64 references)
add_executable(gqa_attn_test tests/unit/gqa_attn_test.cu)
target_link_libraries(gqa_attn_test PRIVATE truss_kernels truss_core)
add_executable(wide_mixers_test tests/unit/wide_mixers_test.cu)   # wide residual, gated delta product, shared-KV attention vs fp64
target_link_libraries(wide_mixers_test PRIVATE truss_kernels truss_core)
add_executable(gated_gqa_test tests/unit/gated_gqa_test.cu)   # Muse Glimmer: gated GQA, ring window, fp64 reference
target_link_libraries(gated_gqa_test PRIVATE truss_kernels truss_core OpenMP::OpenMP_CXX)
target_compile_options(gated_gqa_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fopenmp>)
add_executable(lfm_small_ops_test tests/unit/lfm_small_ops_test.cu)
target_link_libraries(lfm_small_ops_test PRIVATE truss_kernels truss_core)
add_executable(tk-bench-moe-subbatch tools/tk-bench/moe_subbatch_bench.cu)   # X3.2 S6-diag: 1 launch vs sub-batches at real routing
target_link_libraries(tk-bench-moe-subbatch PRIVATE truss_kernels)
add_executable(tk-bench-expert-ceiling tools/tk-bench/expert_ceiling_bench.cu)   # X3.2 S6.4: expert ceiling arms a-d
target_link_libraries(tk-bench-expert-ceiling PRIVATE truss_kernels)

# Third-party notices

TRUSS contains code ported from the projects below. Each ported file names its source in its header.

| project | license | ported here |
|---|---|---|
| [tqLLM](https://github.com/turbo-tan/tqllm), Copyright 2026 David Y. Tan (turbo-tan) | Apache-2.0 ([text](licenses/Apache-2.0.txt), [its NOTICE](licenses/tqLLM-NOTICE.txt)) | `src/kernels/trellis/dense/{gemv_window.cu, reconstruct.cu, had128.cuh, plan.hpp}`, `src/kernels/dense/int8_gemm.{cu,cuh}`, `src/kernels/gdp/gdp.{cu,cuh}`, `src/kernels/wide/wide_residual.{cu,cuh}`, `src/kernels/attn/shared_kv.{cu,cuh}` |
| [TensorFold](https://github.com/ashhart/TensorFold), Copyright 2026 TensorFold contributors | Apache-2.0 ([text](licenses/Apache-2.0.txt), [its NOTICE](licenses/TensorFold-NOTICE.txt)) | `src/kernels/dense/plain8_gemm.{cu,cuh}`, `src/kernels/moe/route_plan.cu` and the gate_up path of `moe_prefill.cu`, `src/kernels/ffn/route_tf.cu`, parts of `src/kernels/dsa/dsa_prefill.cu` and `src/kernels/gdn/gdn_prefill.{cu,cuh}`, `tools/tk-bench/{plain8_bench,mul1_i8_bench}.cu`, `wide_block_attention` in `src/model/dflash2/kernels.cu` (its Nano DFlash2 attention) and the tap points and per-layer windows of that drafter |
| [ExLlamaV3](https://github.com/turboderp-org/exllamav3), Copyright (c) 2025 Turboderp | MIT ([text](licenses/exllamav3-MIT.txt)) | the trellis codec and its decode primitives: `src/kernels/trellis/codec_mul1.cuh` and the trellis files above, by way of llama.cpp's CUDA backend |
| [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp), Copyright (c) 2023-2026 The ggml authors | MIT ([text](licenses/ggml-MIT.txt)) | the same trellis files (an intermediate port lived in a llama.cpp fork) |
| [Basalt](https://github.com/jesdga95/basalt), Copyright (c) 2026 Jesús Gulfo | MIT ([text](licenses/basalt-MIT.txt)) | the Muse Glimmer tool-call parser in `server/muse.py`; the Mistral 5 prompt rendering and reply parser in `server/mistral5.py`; the MTP draft chain and its cache rule in `src/model/nemochonk/mtp.cu`; the expert profile and layer weights read by `tools/tk-pack/basalt_profile.py` |

All ported files were changed to fit TRUSS (file layout, codec, launch and scratch handling).

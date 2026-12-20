---
license: apache-2.0
base_model: meta-models/Muse-Glimmer-1.5-30B
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
tags:
- quantization
- trellis-codec
- paw
- gguf
- muse-glimmer
- dflash
- speculative-decoding
---

# PAW-30B-X3.2

Run **[Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)** (dense, 52 layers) on one
**RTX 3090 (24 GB)** with a **262,144-token** context, at 2.5, 3.0, 3.5 or 4.0 bits per weight.

Requires **[TRUSS](https://github.com/irawanw/truss)** (branch `main`): stock llama.cpp cannot read the `m3_trellis`
tensors. Text only: the vision encoder is not in these files.

Measured on one 3090 at a 275 W power limit, 4.0 bpw: **40 tok/s** plain decode, **101-146 tok/s** with the DFlash2
drafter on ordinary chat, code and reasoning prompts (up to 278 on very repetitive structured text), **1,430-1,590
tok/s** prefill on 7K-44K token prompts in a coding agent. The full 262,144-token context with the drafter uses 22.4 GB.

_If this model is useful to you, support the work by following [@nawariokra](https://x.com/nawariokra) on X, or buy me a coffee on [Ko-fi](https://ko-fi.com/lackonendes)._

## Demos

Three web pages written by Muse Glimmer 1.5 30B, running the 4.0 bpw pack on TRUSS with one RTX 3090 and a coding agent.

**Pagoda garden (voxels)**

<video controls muted playsinline preload="metadata" width="100%" src="https://huggingface.co/lackonendes/PAW-30B-X3.2-GGUF/resolve/main/assets/pagoda_muse_glimmer.mp4"></video>

[Open the video](https://huggingface.co/lackonendes/PAW-30B-X3.2-GGUF/resolve/main/assets/pagoda_muse_glimmer.mp4)

**Eiffel Tower at night (voxels)**

<video controls muted playsinline preload="metadata" width="100%" src="https://huggingface.co/lackonendes/PAW-30B-X3.2-GGUF/resolve/main/assets/eiffel_muse_glimmer.mp4"></video>

[Open the video](https://huggingface.co/lackonendes/PAW-30B-X3.2-GGUF/resolve/main/assets/eiffel_muse_glimmer.mp4)

**Rocket launch**

<video controls muted playsinline preload="metadata" width="100%" src="https://huggingface.co/lackonendes/PAW-30B-X3.2-GGUF/resolve/main/assets/rocket_muse_glimmer.mp4"></video>

[Open the video](https://huggingface.co/lackonendes/PAW-30B-X3.2-GGUF/resolve/main/assets/rocket_muse_glimmer.mp4)

## Files

One pack plus, optionally, the drafter. The same drafter works with every pack.

| file | size | KL (int8 prefill, default) | KL (fp16) | top-1 (fp16) | PPL (fp16) |
|---|---:|---:|---:|---:|---:|
| `PAW-30B-X3.2-4.0bpw.gguf` (**recommended**) | 15.46 GB | 0.0134 | **0.0105** | 95.92 % | 6.304 |
| `PAW-30B-X3.2-3.5bpw.gguf` | 13.89 GB | 0.0237 | **0.0208** | 94.22 % | 6.326 |
| `PAW-30B-X3.2-3.0bpw.gguf` | 12.31 GB | 0.0450 | **0.0421** | 92.23 % | 6.429 |
| `PAW-30B-X3.2-2.5bpw.gguf` | 10.74 GB | 0.0849 | **0.0821** | 89.12 % | 6.661 |
| `Muse-Glimmer-1.5-30B-DFlash2-Q8_0.gguf` | 2.95 GB | | | | |

Also here: `tokenizer.json`, `chat_template.jinja`, `generation_config.json`, a `.sha256` per GGUF, Meta's `LICENSE` and
`USAGE_POLICY.md`.

`KL` is the mean forward KL against the official BF16 weights on the **WikiText-2 test** split: 32 windows of 1,024
tokens, the second half of each scored (16,352 tokens), run through TRUSS itself. Lower is better. BF16 perplexity on
these tokens is 6.258. WikiText-2 was never used for calibration. No task benchmarks have been run on these packs.

By default TRUSS reads prompts with int8 activations, which is faster and costs about 0.003 KL;
`TRUSS_PREFILL_INT8=0` reads them in fp16.

## Speed

One RTX 3090, 275 W power limit, greedy, tok/s. The drafter proposes up to 15 tokens and the engine picks the number each
round. Drafted tokens are checked by the model: in these runs the output was identical to plain decoding.

| pack | plain | reasoning | chat | code | structured text |
|---|---:|---:|---:|---:|---:|
| 4.0 bpw | 40.4 | 145.5 | 103.3 | 100.8 | 251.6 |
| 3.5 bpw | 39.1 | 141.3 | 117.3 | 99.4 | 261.6 |
| 3.0 bpw | 42.1 | 163.5 | 115.1 | 85.0 | 249.4 |
| 2.5 bpw | 41.4 | 148.7 | 114.3 | 116.2 | 215.7 |

One prompt per column, so the differences between packs are mostly luck in how many drafts were accepted. Free prose is
the worst case: 66.7 tok/s at 4.0 bpw. A long coding-agent session at 25K-100K context ran at 76-175 tok/s.

## Run it

```sh
git clone https://github.com/irawanw/truss && cd truss
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=86 && cmake --build build -j --target truss
pip install fastapi uvicorn anyio numpy transformers torch
hf download lackonendes/PAW-30B-X3.2-GGUF --exclude "*3.5bpw*" "*3.0bpw*" "*2.5bpw*" --local-dir muse

python3 -m server.app \
  --model muse/PAW-30B-X3.2-4.0bpw.gguf --tokenizer muse/tokenizer.json \
  --mtp muse/Muse-Glimmer-1.5-30B-DFlash2-Q8_0.gguf --drafts 15 \
  --n-ctx 262144 --chunk 2048 --host 127.0.0.1 --port 8116 --name muse-glimmer
```

OpenAI-compatible: `/v1/chat/completions` (streaming, tool calls, reasoning) and `/v1/models`. Details, settings and
troubleshooting: [SERVING.md](SERVING.md).

## Limits

- **Text only.** Images and video need the vision encoder, which TRUSS does not run for this model yet.
- **RTX 30 series (sm_86)** is what TRUSS is built and tested for.
- Prefill is limited by the 275 W power limit on our card; other limits were not measured.
- The 3.5 bpw pack ties with an ExLlamaV3 3.5 bpw quant of the same size on this test (0.0208 against 0.0205, within noise).

## Credits

- **[Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)** and its
  **[DFlash-2 drafter](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)** (Meta, Apache-2.0). These files
  are quantized derivatives; Meta's [usage policy](USAGE_POLICY.md) applies. Not made or endorsed by Meta.

TRUSS's kernels are ported from, or built on, the open engines below; the repo's
[THIRD_PARTY_NOTICES.md](https://github.com/irawanw/truss/blob/main/THIRD_PARTY_NOTICES.md) lists the files and licenses.

- **[tqLLM](https://github.com/turbo-tan/tqllm)** by David Y. Tan (turbo-tan, [@coffeecup2020](https://x.com/coffeecup2020),
  [tqllm.com](https://tqllm.com); Copyright 2026 David Y. Tan, Apache-2.0): the dense trellis GEMV, the
  trellis reconstruct (fp16 and int8) and the int8 prompt GEMM are ports of its kernels; also the exact-attention rule for
  drafts and the retrieval-draft idea.
- **[TensorFold](https://github.com/ashhart/TensorFold)** (ashhart and contributors, Apache-2.0): the plain8 GEMM and
  GEMV, expert planning and top-k routing, and parts of the sparse-attention and gated-delta prefill kernels are ports of
  its kernels; also exact DSpark speculation, the q4 draft head and pipelined prompt reading.
- **[ExLlamaV3](https://github.com/turboderp-org/exllamav3)** (turboderp, MIT) and the **QTIP** paper
  ([arXiv 2406.11235](https://arxiv.org/abs/2406.11235)): the EXL3 trellis codec behind X3 / X3.1 / X3.2, its decode
  primitives and its encoder.
- **[llama.cpp / ggml](https://github.com/ggml-org/llama.cpp)** (the ggml authors, MIT): the GGUF format, the Q8_0 and
  K-quant layouts, and the CUDA backend our first trellis kernels were written in.
- **[Basalt](https://github.com/jesdga95/basalt)** (Jesús Gulfo, MIT): the Muse Glimmer tool-call parser is a port; also a
  reference for the DFlash2 block drafter.
- **[Strata](https://github.com/Niko1221/Strata)** (Niko1221 and contributors, MIT): the serving design: hot experts on
  the GPU, the rest on the CPU, the doorbell handoff in pinned memory, usage-ranked residency, the int8 KV layout and
  accepting drafts row by row.
- **[mmnga/Strata](https://github.com/mmnga/Strata)** (MIT): the DeepSeek-V4.1 tensor names and metadata keys.
- **[PolyStrata](https://github.com/VecSzn/PolyStrata)** (VecSzn): the tensor-core attention pattern.
- **[Maya](https://github.com/mw00/project-maya)** (mw00, MIT): large prompt chunks, experts borrowing VRAM during
  prompts, and the long-prompt skip.
- **[DeepInfer](https://github.com/deepseek-ai/DeepInfer)** (DeepSeek, Apache-2.0): the DeepSeek-V4.1 architecture details.
- **[sybil-solutions/dsv41-flash-offload](https://github.com/sybil-solutions/dsv41-flash-offload)** (MIT): staged-DMA
  prefill and FP16 GEMM for experts with many rows.
- **[dsx](https://github.com/lxe/dsx)** (lxe, MIT): deferring low-rank CPU experts by one layer, and reading the coldest
  experts from disk with O_DIRECT.
- **[Xolotl](https://github.com/Indras-Mirror/Xolotl)** (Indras-Mirror, MIT): moving the draft model off the card during
  long prompts, and learning experts per conversation.

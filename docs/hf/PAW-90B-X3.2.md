---
license: other
license_name: mistral-5-ecosystem-open-weight-license
license_link: LICENSE.md
base_model: mistralai/NemoChonk-Nano-95B-A7B-Preview
base_model_relation: quantized
library_name: gguf
pipeline_tag: text-generation
tags:
- quantization
- trellis-codec
- paw
- gguf
- nemochonk
- moe
- mtp
- speculative-decoding
---

# PAW-90B-X3.2

Run **[NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)** (mixture of experts, 512
experts per layer) on one **RTX 3090 (24 GB)** plus system RAM, with a **262,144-token** context, at **3.12 bits per weight**.

Requires **[TRUSS](https://github.com/irawanw/truss)** (branch `nano`): stock llama.cpp cannot read these tensors. Text only:
the vision encoder is not in this file.

Measured on one 3090 at a 275 W power limit, in a coding agent with the full context open: **63 tok/s** decode with the model's own
MTP drafter (56-80 per reply) and **1,050-1,980 tok/s** prefill on reads of 7K-90K tokens.

_If this model is useful to you, support the work by following [@nawariokra](https://x.com/nawariokra) on X, or buy me a coffee on [Ko-fi](https://ko-fi.com/lackonendes)._

## Demos

Three web pages written by this pack, running on TRUSS with one RTX 3090 and a coding agent.

**Pagoda garden (200,000 voxels)**

<video controls muted playsinline preload="metadata" width="100%" src="https://huggingface.co/lackonendes/PAW-90B-X3.2-GGUF/resolve/main/assets/pagoda_nemochonk.mp4"></video>

[Open the video](https://huggingface.co/lackonendes/PAW-90B-X3.2-GGUF/resolve/main/assets/pagoda_nemochonk.mp4)

**Eiffel Tower and Paris (607,040 voxels)**

<video controls muted playsinline preload="metadata" width="100%" src="https://huggingface.co/lackonendes/PAW-90B-X3.2-GGUF/resolve/main/assets/eiffel_nemochonk.mp4"></video>

[Open the video](https://huggingface.co/lackonendes/PAW-90B-X3.2-GGUF/resolve/main/assets/eiffel_nemochonk.mp4)

**Rocket launch**

<video controls muted playsinline preload="metadata" width="100%" src="https://huggingface.co/lackonendes/PAW-90B-X3.2-GGUF/resolve/main/assets/rocket_nemochonk.mp4"></video>

[Open the video](https://huggingface.co/lackonendes/PAW-90B-X3.2-GGUF/resolve/main/assets/rocket_nemochonk.mp4)

## Files

| file | size | |
|---|---:|---|
| `PAW-90B-X3.2-3.12bpw.gguf` | 39.59 GB | the model and its MTP drafter |
| `expert-usage.f32` | 82 KB | which experts to keep on the card; needed for the speeds below |

Also here: `tokenizer.json`, `chat_template.jinja`, `generation_config.json`, a `.sha256` for the GGUF, Mistral's `LICENSE.md`.

Bits per weight: experts 3, output head 4, shared experts and dense feed-forward 5, attention, recurrent layers and the projections
around the experts 7. The token embedding is Q8_0.

## Quality

Mean forward KL against the original weights on the **WikiText-2 test** split: 32 windows of 1,024 tokens, the second half of each
scored (16,352 tokens). Lower is better. Both packs were run through TRUSS at the same size and the same bits per tensor.

| pack | KL | top-1 | PPL |
|---|---:|---:|---:|
| original | | | 6.222 |
| **PAW-90B-X3.2, 3.12 bpw** | **0.0178** | **94.17 %** | **6.291** |
| [turboderp's EXL3 3.12 bpw](https://huggingface.co/turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3) | 0.0235 | 93.13 % | 6.341 |

PAW-90B was encoded with ExLlamaV3 1.7.5, each expert calibrated on the tokens the router sends to it. We did not isolate how much of
the difference comes from that. No task benchmarks have been run on this pack.

## Speed

One RTX 3090, 275 W power limit. The experts that do not fit on the card stay in system RAM.

Coding agent, 262,144-token context, temperature 1.0, MTP with up to 3 drafts. 99 replies of 200 tokens or more:

| prompt length | decode, tok/s |
|---|---:|
| under 32K | 64.0 |
| 32K-64K | 60.8 |
| 64K-100K | 61.9 |
| over 100K (up to 126K) | 65.0 |

56 % of the drafted tokens were accepted.

Greedy engine test, 160 tokens per prompt, 4,096-token context, tok/s. The output with MTP was identical to plain decoding:

| | prose (WikiText) | chat request |
|---|---:|---:|
| plain | 52 | 53 |
| MTP, up to 3 drafts | 59 | 75 |

## Run it

Needs about **26 GB of free system RAM** and 23 GB of VRAM at the full context.

```sh
git clone -b nano https://github.com/irawanw/truss && cd truss
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=86 && cmake --build build -j --target truss
pip install fastapi uvicorn anyio numpy transformers torch
hf download lackonendes/PAW-90B-X3.2-GGUF --exclude "assets/*" --local-dir paw90b

python3 -m server.app \
  --model paw90b/PAW-90B-X3.2-3.12bpw.gguf --tokenizer paw90b/tokenizer.json \
  --expert-usage paw90b/expert-usage.f32 \
  --mtp paw90b/PAW-90B-X3.2-3.12bpw.gguf --drafts 3 --draft-min-p 0.4 \
  --n-ctx 262144 --chunk 2048 --host 127.0.0.1 --port 8120 --name paw-90b
```

OpenAI-compatible: `/v1/chat/completions` (streaming, tool calls, reasoning) and `/v1/models`. Settings and troubleshooting:
[SERVING.md](SERVING.md).

## Limits

- **Text only.** TRUSS does not run the vision encoder for this model yet.
- **RTX 30 series (sm_86)** is what TRUSS is built and tested for.
- One conversation at a time in the setup above; switching between two makes the server read the whole prompt again.
- The model sometimes writes a tool call with invalid JSON. The server passes it on as a tool call with the text as written, so check
  that your client reports the error instead of saving half a file.

## License

[Mistral 5 Ecosystem Open-Weight License](LICENSE.md). **Attribution notice: 2026 - Mistral.** This is a quantized derivative, not made
or endorsed by Mistral. Read section 2 before commercial use: offering the model as a service, or revenue above 1 billion US dollars,
needs a separate license from Mistral.

## Credits

- **[NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)** (Mistral).

TRUSS's kernels are ported from, or built on, the open engines below; the repo's
[THIRD_PARTY_NOTICES.md](https://github.com/irawanw/truss/blob/main/THIRD_PARTY_NOTICES.md) lists the files and licenses.

- **[tqLLM](https://github.com/turbo-tan/tqllm)** by David Y. Tan (turbo-tan, [@coffeecup2020](https://x.com/coffeecup2020),
  [tqllm.com](https://tqllm.com); Copyright 2026 David Y. Tan, Apache-2.0): the dense trellis GEMV, the
  trellis reconstruct (fp16 and int8), the int8 prompt GEMM, and Nano's gated-delta, wide-residual and shared-KV attention
  kernels are ports of its kernels; also the exact-attention rule for
  drafts and the retrieval-draft idea.
- **[TensorFold](https://github.com/ashhart/TensorFold)** (ashhart and contributors, Apache-2.0): the plain8 GEMM and
  GEMV, expert planning and top-k routing, and parts of the sparse-attention and gated-delta prefill kernels are ports of
  its kernels; also exact DSpark speculation, the q4 draft head and pipelined prompt reading.
- **[ExLlamaV3](https://github.com/turboderp-org/exllamav3)** (turboderp, MIT) and the **QTIP** paper
  ([arXiv 2406.11235](https://arxiv.org/abs/2406.11235)): the EXL3 trellis codec behind X3 / X3.1 / X3.2, its decode
  primitives and its encoder.
- **[llama.cpp / ggml](https://github.com/ggml-org/llama.cpp)** (the ggml authors, MIT): the GGUF format, the Q8_0 and
  K-quant layouts, and the CUDA backend our first trellis kernels were written in.
- **[Basalt](https://github.com/jesdga95/basalt)** (Jesús Gulfo, MIT): the Mistral 5 prompt rendering and reply parser, the MTP
  draft chain and its cache rule are ports; `expert-usage.f32` is converted from its NemoChonk Nano expert profile.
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

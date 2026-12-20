# TRUSS (trellis-kernel)

An inference engine, built on kernels ported from other open engines ([credits](#credits)), for **trellis-quantized MoE models on one or two RTX 3090s** (Ampere, sm_86), served through
an OpenAI-compatible API. It also runs dense models: **[PAW-30B-X3.2](https://huggingface.co/lackonendes/PAW-30B-X3.2-GGUF)**
(Muse Glimmer 1.5 30B, one RTX 3090, 262,144 tokens of context). The mixture-of-experts models:
**[PAW-763B-X3.1](https://huggingface.co/lackonendes/PAW-763B-X3.1)** (DeepSeek-V4.1-Flash-1017, 763B parameters, all 384
experts, image input, two RTX 3090s) and **[PAW-125B-FLASH-NEXT-X3.1](https://huggingface.co/lackonendes/PAW-125B-FLASH-NEXT-X3.1)** (Qwen3.8 Flash-Next, 125B).

_If this model is useful to you, support the work by following [@nawariokra](https://x.com/nawariokra) on X, or buy me a coffee on [Ko-fi](https://ko-fi.com/lackonendes)._

<a href="https://ko-fi.com/F4P3296XP7"><img src="https://ko-fi.com/img/githubbutton_sm.svg" alt="Support me on Ko-fi" height="32"></a>


## PAW-90B-X3.2: NemoChonk Nano 95B-A7B on one RTX 3090 plus RAM (2026-12-20)

**[lackonendes/PAW-90B-X3.2-GGUF](https://huggingface.co/lackonendes/PAW-90B-X3.2-GGUF)** (39.59 GB, 3.12 bpw, text only): Mistral's
mixture-of-experts model with its own MTP drafter. One card at 275 W, 262,144 tokens of context, about 26 GB of RAM.

| | measured |
|---|---:|
| KL vs the original, WikiText-2 | **0.0178** (an EXL3 pack of the same size: 0.0235) |
| decode, coding agent, MTP | **63 tok/s** (56-80 per reply) |
| prefill, reads of 7K-90K tokens | **1,050-1,980 tok/s** |

How to run it: [docs/SERVING-NEMOCHONK.md](docs/SERVING-NEMOCHONK.md); model card: [docs/hf/PAW-90B-X3.2.md](docs/hf/PAW-90B-X3.2.md);
internals: [docs/reference/model-nemochonk.md](docs/reference/model-nemochonk.md).

## PAW-30B-X3.2: Muse Glimmer 1.5 30B on one RTX 3090 (2026-12-20)

**[lackonendes/PAW-30B-X3.2-GGUF](https://huggingface.co/lackonendes/PAW-30B-X3.2-GGUF)**: four packs of
Muse-Glimmer-1.5-30B (text only) plus its DFlash2 drafter. One card, 275 W power limit, 262,144 tokens of context in 22.4 GB.

| pack | size | KL vs BF16, WikiText-2 (fp16 / int8 prefill) | plain decode | with the drafter: reasoning / chat / code |
|---|---:|---:|---:|---:|
| 4.0 bpw | 15.46 GB | 0.0105 / 0.0134 | 40.4 tok/s | 145.5 / 103.3 / 100.8 tok/s |
| 3.5 bpw | 13.89 GB | 0.0208 / 0.0237 | 39.1 tok/s | 141.3 / 117.3 / 99.4 tok/s |
| 3.0 bpw | 12.31 GB | 0.0421 / 0.0450 | 42.1 tok/s | 163.5 / 115.1 / 85.0 tok/s |
| 2.5 bpw | 10.74 GB | 0.0821 / 0.0849 | 41.4 tok/s | 148.7 / 114.3 / 116.2 tok/s |

Prefill is 1,430-1,590 tok/s on 7K-44K token agent prompts. How to run it: [docs/SERVING-MUSE.md](docs/SERVING-MUSE.md);
model card: [docs/hf/PAW-30B-X3.2.md](docs/hf/PAW-30B-X3.2.md).

## PAW-763B-X3.1: all 384 experts and image input (2026-10-25)

**[lackonendes/PAW-763B-X3.1](https://huggingface.co/lackonendes/PAW-763B-X3.1)** (277 GB) keeps all 384 routed experts
per layer: the 128 rarest per layer stay on the NVMe and are read on demand (the far tier, `src/runtime/expert_far.*`).
Served with them (E2) its KL against the original checkpoint is **0.071** with no expert skipping (20-24 tok/s decode
in an agent session); routing around them (E1, the default) decodes faster at KL 0.203. It also takes **images**:
DeepSeek's own vision tower runs on the engine (`src/model/deepseek41/vision/`, `ds41-mmproj-f16.gguf`), any number of
images per request, matching DeepSeek's reference at cosine 0.99999. Run it with `TRUSS_MODEL_DIR=<download>
scripts/serve_ds41.sh` ([docs/SERVING-DS41.md](docs/SERVING-DS41.md)); model card: [docs/hf/PAW-763B-X3.1.md](docs/hf/PAW-763B-X3.1.md).

## PAW-763B-X3: DeepSeek-V4.1-Flash-1017 on two RTX 3090s (2026-10-21)

TRUSS now serves **PAW-763B-X3**, a 763B-parameter DeepSeek model (557B routed experts, 197B n-gram tables) on two 24 GB
cards plus CPU and NVMe, with the full 262,144-token context. The pack keeps 256 of the 384 experts per layer at 2-3
bit. Files and model card: **[lackonendes/PAW-763B-X3](https://huggingface.co/lackonendes/PAW-763B-X3)**
(227 GB). How to run it: **[docs/SERVING-DS41.md](docs/SERVING-DS41.md)**.

| two RTX 3090s, 128 GB RAM, NVMe | measured |
|---|---:|
| decode, bench (speculative, 3 drafts) | **29-30.5 tok/s** |
| decode, real agent session at 70-95K context | **20-23 tok/s** |
| prefill, 21K-token prompt | **1,100-1,300 tok/s** |
| KL against the original checkpoint (8 sequences; budget 0.0728) | **0.061-0.069** |
| recall of a passage copied from 21K / 60K / 100K / 200K tokens back | 99.6% / 100% / 100% / 100% |

Pending, not solved: (1) past about 60K tokens of context roughly 30% of agent turns loop in their reasoning; a loop
guard in the server ends the loop, the cause is not found and the test that isolates it (`tools/tk-bench/arms_loop.py`)
has not run yet; (2) decode and prefill are below the 70 / 2,000 tok/s goals, because 130-150 routed experts per pass are
not in VRAM and every prompt chunk re-streams the cold ones; (3) quality is measured by KL and recall only, no task
benchmarks yet. The plan and every measurement: [docs/PLAN-20261021-ds41-70-2000.md](docs/PLAN-20261021-ds41-70-2000.md).

## PAW-125B-FLASH-NEXT-X3.1

## Status (2026-10-13)

PAW-125B-FLASH-NEXT-X3.1 (Qwen3.8-Flash-Next, 125B MoE, 24,576 experts at 3.5 / 2.5 bit, Q8_0 dense, 47.7 GiB n-gram
table read from NVMe), full 262,144-token context, Threadripper 3960X:

| | two RTX 3090s (layer split) | one RTX 3090 (250 W) |
|---|---:|---:|
| decode, real agent sessions (temperature 0.8, thinking, tools, up to 150K context) | **115-116 tok/s** | - |
| decode, 150K-token context (greedy) | **128 tok/s** | 57-60 tok/s |
| decode, short prompt | not measured | peak 80+ tok/s |
| prefill, fresh 150K-token prompt | **about 4,500 tok/s** | 2,170-2,270 tok/s |
| memory | about 23.5 GiB per GPU, RAM about 25 GB | GPU 23.6 GiB, RAM 43 GB |

NVMe 97 GB in both setups. Two GPUs split the model by layers (layers 0-23 on one card; layers 24-47, the output head
and the MTP drafter on the other; prompt chunks pipelined across both, no NVLink): 55% of the routed experts fit on the
GPUs instead of about a third, which is where most of the 2x comes from. Decode varies by a few percent on a shared
machine. Model card: [PAW-125B-FLASH-NEXT-X3.1](https://huggingface.co/lackonendes/PAW-125B-FLASH-NEXT-X3.1).

Images: `flashnext-mmproj-f16.gguf` (0.84 GiB, the Qwen3.8-Flash-Next ViT) makes the same server a vision model.
`VIT=` / `--mmproj` puts the encoder on a card of its own and the API takes `image_url` parts beside text: a 448x448
picture is 196 prompt tokens, the long side is capped at 1,344. See
[docs/SERVING-FLASHNEXT-X31.md](docs/SERVING-FLASHNEXT-X31.md#images-vision).
Every number has a row in TRACKER.md (kept locally, internal-only, not in this repo) with the command that produced it.

Tried on the two-GPU decode on 2026-10-13 (measured on a replay of 16 real agent requests, served
sampling, run-to-run spread 1.2%):
- **Fused small kernels** (`TRUSS_HC_SILU`, `TRUSS_HC_COLLAPSE`, `TRUSS_ROUTE_PUBLISH`): adopted, bit-exact,
  +4.7% (122 -> 128 tok/s greedy at 150K).
- **Context lookup drafts** (branch `agent/draft-tokens`, `TRUSS_LOOKUP`, off by default): exact, but 114 tok/s vs
  115-116 without. MTP drafts already cover what the context would add.
- **Draft stop rule and draft count** (min-p 0.3-0.6, 5-7 drafts): the served 0.5 / 7 is on a plateau; other values
  lose 4-8%.
- **Early expert window, helper experts** (branches `agent/early-window`, `agent/helper-experts`): slower; the
  expert window is DRAM-bound (~580 GB/s) and the split adds ~70 us per layer.

## Start here

- **[docs/SERVING-DS41.md](docs/SERVING-DS41.md)** — run PAW-763B-X3 (DeepSeek-V4.1-Flash-1017): install, download, settings, benchmark.
- **[docs/reference/](docs/reference/README.md)** — every source file: what it computes, API and shapes, layouts,
  numerics, invariants, tests, tunables, how to change it. Start with its README (data flow of one forward pass).
- **[docs/HANDOVER-20261014-engine-lfm.md](docs/HANDOVER-20261014-engine-lfm.md)** — current state, what is running, next steps in order.
- **[docs/ENGINE.md](docs/ENGINE.md)** — the engine / blocks / model split, and how to add a model (a folder, one registry line).
- [docs/CODE.md](docs/CODE.md) — code rules: where files go, extension points, kernel and test rules, no file over 500 lines.
- **[docs/PLAN-20261003-x31-tg140-pp4000.md](docs/PLAN-20261003-x31-tg140-pp4000.md)** — current plan: X3.1 weights that stop the thinking loops (no K1 holes, rates from agent traffic), 1 GPU + 64 GB RAM, decode 140 / prefill 4,000 tok/s at 256K (budgets, phases A-D, gates, kill rules).
- [docs/PLAN-20261002-tg100-pp3000.md](docs/PLAN-20261002-tg100-pp3000.md) — previous plan (decode 100 / prefill 3,000; its §5 results are the new plan's starting point).
- TRACKER.md (kept locally, internal-only — not in this repo) — every experiment and measurement, checkpoints (CP0–CP9), the "Do not repeat" list.
- [docs/06-truss.md](docs/06-truss.md) — design; `docs/01..05`, `PLAN.md` — the evidence and plans that led here.

## Quickstart

PAW-763B-X3 (two 24 GB GPUs, 128 GB RAM): see [docs/SERVING-DS41.md](docs/SERVING-DS41.md). Serve **PAW-125B-FLASH-NEXT-X3.1** ([model on Hugging Face](https://huggingface.co/lackonendes/PAW-125B-FLASH-NEXT-X3.1))
on one or two 24 GB GPUs plus CPU: **[docs/SERVING-FLASHNEXT-X31.md](docs/SERVING-FLASHNEXT-X31.md)** (install, download,
the best settings, memory, expected speed). Short version:

```bash
cmake -S . -B build -G Ninja && cmake --build build
MODEL_DIR=/nvme/flashnext TOKENIZER=/nvme/flashnext/tokenizer.json GPUS=0,1 tools/serve/serve_flashnext_x31.sh   # two GPUs
MODEL_DIR=/nvme/flashnext TOKENIZER=/nvme/flashnext/tokenizer.json GPU=0 tools/serve/serve_flashnext_x31.sh      # one GPU
curl localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"hi"}],"max_tokens":64}'
```

Tests and benchmarks: [docs/reference/tests-tools.md](docs/reference/tests-tools.md).

## Credits

TRUSS's kernels are not original work: they are ported from, or built on, the kernels and designs of the open engines
below. TRUSS puts them into one engine, changes them to fit its formats and layouts, and tunes them for the RTX 3090.
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists the files with ported code and their licenses. Thank you to
everyone below.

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
- **[DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)** (DeepSeek, MIT): the
  model itself.

## License

TRUSS is licensed under the [Apache License 2.0](LICENSE). Ported code keeps its authors' copyright and license: see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [licenses/](licenses). Model files have their own licenses.

## Layout

```
include/truss/truss.h      C API (libtruss.so)
src/formats/               GGUF reader, trellis expert tables
src/core/                  device tensors, scratch, error checks
src/kernels/<op>/          fast kernels (trellis, moe, dense, dsa, gdn, hc, ffn, ple, sampling) + reference/
src/engine/                model-agnostic engine: Pipeline (sequences, slots, spec rounds, layer split), Stage, options
src/blocks/                reusable layer blocks (Linear, Head, Hc, Gdn, Dsa, Ple, Moe) with per-slot state
src/model/<family>/        THE ONLY MODEL CODE: config, weight binding, composition of blocks (qwen4exp today)
src/model/registry.cc      general.architecture -> family
src/runtime/               routed-expert runtime: residency, PCIe streaming, doorbell driver, CPU tier
src/api/                   C API implementation
src/encode/                pack-time trellis encoders
server/                    OpenAI-compatible server (Python, ctypes)
tests/unit, tests/layer    op tests; model blocks and chains vs llama-paw and the fp32 reference
tools/                     benchmarks, parity dumps and KL, pack inspection, codec lab
```

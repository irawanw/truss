# Serving PAW-56B-X3.1 (Qwen4-35B-A3B) with TRUSS

Model: Qwen4-35B-A3B (56.8 B parameters counting the 20.5 B-row PLE n-gram table), packed as trellis expert
overlays ("X3.1"). One 24 GB GPU **with no CPU expert tier needed**, the full 262,144-token context, OpenAI-compatible
API, on our engine [TRUSS](https://github.com/irawanw/truss). Stock llama.cpp cannot read the `m3_trellis` expert
tensors; llama.cpp *can* read the original Unsloth GGUF (that is what the reference numbers below use).

The pack is two files that the server opens together: the **base** (dense trunk + PLE table, 23.88 GB) and **one
expert overlay** (14.25 GB at K3.5). Swapping the overlay swaps the quality/size point; the base never changes.

## What you need

| | |
|---|---|
| GPU | one 24 GB NVIDIA card, Ampere (sm_86) or newer. Tested on an RTX 3090 (24 GB) |
| CPU | any modern x86-64 with AVX2; 8+ cores is plenty (host RSS is 5.6 GB) |
| RAM | 16 GB free. The server keeps the experts on the GPU, not in RAM |
| Disk | 40 GB on **NVMe** for base + overlay (the GGUF is mmapped at load; the overlays are read once) |
| Software | Linux, CUDA 12.x, CMake 3.24+, Ninja, Python 3.10+ (`fastapi uvicorn anyio numpy transformers torch`) |

## Install

```sh
git clone https://github.com/irawanw/truss && cd truss
git checkout q4lite                      # the Q4Lite shapes this pack needs
cmake -S . -B build-q4lite -G Ninja && cmake --build build-q4lite
ln -sfn build-q4lite build               # server/truss_ctypes.py loads ./build/libtruss.so
pip install fastapi uvicorn anyio numpy transformers torch
```

The pack files (ask for them; they are not on the Hub yet):

| file | size | what |
|---|---:|---|
| `paw-base.gguf` | 23.88 GB | dense trunk (Q8_0) + `per_layer_token_embd.q8` (int8 rows, fp16 scale per row) |
| `paw-x31-K3.5-experts.gguf` | 14.25 GB | routed experts, 40/40 layers, trellis `m3_trellis` at 3.5 bit (+ `.layers.json`) |
| `tokenizer.json` | 13 MB | built from the base model's tokenizer assets (vocab + merges + chat template); the server never needs `trust_remote_code` |

Cheaper/larger overlays are the same format. `K4` (4.0 bit) and `K2.5` (2.5 bit) are built by the same encoder;
`paw-x31-K3.5-merged.gguf` (35.51 GiB) is the single-file variant for tools that can only open one file.

## Run (best settings)

```sh
export CUDA_VISIBLE_DEVICES=0
export TRUSS_EXPERT_OVERLAY=/nvme/paw/paw-x31-K3.5-experts.gguf
python3 -m server.app \
  --model /nvme/paw/paw-base.gguf \
  --tokenizer /nvme/paw/tokenizer.json \
  --n-ctx 262144 --chunk 2048 \
  --host 127.0.0.1 --port 8116 --name qwen4-k35 \
  --log /nvme/paw/requests.log
```

Loading takes about 40 s. That is the whole configuration: every routed expert of all 40 layers is resident, so no
`TRUSS_CPU_*`, no ring, no hinting, no KV format change. The knobs that matter are the two above plus:

| variable | why |
|---|---|
| `TRUSS_EXPERT_OVERLAY` | the expert file; without it the model loads but every MoE block is missing its experts |
| `TRUSS_PREFILL_ROWS` | only for tools: the engine's default prefill window is 512 rows, so a 1024-token tool prefill needs `TRUSS_PREFILL_ROWS=1024` |
| `TRUSS_KV_INT8` | not needed at 24 GB with this pack (see the VRAM row), but it works if you want more than 262K |
| `TRUSS_HC_SILU`, `TRUSS_HC_COLLAPSE` | fused hyper-connection kernels; on by default in `q4lite` |

### API

OpenAI `/v1/chat/completions` and `/v1/models`. Qwen4 thinks by default: pass
`"chat_template_kwargs": {"enable_thinking": false}` for a short answer, otherwise the response is a long reasoning
block. The tokenizer needs `eos`/`<think`/`</think` from the model's chat template, which the server applies.

### Is it healthy? (one command)

```sh
python3 qwen4_fit.py --url http://127.0.0.1:8116 --gpu 0 --pid $(pgrep -f 'server.app.*paw-base' | head -1)
```

(`qwen4_fit.py` ships with the pack's tooling.) It checks `/v1/models`, sends a 16K and a 200K prompt with a needle, reads VRAM and RSS, and prints PASS/FAIL. Expected
on a 3090 at 262,144 ctx: VRAM 23,356 MiB after load, 23,360 MiB after the prompts, **1,216 MiB free**, RSS 5,608 MiB,
16K prompt 3.6 s, 200K prompt 41.9 s, needle correct.

## Measured (2026-12-05, 1 x RTX 3090 24 GB, TRUSS `q4lite`)

| | K3.5 pack | Unsloth UD-Q4_K_M (reference) |
|---|---|---|
| files | 23.88 GB base + 14.25 GB experts (35.51 GiB merged) | 35.18 GB, one file set |
| expert bits/weight | 3.5 | 4.5 |
| VRAM after load / after a 16K prompt at 262,144 ctx | 23,356 / 23,360 MiB (1,216 free) | 23,592 MiB (Strata, one 35 GB file) |
| decode, chat, ~2K generated | 84.6 tok/s | 142-143 tok/s |
| prefill 16K / 200K prompt | 4,529 / 4,742 tok/s | 3,850 tok/s (16K) |
| PPL, 8 code chunks x 1024 (scored 512..1022) | **5.042** | **5.515** |
| thinking health (8 prompts, 4096 max, temp 1.0) | 0 empty / 0 loops / 4 finished | 0 / 0 / 4 |

PPL is the comparable number: both models were scored on the **same tokens** with `tk-parity-kl` (K3.5) and
llama-perplexity (UD-Q4_K_M), 4,088 scored tokens. The pack is 9% lower, which is what a better trunk (Q8_0 at 8.5
bpw vs Q4) buys at one bit less on the experts.

**Do not trust a KL number against the old BF16 logits file.** Our HF reference stream scored 8.823 on those tokens
while two independent builds scored 5.0-5.5: the reference was (not the pack) the outlier, because its fast QSA
indexer returned a mask where the attention expects key indices, leaving all 10 full-attention layers blind to
keys 2..T (fixed 12-05 03:39; see `TRACKER.md` row K1). The packs were fitted on that stream's layer outputs and still
match an independent Q4 build, which is why PPL is quoted against UD-Q4_K_M.

## Faster single-GPU config (X3.2 engine flags)

All flags are opt-in; with none set the engine takes its earlier paths. Measured 12-11 on one RTX 3090 with the K4fit
overlay, 262,144 context, every expert on the GPU, plain decode (no drafter), median of 3 runs after a warm-up:

| | tok/s |
|---|---|
| decode, 512 tokens | 125.3 |
| decode after a 16K prompt | 120.3 |
| prefill, 4K prompt | 7,178 |

```sh
TRUSS_RING_GB=0.85 TRUSS_VRAM_MARGIN_MB=256 TRUSS_DECODE_GRAPH=1 TRUSS_SHARED_SIDE=1 TRUSS_SERVE_OVERLAP=1 \
TRUSS_HC_UPMIX=1 TRUSS_GDN_TPR=1 TRUSS_TF_GDN_FRONT=1 TRUSS_TF_ROUTE=1 TRUSS_TF_HCUPMIX=1 TRUSS_TF_PROD_FUSE=1 \
TRUSS_TRUNK_PLAIN8=1 TRUSS_PLAIN8_FILE=<trunk.p8t> TRUSS_TF_DEC_U1=1 TRUSS_TF_KV8=1 TRUSS_MOE_EXPERT_GROUPS=1 \
TRUSS_MOE_PIECE_ROWS=4096 TRUSS_TF_DEC_STREAMS=1 TRUSS_TF_ROPE_ONCE=1   # and --chunk 4096
```

- `TRUSS_TRUNK_PLAIN8` and `TRUSS_TF_KV8` change number formats (8-bit rotated trunk, 8-bit KV). Free-running KL on the
  code set goes from 0.0281 to 0.0289 with each alone; the other flags keep the same math up to rounding.
- The plain8 file holds the trunk in a second format and has to be made for the pack; without it leave
  `TRUSS_TRUNK_PLAIN8` unset.
- Off by default because they measured slower or are not finished: `TRUSS_TF_DEC_PROD_FUSE`, `TRUSS_TF_KV8_DIRECT`,
  `TRUSS_TF_GDN_ROWS8`, `TRUSS_MOE_W3`, `TRUSS_TF_GDN_FRONT1`.

## Known limits of this pack

- **Decode is slower than Strata's** (84.6 vs 142 tok/s) even though prefill is faster. That is the TRUSS Q4Lite path,
  not the weights: one 3090 at 3.5 bit reads fewer bytes per token than Q4, so the gap is launch/dispatch overhead in
  the new shapes. Profile with `tools/tk-bench/decode` before blaming the pack.
- **One overlay at a time.** Switching K means restarting the server with another `TRUSS_EXPERT_OVERLAY`.
- **Text only.** No vision tower. The MTP draft head is **not** in `paw-base.gguf` (it is built with `--no-nextn`);
  it ships separately as `paw-x31-mtp-<K>.gguf`, which the server opens with `--mtp`. Without that flag no
  speculative decoding happens.
- **The fast QSA indexer has two known defects** (`scripts/qwen4_stream_engine.py`, `qsa_indexer_fast`): it only
  accepts a `(B,1,T,T)` mask, while the model hands the indexer cumulative counts, and its block-0 boundary adds one
  token per query. Neither leaks future tokens at 1024 ctx (measured), but both must be fixed before relying on the
  fast path at longer contexts. The engine's own DSA kernels are unaffected.
- **256 of 256 experts** are kept in this pack (no expert dropping), so quality tracks K only.

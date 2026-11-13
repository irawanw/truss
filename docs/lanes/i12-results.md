# I12 results - PAW-27B-X3.1 lanes on ONE 3090 (GPU 1), 11-13 09:1x

**Answer: YES for decode - 8 lanes = 5.10x the 1-lane rate. NO for the I1 request shapes as served - 3.09x - because
~half the wall of those requests is prefill, and lanes do not speed prefill up at all (2316 tok/s at C=8 vs 2254 at
C=1).** Engine: `tqLLM`'s `build/tqserve` (`~/ML_projects/paw27b/20261017_pp_x3/tqllm`, `src/paw_gguf.cpp`), because
**TRUSS cannot open this file at all** - it is `general.architecture = paw-dense` and `src/model/registry.cc:13-19`
knows only qwen4exp/lfm2moe/deepseek41 and throws otherwise on every local branch (docs/lanes/i12-notes.md).

## Setup (planner-approved route (b), GPU 1 only)

`tqserve --model PAW-27B-X3.1.gguf --host 127.0.0.1 --port 8120 --np 8 --context 65536 -ctk q8_0 -ctv q8_0 -fitt 256`
under `~/bin/job-capped 24G`, `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1` (verified in
`nvidia-smi --query-compute-apps`: pid 753223 on GPU-443d9c48 = index 1; GPUs 0/2/3 untouched). Greedy (`temperature
0`), `max_tokens 256`, `/v1/completions` with the raw prompt text - the server takes only a string prompt
(`tools/serve/session.hpp:493-499` "prompt must be a non-empty string"), so the I1 lane id arrays
(`/home/green-gpu/lanes-e2/w1/in/P1_lane_{1..8}.i32`) were decoded with the model's own GGUF token table
(248320 tokens, byte-level BPE): 4096/1696/4096/2837/4096/4096/4096/3490 ids = 26,285 tokens of HTML/JS continuation
text, 1696-4096 each (the I1 mix is longer than the ~1K the brief assumed - it matters, see below).

Launch gate at the moment of launch, both times: MemAvailable 61.3 GB (>= 40), 1-min load 24.89 then 23.02 (< 32),
GPU 1 at 1 MiB. GPU 1 held 09:11:00-09:15:45 (4 min 45 s) for the measured run; an earlier 2 min 29 s attempt was
aborted because with fp16 KV the engine's fit put the **LM head and the token embeddings in host RAM**, which would
have made the numbers meaningless - int8 KV + `-fitt 256` keeps all 12.35 GB of weights on the card. Card back to
1 MiB after the kill (checked).

## Full requests - the same 2039 completions at every lane count (prefill included, as served)

| lanes | how | wall for the same work | aggregate tok/s | tok/s per lane | gain vs 1 lane |
|---|---|---|---|---|---|
| 1 | the 8 prompts one at a time | 71.47 s | **28.53** | 28.56 mean (27.94-30.82) | 1.00x |
| 4 | two waves of 4 (1-4 then 5-8) | 29.96 s | **68.06** | 17.11 mean | 2.38x |
| 8 | all 8 at once | 23.14 s | **88.11** | 11.04 mean (10.86-11.09) | **3.09x** |

Per-lane detail (tokens / wall, `finish=length` everywhere but lane 4 which hit EOS at 247): C=1 - 9.02, 8.31, 9.09,
8.50, 9.12, 9.14, 9.16, 9.13 s. C=8 - 23.14 s for seven lanes, 22.74 s for lane 4 (it stopped early, so it reads
10.86 tok/s).

## Decode-only probe - the same measurement with prefill taken out

Short prompt (115 tokens), 256 tokens generated to length, so the wall is steps only:

| lanes | wall | aggregate tok/s | ms per step | gain vs 1 lane |
|---|---|---|---|---|
| 1 | 7.51 s | **34.10** | 29.33 | 1.00x |
| 8 | 11.79 s | **173.75** | 46.04 | **5.10x** |

An 8-row step costs 1.569x a 1-row step. That is the brief's answer to "is 8-lane aggregate >= 4x": **yes, 5.10x**,
and it sits just under the 6.38x ceiling the trellis-dense GEMV proxy in the section below predicted - the gap is the
48 SSM state updates, the 16 attention blocks, the sampler and the graph/step overhead, none of which amortize the
way a weight read does.

## Why the served number is 3.09x and not 5.10x

Subtracting the measured decode time from each wall: C=8 decode is 11.79 s of its 23.14 s, so prefill+overhead is
11.35 s for 26,285 prompt tokens = **2316 tok/s**; C=1 decode is 2039 x 29.33 ms = 59.81 s of its 71.47 s, so
prefill is 11.66 s = **2254 tok/s**. Lanes buy nothing on prefill - a 32K-token batched prefill was already
throughput-saturated at C=1 - so with this mix (26,285 prompt tokens against 2,039 generated, 13:1) roughly half the
wall is work that does not batch, and the served gain lands at 3.09x. The same 8 lanes on decode-heavy work
(long answers, short prompts) run at 5.10x. For a ~1K-prompt / 256-answer mix the expected served gain is between
the two, nearer 4x.

## VRAM and step cost

Peak 22,778 MiB of 24,576 MiB on GPU 1 (sampled every 4 s, GPU util pegged at 100% during the runs) with 8 slots x
8192 positions and int8 KV; 12.35 GB of that is the weights, ~2.1 GB the KV. ms/step: 29.33 (1 lane) -> 46.04 (8
lanes). No host-RAM fallback was in play in the measured run.

## Supporting proxy, measured before the server route was approved (no TRUSS family needed)

`build-dsv41/tk-bench-trellis-dense` on this file's own matrices, us per call over the 9 shape groups: 495.6 at
n=1, 514.5 at n=4, 621.3 at n=8, 921.3 at n=16 -> a kernel-level ceiling of 3.85x / 6.38x / 8.61x at 4 / 8 / 16
lanes; at n=1 the trellis read already runs 417-561 GB/s on this card, which is why it is not 8x. One 12-row call is
1.26-1.46x cheaper than an 8-row plus a 4-row call - evidence for one batched pass over all lanes rather than two
narrower passes.

| group | rate | n=1 us | n=4 us | n=8 us | n=16 us | GB/s @n=1 | 12-row vs 8+4 |
|---|---|---|---|---|---|---|---|
| blk.0.ffn_gate+blk.0.ffn_up | 35 | 142.4 | 153.1 | 188.6 | 264.6 | 548 | 249 vs 348 (1.40x) |
| blk.0.ffn_gate | 35 | 83.9 | 81.6 | 93.6 | 139.0 | 465 | 128 vs 168 (1.32x) |
| blk.0.ffn_down | 35 | 69.5 | 71.2 | 101.4 | 145.2 | 561 | 132 vs 178 (1.35x) |
| blk.0.attn_qkv | 35 | 44.2 | 46.7 | 60.5 | 92.3 | 519 | 85 vs 107 (1.26x) |
| blk.0.attn_gate | 35 | 30.5 | 32.3 | 34.3 | 55.1 | 452 | 54 vs 70 (1.29x) |
| blk.0.ssm_out | 3 | 28.3 | 30.1 | 32.3 | 49.0 | 417 | 51 vs 67 (1.31x) |
| blk.3.attn_q | 3 | 49.3 | 51.2 | 60.5 | 100.9 | 478 | 88 vs 114 (1.30x) |
| blk.3.attn_k+blk.3.attn_v | 35 | 18.8 | 18.7 | 19.0 | 27.2 | 244 | 24 vs 35 (1.46x) |
| blk.3.attn_output | 3 | 28.7 | 29.6 | 31.1 | 48.0 | 411 | 49 vs 66 (1.35x) |
| **sum of the 9 groups** | | **495.6** | **514.5** | **621.3** | **921.3** | | |

## Caveats

- The prompts are re-tokenized by the server from my decoded text, so a lane's `prompt_tokens` can differ by a few
  tokens from the original id count; the server's own counts (26,285 total) are what the timings cover.
- tqserve's `--np` batching is not TRUSS's `TRUSS_SLOTS` batching; this answers "does a dense 27B on one 3090 pay
  for 8 lanes" for an engine that supports the file, not what TRUSS would do. The GEMV row is TRUSS's own kernel and
  is the closer read of what a TRUSS paw-dense family would get.
- Load average was 24.9-26.8 from the renters all morning; the launch gate (MemAvailable >= 40 GB, 1-min load < 32)
  was checked and passed at both launches, and every run was GPU-bound on GPU 1.

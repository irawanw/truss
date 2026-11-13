# I12 results - PAW-27B-X3.1 lanes on ONE 3090 (GPU 1), 11-13 09:0x

**Verdict: BLOCKED in TRUSS** - `general.architecture = paw-dense` has no family in the engine
(`src/model/registry.cc:13-19` throws for it on every local branch), so no server and no bench can open the file,
and there is no 1-lane vs 8-lane tok/s to take. What IS measured below is the one thing that runs today without a
family: the trellis-dense weight matvec on this file's own matrices, 1 vs 4 vs 8 vs 16 rows - which is the part of
decode that decides whether lanes pay on a dense model with no misses.

## Measured: `build-dsv41/tk-bench-trellis-dense ~/ML_projects/paw27b_lanes/data/PAW-27B-X3.1.gguf`

GPU 1 only (`CUDA_VISIBLE_DEVICES=1`), under `~/bin/job-capped 24G`, one run, ~50 s wall, rc=0, GPU 1 back to
1 MiB used afterwards. us per call, best of 5 x 50 graph-timed iterations; GB/s = trellis bytes read at n=1.

| group (the real blk.0 / blk.3 matrices) | rate | n=1 us | n=4 us | n=8 us | n=16 us | GB/s @n=1 | one 12-row call vs 8+4 |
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

### What that says about lanes (kernel-level ceiling, not tok/s)

| lanes (rows in one pass) | us per 9-group step | x cost vs 1 lane | aggregate vs 1 lane |
|---|---|---|---|
| 1 | 495.6 | 1.000x | 1.00x |
| 4 | 514.5 | 1.038x | **3.85x** |
| 8 | 621.3 | 1.254x | **6.38x** |
| 16 | 921.3 | 1.859x | **8.61x** |

- The brief's bar (8 lanes >= 4x the 1-lane rate) is cleared by the weight matvec alone with ~60% margin: 8 rows cost
  only 1.25x a single row, because at n=1 the trellis read already runs 417-561 GB/s on this card, so extra rows ride
  on bytes the memory system is fetching anyway.
- It is not 8x because the kernel is not purely bandwidth-bound at n=1 (a 3090 does ~936 GB/s and these groups read
  417-561 GB/s of trellis bytes), and the `12col` column shows the shape of the remaining win: ONE call with 12 rows
  is 1.26-1.46x cheaper than an 8-row call plus a 4-row call. For the engine that argues for one batched pass over
  all lanes (xslot's `xrows`) rather than two narrower passes - two passes of 4 rows pay the weight read twice.
- NOT measured (no family, so no end-to-end number): tok/s per lane, ms/step of a full 64-block pass, the 48 SSM
  state updates, attention over the 262144 ctx, the sampler, and any server overhead. VRAM is arithmetic, not
  measured: 12.35 GB of weights + KV; the bench itself only loads the 9 groups (~0.6 GB).

## Host note (honest)

`free -g`/`uptime` were checked before the run: MemAvailable 61.6 GiB (>= 40 ok), 1-min load 12.98 at 08:56. By the
time the run actually started (09:00:33) the 1-min load had risen to 26.04 - above the brief's 24 - and the run was
already in flight; it lasted ~50 s on GPU 1 only and left the card at 1 MiB. Any further GPU 1 run must wait for the
load to be under 24 at the moment of launch (it was 26.75 at 09:02).

## Two ways to get the real number (for the planner to pick)

1. **Build the family** (not done, per the brief): `src/model/pawdense/` + one `registry.cc` line. The names are
   qwen4exp's (`src/model/qwen4exp/weights.cc:40-58`) minus indexer/hc/ple/experts, plus `post_attention_norm`, the
   4-section rope and the `mul1-v1` rewrite; the FFN is `blocks::DenseFfn`; the binder already resolves
   `X` -> `X.m3_trellis` (`src/formats/binder.h:28`) and `blocks::Linear` already runs the trellis-dense matvec
   (`src/blocks/linear.h:18`). Then the existing `TRUSS_SLOTS` server on :8120 and `tk-bench-xslot S=1,8` work as-is.
2. **Measure today in the engine that does load this file**: `tqLLM` (`~/ML_projects/paw27b/20261017_pp_x3/tqllm`,
   `src/paw_gguf.cpp`) has a built `build/tqserve` whose `--np N` is exactly lanes ("serve N requests concurrently
   (batched verify)", plus a live `POST /admin/slots {"slots": k}`). `tqserve --model <the gguf> --np 8 --port 8120`
   on GPU 1 with C=1 and C=8 clients would answer the question in one ~8 min GPU hold; it needs ~1K-token text
   prompts, and the lane mix on disk is tokenized (`/home/green-gpu/lanes-e2/w1/in/P1_lane_{1..8}.i32`), so the
   prompts need decoding first. Say the word and I will run it on GPU 1 only.

# I13 — the `dense_hybrid` family loads PAW-27B-X3.1 (TRUSS, GPU 1, job-capped 24G)

Model: `/home/green-gpu/ML_projects/paw27b_lanes/data/PAW-27B-X3.1.gguf` — arch `paw-dense`, 1652 tensors, 64 layers
(16 attention at every 4th layer, 48 Gated DeltaNet), d=5120, H=24, HKV=4, head_dim 256, FFN 17408, vocab 248320.
Build: `build-i13` (private), `ninja -j8` under `~/bin/job-capped 24G`. One process at a time on GPU 1, GPU 1 back to
1 MiB after each run.

## M1 — one lane, greedy 128 tokens, against tqserve: **not met**, first divergence at step 0

| run | prompt | prefill | decode | first id (TRUSS) | first id (tqserve) | my top-2 margin at step 0 |
| --- | --- | --- | --- | --- | --- | --- |
| full | `P1_lane_2` (1696 tokens) | 1451 ms = 1169 tok/s | 128 steps in 3808 ms = 29.75 ms/step = **33.61 tok/s** | 198 | 271 | 1.197 — my top-2 *is* 271, the reference's top-1 |
| short | the first 70 ids of the same prompt | 264 ms = 265 tok/s | 8 steps = 25.75 ms/step = 38.84 tok/s | 72 | 287 | 0.293 |

Reference: tqserve (engine `turbo-tan/tqllm 367611d`), same file, GPU 1,
`./build/tqserve --model …/PAW-27B-X3.1.gguf --host 127.0.0.1 --port 8120 --np 8 --context 65536 -ctk q8_0 -ctv q8_0
-fitt 256 --name paw-27b`, `temperature: 0`, `return_token_ids: true` → 128 ids in 4.77 s = 26.86 tok/s for one lane on
this prompt (tqserve's own KV is q8_0; TRUSS's dense_hybrid KV is fp16). The reference's continuation is
`"\n\n## Lane 3 — \`hp-structures.js\`…"`, TRUSS's is `198 11 417 11 283 198 …` degenerating into repeating pairs.

So this is not a near-tie and not requantization noise: the forward pass is wrong somewhere. The step-0 top-2 being
the reference's top-1 says the logits are in the right neighbourhood, and the 70-token prompt diverges the same way as
the 1696-token one, so the error is in the per-token math rather than in the sequence machinery (chunking, block
lists, state carry).

Checked against the reference engine's own graph (`tqllm/src/qwen35.cpp`, the GGUF branch at ~1184–1215 and the
forward at ~476–550) and matching: which layers are attention (`(l+1) % full_attention_interval == 0`), the norm
order (`attn_norm` before the mixer, `post_attention_norm` before the FFN, `output_norm` before the head, weights
used as-is, not 1+w), `attn_q` = `2*heads*head_dim` split per head into q|gate with the RMSNorm over each head's
first half (`rms_f(qg, 2*hd, …)`), NEOX rope over the first `rope.dimension_count=64` dims with plain 1-D positions
and no mrope (`rope_partial`, `rope.scaling.type` absent → no scaling table), `sigmoid` gate on the attention output,
scale `1/sqrt(256)`, the GDN order (`attn_qkv` → conv → `gdn_step(ssm_alpha, ssm_beta, ssm_a, ssm_dt.bias)` →
`gated_rms(ssm_norm)` → `ssm_out`), and the dense FFN (`swiglu(ffn_gate, ffn_up)` → `ffn_down`).

Different by construction, and the remaining suspects: the two global tables are requantized to the engine's Q8
(the file stores the embedding as Q4_K and the head as Q5_K, and `blocks::Linear` only uploads trellis groups and
Q8_0 — see `docs/reference/model-dense-hybrid.md`), `ssm_alpha`/`ssm_beta` are requantized from F32 to Q8, and the
intermediates are fp16/fp32 where the reference runs bf16 with an i8-rotated GEMM path.

## Loader accounting (one lane, n_ctx 8192, chunk 2048)

`stage 0-63: 0.58 GiB before it, weights 10.00, buffers + state 3.32`, prompt buffers at 2048 rows 0.59 GiB. The two
global tables are not in the 10.00 GiB: they are decoded on the device into Q8 at load (2.8 GiB resident, the file's
Q4_K/Q5_K blocks staged through a temporary device buffer and freed).

## M1b run 1 (10:57) — `ssm_alpha` / `ssm_beta` kept F32: **hypothesis eliminated**

`weights.cc mat()` now passes an F32 2-D tensor through as it stands instead of requantizing it to Q8_0, and
`blocks/gdn.cu` routes any projection that is neither trellis nor Q8_0 to `Linear::lin32_multi` with an exact
fp16→fp32 copy of the activation (`upconvert_f32`, one new kernel). qwen4exp is untouched: all four of its
projections stay trellis/Q8, so it issues the identical `lin_multi` in the identical order.

weights 10.00 → **10.06 GiB** (the 96 F32 matrices uploaded as-is), prefill 1456 ms = 1165 tok/s, decode 3852.6 ms =
30.10 ms/step = **33.22 tok/s**, first id **198 again**, margin **1.1931** (was 1.1973), min margin 0.0274 at step 7.
The continuation still degenerates into repeating pairs. Not the bug; kept, because it is a strict accuracy
improvement at ~0 cost. Log `/tmp/lanes/i13/f32ab_P1_lane_2.log`.

## Teacher forcing over the whole prompt — the decisive evidence (offline, no GPU)

`TRUSS_TF_DUMP` (added to `tools/tk-bench/dense_greedy.cu`) writes TRUSS's argmax at every prompt position;
`TQLLM_DEBUG=tf_dump:FILE` does the same in the reference. Over the same 1696 prompt tokens:

| | agrees with the other | argmax == the actual next prompt token |
| --- | --- | --- |
| tqserve | — | 1508 / 1696 = 88.9% |
| TRUSS | 126 / 1696 = **7.4%** | 122 / 1696 = 7.2% |

First disagreement at **position 0**, and the rate is flat over the prompt: the forward pass is wrong at every
position, so this is not a near-tie, not sequence machinery (chunking / block lists / state carry) and not
requantization noise. Dumps `/tmp/lanes/i13/tf_ref_1696.txt`, `tf_truss_1696.txt`.

## M1b run 2 (11:12) — the two global tables decode correctly: **hypothesis eliminated**

New tool `tools/tk-bench/qk_decode_check.cu` (`tk-qk-check`, links `truss_engine`): `gguf::File` only, no Python and
no whole-file read. It takes the first 4 rows of each table as a synthetic sub-`gguf::Tensor` (exactly what
`globals.cu` builds), runs the engine's `build_q8_table` on GPU 1, reads `q`/`d` back, and compares weight by weight
against a C++ transcription of ggml's own `dequantize_row_q4_K` (`/home/green-gpu/llama-paw/ggml/src/ggml-quants.c:1529`)
and `dequantize_row_q5_K` (`:1731`), including `get_scale_min_k4` and the Q5_K 5th-bit planes.

| table | file type | mean abs err | as % of rms &#124;w&#124; | Q8 scale vs max&#124;w&#124;/127 | cosine(file, decoded) |
| --- | --- | --- | --- | --- | --- |
| `token_embd.weight` | Q4_K | 8.13e-05 | 0.58% | rel 1.81e-04 | **0.9999627** |
| `output.weight` | Q5_K | 6.17e-05 | 0.44% | rel 1.74e-04 | **0.9999856** |

The scale of every 32-weight Q8 group is the group's max &#124;w&#124;/127 to 2e-4 relative, and the vector norms agree to
2e-4, so the nibble / 5th-bit / scale-min indexing is right and the residual is exactly the requantization the
engine adds on top of the file's own 4-/5-bit values. Not the bug. (The tool's ">2% off" counter counts relative
error against near-zero weights; it is not a decode failure.)

## Structural diff against tqLLM, one GDN layer and one attention layer (planner steer 11:01) — all ops match

Reference: `tqllm/src/qwen35.cpp` (decode forward 455–574, GGUF load 1180–1217) + `tqllm/kernels/qwen35.cu`.

GDN — `conv_step_k:63`, `gdn_step_k:80`, `gated_rms_k:130` vs `src/kernels/gdn/gdn_prepare.cu` + `gdn_prefill.cu`:
conv taps contiguous per channel `w[c*K+t]` with an oldest-first `[K-1][C]` state and silu on the conv output; q|k
L2-normed per key head (the reference's extra `1/sqrt(dk)` on q, `gdn_step_k:100`, TRUSS applies to the delta-rule
**output** — `gdn_prefill.cu:58,153` — which is equivalent because the output is linear in q);
`g = softplus(alpha + dt_bias)·ssm_a` with the `x>20` clamp, `decay = exp(g)`, `beta = sigmoid(beta_raw)`; value head
→ key head `hk = h % Hk`, which is the reference's `tiled` order and the GGUF branch does set `c.tiled = true`
(`qwen35.cpp:344`); state `[Hv][dk][dv]`, `delta = (v − Sk)·beta`, `out = S_new·q`, then
`out·rms_norm(core)·ssm_norm·silu(z)`.

Attention — `qwen35.cpp:483–506` vs `src/kernels/dsa/dsa_prepare.cu:72` (`qkv_kernel`) + `dense_hybrid/attn.cu`: q =
the first `head_dim` of each `2·head_dim` pair and the gate the second, RMSNorm over the first half, gate applied to
the attention output before `attn_output`; NEOX rope over pairs `(d, d+32)` of the first 64 dims with angle
`pos·base^(−2p/64)` and no scaling table; k/v written to a `[pos][HKV][D]` fp16 cache at the token's own position;
`1/sqrt(256)`; the causal block list reads `R·n_blocks + tail = pos+1` cells, i.e. plain causal.

Also checked: the FFN is `down(silu(gate·x)·(up·x))` in both (`blocks/ffn_dense.h:25-26`); the reference adds 1 to
norm weights **only** on the safetensors path (`st_f32(…, 1.f)`, `qwen35.cpp:811-837`) — its GGUF `g_f32` has no add,
so the file's norms are already `1+w` and TRUSS using them as-is is right; every dense matrix of this file is an
`m3_trellis`/`m3_suh`/`m3_svh` group and TRUSS applies **both** Hadamard rotations (runtime
`trellis/dense/gemv_window.cu` had_in/out, prompt `reconstruct.cu` per 128×128 tile) with the same H128 the
reference's x3 codec uses (`tqllm/kernels/formats/x3/had128.cuh`) — the GGUF's `rht_block = 1024` is used by neither
engine. And nothing of the 125B's stream layout leaks in: hyper-connections and PLE are their own blocks
(`src/blocks/hc.cu`, `ple.cu`) that `dense_hybrid/model.cu` never constructs, and `blocks/gdn.cu` contains no `hc_`
reference at all.

**Where that leaves M1**: the loader, the two global tables, the codec, the GDN math, the attention math, the norm
convention and the residual wiring all match the reference, yet the pass is wrong at every position. The next thing
worth doing is not another suspect — it is a **per-layer numeric bisection**: dump the hidden state after layer 0
(48 of 64 layers are GDN, and layer 0 is one) from both engines for the same single token and compare, so the first
diverging layer and the first diverging tensor inside it are measured instead of guessed. `dense_hybrid` needs one
dump hook in `StageModel::forward`'s layer loop; the reference has `capture_feature` but it throws on this file's
quant types (`qwen35.cpp:456`), so the reference side needs its own hook in the GGUF/bf16 path.

## M1c (11:25) — the trellis matrices themselves decode correctly: **codec / rate-K hypothesis eliminated**

`tk-qk-check <model> mats` (planner steer 11:14): for three matrices of this file it compares the weights
`trellis_dense::reconstruct` writes — the prompt path's matrix in the original basis, both Hadamards folded in —
against the transform form of the decode path (`gemv_window.cu`: `A = H128(x·suh)`, `y = svh·H128(C)`), with the
matrix decoded by the **independent** bitstream reference `ref::trellis_dequant`
(`src/kernels/reference/ref_trellis.cu`, the mul1 definition of `docs/reference/kernels-reference.md:22`, which
contains no Hadamard and no suh/svh) and the two Hadamards plus both scale vectors applied on the CPU in fp64. One
fixed random `x`, the first 128 output rows (= one output Hadamard block).

| matrix | rate K | in × out | mean &#124;W_hat&#124; → mean &#124;W_orig&#124; | cosine(y_reconstruct, y_transform) | max &#124;diff&#124; |
| --- | --- | --- | --- | --- | --- |
| `blk.0.ssm_out` | 3 | 6144 × 5120 | 0.7408 → 0.01130 | **0.99999962** | 0.092% of max &#124;y&#124; |
| `blk.3.attn_q` | 3 | 5120 × 12288 | 0.7414 → 0.01122 | **0.99999961** | 0.110% |
| `blk.63.ffn_down` | **35** (= K3.5) | 17408 × 5120 | 0.7300 → 0.00923 | **0.99999958** | 0.088% |

The rate code does differ per tensor (K 3 for the mixer matrices, the fractional K 3.5 for `ffn_down`) and the engine
resolves it from the group; the codec, the tile order, the suh/svh scales and both Hadamard sides agree to the fp16
rounding of the folded weights. So the weights of this file are decoded correctly — as are its two global tables
(M1b) — and the remaining gap is in the ops, not the values.

## M1d (11:47) — the per-layer residual profile: the instrument works; the first reading of it was wrong (corrected below)

No per-layer dump exists in the reference (`TQLLM_DEBUG` has `tf_dump`, `memlog`, `stageprof`, `fakeq_k/v`, `x3v`,
`full_head`, nothing that prints a hidden state), and `capture_feature` throws on this file's weight types, so the
bisection starts on our side: `tk-bench-dense` grew an optional 8th argument, a file, and reads the residual through
the engine's existing `LayerHook` (`engine/model.h:57`, called after every layer with `g.sync()` before it — and note
that installing a hook makes the loop materialize the FFN add early via `if (hook || l+1 == le_)`, which is
behaviour-preserving, so the dump is trustworthy). Per layer and per row it writes the stream norm and the norm of
the change since the previous layer, i.e. what that layer contributed.

`/tmp/lanes/i13/ld_P1.txt`, the 1696-token prompt in one pass, row 0 = the first token, row 1 = the last:

| layer | row 0 stream &#124;added&#124; | row 1 stream &#124;added&#124; |
| --- | --- | --- |
| 0 (GDN) | **32.65** &#124;—&#124; | **7.90** &#124;—&#124; |
| 1 | 51.18 28.44 | 24.05 19.98 |
| 3 (ATT) | 86.37 32.56 | — |
| 14/15 | 107.72 8.62 | 107.94 11.55 |
| 23 | 73.21 15.44 | — |
| 31 | 53.30 13.76 | — |
| 39 | 40.48 9.55 | 77.82 8.64 |
| 47 | 49.49 29.78 | 63.92 20.37 |
| 55 | 147.78 83.34 | 116.32 33.61 |
| 62 | 238.80 109.88 | 213.10 126.69 |
| 63 (ATT, the hook also carries the last FFN) | 558.47 505.31 | 627.96 533.18 |

Two things looked wrong in shape at first reading; both readings were wrong, and the correction is at the end of this
section — the numbers below stand, the interpretation does not:

1. **Layer 0 starts at 32.65 (row 0) / 7.90 (row 1) from a stream of about 1** (`tk-qk-check` measured the file's
   `token_embd` rows at norm ≈ 1.0 each: rms &#124;w&#124; 0.0141 over 5120 values). This was read as a mis-scaled
   mixer; see the correction — the comparison was against the wrong scale.
2. The stream then **shrinks** through the middle (108 → 40 on row 0) and blows up again in the last 8 layers to
   558/628, the last layer alone adding 2.4× the stream. This was read as abnormal; whether it is, cannot be decided
   without a profile from a model this engine is known to get right.

**Correction, same run window: the "30× too large" reading above is wrong and the next window should not chase it.**
The expectation it was measured against was wrong in two ways. A row entering a mixer is RMSNormed, so its norm is
&#124;row&#124; ≈ sqrt(5120) ≈ 71.6, not the embedding row's ≈ 1.0; and the mixer writes `ssm_out(core)` with `core` in
ℝ^6144, so the contribution scales with sqrt(6144) too. From `tk-qk-check`'s own numbers for `blk.0.ssm_out`
(x uniform(−1,1) over 6144 → ‖x‖ 45.3, max ‖y‖ 1.94 over 128 rows ⇒ gain ‖Wx‖/‖x‖ = 0.19, 0.32 per unit-rms input),
a core of 6144 values at per-element rms r predicts

| core rms r | predicted ‖ssm_out·core‖ |
| --- | --- |
| 0.5 | 12.7 |
| 0.8 | 20.3 |
| 1.0 | 25.3 |
| 1.25 | 31.7 |

and layer 0 leaves 32.65 — inside what the layer's own verified weights imply. So layer 0 is **not** shown to be
wrong, and neither is the shrink-then-rise shape on its own: without a profile from a model this engine gets right,
a mid-network dip from 108 to 40 and a rise to 558 by layer 63 are unjudgementable, not evidence.

What the run does establish: the hook is in place, costs nothing when the argument is absent, does not change the
result (first id 198 and margin 1.1931 unchanged), and gives ‖stream‖ and ‖layer contribution‖ per layer for the
first and last row of any pass of any family the engine runs. That is the instrument the bisection needs; the
missing half is a profile to compare against. The cheapest legitimate one is **a model this engine is known to get
right** — qwen4exp through the same hook, same kernels, same norms — which needs that file on a free GPU; the other
is a dump hook in tqllm's GGUF path. Both are one run; neither was possible in this window (GPUs 0/2/3 busy, and the
reference's `capture_feature` throws on this file's weight types).

## M1e — the rotation question closed from source; the per-layer bisection instrumented on both sides

**The activation-rotation question (planner hint): answered, they match.** In the reference tree the weight formats
declare which basis their matrices were coded in — `enum class Basis { Plain, Tq3Rot32, Tq4Rot128 }`
(`src/formats/weight_format.hpp:18`) — and `X3Format::basis()` returns **`Basis::Plain`**
(`src/formats/x3.cpp:109`). `quantized` is set only by `Tq3Rot32` (`src/qwen35.cpp:856`) or a `GGML_TQ3_4S` tensor
(`:932`), so for this file `quantized == false`: `prep()` (`:727`) is a no-op, `norm_prep()` is the plain RMSNorm,
the residual uses `residual()` not `add_sumsq()`, and the **bf16 activation goes to the x3 codec unrotated** — the
codec applies `suh·H128` / `svh·H128` itself. TRUSS feeds its trellis path an unrotated Q8_1 activation and applies
both rotations inside the kernel, which M1c showed is the same function. So there is no missing rotation, and the
`rht_block = 1024` metadata is unused by both engines.

**Why the bisection needed a new reference build.** `step()` — the single-token decode — refuses this file
(`src/qwen35.cpp:455`: unless the probe matrix is TQ3_4S or BF16 it routes to `verify(&id, 1, pos, &next)`), so the
existing `capture` argument in `step()`'s body is unreachable for paw-dense; the per-layer residual lives in
`verify()`'s layer loop. The main checkout has also moved on (now `c3b611f`) and **cannot be built on this box**:
three test targets set `CUDA_STANDARD 20` and this machine's CMake/nvcc refuse it
(`requires the language dialect "CUDA20"`). So the hook went into a worktree of the commit that produced the
ground-truth ids:

```
git -C /home/green-gpu/tqllm worktree add /home/green-gpu/ML_projects/paw27b_lanes/tqllm-367611d 367611d
cmake -S . -B build -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.6/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=86
```

The default `/usr/bin/nvcc` is a 59-byte stub whose toolkit has no `cuda_fp8.h`, hence the explicit compiler. The
worktree carries an **uncommitted local diff** (mine, revert with `git -C … checkout -- .` and
`git -C /home/green-gpu/tqllm worktree remove …`): `CUDA_STANDARD 20 → 17` on the three test targets, and a
`TQLLM_LAYER_DUMP=FILE` hook in `verify()` — a `layer_dump(l)` lambda that copies the last row of the residual `X`
to the host as float32 text, called at the **input of every layer** and once after the loop (the stream the head
reads). Off unless the variable is set; it syncs per layer, so it is a debug path only.

**Our side:** `LayerDump` in `tk-bench-dense` now also writes the full last row per layer to `<file>.rows` and is
installed on the decode steps as well as the prompt pass. `tools/lanes/cmp_layers.py` aligns the two dumps (TRUSS
reports the residual **after** layer *l*, tqLLM **before** layer *l+1*, and both carry one extra line for the head
input), prints cosine and rel-L2 per layer for a chosen pass, and names the first layer under a cosine gate.

Dump taken: 16 tokens + 4 decode steps, `/tmp/lanes/i13/ld_short.txt{,.rows}` and
`/tmp/lanes/i13/truss_16.ids` (first id 220, margin 0.4068; the hook's per-layer syncs take decode to 96.6 ms/step,
which is expected and does not change the result). **Remaining:** finish the `tqserve` build, run the same 16 ids and
4 steps there with `TQLLM_LAYER_DUMP`, and run `cmp_layers.py` — the first layer under cosine 0.999 is the bug, and
the mixer-vs-FFN split of that layer is the next line of the same script.

## M1f — the curve: layer 0 diverges, and the embedding is not the cause

Same prompt through both engines (`/tmp/lanes/quality/P1/lane_2.txt`, which tqLLM tokenizes to **exactly the 1696 ids**
in `/tmp/lanes/w1/in/P1_lane_2.i32`, so the two sequences are identical by construction), last row (position 1695):

| pair | cosine | rel-L2 |
|---|---|---|
| TRUSS after layer 0 vs tqLLM row 1 (input of layer 1) | **0.4541** | 89.3% |
| layer 1 | 0.8761 | 65.6% |
| layers 2-6 | 0.83 - 0.95 | 92 - 135% |
| layers 60-63 | 0.44 - 0.58 | 89 - 123% |
| head input (TRUSS after layer 63 = tqLLM row 64) | 0.5809 | 122.7% |

The first pair is already under the gate, so the divergence is in **layer 0** (a Gated DeltaNet layer), not something
accumulated over the network; everything downstream is that error propagating.

**Is it the embedding?** No. `tk-qk-check <model> row token_embd.weight 71093` builds the engine's Q8 table over a
one-row view of the tensor (legal because the Q4_K super-blocks are row-aligned: 5120 % 256 == 0) and writes the row
the engine's `q8_rows` gather would produce for the last prompt token id. Against tqLLM's row 0 — which *is* its
layer-0 input, the embedding — that row gives **cosine 0.9999809, rel-L2 0.62%**, norms 1.12501 vs 1.12537. 0.62% is
the Q8 requantization cost documented in `src/model/dense_hybrid/globals.cuh`, not a bug. So the gather, the Q4_K
decode and the row indexing are right, and **layer 0's mixer is where the two engines part**.

**Splitting mixer from FFN inside layer 0** needs two more dump points in the reference (its `M` after the mixer
residual and `X` after the FFN residual) and a matching TRUSS-side split; the single-token case, which isolates the
GDN recurrence from the chunked prefill scan, needs CUDA-graph capture off in the reference server: the hook's D2H
copy is illegal inside a captured graph (`generation failed: operation not permitted when stream is capturing`) and
that is why the 1696-token prefill dumped fine (prefill is not captured) while a 1-token request produced nothing.
`--graph-cache 0` is the switch being tried.

## M1g — the root cause: the gated norm applied the bare sigmoid (planner steer 11:57)

The stage dump (both engines, layer 0, the same 1696-token prefill, the last row) localised the divergence to one
kernel. Before the fix:

| stage | cosine | reading |
|---|---|---|
| qkv projection | 0.999990 | in-norm, the fused projection and the `q \| k \| v` split order agree |
| gate `z` | 0.999964 | agrees |
| conv `q` / conv `k` | 0.8895 / 0.5339 | dump-point mismatch, see below |
| conv `v` | 0.999996 | the conv's tap order and its SiLU are right |
| delta-rule core | 0.999994 | agrees |
| **gated RMSNorm** | **-0.9477** | same core and same `z` in, near-opposite vector out |
| **mixer output** | **-0.9798** | and 3.15x too small (norm 4.60 against 14.51) |

Per value head the outputs still matched their own index (no permutation), but the elementwise ratio
`reference / TRUSS` at that stage is the gate value itself - cosine 0.9146 against `z` over 6141 channels, samples
-3.7482 against -3.7662, -0.9946 against -0.9895, -2.8235 against -2.7697 - which is what `silu(z) / sigmoid(z)` is.
`gdn_prepare.cu:85` multiplied by `sigmoid(z)`; the conv two functions earlier in the same file uses silu correctly,
and the reference's `gated_rms` is `w * norm * silu(z)`. The weight binding was not involved: both engines read
`ssm_norm.weight` as stored and index it per channel within a head, which would have made the ratio a function of
the weight, not of `z`.

The gate is a property of the family, so `gdn::Dims` and `blocks::GdnDims` carry `silu_gate` (default: the previous
behaviour, so qwen4exp's numbers are untouched - that lane should check its own reference), and `dense_hybrid` sets
it. After the fix the same table reads 0.999988 at the gated norm and 0.999778 at the mixer output, and the
per-layer curve on the same prompt runs 0.999686, 0.999188, then drifts smoothly to 0.971354 at layer 63 and at the
head input - no structural break left, just accumulated numerical difference (rel-L2 3.4% to 23.9% over 64 layers).
The two conv rows are a mismatch of dump points, not of math: TRUSS hands the recurrence l2-normalised `q` and `k`,
the reference's dump point is the raw conv row, and after normalising the reference's slices per head the `q` slice
scores 0.969 against 0.082 for the other slice and `k` 0.874 against 0.100 - the layout is `q \| k \| v` as assumed,
and the core agreeing to 6e-6 proves the conv.

## M1 — met under the near-tie clause, not as an exact match

Three prompts, 128 greedy tokens each, against the reference engine at 367611d on GPU 1, same tokenizer, same ids.

| prompt | prompt tokens | tokens matched | step | TRUSS top-1 | TRUSS runner-up | margin | reference token |
|---|---|---|---|---|---|---|---|
| P1 lane 2 | 1696 | 1 | 1 | 71093 | **550** | 0.1412 | 550 |
| P1 lane 4 | 2837 | 37 | 37 | 1363 | **264** | 0.1692 | 264 |
| P1 lane 8 | 3490 | 12 | 12 | 248046 | **198** | 0.2364 | 198 |

Every first divergence is a near-tie in which the reference's token is our runner-up, against typical margins of 2
to 16 in the same runs; before the fix all three diverged at step 0. What is left is the residual numerical gap
(head-input cosine 0.971), not a wrong op: layers 0 and 1, both GDN, now agree to 0.9997 and 0.9992.

## M2 — eight slots buy nothing through the server; the engine itself reaches 5.78x

TRUSS server (`python3 -m server.app`), PAW-27B-X3.1 on GPU 1, `TRUSS_SLOTS=8`, `--n-ctx 40960` (8 slots x 5120
positions), `--chunk 4096`, greedy, `max_tokens 256`, peak 18902 MiB. Client: `tools/lanes/m2_probe.py`, one shape
per run.

| shape | 1 lane | 8 lanes | gain |
|---|---|---|---|
| decode-only (139 tokens in, 256 out) | 8.05 s, 31.80 tok/s | 64.26 s, 31.87 tok/s | **1.00x** |
| the I1 mix (8 lane prompts, 28503 prompt tokens) | 79.82 s, 22.60 tok/s | 79.57 s, 22.67 tok/s | **1.00x** |

`TRUSS_XSLOT=1 TRUSS_XSLOT_MIXER=1` changes nothing served (8.19 s / 31.27 and 65.36 s / 31.34; mix 79.81 s / 22.60)
because the server never asks for a cross-slot pass: `server/generate.py:233` steps one slot per engine call under
the engine lock, so eight concurrent requests cost 8.0x the wall of one with zero throughput gain. For context only,
I12 measured 34.10 / 173.75 tok/s decode and 28.5 / 88.1 served on the engine it used.

The engine, measured directly with `tk-bench-xslot` (8 lane prompts x 1024 ids, 64 steps, one load, `TRUSS_XSLOT_MIXER=0`):

| arm | pass ms | aggregate tok/s | vs running the slots one at a time |
|---|---|---|---|
| S=1 | 30.320 | 33.0 | 1.003x (solo 30.414 ms) |
| S=8 | 42.982 | **186.1** | **5.780x** (solo group 248.421 ms) |

and the tool's own correctness gate reports `S=8 gate rows=512 mismatches=0 OK (every row = that slot alone)`: every
batched row equals that slot run alone, over 64 steps for all eight slots. That is 91% of the 6.38x ceiling I12's
kernel table predicted. So the 1.00x is a server gap, not a `dense_hybrid` gap; what this family still lacks is the
batched cross-slot mixer, which `src/model/dense_hybrid/attn.cu:76` refuses by name (`TRUSS_XSLOT_MIXER=1` throws),
while `src/blocks/gdn.h:70` already carries the device tables the mixer side needs. The bench itself needed a fix:
`tools/tk-bench/xslot.cu:316` printed the expert ring of a family that has no expert store and segfaulted before its
first arm. Design for the server side: `docs/lanes/i13-notes.md`.

## M1 — re-gated against llama-paw: exact

llama-paw at 873c8b4 (`build/bin/llama-server`, `-ngl 99 -np 1 -c 4096 -fa on --temp 0 --no-warmup --reasoning off`),
the same three prompts, 128 greedy tokens: **128/128 exact** on the 1696-token and the 2837-token prompt (byte-identical
continuations, 516 and 532 chars), and on the 3490-token prompt the reference stops after thirteen tokens of which ours
match all thirteen - the last being 248046, the end-of-turn token it stopped on. Our own argmax margins in those runs
dip to 0.0419 (lane 2, step 122), 0.0198 (lane 4, step 24) and 0.0086 (lane 8, step 92), so the ties are real and the
argmax still lands on the same token. That build redacts token ids from `/v1/completions`, `/completion` and `/tokenize`
(all return empty arrays), so the reference ids are its generated text re-tokenized with the model's `tokenizer.json`,
and our ids were decoded with the same file: both sides go through one codec. Before the gate's fix all three prompts
diverged at step 0, and the divergences measured against the earlier engine were that engine's, not ours.







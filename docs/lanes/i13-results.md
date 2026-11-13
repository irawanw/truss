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

## M2 — not started, blocked on M1 correctness.

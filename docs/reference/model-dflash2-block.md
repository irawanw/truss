# dflash2, non-causal block (`BlockDrafter`) — the DFlash2 block-diffusion drafter (Qwen3.8-27B-DFlash2)

`general.architecture = "dflash"` → `src/model/dflash2/block_drafter.*`, for `dense_hybrid` and `muse_glimmer`. The causal 8-row drafter of qwen4exp is
[model-dflash2.md](model-dflash2.md); both share config, weights and kernels.
This page is the file's measured catalog: the tensor list, the hparams, and how the reference graph uses each tensor.
Read from `/home/green-gpu/models/drafters/Qwen3.8-27B-DFlash2-TQ3.gguf` (copy of
`/mnt/hdd/ml/tqllm/models/drafters/Qwen3.8-27B-DFlash2-TQ3.gguf`, `cmp` identical) with
`tk-pack-inspect <file> list` and `tk-pack-inspect <file> meta`, both under `~/bin/job-capped 4G`. No tqLLM code was
run; its source was read only for the container layout of type 301.

Reference: `~/llama-paw-qwen4exp` **61159404b** ("paw: port DFlash2 (conv + top-k selector) from llama.cpp PR
#27342"): `src/models/dflash.cpp:153` (`build_dflash2_conv`), `:223` (`build_dflash2_selector`),
`common/speculative.cpp:1177` (the CPU-side lattice walk), `src/llama-arch.cpp:623` (tensor names). A stock
`Q4_K_M` checkpoint of the same drafter exists at `/mnt/hdd/ml/tqllm/models/drafters/df2_stock_q4km.gguf`
(81 tensors: 32 F32 / 45 Q4_K / 4 Q6_K, same hparams); llama-paw cannot read the TQ3 file at all (type 301 is
outside ggml's numbering), so that stock file is the reference-runnable twin — its weights differ by quantization,
which the acceptance-count comparison in step 2 has to keep in mind.

## File

| | |
|---|---|
| tensors | 81 |
| bytes | 774,538,240 = 0.721 GiB = 0.7745 GB |
| types | **TQ3** 47 tensors (701,952,000 B, 90.6%), **Q4_K** 2 (71,516,160 B, 9.2%), **F32** 32 (1,070,080 B, 0.14%) |
| shards | 1 |
| per-block bytes | 130,253,824 = 124.2 MiB, identical for all 5 blocks |
| top-level bytes | 123,269,120 = 117.6 MiB |

TQ3 is tqLLM's own id **301**: 128 elements per block, 50 bytes per block (an fp16 scale + 48 B of 3-bit planes;
`tqllm/src/gguf.hpp:31`, `tqllm/src/gguf.cpp:109`). TQ4 is 300, 128/66 B. `src/formats/gguf.cc` now sizes those two
ids so the catalog can be read; no TRUSS kernel decodes TQ3 yet, and no existing type's behaviour changed.

## hparams (all from the file)

| key (`dflash.` prefix) | value | used for |
| --- | --- | --- |
| `block_count` | 5 | drafter layers |
| `embedding_length` | 5120 | `d_model` / residual width |
| `feed_forward_length` | 17408 | `ffn_gate`/`ffn_up`/`ffn_down` |
| `attention.head_count` / `head_count_kv` | 32 / 8 | GQA (4 query heads per KV head) |
| `attention.key_length` = `value_length` | 128 | head dim; `n_rot` = 128 (`rope.dimension_count` absent, so llama.cpp defaults it to head_dim; `rope.dimension_sections = [64,0,0,0]` is mrope metadata and is ignored for this arch) |
| `attention.layer_norm_rms_epsilon` | 1e-6 | every RMSNorm |
| `attention.causal` | **false** | the noise block attends bidirectionally (DFlash block diffusion) |
| `attention.sliding_window` / `sliding_window_pattern` | 2048 / `[true × 5]` | every layer is SWA — the drafter's KV cache is per-layer 2048 positions, not 262144 |
| `context_length` | 262144 | reported only; the run's window is the caller's |
| `rope.freq_base` | 1e7 | NEOX rope (stock reference) |
| `block_size` | **8** | noise block: `[last id, mask × 7]` → at most 7 drafts per step |
| `conv_kernel_size` | **2** | the per-channel conv taps each side mixes |
| `conv_group_size` | **16** | activation groups: `n_groups = 5120 / 16 = 320` |
| `selector_rank` | **256** | selector gate width |
| `selector_top_k` | **16** | 16 candidate ids per position + 16×16 transition scores |
| `target_layers` | `[6, 20, 34, 48, 62]` | target hidden states fused by `fc` (5 × 5120 = 25600 in) |

The stock twin also carries `rope.dimension_sections = [64, 0, 0, 0]`, but llama.cpp reads
`rope.dimension_count` for `n_rot`, not the section array; with that key absent `n_rot` is the head dim, **128**.
The TQ3 file omits both keys, so the same 128 applies.

## code

`src/model/dflash2/`: `config.h`, `config.cc` (hparams), `weights.h`, `weights.cc` (bindings; K-quants become
`Q8HostTensor`), `kernels.h`, `kernels.cu` (q/k norm + NEOX rope, conv pair), `block_drafter.h`,
`block_drafter.cu` (encoder, K/V injection, decoder block, selector lattice, state/checkpoints). The target side is
`src/model/dense_hybrid/model.cu` (`StageModel` implements `dflash2::Target`).

## tensors (ggml order, `[in, out]`)

There is **no** `token_embd` and **no** `output`: the drafter shares the target model's embedding gather and lm head
(`src/models/dflash.cpp:500`, `:558`) and is always run with the target's context. 6 top-level tensors + 15 per
block × 5 = 81.

| tensor | type | shape | role |
| --- | --- | --- | --- |
| `fc.weight` | TQ3 | `[25600, 5120]` | encoder: 5 target features (5 × 5120) → one 5120 feature row |
| `enc.output_norm.weight` | F32 | `[5120]` | encoder RMSNorm after `fc`; its output is injected as K/V into all 5 layers |
| `output_norm.weight` | F32 | `[5120]` | decoder final RMSNorm before the target's head |
| `selector_hidden.weight` | TQ3 | `[5120, 256]` | selector gate `rank = hidden @ t_embd` |
| `selector_predecessor.weight` | Q4_K | `[256, 248320]` | `get_rows` by candidate id: predecessor embedding (rank) |
| `selector_successor.weight` | Q4_K | `[256, 248320]` | `get_rows` by candidate id: successor embedding (rank) |

Per block `blk.{0..4}.` — attention: `attn_norm [5120] F32`; `attn_q [5120,4096] TQ3`; `attn_k [5120,1024] TQ3`;
`attn_v [5120,1024] TQ3`; `attn_output [4096,5120] TQ3`; `attn_q_norm [128] F32`; `attn_k_norm [128] F32`;
`attn_conv_base [5120,2,2] F32`; `attn_conv_proj [5120,1280] TQ3`. FFN: `ffn_norm [5120] F32`;
`ffn_gate [5120,17408] TQ3`; `ffn_up [5120,17408] TQ3`; `ffn_down [17408,5120] TQ3`; `ffn_conv_base [5120,2,2] F32`;
`ffn_conv_proj [5120,1280] TQ3`.

`attn_conv_proj`'s 1280 outputs are `n_groups(320) × kernel(2) × side(2)`; `*_conv_base` is `[5120][2][2]`, the
per-channel part of the same coefficient. Shape order is why the reference views it as
`[group_size, n_groups, kernel, 1]`.

## the reference graph (what step 2 implements)

Per `src/models/dflash.cpp:430-580`:

1. **Encoder** (`graph<true>`): `h = rmsnorm_enc(fc(concat(target_hidden[l] for l in target_layers)))`, emitted as
   `h_nextn` and also injected per layer: `K = wk(h)`, `V = wv(h)`, `K = rmsnorm_k(K)`, rope on K, then copied into
   every layer's KV cache at the prompt positions. This is how the drafter sees the prompt without re-running it.
2. **Decoder** (`graph<false>`, token batch): ids `[last, mask × (block_size-1)]` → **the target's** embedding rows.
   Per layer, residual `x`:
   - `n = rmsnorm(attn_norm, x)`;
   - `d = attn_conv_proj(n)` → `n = conv(n, d, attn_conv_base, side 0)` (kernel-2 channelwise mixing, tap 0 is the
     row itself, tap 1 the previous row; zero-padded at the block start);
   - `q,k,v` projections; per-head `q_norm`/`k_norm`; NEOX rope; **non-causal** attention over the injected prompt
     K/V plus the noise block; `attn_output`;
   - `x = conv(attn_output, d, attn_conv_base, side 1) + x`;
   - `n = rmsnorm(ffn_norm, x)`; the same conv pair around the SwiGLU FFN (`ffn_conv_base`, side 0 before, side 1
     after); `x += ffn_out`.
3. `logits = target_head(rmsnorm(output_norm, x))`.
4. **Selector** (`build_dflash2_selector`, only when `selector_top_k > 0`): `top_k(logits)` gives candidate ids;
   `unary` = their logits; `gate = selector_hidden(t_embd)`. For each block position, scores are
   `successor[cands] · (predecessor[pred] * gate)` + unary, i.e. a `[top_k × top_k]` transition matrix from the
   predecessor slot. The packed row is `[candidate ids (top_k), transition scores (top_k²), zeros to 5120]`.
5. **CPU walk** (`common/speculative.cpp:1177`): position 1 starts from the anchor token id; at each step take
   `argmax(scores[predecessor, :])`, emit `candidate[predecessor]`, and carry the index. If `p_min > 0`, stop when
   the softmax mass at the argmax falls below it. The block is `[id_last, mask × (block_size-1)]`, so one step drafts
   at most `block_size - 1 = 7` tokens; DFlash v1 checkpoints have no selector and take the sampling path instead.

## open for step 2

- No TQ3 kernel or host decode exists in TRUSS. The 47 TQ3 matrices need a decode (fp16 scale + 3-bit planes,
  128/50 B); everything else is F32 or Q4_K, which `globals.cu`/`qk_to_q8` already handle for the dense family.
- The drafter needs the target's embedding table, lm head and 5 target hidden taps; those are per-layer streams of
  `dense_hybrid` (layers 6/20/34/48/62), not globals.
- The TQ3 file lacks the rope section keys; `n_rot` is the head dim **128** (`rope.dimension_sections` is not `n_rot`).
- Reference draft tokens: llama-paw can run only the `Q4_K_M` stock twin, not this TQ3 file.

## Second target: Muse Glimmer 1.5 (2026-12-20)

`Muse-Glimmer-1.5-30B-assistant`, packed by `tools/tk-pack/muse_dflash2.py`: d 6656, FFN 19,968, block 16, rope base 5e5,
`target_layers` [2, 14, 26, 38, 50], mask id 201818. What changed in the shared code:

- `dflash.vocab_size` sizes the vocabulary; without it the length of `tokenizer.ggml.tokens` does, as before.
- The selector tables may be Q8_0 (any rank divisible by 32) or Q4_K (rank 256); any other type throws at load.
- The taps hold one pass, `[n_tap][max(prompt chunk, verify window)][d_model]`, not the whole context.

Known limit: the top-K merge and the chain walk run on the host.

## Draft round on the GPU

- **Attention** is `attn::gated_gqa_attention` with `GatedGqaShape::block` (no gate): the block's own K/V are written to
  cache rows `pos .. pos + B - 1` first, which the next commit overwrites.
- **Cache**: every layer is a 2,048 window, so a slot's K/V is a ring of window + block rows (or the context + block, when
  that is smaller), and a checkpoint copies only the ring.
- **Loading**: `open_pack` (weights.h) binds a drafter file and checks vocabulary, width and target layers.
- **Tests**: `gated_gqa_test`, cases `block` and `block8`.
- **Products**: Q/K/V in one launch; the context's K/V of all layers in launches of up to `dense::MULTI_MAX` matrices.
- **Head** and top-K run on rows `1 .. B - 1` only (row 0 is the anchor). `topk_kernel` keeps each 4,096-id chunk's best
  `selector_top_k` logits; `selector()` merges them on the host and walks the chain.
- **Confidence**: `draft_confidence()` gives each draft's softmax share among its position's candidates. A family that
  states `Family::round_cost(rows)` gets each round's width from it (`varlen_pick`, pipeline_slots.cu). Muse states it;
  without it every draft is verified. `TRUSS_DSPARK_VARLEN=0/1` overrides.
- **Window**: up to `Family::max_spec_rows()` rows (Muse 16, others 8): up to 15 drafts (`DRAFTS_MAX`).
- Greedy tokens must equal the plain run's: `~/muse_glimmer_15/scripts/df_bench.sh` prints `same` / `DIFFERENT`.
- Tried and dropped: Basalt's candidate tree. Replayed on real scores at our round cost it gave -2% to +4%.

## Third target: NemoChonk Nano (2026-12-20)

Optional keys, written by `muse_dflash2.py` when the checkpoint mixes layer types: `dflash.global_layers` and
`dflash.global_window` (those layers' window; the others use `attention.sliding_window`), `dflash.no_rope_layers`. Every
layer has its own cache length. 24 query heads on 8 KV heads do not fit `gated_gqa` (H / HKV must divide 128), so this
drafter runs `wide_block_attention` (kernels.h). Any `conv_kernel_size` is accepted.

# Model family muse_glimmer (Meta Muse Glimmer 1.5 30B, text): src/model/muse_glimmer/

Added 2026-12-20 as a composition of blocks: no edits to engine/, runtime/, api/ or server/. Dense trellis matrices
(mul1 codes, the same bytes as an EXL3 pack), Q8_0 embedding and head. Drafter: DFlash2 (`model/dflash2`,
model-dflash2-block.md). Not implemented: image input, cross-slot passes, graph decode.

## Numbers

52 layers; d_model 6656; SwiGLU 19,968; 32 query / 2 KV heads of dim 128 (16 queries per KV head); vocab 202,048, untied
head. Layers repeat [window, window, window, full]: a window layer sees 2,048 cells (itself included) and uses NEOX rope
base 5e5; a full layer has no position encoding.

    h   = rms_norm(embed)                                   no weight, eps 1e-5
    h  += post(attn(norm(h)));  h += post(ffn(norm(h)))     norm eps 1e-5, post eps 1e-8
    attn: q, k = rms_norm per head (no weight); scores q k^T * 3.87 / sqrt(128); o( sigmoid(gate(x)) * softmax(..) v )
    logits = 20 tanh(head(norm(h)) * 0.19611613 / 20)

The checkpoint's four layer norms are centred (1 + w); the final norm is not.

## Files

| file | content |
|---|---|
| `config.h/.cc` | `Config::from_gguf`: the `muse-glimmer.*` keys, the per-layer window pattern |
| `weights.h/.cc` | binding through `formats::Binder` (every tensor used once, shapes checked); embedding and head must be Q8_0 |
| `model.h/.cu` | `Family`, `StageModel`; the residual add is fused into the next norm unless a layer hook is set or the drafter taps the layer. `dflash2::Target`: `embed_ids` = plain embedding rows (no embedding norm), `head_raw` = plain head products (no logit scale, no softcap), in groups of `GEMV_ROWS_A16` |
| `tools/tk-pack/muse_glimmer.py` | EXL3 pack + BF16 checkpoint -> one GGUF. Folds the norms' + 1, writes ones for the embedding norm, keeps the trellis bytes |
| `tools/tk-pack/muse_dflash2.py` | the `-assistant` checkpoint (BF16) -> the drafter's GGUF: matrices and selector tables Q8_0, norms and base kernels F32, `target_layers` = checkpoint ids + 1 |

## Blocks and kernels it added (reusable)

- `blocks/attn_gated_gqa.*` `AttnGatedGqa`. A full layer's K/V is positional. A window layer keeps a ring of
  window + max(largest chunk, verify window) rows, so a verify window never overwrites a cell the accepted position still
  sees. A rewind further back would read overwritten cells, therefore the ring is part of the slot checkpoint.
- `kernels/attn/gated_gqa.*` prepare (norm, rope, cache write at pos % cap) and attention (chunk and combine
  kernels). Invariant: pos0 + T <= cap (nothing wraps), or, windowed only, cap >= window + T - 1; checked on every call. D is fixed at 128; H / HKV must divide 64.
- `kernels/head/softcap.*` the scaled tanh on the logits, in place.

## Tests

`gated_gqa_test`: fp64 reference, a ring that wraps twice, a window on a cache that never wraps and a full layer, T 1 to 512; gate rel <= 3e-3 (worst 9.1e-4).
Model parity: `tk-parity-kl` against log probs of the same pack run by exllamav3 (12-20, EXL3 3.5 bpw, WikiText-2
32 x 1,024: top-1 99.52%). Set `TRUSS_PREFILL_ROWS` to the window; exllamav3's padded vocabulary tail is skipped.
Drafter: `tk-bench-dense ... - - - <drafter.gguf> <drafts 1..15>` must print the same `IDS` as without one.

## Int8 prefill

On by default for passes of 256 rows or more; `TRUSS_PREFILL_INT8=0` runs fp16. KL against BF16 on WikiText-2 test
(32 x 1,024), 3090 at 275 W:

| pack | int8 KL | fp16 KL |
|---|---|---|
| 4.0 bpw | 0.0134 | 0.0105 |
| 3.5 bpw | 0.0237 | 0.0208 |
| 3.0 bpw | 0.0450 | |
| 2.5 bpw | 0.0849 | |

A warm 2,048-row chunk of the 4.0 pack reads at 1,710 tok/s in int8 and 1,363 in fp16.

## Serving

`scripts/muse_serve_8116.sh` (env `PACK`, `GPU`, `N_CTX`, `LIB`, `PORT`) serves a pack with its drafter: 256K context in
22.4 of 24 GB with the 4.0 pack. `server/muse.py` (`MuseChat`, `MuseStream`) renders the checkpoint's `chat_template.jinja`
and parses reasoning and tool calls (runtime-api-server.md, "Chat dialects"). Put `chat_template.jinja` beside the
tokenizer: the GGUF carries none. Host test: `tests/server/muse_chat_test.py <tokenizer dir>`.

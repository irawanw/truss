# Model family nemochonk (Mistral NemoChonk Nano 95B A7B, text): src/model/nemochonk/

A composition of blocks on one GPU with the routed experts partly in VRAM and the rest in host RAM. Not implemented:
image input, a layer split with a DFlash2 drafter.

## Numbers

40 blocks: 32 gated-delta-product mixers, 8 attention mixers; FFN: 4 dense, 28 MoE, 8 blocks without. d_model 3072,
vocab 262,144, untied head. The order is the GGUF key `layer_pattern`, e.g. `M-M-M*EMEM..`: a mixer (`M`, `*`) opens a
block, an FFN (`-` dense, `E` MoE) joins the block before it. Mistral's own checkpoint numbers a layer by its place in
this pattern, not by block.

    streams s = 0..2 start as the embedding row
    x       = norm(sum_s read[s] stream[s]);  u = mixer(x);  stream[s] = keep[s] stream[s] + write[s] u
    then the FFN the same way, reading the updated streams
    MoE:  r = moe_norm(sum_s moe_read[s] stream[s])   on the streams BEFORE the block's mixer
          out = up(norm(3.16 sum_e w_e expert_e(down r))) + shared(x)
    router: sigmoid(R r) + bias picks 10 of 512; weights = the sigmoids without the bias, renormalized
    expert 768 -> 4096 -> 768, dense and shared FFN: down(f(up x)), f(v) = (16 tanh(max(v, 0) / 16))^2
    logits  = head(norm(sum_s read_out[s] stream[s]))

Attention: 16 query heads of 256 over one K/V head, no positions; past 2,048 rows of context every query row reads the
2,048 rows its indexer scores highest.

## Files

| file | content |
|---|---|
| `config.h/.cc` | `Config::from_gguf`: the `nemochonk.*` keys and the block kinds from the pattern |
| `weights.h/.cc` | binding through `formats::Binder` (every tensor used once, shapes checked) |
| `model.h/.cu` | `Family`, `StageModel`. The write of one sub-block and the reads after it are one `wide::step` launch, which also yields the routing rows before the mixer overwrites the streams. The routed scale 3.16 is folded into the latent norm's eps |
| `tools/tk-pack/nemochonk.py` | an EXL3 pack + the original embedding -> one GGUF: trellis bytes copied, the residual factors and the decay `A = -exp(A_log)` folded, a layer's 512 experts joined into one table per matrix |
| `tools/tk-pack/exl3_gguf.py` | what the EXL3 converters share: safetensors reader, Q8_0, rate codes, GGUF writer |

Blocks: `gdp`, `attn_shared_kv`, `ffn_relu2`, `moe_latent` (engine-blocks.md). Kernels: `wide`, `gdp`, `attn/shared_kv`
(kernels-mixers.md).

## Drafters

One of two, chosen by the drafter file (`--mtp`, second argument of `tk-bench-spec`); none without it, and then the MTP
weights are not uploaded.

- **The model file itself: its MTP block** (`mtp.{h,cu}`, `MtpDrafter`). Input `proj [norm_e(embedding) | norm_h(hidden)]`,
  attention, MoE; the normed output is the next draft's hidden row. Cache row p belongs to the token at p + 1. Committed
  rows store K, V and the index key only (`AttnSharedKv::store`): no attention, no experts. Its experts are the last store
  layer and rank above all others when a usage file is given.
- **A DFlash2 GGUF** (`tools/tk-pack/muse_dflash2.py` from TensorFold/NemoChonk-Nano-95B-A7B-DFlash2, 0.98 GB):
  `dflash2::BlockDrafter`. A tap after layer l is layer l + 1's normed attention input; after the last, the normed output.
  Layers 0-3 see 4,096 cells, layer 4 (no rope) 16,384, as in TensorFold.

Windows hold at most 8 rows (7 drafts). Invariant: greedy output with a drafter equals plain greedy output
(`tk-bench-spec` compares them).

Measured 12-20, PAW-90B, RTX 3090 at 275 W, n_ctx 4,096, `tools/tk-pack/basalt_profile.py` usage file, 160 greedy tokens
per prompt, tok/s; every arm's tokens equal plain greedy:

| | WikiText (1,700 tokens) | a chat request (102 tokens) |
|---|---|---|
| plain | 52 | 53 |
| DFlash2, 4 drafts | 47 | 53 |
| DFlash2, 2 drafts | 52 | 58 |
| MTP, 3 drafts | 54 | 71 |
| MTP, 3 drafts, stop under p 0.4 | 59 | 75 |

## Tests

- `wide_mixers_test`: the three kernel groups against fp64; rows alone are bit-identical to rows in a chunk.
- `residual_parity <model.gguf> <ref dir> [prompt rows] [step] [max KL]`: every block's streams and the logits against an
  fp32 reference of the same pack. 3.12 bpw EXL3 pack, WikiText-2, 200 prompt rows + 56 single steps: KL 5.3e-4 / 2.7e-4,
  top-1 252 of 256. Past 2,048 rows (the indexer picks rows), 3,008 prompt rows + 64 single steps: KL 7.3e-4 / 6.4e-4, top-1 3,038
  of 3,072, worst row 0.37.
- `python3 tests/server/mistral5_chat_test.py <tokenizer dir>`: the chat adapter (host only).

## Serving

`scripts/nemochonk_serve_8120.sh` (port 8120, n_ctx 262,144, chunk 2,048). `server/mistral5.py` is the chat dialect, ported from
Basalt's `serve/models/mistral5.py`: prompt rendering, `[THINK]` reasoning, `[TOOL_CALLS]NAME[ARGS]{json}` calls, efforts low /
high / max. A finished call whose JSON is invalid is still returned as a call with its text as written (vLLM's rule), so an agent
client can answer it; a call cut by the token limit is returned as text. `--no-output-cap` ignores a request's max_tokens, so a reply may fill the context; the loop guard stays on.

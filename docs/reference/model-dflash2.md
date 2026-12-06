# dflash2 — the DFlash2 block-diffusion drafter (Qwen4-35B-A3B)

A sibling of `qwen4exp/`'s MTP head: a second, much smaller model that proposes a whole block of draft tokens in
one forward, which the target then verifies. `general.architecture = "dflash2"`; the family that loads it decides
whether a draft block beats the MTP head by tokens per pass (TRACKER, Phase E). This page covers the two host-side
files — the config and the weight binding. The drafter's forward, the target-side taps and the selector walk land
with the engine work (see `model-qwen4exp.md` for the target side).

Reference checkpoint: `/home/green-gpu/models/drafters/Qwen4-35B-A3B-Dflash2` (RadixArk, BF16, 81 tensors).
Converted pack: `data/dflash2/qwen4-dflash2-q8.gguf` (0.43 GB) by `tools/tk-pack/qwen4_dflash2.py`
(`tests-tools.md`). The upstream design notes are `refs/truss-e18-dflash2/` (read-only) and basalt's
`dflash2.cpp` / `dflash2_attach.py` under `refs/upstream/`.

## Files

| file | what it does |
|---|---|
| `src/model/dflash2/config.h` | the hparams struct + derived dims (`q_dim`, `kv_dim`, `groups`, `conv_dim`) |
| `src/model/dflash2/config.cc` | `Config::from_gguf`: every hparam from the drafter file's `dflash2.*` keys, the vocab from `tokenizer.ggml.tokens`, the mask id from `tokenizer.ggml.mask_token_id`; all shape validations |
| `src/model/dflash2/weights.h` | the weight views: `Layer` (14 tensors per drafter layer), `Weights` (fc, norms, selector, 5 layers) |
| `src/model/dflash2/weights.cc` | `bind`: every tensor through `formats::Binder` (shape-checked, used exactly once); matrices must be F32 or Q8_0 |
| `tests/unit/dflash2_bind_test.cc` | host test: opens the converted pack, checks every hparam and the codebook row count, prints the catalog; `PASS` |

## The file

81 tensors, one shard: 49 Q8_0 (every matrix: `fc`, the four attention projections, gate/up/down, both conv
projections, `selector_hidden`, and the two selector codebooks) + 32 F32 (the four norms per layer, the two conv
bases, `enc.output_norm`, `output_norm`). Stored in ggml order — `shape[0]` is the contiguous dimension — with the
bytes in the checkpoint's torch order (the GGUFWriter reverses the recorded shape, not the data), the same
convention as the target pack: a matrix `[in, out]` is read `out` rows of `in`, Q8_0 blocks of 32 consecutive `in`
values row-major over `[out][in/32]`.

The two codebooks (`selector_predecessor.weight`, `selector_successor.weight`, `[256, 248320]`) are the only
tensors never uploaded: the selector reads them a row at a time on the host, indexed by token id, exactly as the
reference's `ggml_get_rows` does.

## hparams (all from the file)

| key (`dflash2.` prefix) | value | used for |
|---|---|---|
| `block_count` | 5 | drafter layers |
| `embedding_length` | 2048 | `d_model` / residual width |
| `feed_forward_length` | 6144 | gate/up/down |
| `attention.head_count` / `head_count_kv` | 16 / 2 | GQA (8 query heads per KV head) |
| `attention.key_length` / `value_length` | 128 / 128 | head_dim |
| `rope.dimension_count` | 128 | full-128 NEOX rope, `rope.freq_base` 1e7 |
| `attention.causal` | true | causal block attention |
| `attention.sliding_window` | 2048 | the block attends within the whole context window |
| `block_size` | 8 | anchor + 7 MASK positions per draft block |
| `conv_kernel_size` / `conv_group_size` | 2 / 16 | grouped causal conv: 128 groups, `conv_dim` 512 |
| `selector_rank` / `selector_top_k` | 256 / 16 | the lattice walk's hidden size and beam |
| `target_layers` | [19, 23, 27, 31, 35] | the target's layer *inputs* the encoder fuses |
| `tokenizer.ggml.mask_token_id` | 248077 | the MASK position id |

`n_vocab` (248320) comes from the token list, which the converter copies from the target pack so the codebook rows
and the draft head's vocab line up.

## Taps

`target_layers` names the target's layers whose *inputs* the encoder fuses: for each `t`, the tap is the block
input of layer `t+1` — the target's `mixed` right after that layer's first `hc_->mix` (qwen4exp `model.cu`), not
the layer's output (Strata §13: the other choice is a training mismatch). The target copies the five `[T][2048]`
taps into a `[5][T][2048]` buffer only when a DFlash2 drafter is loaded; `fc` (`[10240, 2048]`) maps the
concatenation to the drafter's width, then `enc.output_norm`.

## Per-layer tensor names (prefix `blk.<i>.`)

`attn_norm`, `attn_q_norm` `[128]`, `attn_k_norm` `[128]`, `ffn_norm`, `attn_conv_base` / `ffn_conv_base`
(`[2048, 2, 2]`, F32, torch order `[side, tap, channel]`), `attn_q` `[2048, 2048]`, `attn_k` / `attn_v`
`[2048, 256]`, `attn_output` `[2048, 2048]`, `ffn_gate` / `ffn_up` `[2048, 6144]`, `ffn_down` `[6144, 2048]`,
`attn_conv_proj` / `ffn_conv_proj` `[2048, 512]`. Top level: `fc.weight`, `enc.output_norm.weight`,
`output_norm.weight`, `selector_hidden.weight` `[2048, 256]`, the two codebooks.

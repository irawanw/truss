# dflash2 — the DFlash2 block-diffusion drafter (Qwen4-35B-A3B)

A sibling of `qwen4exp/`'s MTP head: a second, much smaller model that proposes a whole block of draft tokens in
one forward, which the target then verifies. `general.architecture = "dflash2"`; the family that loads it decides
whether a draft block beats the MTP head by tokens per pass (TRACKER, Phase E). This page covers the host-side
config and weight binding, and — since E4 — the drafter's forward, the target-side taps and the selector walk
(`kernels.{h,cu}`, `drafter.{h,cu}`); see `model-qwen4exp.md` for the target-side wiring.

Reference checkpoint: `/home/green-gpu/models/drafters/Qwen4-35B-A3B-Dflash2` (RadixArk, BF16, 81 tensors).
Converted pack: `data/dflash2/qwen4-dflash2-q8.gguf` (0.43 GB) by `tools/tk-pack/qwen4_dflash2.py`
(`tests-tools.md`). The upstream design notes are `refs/truss-e18-dflash2/` (read-only) and basalt's
`dflash2.cpp` / `dflash2_attach.py` under `refs/upstream/`.

## Files

| file | what it does |
|---|---|
| `src/model/dflash2/config.h` | the hparams struct + derived dims (`q_dim`, `kv_dim`, `groups`, `conv_dim`) |
| `src/model/dflash2/config.cc` | `Config::from_gguf`: every hparam from the drafter file's `dflash2.*` (or `dflash.*`) keys, the vocab from `vocab_size` or `tokenizer.ggml.tokens`, the mask id from `tokenizer.ggml.mask_token_id`; all shape validations |
| `src/model/dflash2/weights.h` | the weight views: `Layer` (14 tensors per drafter layer), `Weights` (fc, norms, selector, 5 layers) |
| `src/model/dflash2/weights.cc` | `bind`: every tensor through `formats::Binder` (shape-checked, used exactly once); K-quant matrices become Q8_0 at load. `open_pack` opens, binds and checks a file for a target |
| `src/model/dflash2/target.h` | `Target`: what a drafter needs from its family (embedding rows, head products) |
| `src/model/dflash2/block_drafter.h` / `block_drafter.cu` | the sibling for non-causal checkpoints (Qwen3.8-27B, Muse Glimmer): model-dflash2-block.md. Config, weights and kernels are shared |
| `src/model/dflash2/kernels.h` / `kernels.cu` | the drafter's device kernels: q/k/v prepare with NEOX rope and the ring write, the grouped causal conv (both sides), the split-K causal block attention over the wrapping ring, the device selector (top-16, draft-vocab map, lattice scores, the min-p chain, the best-first tree), add/cast |
| `src/model/dflash2/drafter.h` / `drafter.cu` | the `engine::Drafter` + `engine::Stateful`: the encoder (taps → `fc` → per-layer K/V into the ring), the 8-row block forward, the device selector walk (`draft`: the greedy chain; `draft_tree`: the best-first tree), checkpoint/restore |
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

## Engine (E4)

`dflash2::Drafter` is an `engine::Drafter` *and* an `engine::Stateful`, registered on the target's last stage the
same way the MTP head is (the family's `drafter()` returns it; the stage calls `alloc_slots` after `build`). It
reaches the target through a small `dflash2::Target` interface the qwen4exp `StageModel` implements: `embed_ids`
(the raw embedding rows — no hyper-connection expand, the checkpoint trained on gathered rows), `head_raw` (the
output projection on the already-normed block rows, scoring the draft-vocab subset when one was given) and
`head_rows`.

**The K/V ring.** Each layer keeps a `[ring][kv_dim]` K and V buffer per slot, `ring = sliding_window` (2048) —
not the context. Position `p` lives at index `p % ring`, so a rejected draft rolls the ring back by simply not
advancing `len` (the committed-position count); nothing is copied. Attention for block row `i` (query position
`np + i`, `np = len`) reads ring indices whose position `p(i) = i + ring·⌊(np−1−i)/ring⌋` is `< np` and within the
window, plus the block's own K/V for rows `≤ i` (causal). It runs **split-K**: the ring keys are cut into chunks of
`kDfAttnChunk` (≤ `kDfAttnSplits` chunks per row/head), one warp per (row, head, chunk) reduces its chunk to an
online-softmax partial `(acc, max, sum)` and a combine kernel merges the partials in chunk order — the causal block
rows ride the last chunk, so the merge equals the old serial ring-then-block sweep up to float rounding. The whole
ring is `2·5·n_slots·2048·256·2 B ≈ 10.5 MB` per slot — the flat `[seq_ctx]` ring the reference uses would be
1.34 GB at a 262144 context.

**Encoder** (`encode`, run from `on_commit` for a committed chunk and `on_accept` for the accepted window rows):
per 256-row tile, gather the five taps (`[5][tap_rows][2048]` device buffer, fixed `tap_rows` stride — E3 wrote a
`T` stride and the slots overlapped), `fc` → `enc.output_norm`, then per layer `wk`/`wv` and a rope+ring write at
the absolute position. `len = pos0 + T` after.

**Block forward** (`run_block`): embed the anchor + 7 MASK ids, then per layer `attn_norm` → conv side 0 →
q/k/v (rope at `pos + i`, no ring write) → split-K causal block attention over the ring → `wo` → conv side 1 → add;
`ffn_norm` → conv side 0 → dense FFN → conv side 1 → add. Then `output_norm`, `head_raw`, and `selector_hidden`
(the gate). The conv base is read in torch order `[side, tap, channel]`; the dynamic conv row is
`[T][side][tap][group]`, exactly basalt's `dyn_conv2`.

**Selector** (device): for rows `1..B−1` take the top-16 logits (`topk16_big`, ties to the smaller index), map each
row through the draft vocab to a token id (`map_ids`), score the predecessor/successor lattice (`dflash_lattice`:
`succ·(pred ⊙ gate) + unary` over the Q8_0 codebook rows, 272 B = 8 blocks of 32, decoded by `sel_at_q8` exactly as
the host's `q8_row` did), and walk it into draft tokens with the min-p rule (`dflash_chain`). Row 1's predecessor is
the anchor. The codebooks are uploaded to the device once (rows by token id) in `alloc_slots`.

**`draft`**: ids `[next, MASK×7]`, `run_block`, then the device selector for up to `n` tokens — only the draft tokens
and their count cross back to the host. The target verifies the block, so a wrong drafter only lowers tokens/pass —
the result is EXACT by construction. `tk-bench-spec` selects it with `TRUSS_DRAFTER=dflash2 TRUSS_DFLASH2=<gguf>`
(window forced to anchor + 7).

**`draft_tree`** (the tree verify's draft side): the same block forward and lattice (`run_lattice`, shared with
`draft`), walked instead into the best-first token tree (`dflash_tree`): `tok[0]` = the anchor (`par -1`, `dep 0`),
then up to `n` nodes parent-before-child; a node's cumulative log-prob is its parent's plus the log-softmax of its
score row (depth 1 reads the anchor's row 0), the frontier takes the highest cumulative log-prob first, and a node
below `min_p` ends the tree (at least one draft). The engine's verify path does not consume it yet: the target
verifies a linear chain, and a tree needs tree-variant target kernels (the GDN state/conv, the DSA indexer/attention
and the PLE conv all follow the window's row order, not a node's ancestor path) before tree nodes can be verified.

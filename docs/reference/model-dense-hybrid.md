# dense_hybrid — the dense hybrid family (PAW-27B-X3.1 today, Qwen4-27B next)

`general.architecture = "paw-dense"` → `src/model/dense_hybrid/` (registry: `src/model/registry.cc`).

The same block family as `qwen4exp` (Flash-Next 125B) **without** the routed experts, hyper-connections, PLE and the
DSA indexer: every layer is `res += mixer(op_norm(res)); res += ffn(post_attention_norm(res))` where the mixer is a
gated delta net (GDN) on most layers and dense causal attention every `full_attention_interval`-th layer. Embedding
rows in, `output_norm` + untied output head out.

```
x = token_embd row                                   res [T][d]
for l in 0 .. n_layer-1:
    x16 = rmsnorm(attn_norm, res)                    blocks::RmsNorm::forward_add
    res += (is_attn(l) ? AttnDense : Gdn)(x16)       blocks::Gdn, dense_hybrid::AttnDense
    x16 = rmsnorm(post_attention_norm, res)
    res += DenseFfn(x16)                             down(silu(gate x) * up x)
logits = output @ rmsnorm(output_norm, res)          the family's own head over its Q8 table (globals.cuh)
```

## hparam keys (all read from the file; nothing hardcoded)

| key (`paw-dense.` prefix) | 27B value | used for |
| --- | --- | --- |
| `block_count` | 64 | layers |
| `embedding_length` | 5120 | `d_model` |
| `feed_forward_length` | 17408 | DenseFfn |
| `vocab_size` | 248320 | head rows (falls back to `token_embd` shape) |
| `context_length` | 262144 | reported; the run's `n_ctx` is the caller's |
| `attention.head_count` / `head_count_kv` | 24 / 4 | attention shape (H, HKV) |
| `attention.key_length` = `value_length` | 256 | head dim D (must equal) |
| `full_attention_interval` | 4 | attention iff `(l + 1) % interval == 0` |
| `attention.recurrent_layers` | absent | if present, the per-layer mixer list wins over the interval |
| `rope.freq_base` | 1e7 | NEOX rope base |
| `rope.dimension_count` | 64 | rope dims per head (of D = 256) |
| `rope.dimension_sections` | [11, 11, 10, 0] | mrope axes: checked to sum to `dimension_count / 2`, unused for text |
| `ssm.conv_kernel` / `state_size` / `group_count` / `time_step_rank` / `inner_size` | 4 / 128 / 16 / 48 / 6144 | `blocks::GdnDims` |
| `attention.layer_norm_rms_epsilon` | 1e-6 | every RmsNorm |
| `paw.format_version` | 3 | must be 3 (the `paw.` prefix is the file-format tag, not the architecture's) |
| `paw.x3_rewrite` | `mul1-v1` | must be `mul1-v1`: the trellis-dense codec `blocks::Linear` decodes |
| `rht_block` | 1024 | the converter's Hadamard block; the codec carries it per group, read for the record |

Unknown key → `dense_hybrid config: ...` naming it. Unknown tensor → `formats::Binder::check_all_used()` names it.

## tensors (ggml order, `[in, out]`; a `.m3_trellis` group shadows the plain name)

globals: `token_embd.weight [d, n_vocab]` (**Q4_K** in PAW-27B-X3.1), `output.weight [d, n_vocab]` (**Q5_K**, untied),
`output_norm.weight [d]`, `mach1.ne_tlut [2, 512]` — bound and **unused**: the legacy rt codec table, dropped by the
reference loader too (`tqllm/src/paw_gguf.cpp:118`).

## the two global tables are not `blocks::Linear` tensors (`globals.cuh`)

`blocks::Linear::add` knows three kinds of tensor - a trellis group, a `Q8_0` matrix, and an fp32/fp16 vector - and
this file stores the embedding as Q4_K and the head as Q5_K, so neither can go through it. Two paths, both in
`src/model/dense_hybrid/globals.cu`:

* **the embedding and the head** are decoded on the device into the engine's own Q8 storage (`dense::Q8Matrix`: flat
  `int8 q[out][in]` plus an `fp16 d[out][in/32]`, the layout `q8_rows` / `q8_gemv_a16` / `q8_gemm_a16` read), so
  `embed()` and `head()` are the same calls qwen4exp makes for its Q8_0 globals. One warp per 256-weight block
  decodes the K-quant (ggml's `get_scale_min_k4` packing) and requantizes each 32-weight group to int8 on its own
  fp16 scale. An unknown file type throws naming the tensor.
* **a layer matrix the file keeps as fp32/fp16** (`ssm_alpha`, `ssm_beta`) is requantized to `Q8_0` blocks at bind
  time behind a synthetic `gguf::Tensor` (`Q8HostTensor`) that the blocks' own `add_tensors` hands to Linear, so
  `blocks::Gdn` sees the Q8 projection it already knows. Its buffer is mmap'd, never malloc'd: `Linear::upload`
  calls `release_tensor` (MADV_DONTNEED) on everything it copies, which is a no-op on a file mapping and
  destructive on heap pages shared with live allocations.

Both cost one extra rounding (the source is 4.5 and 5.5 bits per weight, the target 8.5): the tables keep their
information, but they are not bit-identical to what the reference engine multiplies with. The head is likewise not
`blocks::Head` (whose fp16 tile scratch is sized for the widest layer matrix, not a 248320-row vocabulary): the
family runs `q8_gemv_a16` for a decode step and its own tiled `q8_gemm_a16` loop for a prompt chunk.

per SSM layer `blk.<l>.`: `attn_norm.weight [d]`, `attn_qkv [d, conv_dim]`, `attn_gate [d, value_dim]`,
`ssm_conv1d.weight [conv, conv_dim]`, `ssm_dt.bias [v_heads]`, `ssm_a [v_heads]`, `ssm_alpha [d, v_heads]`,
`ssm_beta [d, v_heads]`, `ssm_norm.weight [state]`, `ssm_out [value_dim, d]`, `post_attention_norm.weight [d]`,
`ffn_gate [d, d_ff]`, `ffn_up [d, d_ff]`, `ffn_down [d_ff, d]`.
`key_dim = state * groups`, `value_dim = state * v_heads`, `conv_dim = 2 * key_dim + value_dim`.

per attention layer `blk.<l>.`: `attn_norm.weight [d]`, `attn_q [d, 2 * H * D]` (per head `q | gate`),
`attn_k [d, HKV * D]`, `attn_v [d, HKV * D]`, `attn_q_norm [D]`, `attn_k_norm [D]`, `attn_output [H * D, d]`,
`post_attention_norm.weight [d]`, the same three FFN matrices.

## the attention block (`dense_hybrid::AttnDense`)

Dense (never sparse) use of the DSA kernels — `blocks::Dsa` needs indexer tensors this family does not have, so the
block is family-local and reuses the kernels:

1. `lin_multi` of q / k / v (one launch at decode rows),
2. `dsa::rope_table` + `dsa::prepare_qkv` — per-head RMSNorm of q and k, NEOX rope on the first `rope_dims` dims
   (pair `(p, p + rope_dims/2)`), fp16 q, fp32 gate, the K/V cache rows written,
3. a causal block list: `n_blocks[t] = (pos + 1) / RATIO`, `blocks[t][b] = b` — with every block selected,
   `dsa::attention` reads `RATIO * n_blocks + tail = pos + 1` cells, i.e. **plain causal attention**, and fuses the
   output gate `out = softmax(q k^T / sqrt(D)) v * sigmoid(gate)`,
4. `lin(attn_output)`.

Per slot the K/V cache is a sub-range of one `n_ctx` array (positions past the committed one are rewritten, so a
verify window needs no undo and a checkpoint copies nothing) — same contract as `blocks::AttnGqa`.

`RATIO = 4`, `TOP_BLOCKS = 2048` are compile-time (`dsa::PawDense`): a slot's context is capped at
`RATIO * TOP_BLOCKS + RATIO - 1 = 8223` positions and `alloc_slots` says so. Raise `TOP_BLOCKS` for a longer context;
the block list costs `chunk_rows * TOP_BLOCKS * 4` bytes of scratch (64 MB at 8192 rows — run long prompts with a
smaller chunk).

Cross-slot (`Options::xslot`, `TRUSS_XSLOT`): the I3 per-row path is implemented (one kernel call per row against that
row's slot); the I5 batched path (`TRUSS_XSLOT_MIXER=1`) is **not** — the block errors naming the option.

mrope / vision: `rope.dimension_sections` is validated but not applied (text-only, `RopePos.sec = nullptr`). A
multimodal prompt would need the axis table like `qwen4exp`'s `rope_sec`.

## adding a model

1. Its GGUF must carry `<arch>.` keys of the table above; add one line to `src/model/registry.cc` mapping its
   `general.architecture` to `dense_hybrid::Family`. The Config takes the prefix from `general.architecture`, so a
   file whose keys are `qwen4-27b.*` needs no code change.
2. If its attention shape (H, HKV, D, rope dims) or its FFN/norm differs from `dsa::PawDense`, add a shape struct in
   `src/kernels/dsa/dsa_prefill.cuh` and the four explicit instantiations at the bottom of `dsa_prepare.cu` /
   `dsa_prefill.cu` (the pattern is the `PawDense` lines), then pass it to `AttnDense`.
3. Routed experts, hyper-connections, PLE or a sparse indexer are **not** this family: those are `qwen4exp`.

## references

* math of the shared kernels: `docs/reference/kernels-mixers.md`
* I13 measurement (this family vs tqLLM): `docs/lanes/i13-results.md`
* the 27B file: `/home/green-gpu/ML_projects/paw27b_lanes/data/PAW-27B-X3.1.gguf` (GGUF v3, 1652 tensors, 12,346,158,560 B)

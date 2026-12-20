# Engine, blocks, routed-expert runtime: src/engine/, src/blocks/, src/runtime/moe_*

The model-agnostic part of TRUSS (docs/ENGINE.md). A model family (src/model/<family>/) only composes blocks;
everything here is shared by every model. Split out of the old `qwen4exp::Forward` on 2026-10-14 with the output
unchanged byte for byte (`tests/golden/`, 10 engine configurations, TRACKER #160).

## src/engine/

| file | what |
|---|---|
| `model.h` | the family interface: `Family` (hyperparameters the engine needs, `stage(lb, le, n_ctx)`), `StageModel` (one stage's blocks: `add_tensors`, `moe_layers`, `scratch_bytes`, `build`, `bind_experts`, `embed`, `layers`, `head`, `states`, `table_stats`, `graph_info` (B1: the decode kernels taking pos0 by value + the re-capture epoch)), `Drafter` (speculative drafts on the last stage: `draft` walks the lattice into a greedy chain, `draft_tree` into the best-first token nodes `tok`/`par`/`dep` — default 0, no tree), `Chunk`, `DrafterFiles`, `open_family()` (src/model/registry.cc). `Drafter::draft_confidence(int * n)`: the drafter's per-draft acceptance probability p_i (nullptr = none ✓; the DSpark's confidence head ✓, E15 item 8 ✓) — the engine's confidence-scheduled verify (`TRUSS_DSPARK_VARLEN=1` ✓, `src/engine/pipeline_slots.cu` ✓) verifies only the prefix n that maximizes `(1 + Σ cumprod(p)_1..n) / cost(n)` ✓ (`TRUSS_VARLEN_C0` / `TRUSS_VARLEN_C1` ✓) |
| `block.h` | `Stateful`: a block's per-slot state - `alloc_slots`, `reset`, `accept(slot, n, window)`, `commit(tokens)`, `ck_buffers` / `ck_save` / `ck_load`, `positional` (E6 lending) |
| `stage.h`, `stage.cu`, `stage_seq.cu` | `Stage`: one device's layer range. Construction = the memory plan (dense weights, small buffers, blocks and their slot states, then the expert store takes the VRAM left, then the prompt buffers carved from its spare region). `run_chunk`, `head`, `accept`, `checkpoint` / `restore` / `reset`, `select` / `settle`, the stage lock and the layer-split hand-off |
| `pipeline.h`, `pipeline.cu`, `pipeline_slots.cu`, `pipeline_stats.cu` | `Pipeline`: the public engine (one stage or a layer split). Selected-slot calls (`run`, `head`, `verify`/`accept`, `draft`, `reset`, `checkpoint`/`restore`, `set_position` (B1: re-align the host cursor, graph mode)), the concurrent slot calls `prompt()` (first stage a chunk ahead on its own thread, decode share) and `round()` (drafts, verify window over both stages, pick, accept; unwind on a throw), diagnostics summed over stages (`split`, `all_resident`, `graph_info` for B1) |
| `graph_step.h`, `graph_step.cu` | `GraphStep` (B1): one all-resident T=1 decode step (run + head + greedy argmax + token copy-back) as a reusable CUDA graph; per step refreshes pos0 in the model's pos-taking nodes (`cudaGraphExecKernelNodeSetParams`), rewrites the pinned token, launches + syncs; re-captures on the model's epoch change; requires no split, all experts resident, same logits/next_d addresses; always `cudaGraphInstantiateWithFlags` (the legacy 3-arg call segfaults, TRACKER #169) |
| `options.h`, `options.cc` | `Options` (every engine knob, `MoeOptions` inside) and `apply_env` (all `TRUSS_*` knobs: one place; `TRUSS_SKIP_WEIGHT` for the D10 weight-share skip) |
| `gpu.h` | `Gpu`: a stage's device, stream, cuBLAS handle, current scratch, owned allocations |
| `limits.h` | `FETCH_ROWS` (32): fetch vs stream chunks, row-invariant fp32 gemv size |
| `profile.h`, `profile.cc` | `Profile`: `TRUSS_PROFILE_SECTIONS` / `TRUSS_SECT_CSV` section events per layer (0..6 layer chain, 7..12 doorbell MoE split) |
| `round_trace.h` | `TRUSS_ROUND_TRACE` interval log (track U) |
| `stage_lock.h` | `StageLock` (FIFO, hand-off ticket order, bounded waits), `Held<>` |
| `util.h`, `util.cc` | `require`, `load_mark` (`TRUSS_LOAD_TIMES`), `spin_timeout_s`, `robust_on`, `inject_fault` (`TRUSS_FAULT`), `dmalloc`, `DeviceGuard` |

**Invariants.** Every chunk is one ordered launch sequence on the stage's stream. Per-slot state lives in the blocks
(indexed by slot, nothing swapped on a slot change); position-indexed caches are sub-ranges of one n_ctx array per
block. A verify window runs tentative: recurrent blocks snapshot before it and replay `accept(n)` rows after; the
drafter defers its commit to the next `draft()`. `select()` inside the last stage's open window is an error.

**How to change.** A new engine feature that every model gets goes here; if it needs model knowledge, add a
`StageModel` / `Stateful` hook with a default, never a family name. Gate: `tests/golden/run.sh` identical.

## src/blocks/

| file | block | state per slot |
|---|---|---|
| `weights.h` | the blocks' host weight views (`HcWeights`, `GdnWeights`, `DsaWeights`, `PleWeights`, `MoeWeights`, `SkHcWeights`, `Ds41AttnWeights`, `EngramWeights`) | - |
| `linear.h/.cu` | `Linear`: every projection by the tensor's format (Q8_0 repacked at upload, F32, trellis), `Act` (quantize once per input), `lin`, `lin32` (row-invariant gemv <= 32 rows), `lin_multi` (one launch at decode rows), `lin_multi_silu`; host-resident rows (untied embedding in pinned memory, TRACKER #60) | - |
| `head.h/.cu` | `Head`: output projection; drafter vocab subset (`set_draft_vocab`); FP16 vocab tiling | - |
| `hc.h/.cu` | `Hc`: hyper-connection mix / combine / expand (`TRUSS_HC_SILU`, `TRUSS_HC_COLLAPSE` fusions) | - |
| `gdn.h/.cu` | `Gdn`: gated delta net mixer | state x2 (window flip), conv rows; snapshot + raw rows for replay |
| `attn_dsa.h/.cu` | `Dsa<Shape>`: sparse attention mixer (instantiated for `dsa::FlashNext`) | K/V + indexer blocks (positional), indexer open block + snapshot |
| `ple.h/.cu` | `PleTable` (stage: n-gram window, reader, lookahead) and `Ple` (layer: key/value, gate, conv history) | token window; history + snapshot |
| `ple_hash.h/.cc` | `PleDims`, `ple_rows` (n-gram hash), `ple_gather` (mapping path) | - |
| `ple_reader.h/.cc` | `PleReader`: rows by parallel reads + row cache (TRACKER #88) | - |
| `norm.h` | `RmsNorm`: row RMSNorm (fp32 / fp16 out); `forward_add` fuses the residual add before it (`norm::add_rms`, bit-equal to add + norm) | - |
| `q8_head.h` | `q8_head`: a dense family's Q8_0 output head: the fused gemv up to `decode_rows` rows, else fp16 tiles of `Q8_HEAD_TILE` (4,096) output rows through cuBLAS (muse_glimmer, dense_hybrid) | - |
| `ffn_dense.h` | `DenseFfn`: SwiGLU (gate + up in one launch at decode rows) | - |
| `shortconv.h/.cu` | `ShortConv`: in_proj -> B*x causal depthwise conv -> C* -> out_proj | conv rows; snapshot + window rows (`tail_rows`) |
| `attn_gqa.h/.cu` | `AttnGqa`: q/k/v, per-head norm + rope + cache write, dense causal GQA (kernels/attn/gqa) | K/V (positional) |
| `attn_gated_gqa.h/.cu` | `AttnGatedGqa`: q/k/v/gate, scaleless q/k norm, optional rope, sliding window or full view, sigmoid output gate (kernels/attn/gated_gqa) | K/V: full = positional, window = ring (checkpointed) |
| `attn_ds41.h/.cu` | `AttnDs41`: DeepSeek-V4.1 attention (q LoRA, shared latent kv = key and value, window 128 + compressed top-512, sinks, inverse rope, grouped output LoRA: decode rows with fp16 activations `dense::q8_gemv_grouped_a16` (10-22, `TRUSS_DS41_WOA_GEMV=0`: the old paths), else one wo_a of T x 8 rows + `pick_groups` / the grouped GEMM); KV sources compress (ratio 1 projection, ratio 2 gated pooling) into the compressed cache + fp32 index keys; index sources score and select (`IDX_ROWS` = 64 rows at a time), the candidate source also picks 2,048 blocks of 8; consumers get source pointers (`set_sources`); the spill `sparse_attn` is v5 (`sparse_attn_tc_16w`, 32 heads per CTA, 16 warps, S split over the reduction) by default, else v4 (`sparse_attn_tc_h32`, 32 heads, 8 warps) under `TRUSS_DS41_ATTN_TC=3`, v3 (`sparse_attn_tc_async`, cp.async key double buffer) under `=2`, v2 (`sparse_attn_tc`) under `=1`; `alloc()` for tests without a stage. Gate: `ds41_attn_parity` (#177) | window ring (256 rows); KV sources: compressed cache, index keys (positional), ratio-2 raw rings; chunk top-k / candidates on the source |
| `attn_ds41.h/.cu` (the tail prefill) | `forward(..., int row_off = 0, int clip = 0)`: the layer's rows are the chunk's rows `[row_off, row_off + T)` ✓ (the tail prefill ✓, `TRUSS_TAIL_PREFILL` ✓) → the chunk's top-k is read at the shifted row ✓; `clip` is the sliding window's first position ✓ (the chunk's start ✓ — the rows before it were not written into the ring ✓ and their slots hold stale data ✓) → `SparseAttnArgs::row_off` / `::clip` ✓ (all five kernels ✓) | the ring write keeps the shifted positions ✓ |
| `engram.h/.cu` | `Engram`: DeepSeek-V4.1 n-gram lookup at its layers (before attention): host hash of the 2-4-grams over the compressed vocab (24 row ids per token), int4 rows by a pread pool (16 threads) into pinned memory, `engram_dequant_q4` -> wkv (Q8_0) -> `engram_gate` per copy. v1 syncs the stream before reusing the pinned rows. Gate: `ds41_engram_parity` (#178) | last 3 committed tokens (`commit`; checkpointed) |
| `hc_sinkhorn.h` | `HcSinkhorn`: DeepSeek-V4 mHC around one sub-block (`mix` -> [T][24] coef, `collapse`, `post` in place; coef row stride per call, residual stride from the dims) | - |
| `moe.h/.cu` | `Moe`: router (fp32) + routed experts through `runtime::MoeExec` + optional shared expert (gated when `shexp_gate_inp` exists, else plain: DeepSeek); routing rule (`RouteFn`: softmax / sigmoid+bias / `route_sqrtsoftplus_bias`), `MoeDims::swiglu_limit` (shared expert clamp) and `route_scale` (routed x scale, `ffn::scaled_add`) are parameters | - (residency is the runtime's) |

**Int8 prompt passes (`Linear::set_int8_prefill(min_rows)`).** An opt-in per family, for trellis matrices and passes of
at least `min_rows` rows: `reconstruct_i8` writes int8 weights, `quant8` turns the input into an `Act8` (int8 rows, plus
the outlier channels in fp32), `lin_trellis8` multiplies. The `Act8` of one input serves every matrix that reads it.
`set_int8_wide(T)` gives one matrix 1,024 outlier channels through a small fp16 GEMM; Muse uses it for `ffn_down`. It is an
approximation, so a family turns it on only after a KL test. `Options::int8_prefill` (`TRUSS_PREFILL_INT8=0`) turns it off.

**Verify windows.** `Family::max_spec_rows()` is the widest window the family's decode kernels take (default 8, Muse 16),
and `Family::round_cost(rows)` the time of a round; a family that states the cost gets each round's width chosen from the
drafts' confidence. `Drafter::flush / park / unpark` are no-ops unless a drafter overrides them.

**The weight formats.** `Linear` picks the kernel by the weight's format: Q8_0 (repacked at upload, `dense::q8_gemv` /
`q8_gemm`), F32 (cuBLAS SGEMM or the row-invariant `f32_gemv`) and trellis (PAW X3.1 mul1 tiles: the window GEMV at
decode rows, reconstruct + GEMM for the prompt rows - `docs/reference/kernels-trellis-dense.md`). A trellis matrix is
bound by name like any other weight (`formats::Binder::need` resolves `<name>` to the plain tensor or to the
`<name>.m3_trellis` group), so no model family names a format.

**Adding a block** (a new layer kind: GQA attention, short conv, Mamba-2, dense FFN): a class with a dims struct,
`add_tensors`, `forward(gpu, slot, ...)`, and `Stateful` if it keeps per-sequence state; a unit test vs a reference;
a line in CMake and in this table.

## src/runtime/moe_* — routed experts of a stage

`MoeExec` (moe_exec.h) owns the `ExpertStore`, the doorbell driver, the CPU tier and the residency policies, and runs
one MoE layer per `run(Call)`; it sees expert tables (`MoeLayer`), a kernel table (`MoeKernels::of<Shape>()`,
moe_kernels.h) and router outputs, never a model.

| file | content |
|---|---|
| `moe_exec.h` | `MoeOptions` (incl. the skip knobs `tail_skip`, `skip_weight` and `pin_fill`, E7's ring refill), `MoeLayer` (tables, model layer, `cpu_ok`, `next_in_stage`, `profiled`), `MoeExec`, `all_resident()` (B1) |
| `moe_exec.cu` | construction (budget, hot-set plan, store, CPU tier, route trace, doorbells), `run()` dispatch (all-resident path: every expert on the device and no CPU tier -> the window kernel right after the routing, no doorbell / plan wait / hint; 10-15) + stream path + joins, adaptive tier, routing profile, E6 lending, stats |
| `moe_paths.cu` | doorbell path (publish, job, shared expert while the driver plans, plan wait, window), fetch path (one sync, CPU split, fetch + hint), split path (E7) |
| `moe_driver.cu` | `setup_doorbells`, the driver thread loop (its idle spin also runs E7's `pin_step` / `admit_step` while the refill is pending), watchdog (`TRUSS_DRIVER_DEBUG`) |
| `moe_serve.cu` | `serve()` (route tail skip `TRUSS_TAIL_SKIP=R`: a missed expert ranked >= R by weight in every row of the window is masked (-1) with no CPU slot, i.e. contributes 0, no renormalization - CPU tier only, counted in `tail_skipped()`, #192; weight-share skip `TRUSS_SKIP_WEIGHT=F` (PolyStrata #34, D10): same masking when, in every row routing to it, the expert is under F of that row's K routed weights; either rule may mark an expert, both 0 keeps today's path; static / dynamic CPU split, copies, plan, hints, idle-link admission, `TRUSS_DRIVER_TS`), `fit_cpu_cost` |
| `cpu_tier.cc` | CPU tier loaders: q4s files (Flash-Next expert shape only: another shape fails loudly) or the pinned pack bytes (trellis, any shape the pool takes: DeepSeek 5120 x 2304 with clamp since #181/#191) |
| `moe_kernels.h` | the shape-erased kernel table |
| `moe_exec_state.h` | private `CpuTier` and `Bell` |

Behaviour is the old Forward's, documented per option in `options.h` and runtime-api-server.md (ExpertStore,
doorbell, CPU tier). Known quirk kept for exactness: the idle-link admission's per-pass decay fires on model layer 0
only, so on a layer split's last stage it never decays (admission is off by default).

## Blocks of the wide-residual MoE family

| file | block | state |
|---|---|---|
| `blocks/gdp.h`, `gdp.cu` | `Gdp`: projections, conv, recurrence, out projection | recurrent state (two buffers with verify windows: accepting a whole window is a flip) and conv rows; `accept(n < T)` replays the n rows |
| `blocks/attn_shared_kv.h`, `attn_shared_kv.cu` | `AttnSharedKv`: 16 heads over one K/V head, indexed past `top_k` rows | K, V and index keys by position; a rejected row is rewritten |
| `blocks/ffn_relu2.h` | `Relu2Ffn`: down(f(up x)), f the squared ReLU with a soft ceiling | none |
| `blocks/moe_latent.h`, `moe_latent.cu` | `LatentMoe`: routed experts between a down and an up projection, plus a shared `Relu2Ffn`; routing rows and FFN rows are separate inputs | none |

**Experts of two matrices.** `ExpertLayer` is gate, up, down; an expert of two matrices is `{ up, nullptr, down }`, and every
loop over the three skips the nullptr. The shape says `GATED = false` with `RELU_CLAMP`; `MoeKernels::relu_clamp` carries it
to the CPU tier.

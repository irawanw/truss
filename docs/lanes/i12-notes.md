# I12 notes - PAW-27B-X3.1 on ONE GPU: what TRUSS already has (11-13 09:0x)

1. The file `~/ML_projects/paw27b_lanes/data/PAW-27B-X3.1.gguf` (12,346,158,560 B) is GGUF v3, 1652 tensors,
   `general.architecture = paw-dense` (capped 16 MB header read; the served 125B file says `qwen4exp`).
2. Hparams: 64 blocks, d 5120, d_ff 17408, 24 heads / 4 KV, head 256, rope dim 64 with dimension_sections
   [11,11,10,0], ctx 262144, vocab 248320. Hybrid: 48 SSM blocks (`ssm_conv1d/dt/a/beta/alpha/norm`, inner 6144,
   state 128, rank 48, groups 16) + 16 attention blocks (`full_attention_interval=4`); EVERY weight is a trellis
   group `X.m3_trellis` + `X.m3_suh` + `X.m3_svh` (`paw.format_version=3`, `x3_rewrite=mul1-v1`, `rht_block=1024`);
   `token_embd` Q5_K, `output` Q6_K; NO expert / indexer / hc_* / ple / mtp tensors (a dense sibling of the 125B).
3. BLOCKER: `src/model/registry.cc:13-19` lists exactly three families - `qwen4exp`, `lfm2moe`, `deepseek41` - and
   otherwise `throw std::runtime_error("unsupported architecture " + arch)`. Every local branch that carries that
   file (main, served, dsv41, e16, e17, e18, filler, fix/cpu-empty-y, refactor/engine-blocks) has the same three, so
   `paw-dense` exists only as a name in docs/04-architecture.md:79. Nothing - server, tk-bench, xslot - can open
   this file today, so there is no 1-lane vs 8-lane number to take. NOT built, per the brief.
4. What is family-agnostic and would work the day a family exists: lanes = `TRUSS_SLOTS` (src/engine/options.cc:55 ->
   options.h:35; src/api/truss_c.cu:77,291 `truss_slots()`; server/engine.py:76-94 one permit per free slot, the
   engine runs the slots itself); the cross-slot pass = `TRUSS_XSLOT` + `Pipeline::xrows` (pipeline.h:47,
   pipeline.cu:125-130) driven by tools/tk-bench/xslot.cu (`--pp2` = `TRUSS_XSLOT_PP2`), the I10 path.
5. Also already there: `formats/binder.h:28,52-67` resolves a requested `name` to `name.m3_trellis` by itself, and
   `src/blocks/linear.h:18` includes `kernels/trellis/dense/trellis_dense.h`, so `blocks::Linear` already runs the
   trellis-dense matvec; the FFN is plain `ffn_gate/up/down` = `blocks::DenseFfn` (as in lfm2moe/weights.cc:36-38).
   Missing = one `src/model/pawdense/` family (hparams from the `paw-dense.*` keys, the tensor names of
   qwen4exp/weights.cc:40-58 minus indexer/hc/ple/experts, plus `post_attention_norm`, the 4-section rope and the
   mul1-v1 rewrite) and one registry line.
6. Proxy measurable today without a family: `tools/tk-bench/trellis_dense_bench.cu` (built:
   `build-dsv41/tk-bench-trellis-dense`) times that matvec on THIS file's real matrices at n = 1, 4, 8, 16 rows.
   Decode of a dense model with no misses IS these matvecs, so the n=1 -> n=8 ratio is the ceiling on the 8-lane
   aggregate. Numbers in docs/lanes/i12-results.md.

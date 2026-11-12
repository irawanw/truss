# I5 — the batched cross-slot mixer under TRUSS_XSLOT (setup; no numbers yet)

Written 01:20 by the I5 executor. **No window has been run for I5** — this file describes what is built and what the
window measures; every number in it will come from the window run, which overwrites this file. Stage brief:
`docs/LANES-EXECUTOR.md` Stage I5. Previous stage: `docs/lanes/I4-results.md` (teacher gate + layer bisect).

## What I5 changed (built, not measured)

`TRUSS_XSLOT` (`Options::xslot`) already carries T rows — row t = one step of slot `row_slot[t]` at `row_pos[t]` —
through one decode pass. Until now the three stateful blocks ran their state kernels **once per row** (the existing
kernels at T=1), so a pass at S=8 issued 8x the mixer launches. I5 adds a second mixer mode, chosen by
`Options::xslot_mixer` (env `TRUSS_XSLOT_MIXER`, default 1 = batched; `0` = the I3 per-row path, kept for the A/B):

| block | batched form (one launch for the whole chunk) | how a row finds its own state |
|---|---|---|
| GDN | `gdn::prepare_rows` (conv + state shift + L2 + gates) and `gdn::delta_rule_rows` | `state_by_slot[row_slot[t]]`, `conv_by_slot[row_slot[t]]` |
| DSA | `dsa::rope_table` (per-row positions), `prepare_qkv_rows`, `prepare_index_rows`, `select_rows`, `attention_rows` | `KvCache` / `idx_k` / `idx_partial` tables indexed by slot |
| PLE | `ple::apply_rows` (norm + conv + hist shift) | `hist_by_slot[row_slot[t]]`; the gather stays per row (host-side O_DIRECT table read) |

Mechanism: a **device table indexed by slot** (`src/blocks/slot_ptrs.h`, `SlotPtrs<T>` / `SlotTable<T>`), not
`base + slot * stride`, because each slot's buffers come from their own `cudaMalloc` and are not contiguous. The
tables are staged once and only re-copied when a pointer actually moves (a verify window flips GDN's recurrent
buffer), so in steady state they cost nothing.

Bit-exactness discipline: every batched kernel replicates the per-row (T=1) arithmetic — same tiles, same accumulation
order. Where a row cannot share the grid shape with the others:

* attention runs the split path with `gridDim.z` = the split count of the **longest** row; a row's splits past its own
  count iterate zero cells and store the neutral state (`m = -INFINITY`), which `combine_kernel` skips, so each row's
  merge order is exactly what a one-row call would give it.
* `select` cannot batch across slots (its score kernel shares one `idx_k` tile across 16 queries), so `select_rows`
  takes the identity path — a row of ≤ `TOP_BLOCKS` blocks keeps every block and needs no scores — in one launch, and
  falls back to the ordinary one-row `select` for any longer row.
* `attn_mq_kernel` is deliberately never used for a cross-slot pass: it shares one cache base and one tail range
  across its MQ rows, which is wrong when rows sit in different slots at different lengths.

Nothing outside `TRUSS_XSLOT` changed: with the option off no table is built and no new kernel is reached;
`libtruss.so` is not relinked (`truss_engine` is static), so the served `pm2 truss-x31-2gpu` (:8113) is untouched by
the build. Built `build-dsv41/tk-bench-xslot` at 01:16, CPU only.

## Bench: the `solo2` arm (I5 step 2, the noise floor)

I4's gate could not say what "different" is worth: `max_logit_diff` was already 1.28 at S=1, where the batched arm
carries exactly one row. `tk-bench-xslot --solo2` (implies `--teacher`) runs the **solo arm a second time** — same
slots, same prompts, self-fed — and compares run 2 against run 1 per row and step: both argmax ids, both top1-top2
margins and `max |logit diff|`, written with the teacher gate's columns to `xslot-solo2.csv` next to
`xslot-gate.csv`. That distribution is the bench's own run-to-run noise, and from now on it is the floor the mixer's
numbers are read against (planner rule: teacher mismatches allowed only with solo margin < 0.1, and the S=8
`max_logit_diff` distribution must not exceed solo-vs-solo's).

## The window

`tools/lanes/window_i3.sh` (reused, as the brief says) now defaults to I5: raw `/tmp/lanes/i5`, report
`docs/lanes/I5-results.md`, `TEACHER=1`, `DUMP=none` (the layer bisect stays available with `DUMP=all`). It runs the
bench **once per mixer arm** — `MIXERS="1 0"` — each into its own log/section directory (`/tmp/lanes/i5/m1`,
`/tmp/lanes/i5/m0`), with the same served env, prompts, `SIZES=1,2,4,8`, `STEPS=64`, `PLEN=1024`, plus `--solo2`, and
merges the two reports into this file. Arms per S: `solo` (S separate passes), `xrows` (one cross-slot pass under that
arm's mixer), `solo2` (noise floor). Safety frame unchanged: it builds nothing, stops and restarts
`pm2 truss-x31-2gpu` with `finish()` on every exit path, caps the run with `job-capped`, and touches GPUs 1+2 only.

```
TEACHER=1 timeout 1800 bash tools/lanes/window_i3.sh          # both arms (batched then per-row)
MIXERS=1 LOGD=/tmp/lanes/i5-b DUMP=none timeout 1800 bash tools/lanes/window_i3.sh   # one arm only
```

## What the run has to answer

1. Is the batched mixer exact? Row r of the batched pass vs slot r decoding alone, teacher-fed, at every S — with the
   `solo2` distribution as the yardstick, not zero.
2. What is the mixer worth? `xrows` vs `solo` ms/pass at S=8 under `MIXER=1`, against the same numbers under
   `MIXER=0` (I4 measured 6.23 ms/pass at S=8 per-row vs 2.58 ms at S=1, speedup 2.83x, agg 131.6 vs 46.5 tok/s).
   The `mixer` section per pass is the direct read.
3. Does batching cost anything at S=1, where the per-row path is one call anyway?

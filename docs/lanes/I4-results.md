# I4 - is the cross-slot gate inexact because of a BUG or of fp reduction order? (setup, static findings)

Written by the executor 2026-11-13 00:40. **No numbers here - the window has not run** (the brief: do not run windows;
this stage delivers the gate mode, the bisect and the window flag, and rings `I4 READY`).
Stage I4, `docs/LANES-EXECUTOR.md`. I3's measured table stays in `docs/lanes/I3-results.md` (S=8 cross-slot pass
60.319 ms vs 172.077 ms of solo passes, 2.85x, agg 132.6 vs 46.5 tok/s; gate S1 OK(0), S2 1/128, S4 1/256, S8 29/512).

## What is in place

**1. The teacher gate (`tk-bench-xslot --teacher`).** Every step feeds BOTH arms the solo arm's token, so a mismatch
cannot cascade. For every row and step the bench writes `xslot-gate.csv` (next to `sect.csv` in the raw directory) with
`S,row,step,solo_tok,x_tok,solo_host_top1,solo_margin,x_host_top1,x_margin,max_logit_diff,match` and prints, per S:

```
xslot: S=8 teacher rows=512 mismatches=N margin_lt_0.05=A margin_gt_0.5=B host_argmax_agree=C \
       max_solo_margin_of_mismatch=.. max_logit_diff_all=.. max_logit_diff_of_mismatch=..
xslot: S=8 teacher verdict EXACT | REDUCTION ORDER | MIXED | BUG
```

`BUG` = at least one mismatch whose solo top1-top2 margin is > 0.5 (the brief's rule). `REDUCTION ORDER` = every
mismatch has a solo margin < 0.05. `host_argmax_agree` counts mismatches where the host top-1 of the two arms is
actually the same id - i.e. the flip came from the device argmax kernel's tie handling, not from the logits.
The gate runs after the timed xrows arm and before the solo baseline; the section counters are reset after it, so it
never touches a timed number.

**2. The layer bisect (`TRUSS_XSLOT_DUMP`).** `all`, `none` or a comma list of GLOBAL layer indices. After the gate
found its first mismatching step k, the bench replays BOTH arms to steps k-1 (control) and k with the teacher tokens
and captures each row's residual after every layer through the engine's `LayerHook`, then prints

```
xslot: S=8 dump step=35 layer=L max_abs_diff=.. worst_row=..
xslot: S=8 dump step=35 FIRST LAYER OVER 1e-2: layer=.. row=.. diff=..
```

The first layer over 1e-2 (the fp16-activation floor) names the block; if no layer crosses it the flip is reduction
order. `TRUSS_XSLOT_DUMP_DIR` also writes the raw rows to `xdump-S<s>-step<i>-l<L>-r<r>-{solo,xrows}.f32` (40 KB each).
Engine plumbing added for this: `LayerHook` now reaches `Pipeline::xrows` -> `Stage::run_rows` -> `Model::layers`
(`src/engine/pipeline.{h,cu}`, `src/engine/stage.h`, `src/engine/stage_seq.cu`); every timed pass still passes
`nullptr`, `TRUSS_XSLOT` still defaults off, golden unchanged. Note the hook makes `layers()` run the unfolded
`hc_->combine` instead of the folded one, so both arms of a dump are captured under identical settings.

**3. The window.** `tools/lanes/window_i3.sh` now defaults to I4: `TEACHER=1` (adds `--teacher`), `DUMP=all`
(`TRUSS_XSLOT_DUMP`, raw rows to `$LOGD/dump`), `LOGD=/tmp/lanes/i4`, report `docs/lanes/i4-results.md` - so the I3 run
is not overwritten (the W2-fix lesson). `TEACHER=0` reruns the I3 gate into `/tmp/lanes/i3`. Everything else is the
I3 frame unchanged (GPUs 1,2 only, pm2 stop/start pair with the restore trap, `wait_ram`, `job-capped`, 1800 s self
timeout, builds nothing, rings `I4 DONE`/`I4 BLOCKED` in `docs/lanes/doorbell.txt`). Launch:

```
cmake --build build-dsv41 --target tk-bench-xslot -j 8          # CPU only, done 00:14, binary rebuilt
TEACHER=1 timeout 1800 bash tools/lanes/window_i3.sh            # the planner launches this
```

## Static findings (two read-only audits, no GPU work) - what the gate should confirm

**Ruled out with evidence** (do not re-chase): the per-row loops of the three stateful blocks are argument-for-argument
the solo `T=1` calls - `attn_dsa.cu:78-105` passes per-row bases (`blocks + t*TOP_BLOCKS`, `n_blocks + t`, `cs_t`,
`qfull + t*H*2*D`), `p = rows->pos_h[t]` feeds rope/cell index/`b_lo`/`ld`/`seen`, `Slot & R = s_[rows->slot_h[t]]` for
DSA `kv`, GDN `conv`/`state()` and PLE `hist`/`tail_`; `scratch_per_row()` covers the buffers at T rows. The dense and
MoE math is row-invariant for T <= 8 (`q8_gemv.cu:20-22` `mma_split` from the shape only, `GEMV_ROWS = 8`,
`head.cu:36`, `moe_window.cu:21` "fixed reduction orders, no float atomics"), and `fuse_route` (`blocks/moe.cu:62`)
never fires for this model. **Keep the bench at S <= 8**: at T=9..32 the kernel family itself changes (`moe_window.cuh:13`).

**Leading suspect (fp noise, not a bug)** - the CPU-tier/GPU expert split is planned over the WHOLE window:
`moe_serve.cu:63-95` builds `dist`/`elig` over `n = j.T*K_` entries and `moe_serve.cu:90-94` takes
`best_m = lround(o_.pcie_frac * ne)` of the distinct CPU-eligible misses in that window, so `ne` and the ordering change
with T: an expert a row routes to can be computed on the CPU solo and on the GPU batched. The tiers are not bit-equal
by design (`src/cpu/expert_trellis.h:6`: "same numbers up to summation order"). Served/bench config has it live
(`TRUSS_CPU_TRELLIS=1 TRUSS_CPU_DYNAMIC=1 TRUSS_PCIE_FRAC=0.2`), and the residency machinery around it is per stage and
keyed on the previous pass, not on a slot (`expert_store_ring.cu:91-159` eviction, `moe_serve.cu:15-16` usage bumps T x
per pass, `moe_serve.cu:142-152` hint prefetch over all rows, `stage_seq.cu:127` `kv_reserve(pmax + 1)` vs run_chunk's
`pos0 + T`). Expected signature: teacher mismatches with solo margin < 0.05, max |logit diff| ~1e-5, the dump showing
the difference first in a routed (MoE) residual and growing through the later layers.
**A/B that proves it**: rerun the gate with the CPU tier off - `CPU_TRELLIS=0` is an env override in the window now
(`CPU_TRELLIS=0 DUMP=none SIZES=8 TEACHER=1 LOGD=/tmp/lanes/i4-ab timeout 1800 bash tools/lanes/window_i3.sh`).
Do NOT set `TRUSS_PCIE_FRAC=-1`: that arms the wall-clock fit (`moe_serve.cu:84-89`), which is genuinely
non-deterministic run to run.

**Real bugs the audits did find** (not the measured mismatch, and all outside the bench's path today):
`pipeline.cu:142-143` `m.select(row_slot[0]); m.settle()` settles only row 0's slot, and `stage_seq.cu:114-115` guards
only row 0's `SlotState::open` - so a cross-slot pass next to a verify window would leave another row's deferred accept
unapplied; `run_rows` also skips `d->flush()` and `moe_->after_chunk_aux()` (drafter + pinning only). The PLE read-ahead
ticket is one stage-global `(pos0, slot)` key (`ple.cu:44,71-72`) - today `model.cu:176` skips arming it for xslot, so
it costs the prefetch, not correctness. `moe_serve.cu:35-56` route tail skip would silently drop a non-resident
expert's term if it were ever armed (`TRUSS_SKIP_WEIGHT`, off in this config).

## Step 3 - batching the GDN and attention decode: BLOCKED until the gate reads EXACT or all-margin<0.05

Per the brief this waits for the gate. The shape when it is unblocked: one launch for the GDN conv + delta-rule over
rows with a per-row state pointer array (`state[row_slot[t]]`, which needs `GDN::state(slot)` to stop returning one
pointer), and one attention decode launch with a per-row KV base + length array; the DSA index/select path already
takes per-row blocks and would need the same treatment. I3's mixer section (97.633 ms/pass at S=8, 8x the launches of
a solo pass) is the pessimistic bound it has to beat.

## Deviations from the brief

- The teacher gate keeps the bench's own solo reference (the same prompt, slot decoding alone) as the teacher, so the
  "solo arm's token" is the token the reference phase produced; both arms then see identical inputs by construction.
- The dump captures the residual after every layer of both arms rather than only `TRUSS_XSLOT_DUMP=<one layer>`, so one
  pass names the block; the comparison is per row of `xrows` vs the same slot's solo pass, exactly as specified.
- Prompts are the eight E2/W1 stage-1 files (the brief's `data/prompt_code4k.i32` does not exist), as in I3.

# I10 notes — can stage 0 of group B run while stage 1 of group A runs?

**(a) Yes — the machinery already serves two threads on two stages.** A stage is held only while its work is ENQUEUED
(stage_seq.cu:298-322 acquire/release; stage_lock.h:31-68), so thread A can hold stage 1 while thread B holds stage 0;
`prompt()` runs the front stage on its own thread exactly this way (pipeline_slots.cu:167-232). The hand-off is ONE
pinned slot with a handshake: the producer spins `next->taken >= handed` and waits `next->in_taken_` before writing
`out_host_` (stage_seq.cu:157-164), the consumer spins `prev->handed > taken`, waits `out_ready_`, H2Ds, records
`in_taken_`, `taken++` (stage_seq.cu:148-154) — B's D2H cannot land on A's rows. Order is the ticket: the last stage
is granted only in hand-off order (stage_lock.h:39-48, turn = taken+1) and xrows carries `ticket = handed` from its
own front pass (pipeline.cu:139-145), so B's stage-1 pass is not granted before A's has taken A's hand-off. Buffers
need nothing: `small_.res`/scratch are per stage (stage.cu:141-150) and the lock keeps one pass enqueued per stage —
the ping-pong shape; the two groups' rows name disjoint slots (RowMap + SlotPtrs pick per-row slot state on the
device). Two hazards: (1) `xrows` runs `head()` in a SEPARATE hold after the pass (pipeline.cu:148-152), so the other
group's last-stage pass can slip in between and rewrite `small_.res` under A's head; (2) the last stage has NO device
guard (pipeline.h:133-140) — each driver thread must `cudaSetDevice` its last device itself.

**(b) Doorbell per stage, CPU pool single-owner.** Each stage has its own `MoeExec` — driver thread, job deque,
per-store-layer bells, seq counter (moe_exec.h:207-217, moe_driver.cu:34-146) — so both stages ringing at once is
fine, and each stage's `wait_plan` gates only its own stream (doorbell.cu:30-44). The pool is shared by a split
(pipeline.cu:48-55 `StageSpec{... pool, pool_mu}`; moe_exec_state.h:21-22) and `serve()` holds `pool_mu` from
`pool->start()` to `pool->wait()` (moe_serve.cu:144-147, 245); the fetch path takes `lock_pool()` too
(moe_exec.cu:211). Nothing corrupts if both ring: the second driver blocks on `pool_mu` BEFORE raising need_copy/plan
(moe_serve.cu:192-194), so its GPU spins longer in wait_plan and the two stages' CPU experts serialize on the same
workers — a throughput cost (the ping-pong's win shrinks by whatever the CPU tier needs), not a correctness one.

**(c) Smallest safe change:** run `head()` inside the last stage's hold — enqueue it right after `run_rows` under the
same `Held<Stage>` — when the caller says this pass is one of two ping-pong groups: `Pipeline::xrows(..., bool pp2)`,
allowed by `Options::xslot_pp2` / TRUSS_XSLOT_PP2, both default off, so the single-thread path and golden are
unchanged. No new buffers, no lock changes. The bench drives A and B from two threads, each with the last stage's
device current and its own logits buffer, stream and event.

## (d) I10b: why pp2's output is wrong (06:40: 44.4 ms/pass, gate 330/512, teacher 47/512)

The shape of the failure first, because it decides which suspects are possible: 47 of 512 teacher rows mismatch, spread
over BOTH groups (group A 12, group B 35) and every step bucket (6,6,5,7,3,6,9,5); `xt.i1 == st.i1` never (no ties);
worst `max_logit_diff` 22.6 with solo margins up to 13; first at row 4 step 0. An off-by-one in slots, positions,
buffers or report index would break ~all 256 of group B's rows, deterministically, at step 0. This is one pass in N
reading something the other pass changed.

**(a) head hazard — KILLED as the cause, and the head is where (c) put it.** `head()` is enqueued under the same
`Held<Stage>` as `run_rows` (pipeline.cu:146-152 `head_in_hold`), it reads `cur_.res` on the stage's own stream
(stage_seq.cu:186-192), and the other group's H2D into that same `cur_.res` is stream-ordered behind it. Each group
has its own `plg[k]` (xslot.cu:737) and waits its own `pev[k]` recorded on `f.stream()` = the LAST stage's stream
(pipeline.h `stream()` returns `m_->stream()`), so no group can read the other's logits.
**(b) next-token feed — KILLED.** `ptok`, `pnd`, `pnh`, `pcur` are per-group vectors and step i feeds `pcur[k][r]`,
this group's own argmax of step i-1 (xslot.cu:788, 812); no shared host copy exists to go stale. Now asserted, not
just read: the feed check in the fix.
**(c) hand-off order — KILLED.** With two producers the guard `next->taken >= handed` (stage_seq.cu:157-160) still
means "the consumer took every hand-off I wrote", and StageLock grants the last stage only at `turn == ticket`
(stage_lock.h:39-48, turn = taken+1), the scan passing over waiters that are not eligible yet, so each producer's
`ticket = handed` read inside its own front hold (pipeline.cu:145) is a total order. B's front pass does queue behind
A's consume - that is the pipeline, not a bug.
**(d) per-row slot/pos — KILLED for the batched mixers.** `gdn.cu:31-100` builds `state_ptrs_`/`conv_ptrs_` over all
slots and indexes them by `rows->slot` = the pass's `row_slot` (block.h:31, model.cu:189-224); `pos[t] =
seq_pos_[row_slot[t]]` per row before any hold (pipeline.cu:140). B's rows name slots 4-7 and their own positions.
**(e) teacher gate index — KILLED.** `row = k*G + r` indexes `solo_h[i*step_vocab + row*n_vocab]` and `ref[row]`
(xslot.cu:818-821); the same code on one group (the xrows arm of the same load) reports 5/512.

**The cause is the expert ring: one per-stage resource, and pp2 puts two passes on one stage's compute stream.** A
pass is enqueued whole under the stage lock, so the stream is A(0..23), B(0..23), A'(0..23), ...; the stage's driver
serves jobs in exactly that order (moe_paths.cu:52-56 push, moe_driver.cu:104-119 FIFO) and `serve()` issues that
job's ring copies (moe_serve.cu:162) - so the copies for B's layer l are issued while A's ENTIRE pass is queued and
has run nothing, and `ring_put` may take a slot A's queued layers still read. Wrong weights, wrong logits, either
group, any step: that is the 47/512. The order that is missing is the gate I7h built for exactly this sentence
("a queued window kernel of an earlier layer may still read a slot ring_put() is about to overwrite"):
`run_doorbell` records the pass's compute point on the compute stream (moe_paths.cu:27-37) and `serve()` waits the
copy stream behind it (moe_serve.cu:161, expert_store.cu:344-347), so B's copies wait behind B's own point - which is
behind every kernel of A's queued pass. It is off by default (moe_exec.cu:24-28, TRUSS_DOORBELL_SERIAL unset), so the
I10 window ran pp2 ungated. A gate behind the END of the newest pass would order more, and cannot be used: the GPU is
blocked in this layer's `wait_plan` by then, so the point would never be reached.

**Fix, behind TRUSS_XSLOT_PP2 (still default off).** `MoeOptions::copy_gate` (moe_exec.h:58-62) set from
`Options::xslot_pp2` (options.cc:63-67) forces `serial_gate_` for the stage in the MoeExec constructor, before
`setup_doorbells()` starts the driver thread (moe_exec.cu:30-36); `serial_go_` stays as the env left it - the gate is
what closes the window and go would spend the wait_plan overlap. The gate's event ring goes 2 -> 4 slots
(moe_exec_state.h:39-43, `seq & 3` in moe_paths.cu:34-36 and moe_serve.cu:161): with two driver threads the pass two
ahead has the same parity as the one `serve()` is about to gate on and would rewrite it. Bench, host-side only: the
feed check (xslot.cu:776-779, 789-796, 815) asserts every step that the token a group fed is that group's own previous
argmax, and prints `xslot: S=8 pp2 feed check rows=... bad=N`. Expected cost: the copies now wait behind a pass's
compute point, so 44.4 ms should rise; the two groups' events also share the last stage's stream, so each group's
event waits for the other's already-enqueued stage-1 work. If I10b's teacher gate still shows a mismatch with a big
solo margin, the ring is not the whole story and the next suspect is `adapt_tick`'s `store_->admit()` (moe_exec.cu:227)
running between two groups' passes.

## (e) I10b: residency budget that fits BOTH cards at NCTX = 65536 (8 slots x 8192 positions)

Per device, from the load lines. `/tmp/lanes/i10/pp/xslot.err` (NCTX=196608, EXPERT_GB=13, ran clean) and
`/tmp/lanes/i11/e20/xslot.err` (NCTX=65536, EXPERT_GB=20, OOM at expert_store_util.h:61 = `cudaMalloc` inside the
store's own allocation, after "ring 4.00 GiB ... hot 15.78 GiB"):

| GiB per device | device 1 (front, layers 0-23) | device 0 (last, 24-47 + head) |
| --- | --- | --- |
| CUDA context, before the stage | 0.58 | 0.61 |
| dense weights | 1.98 | 2.59 |
| buffers + state incl. KV @65536 | 1.10 | 1.10 (same KV shape; 1.93 at @196608) |
| expert store = EXPERT_GB (ring 4.00 = 2 slots 0.66 + prompt buffers 2.93; hot = the rest) | E | E |
| **total** | **3.66 + E** | **4.30 + E** |

Cards are 24576 MiB = 24.00 GiB (RTX 3090, NVML total); 600 MB headroom = 0.59 GiB, so the binding device (device 0,
the last stage: it carries the head and 0.64 GiB more weights) allows `E <= 23.41 - 4.30 = 19.1`.

| EXPERT_GB | device 0 total | headroom on device 0 | verdict |
| --- | --- | --- | --- |
| 13 (every window so far) | 17.30 | 6.70 GiB | fits, 8874 of 24576 experts resident |
| 18 | 22.30 | 1.70 GiB | **recommended** |
| 19 | 23.30 | 0.70 GiB | the arithmetic maximum, but see below |
| 19.5 | 23.80 | 0.20 GiB | below the 600 MB floor |
| 20 | 24.30 | -0.30 GiB | does not fit (and e20 died on device 1 at 23.44 already) |

**Use TRUSS_EXPERT_GB=18.** 19 is the largest that the load lines say fits with 600 MB spare, but the e20 attempt
OOMed at 3.66 + 19.78 = 23.44 GiB on device 1 - within ~130 MB of where 19 would put the *other* device - so 18 is
the value to launch, and it still nearly doubles residency: hot 14.0 GiB per stage against 8.78 at 13, about 7000
experts per stage (2.04 MiB each) instead of 4403/4471, ~14000 of 24576. NCTX=65536 costs nothing extra in the load:
`n_ctx` is a bench argument, not an arm argument, and the KV it saves (1.93 -> 1.10 GiB per device) is what pays for
the experts. The budget assumes the bench has the cards to itself, which is what the e20 numbers show it had.

## (f) I10c: every per-stage buffer one pass writes and a later queued kernel of the same stage reads

The shape that matters first. One stage has ONE compute stream (`Gpu::s`, src/engine/gpu.h:18-23) and the stage lock
(src/engine/stage_lock.h:21-69) makes a whole pass enqueue atomically, so with pp2 a stage's stream is

    A0 A1 ... A23 | B0 B1 ... B23 | A'0 ...            (a pass is enqueued whole, under the hold)

and the stage's single driver thread (src/runtime/moe_driver.cu:88-146) serves the job FIFO in that same order. Two
consequences decide everything below:

* when the driver starts serving job **B_l**, the GPU has already executed **every kernel of A's pass** - B_l's
  doorbell is published by B_l's own publish kernel (src/runtime/doorbell.cu, `publish_kernel`), which is
  stream-ordered behind all of A;
* so anything the driver writes **for the job it is serving** is safe, and anything it writes **for the future**
  (hint prefetch, claims, admissions, the E7 refill) races with kernels that are already queued and have not run.

| per-stage object | single-buffered per stage? | can pass B's work overwrite it before A's queued kernel reads it? | file:line |
|---|---|---|---|
| stage scratch (`Gpu::sc`), `Stage::cur_.res/extra/moe_ws`, `MoeExec::window_ws_`, the `b.d_mids` copy inside `wait_plan_kernel` | yes | **no** - all written at enqueue time on `g_.s`, so stream-ordered with the readers | src/engine/gpu.h:22-31, src/engine/stage.h, src/runtime/moe_paths.cu:69-70 |
| the Bell: mapped `ids/pred/mids/w/x/y` + the `doorbell/plan/need_copy/go/cpu_done` words + `seq` | yes, one set per store layer | **no** - the writer of B_l starts only at B_l's doorbell, i.e. after all of A ran on that stage | src/runtime/moe_exec_state.h:32-45, src/runtime/moe_paths.cu:26, src/runtime/moe_driver.cu:113-119 |
| `b.seq` / `cpu_rows_` / the join's `bells_[l].seq` | yes | **no** - plain (not atomic) members, but the stage hold serializes the two groups' enqueueing, so the counters cannot interleave | src/runtime/moe_exec.cu:199-205 |
| cross-stage hand-off `out_host_` + `handed/taken/in_taken_/out_ready_` | yes | **no** - producer waits `next->taken >= handed` and then on `next->in_taken_` before reusing the buffer; checked for the A/B interleave | src/engine/stage_seq.cu:147-164 |
| route ids / counts / gathered rows, the mixer's RowMap/SlotPtrs, per-slot engine state | per stage scratch / per row | **no** - scratch is stream-ordered, the row state is disjoint by slot ((d) already) | src/runtime/moe_paths.cu:21-77 |
| **the ExpertStore ring slots and their device meta tables** | one ring per stage | **YES - this is where pass B's driver work overwrites what pass A's queued kernels read** | see the table below |

### the copy stream (`ExpertStore::copy_`) is the only writer that is not ordered behind the queued kernels

| writer | reaches `copy_` | ordered behind the queued compute? |
|---|---|---|
| `fetch` demand copies (ring.cu:353-375 `ring_put` -> ring.cu:201 `cudaMemcpyAsync(..., copy_)`) | yes | **only when the gate is on**: `wait_compute` at ring.cu:319 runs only if `compute != nullptr`, and the doorbell path passes `nullptr` (src/runtime/moe_serve.cu:162); what orders it is `store_->gate(b.serial_ev[j.seq & 3])` (src/runtime/moe_serve.cu:161) with the event recorded by the compute thread at this call's own enqueue point (src/runtime/moe_paths.cu:34-36). That is the I10b fix, and it is correct: behind B_l's point sits every kernel of A. |
| `prefetch_hint` (ring.cu:488-511), called at src/runtime/moe_serve.cu:226-231 when `HINT_K>0` | yes - `ring_put(next, e, true)` -> copy at ring.cu:201, meta upload at ring.cu:505-507 | **NO gate.** It writes the NEXT layer's slot *and* re-uploads the next layer's device meta table (`ring_meta[p]`) - and with pp2 that layer's kernel of pass A is already queued and reads both. |
| `claim` (ring.cu:391-401), called at src/runtime/moe_serve.cu:245 when `ADMIT_IDLE>0` | `ring_put(l, e, true, /*copy=*/false)` -> `advance()` **evicts** (ring.cu:161-170) | **NO gate, and no eviction protection at all** (`hint=true` only checks `protect_layer_`/`protect_`; a demand/claim put skips the check). |
| `claim_issue` (ring.cu:403-419) | data copy at ring.cu:407, meta upload at ring.cu:417 | **NO gate.** |
| `admit_step` (ring.cu:445+) -> `claim_issue` | yes | **NO gate**, and it runs from the driver's SPIN loops - src/runtime/moe_driver.cu:100-101 (waiting for the next job) and :117-118 (waiting for this layer's doorbell) - i.e. at an arbitrary point inside the queued two-pass window. |
| `pin_step` (ring.cu:274+, the E7 refill), same spin loops | moves `ring_hi_`, `drop()`s FIFO entries, queues claims whose copies go through `claim_issue` | **NO gate.** |
| `admit` (ring.cu:218-228) | yes | gated: `wait_compute` at ring.cu:223. Reached from `MoeExec::adapt_tick` (src/runtime/moe_exec.cu:273-297) on the *enqueueing* thread, so its event is that thread's own stream point. |
| `begin_stream` (src/runtime/expert_store.cu:349-353) | drops entries | gated: `wait_compute` at :353, also on the enqueueing thread. |
| `acquire` meta upload (src/runtime/expert_store.cu:442-461) | yes | safe: it uploads layer `l`'s table and the only reader is layer `l`'s kernel, enqueued after the call, which then waits on `copied_[l%2]` (:459). |
| `reclaim` (ring.cu:110-124, via `MoeExec::kv_reserve` -> src/engine/stage_seq.cu:135) | **no device write** - host bookkeeping only (`drop`, `head_`) | safe by itself; it only makes an expert non-resident so a later (gated) `fetch` re-copies it. |

And the eviction protection that the hint path does have is scoped to **one layer of one group**: `ring_put(hint=true)`
refuses a slot only if it would evict an expert in `protect_` for `protect_layer_` (ring.cu:149-161), and those are set
by the LAST `fetch()` call to that call's layer and ids (ring.cu:346-348). Under pp2 the queued readers span two whole
passes whose routed ids differ, so a hint put for A's layer l+1 may evict a slot that A's layer l+9 or any layer of
pass B (both already queued) reads.

### verdict

The only per-stage objects that pass B's driver work can overwrite before pass A's queued kernel reads them are the
**ring slots and the device meta tables**, written on `copy_` by `prefetch_hint`, `claim`/`claim_issue`, `admit_step`
and `pin_step` - all four ungated, and all four live in the served config (`HINT_K=3`, `ADMIT_IDLE=64`,
`PCIE_FRAC=0.2`). The demand-fetch gate I10b added covers exactly one of the five writers, which is why pp2 stayed at
49/512. The hst config of I10c switches all four of the others off, so arm x0 is a clean test of this list.

### what the fix would be (for the lane after the A/B)

Double-buffering the ring per pp2 group parity is the general answer but expensive (the ring is the whole budget).
The cheap correct version: while the pp2 gate is on (`MoeOptions::copy_gate`), make the ring **immutable while a pass
is in flight** - skip `prefetch_hint`, `claim`/`admit_step` and the `pin_step` refill (src/runtime/moe_serve.cu:226-246,
src/runtime/moe_driver.cu:100-101 and :117-118) and let the gated demand `fetch` do all the movement. Cost: the
speculative overlap is gone on the pp2 path only; the single-group path keeps everything. If x0 comes back EXACT and
x1 does not change it, that is the change to make.

## (g) I10c MEASURED (planner's window, /tmp/lanes/i10c2) - the A/B did not exclude the copies, because hst is not copy-free

Window result (both arms, one load each, pp2 = 2 threads x 4 rows, NCTX=65536, EXPERT_GB=18, STEPS=32):

| arm | env | single-pass teacher (the in-run xrows control) | pp2 teacher | pp2 pass_ms |
|---|---|---|---|---|
| x0 | hst (`HINT_K=0 PCIE_FRAC=0 ADMIT_IDLE=0 TRUSS_SPLIT_T=0`) | **EXACT 0/256** | **BUG 35/256**, `margin_gt_0.5=30`, `max_logit_diff=26.10`, `max_solo_margin_of_mismatch=14.91`, `host_argmax_agree=0` | mean 97.910 (min 78.9, max 135.3) |
| x1 | x0 + `TRUSS_DOORBELL_SERIAL=1` | **EXACT 0/256** | **BUG 24/256** | - |

So the same process, the same config, the same buffers: ONE pass on a stage is bit-exact, TWO queued passes on that stage are not, and the corruption is large (26 logits), not 5e-5 placement noise. The planner's reading stands: **not** the hints, **not** the dynamic split, **not** the demand-fetch ordering, **not** the doorbell/`serial_gate_` ordering (x1 changes the count 35 -> 24, i.e. it moves the timing, it does not fix it).

### The trap in the A/B: hst does NOT stop all ring writers

`HINT_K=0` kills `prefetch_hint`, `PCIE_FRAC=0` kills `fetch`'s demand `ring_put`, `ADMIT_IDLE=0` is supposed to stop the idle admissions - but the E7 refill ignores all three. From the driver's SPIN LOOPS, `src/runtime/moe_driver.cu:100-101` (spinning for the next job) and `src/runtime/moe_driver.cu:117-118` (spinning on a layer's doorbell word):

```
if ((admit_idle_ > 0 || store_->pin_pending()) && i % 64 == 0)   // the link is ours (and E7's refill)
    dbg_phase_ = 8, store_->pin_step(), store_->admit_step(), dbg_phase_ = 1;
```

`ADMIT_IDLE=0` only removes the `admit_idle_ > 0` term; `store_->pin_pending()` keeps both calls alive for as long as the E7 refill has bytes left, and `pin_fill` is set in doorbell mode from `TRUSS_PIN_FILL` (src/engine/options.cc:74 -> src/runtime/moe_exec.cu:59 `z.pin_fill = o_.doorbell ? o_.pin_fill : 0`). The refill runs right after a prompt, which is exactly where the pp2 warm/timed phases sit - consistent with pp2's 97.9 ms mean and the 78.9-135.3 ms spread in a config that has no hints and no demand copies.

**TOP SUSPECT: the E7 refill's `claim_issue` writes the ring slot AND re-uploads the per-layer device meta table on the ungated `copy_` stream, while both passes' kernels are already queued and unexecuted.** Chain: `moe_driver.cu:100-101,117-118` -> `ExpertStore::pin_step` (src/runtime/expert_store_ring.cu:274+, reserves the top of the ring and claims from `fill`) -> `claim` (`:391-401`, `ring_put(l, e, true, false)` - `protect_layer_`/`protect_` are NOT consulted on this path, ring.cu:149-161) -> `claim_issue` (`:403-419`): the expert's data copy at `:407` and the meta upload at `:417`. Two independent corruptions follow, and both fit a 26-logit error rather than a routing flip: (i) the data copy lands in a slot that a queued gemm of pass A (or of the earlier layers of B) is about to read, and (ii) the meta upload rewrites `ring_meta` for an expert whose slot number changes underneath an already-queued kernel, so the kernel indexes a slot holding a different expert. `I10b`'s gate cannot help: `store_->gate(ev)` is called on ONE path only, `src/runtime/moe_serve.cu:161` (the demand `fetch`), and `x1`'s `serial_gate_` likewise only orders `fetch` - nothing puts `pin_step`/`claim_issue` behind `b.serial_ev`. The eviction protection is also per-group-blind: `protect_layer_`/`protect_` are set by the last `fetch()` for ONE layer of ONE group (ring.cu:346-348) while pp2 has 48 layers of two passes in flight.

The one-pass arm being EXACT in the same process is the tell: with one pass the driver is at most one layer ahead of the GPU and the refill's puts are ~always into slots nobody has queued a reader for yet; with two queued passes the ring's free-slot choice is made from the host while 48 layers x 2 passes of readers sit unexecuted on the same stream, so a put can land in a slot whose reader is already queued.

### Runner-ups, in order, if the refill is cleared and pp2 is still wrong

1. `Stage::run_rows` -> `kv_reserve(pmax + 1, false)` (src/engine/stage_seq.cu:134) -> `MoeExec::kv_reserve` (src/runtime/moe_exec.cu:350-359): `kv_reserved_` and `kv_seg_` are ONE per stage, but each pp2 group passes its OWN `pmax`, so the stage's KV/ring boundary is decided by whichever group enqueued last and the `(R < kv_reserved_ && !shrink)` early-return keeps the larger reservation for the other group; `store_->reclaim()` un-resides entries on the host with no ordering against queued readers (only the grow path fences, `:357`).
2. `store_->signal(l, b.go, j.seq)` reuses a single pinned source word per store for every `seq`, so a second signal can overwrite the value before the first H2D has executed - only live in x1 (`serial_go_`), so it cannot explain x0, but it may be why x1 differs from x0.
3. The CPU tier's `b.x`/`b.y`/`b.mids` (mapped, one set per store layer) - I still believe these are safe under pp2 because B_l's driver work starts at B_l's doorbell, i.e. after all of A executed on that stage; if a dump shows the CPU tier's row count disagreeing with `cpu_rows_` (src/runtime/moe_paths.cu:75, read by the join at src/runtime/moe_exec.cu:199-205) then that assumption is wrong and this becomes suspect #1.

### Cheap next A/B for the planner (still pp2 + teacher gate only)

- `x2` = x0 + `TRUSS_PIN_FILL=0` (options.cc:74). If pp2 goes EXACT, the refill is the whole bug and the fix is to keep the ring immutable while a pass is in flight on a `copy_gate` stage (skip `pin_step`/`admit_step`/`prefetch_hint`/`claim` in `moe_serve.cu:226-246` and `moe_driver.cu:100-101,117-118`), not to double-buffer the ring.
- CPU-only check on the logs already on disk, before spending another window: the refill's own line in `x0/xslot.err` (search `pin fill` / `E7`) and its position relative to `phase pp2-warm` in `x0/xslot.log`; if the refill is still running when pp2 starts, the arm was never copy-free. In the log I read, `x0/xslot.err` has no `pin fill` line at all, so check whether the refill is silent-but-live (`dbg_phase_ = 8` in the driver's phase counter is the other tell).

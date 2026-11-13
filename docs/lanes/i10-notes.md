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

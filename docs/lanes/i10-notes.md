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

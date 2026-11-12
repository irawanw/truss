# I7h (planner, 04:21 box): GPU-side ordering race, not the split

## Facts (I7g, measured)

- hpa + AUDIT=3: **SPLIT_IDENTICAL** in solo-a vs solo-b. Every call sends the same entries to the CPU in both runs.
- The logits still differ: solo2 max 7.26, and the first diff is already at **row 0, step 0** (0.955).
- Static (DYNAMIC=0) is exact, but it runs at 110 ms per pass against 59 ms dynamic. In static mode the GPU always waits a long time for the CPU, so every copy lands long before anything reads it. Dynamic mode removes that slack. This fits an **ordering race that the slack hides**, not a logic difference between the modes.

## Candidates (read and check, do not code fixes for all of them)

1. moe_serve.cu:123 `fetch(..., nullptr)`: the doorbell path never calls wait_compute. Can a copy issued at serve(l) overwrite a slot that a kernel still queued or running on the compute stream reads? Think about split 24 (two GPUs, each with its own ring and copy stream) and the l+1 work.
2. The plan handoff: the host writes mids, then a release fence, then `*plan = seq`. Does wait_plan_kernel read plan and mids with volatile loads plus `__threadfence_system`, like the I7 spin fix? Check the go/need_copy read too: if need_copy is read before plan is seen, the GPU can skip the go wait.
3. Step 0 already differs, so check that the **prefill** path is deterministic (moe_paths.cu:104 uses `fetch(.., g_.s)`, plus E7 SPLIT_ROWS=2048). Quick check: does solo-a vs solo-b differ in the first logits right after prefill, before any decode step?

## ONE window question

Does forcing full ordering make dynamic exact? Add `TRUSS_DOORBELL_SERIAL=1` (debug only, default 0). Every layer then has the GPU wait `go` (need_copy = seq always, and signal go on the copy stream even with no copies), and the copy stream waits the compute stream's latest event before its copies, so wait_compute happens on the doorbell path too.

- **Exact:** it is an ordering race. Then bisect the two halves (go only vs compute-wait only) inside the same single load if the setters allow it, or with two arms.
- **Still bad:** look at candidate 3 (prefill) next.

## Window

ONE arm, hpa env + DOORBELL_SERIAL=1, GOLDEN=0, x64. Expect about 4 min. Commit, ring "I7h READY" with the launch line, then STOP. The planner launches it. Never stop pm2 yourself.

Bench budget: docs/CODE.md.

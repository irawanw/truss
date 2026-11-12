# I7c - the bookkeeping is right, the DATA is not: A/B first

I7b measured: the exactly-once audit is CLEAN (20480 checks, 0 violations - every routed expert applied once,
right weight, plan not raised over an unordered table) yet solo2 max logit diff ~20 with CPU_DYNAMIC=1
(fix 6.96 / fix2 20.33), and EXACT with DYNAMIC=0. So the plan is provably correct and a correctly-planned
expert is still applied over wrong BYTES (or the gemm reads the wrong slot). Candidates (unranked, no theory):
a ring slot read before a copy this pass's `go` does not cover (an earlier hint/prefetch's copy, HINT_K=3);
a slot evicted/refilled while a gemm still reads it; the CPU worker reading x before publish.

## A/B (window MODE=I7c, all S=8 teacher + teacher-fed solo2, served env, DYNAMIC=1 unless stated)

- `h0`  TRUSS_HINT_K=0 - no hint/prefetch allocations, hence no hint-driven evictions and no prefetch copies.
- `p0`  TRUSS_PCIE_FRAC=0 - no PCIe copies at all.
- `d0p` CPU_DYNAMIC=0 - re-confirm EXACT on this exact binary (control).
- `ck`  TRUSS_MOE_AUDIT=2 - the slot-bytes audit below, DYNAMIC=1.

## The slot-bytes audit (TRUSS_MOE_AUDIT=2)

`ExpertStore::audit_checksum` (expert_store_ring.cu), called from serve() after fetch and BEFORE the plan is
raised, sampled one layer per stage per pass (`l % 24 == seq % 24`): for every routed cold expert with a ring
slot, the first and last 4 KiB of the slot are read D2H **on the copy stream** (behind every copy issued so
far, this pass's demand/claim/admit copies included) and compared with the pinned host copy after one sync.
A slot that still differs after that was refilled under the reader or never held these bytes. Each ring slot
records how it was filled (`Layer::fill`: 0 claim, 1 hint, 2 adapt, 3 demand fetch; -1 when evicted). First
mismatch prints `MOE_AUDIT2: layer .. seq .. expert .. slot .. bytes .. fill=..: head|tail chunk mismatch at
+.. dev .. host ..`; heartbeat every 2048 checks. Caveat: the sync serializes the driver thread (Heisenbug
risk) - that is why the h0/p0 A/B runs in the same window as the primary tool.

## Golden (I7b's "why did 3 configs not run")

I7b's golden step timed out per pass: run.sh over all 10 configs needs ~6-8 min but the I7b budget
`GT=(remain-1200)/2` floored at 120 s, so only base q8 cold cold_q8 finished before the kill - cpu, kv8_slots,
split and the three mtp configs never ran (not a failure, they never started). I7c: GT floor 240, cap 540.

Gate (fix window, later): fix & fix2 solo2 max logit diff < 0.1, pass_ms reported. This window is the A/B;
the fix lands only when the A/B points at it.

Caveat on I7b's a1 result: the audit's third check reads `meta_pending(l)` AFTER fetch() has already cleared
`meta_up`, so under META_ORDER=0 it was structurally blind - a1's 0 violations does not exonerate the meta
path. What DOES exonerate it is stronger: fix/fix2 ran with META_ORDER=1 (the ordering enforced) and still
measured 6.96 / 20.33.

## Addenda (03:10 / 03:25)

Planner hint 1 -> arm `a0` (DYNAMIC=1, ADMIT_IDLE=0: the claim path off - the only dynamic-only code; exact =>
the bug is in claim/admit_step, incl. hint 2's landing-event ambiguity: `Y.ring_at == off` checks the offset,
not which claim). Hint 4 (checksum also AFTER the layer's compute event) is NOT implemented yet - ck still
checks at fetch time only.

Single-load addendum: NO knob needs a reload - `MoeExec::set_option` already switches `pcie_frac`/`hint_k`
live behind `drain_jobs()`, and `cpu_dynamic`/`admit_idle` setters landed now (serve() reads both per pass;
`admit_u_` is allocated on demand). `TRUSS_MOE_AUDIT` is read once per process (static in serve()) - the only
knob that would need a reload, and it applies to one arm (ck). What is NOT done is the bench `--arms` loop
(one load, re-set between arms, per-arm gate-CSV/log split - xslot.cu's measurement body is one straight-line
function with a single gate-log FILE*) plus the window's single-run parse; the A/B therefore still runs one
process per arm.

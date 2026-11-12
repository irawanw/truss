# I7b - the DYNAMIC split: stale meta table under an unordered upload

Measured I7: `d0` (CPU_DYNAMIC=0) solo2 max logit diff 0 EXACT, but fix=6.92 / fix2=19.66 with CPU_DYNAMIC=1.
The I7 join fix (`spin_add_mapped`, dfee772) is kept - it fixed a real hole - but it is not this bug.

## The bug

`ExpertStore::fetch()` uploads the layer's ring meta table (`ring_meta`, the (K, offset) table every expert
gemm reads) whenever `meta_dirty`, behind the copies queued so far on `copy_`, and returned
`changed || hinted_needed` - *false* when every GPU expert was already resident. The doorbell path orders the
compute stream behind `copy_` ONLY when fetch reports a copy (`signal` -> `go`, `need_copy=seq`): with
`need_copy=0` `wait_plan_kernel` proceeds straight to the gemm.

`claim()` (serve's tail, and pin fill) takes a ring slot without copying; `claim_issue()`/`admit_step()` copy
it later and upload the meta table on `copy_`. Once the copy lands, `on_device(l,e)` is true - and the
DYNAMIC split sends `on_device` experts to the GPU even when `is_cpu` says CPU. Next pass: the expert is in
the plan, `fetch()` returns false, and the gemm can read the OLD table - the entry that just changed says
"absent" - so the expert's term is zero/garbage: a 7-20 logit jump, timing-sensitive, exactly the measured
signature. The STATIC split never applies a claimed expert on the GPU (is_cpu wins), which is why
CPU_DYNAMIC=0 was EXACT. The same hole exists for `prefetch_hint()`'s upload for the hinted layer (hint list
empty or already cleared) and `admit()`'s batch upload.

## The fix

`Layer::meta_up`: every unordered upload site (fetch, claim_issue, admit, prefetch_hint) sets it; `fetch()`
clears it and reports a copy when it was set - the compute side then waits on `go`, which the copy stream
writes behind the table. `acquire()` needs nothing (it already waits on `copied_`). The I7b toggle
`TRUSS_META_ORDER=0` restores the old answer so the audit arm can reproduce the bug in one binary.

## Audit (TRUSS_MOE_AUDIT=1, moe_serve.cu)

Per (layer, pass) after the split + fetch: every routed non-skipped entry must be applied exactly once, with
its weight - by the GPU plan (`mids`) or a CPU slot - weight sums must match; and the plan must not be raised
over a meta table still unordered (`!copied && meta_pending(l)`). First 8 violations print to stderr
(`MOE_AUDIT: ...`); a1 (audit + META_ORDER=0) must print the third kind, fix/fix2 must print none.

## Window

`MODE=I7b`: golden FIRST while pm2 is stopped, GPU 1 only, twice + byte-compare; the mtp slice was missing
(TRACKER #180) - regenerated from `20260930_truss_tg/data/mtp_x3/flashnext-mtp-x3k3.gguf` (38 tensors
blk.48.* -> blk.8.*, KV `truss.mtp.layer` 48 -> 8) at `.i7b-data/mtp_slice8.gguf`, passed via `MTP=`.
Arms `a1` (audit, META_ORDER=0), `fix`, `fix2` (fix, DYNAMIC=1); gate = fix AND fix2 solo2 < 0.1, ms/pass
reported; determinism pair fix/fix2 as I7.

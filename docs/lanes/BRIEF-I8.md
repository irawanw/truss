# I8 (planner, 04:45 box): drafts within 8 rows. Does MTP drafting beat 142 tok/s?

## I7 closed (docs/lanes/i7ij-results.md)

The divergence was timing-dependent CPU-vs-GPU placement, not a bug. The hst env (no hints/PCIe/claims + TRUSS_SPLIT_T=0) is bit-exact.

**New correctness gate:** teacher gate mismatches = 0 against the solo2 floor. solo2 == 0 is NOT required.

## ONE question

With MAX_ROWS=8 unchanged, what aggregate tok/s does the xslot pass give with MTP drafts?

| Config | Rows | Note |
|---|---|---|
| S=8, d=0 | 8 | baseline: 56.4 ms/pass, 142 tok/s (measured) |
| S=4, d=1 | 8 | 4 slots, 1 token + 1 draft each |
| S=2, d=3 | 8 | 2 slots, 1 token + 3 drafts each |

tok/s = accepted tokens per pass x S / pass time. Report the acceptance rate per config.

## Do

1. Read how tk-bench-xslot and the MTP drafter (golden "mtp" config, MTP=.i7b-data/mtp_slice8.gguf) fit together. If xslot cannot run drafts yet, add the smallest path: per slot, rows = 1 + d, verify with the main model, accept the prefix.
2. Window: ONE load, both configs in the same process if they fit, else 2 arms. Served env (dynamic on). Teacher gate on, steps 64, no golden. Expect 6 min or less.
3. Commit, ring "I8 READY" with the launch line, then STOP. The planner launches it. Never stop pm2.

If you are stuck for more than 15 min, ring "I8 STUCK <what>" and the planner sends a code hint.

Bench budget: docs/CODE.md.

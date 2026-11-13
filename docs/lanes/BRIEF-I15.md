# I15 (QUEUED - after I13 M2; BEFORE I14): back to the 125B, two measured levers - planner 11-13 11:10

User 11-13: after the PAW-27B 8-lane probe, "switch again to 125b". I14 (tqLLM ports) waits behind this.

Measured basis (docs/lanes/E2-results.md, TRACKER #157, I8 split, I10b):
- round_ms ~ F + 0.24 ms x U + r x rows; F ~ 24 ms; expert-layer cost 5 us (~bandwidth floor for 1.83 MB).
- F's dense bytes (4.6 GB) at ~400 GB/s would be ~11.5 ms -> F runs at ~half bandwidth. I8: per-row mixer ~13 ms,
  combine ~6.8 ms of a 60 ms pass.
- Resident set ranked by GENERAL usage covers only 27-52% of lane code traffic; top-280/layer ranked by the lanes'
  own routing covers 92.1% (E2 section 1).
- Best correct now: xrows 8 lanes, 18 GB resident, 38.9 ms, 205.4 tok/s (I10b).

## L1: residency ranked by coding traffic (data work first, cheapest)
1. From the existing E2 traces (`/tmp/lanes/w1/m1_lanes.trace`, union.py) build a per-layer rank by lane traffic
   (layers 24-47 are traced; for 0-23 produce a trace in ONE short run or state what you assume). File next to
   `data/usage_strata_rank.f32`, same format, selected by an env/option (no default change).
2. One I10b-shaped run (xrows S=8, EXPERT_GB=18, NCTX=65536, teacher gate): general rank vs coding rank.
   Report pass ms, tok/s, CPU-tier distinct experts/pass, teacher mismatches. The 125B needs GPUs 1+2, which stops
   your brain: ring `I15 L1 READY <commit>` and STOP; the planner runs the window.

## L2: batched mixer across lanes (kernel work)
1. file:line of the per-row mixer loop in the xrows pass (GDN step + DSA attention per row). What prevents one launch
   over all 8 rows (different positions / KV lengths / GDN states per slot)? ≤15 lines in i15-notes.md.
2. Design the batched launch (per-row state pointers + positions as arrays), implement behind an option, gate =
   teacher mismatches at the noise floor, measure the mixer ms in the I8 split. Ring READY for the window.

Rules: as BRIEF-I13. 125B windows need GPUs 1+2 = the brain goes down: ring `I15 READY <commit>` and STOP; the
planner runs it. No subagents.

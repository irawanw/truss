# E2 results (2026-11-12, executor) — U(L) measured, G0 verdict, --core-first quality fix

Inputs: W1 outputs `/tmp/lanes/w1/` (m1_lanes.trace 24 seqs, m1_control.trace 8 seqs, m2_r8_lane0.passlog/.log,
m2_moetrace_R*.log). Analysis: `tools/lanes/union.py` (E2 fix: with `TRUSS_LAYER_SPLITS=24` only the last stage
writes `TRUSS_ROUTE_TRACE`, so records carry model layers 24..47 + the MTP drafter's layer 48; union.py now
iterates the real model layers, maps usage rows by model layer, and skips layer 48 — all 512 of its experts are
resident and it is draft-chain cost, not target-model union cost. Coverage: layers 24-47 only; assumed uniform
over 0-23). CSVs: `docs/lanes/out/e2_union_lanes.csv`, `e2_union_control.csv`.

## 1. Union per layer, merged rounds of 8 rows/lane (layers 24-47, mean over layers and rounds)

Lanes = the 24 raw proxy lane texts (P1 lanes 1-8, P2 1-8, P3 1-8 — same prompt first, then across prompts);
control = the 8 unrelated profile prompts. Resident set = top-185 / top-280 per layer of
`data/usage_strata_rank.f32` (top-185 ≈ today's served residency: the bench log shows 8899 resident ≈ 185/layer,
and the trace's own resident-flag table overlaps usage-top-185 at 164/185).

| L (lanes) | U mean | U p90 | resident @185 (union / traffic) | resident @280 (union / traffic) | control U mean | control @185 | control @280 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1  | 43  | 53  | 29.9% / 26.8% | 48.6% / 43.9% | 47  | 64.0% | 82.6% |
| 8  | 198 | 230 | 32.8% / 33.8% | 52.3% / 52.1% | 170 | 61.2% | 80.4% |
| 16 | 295 | 337 | 41.0% / 39.5% | 59.8% / 57.9% | — (8 lanes available) | — | — |
| 32 | 341 measured @ L=24 (only 24 lanes available); extrapolated U(32) ≈ 370 | 390 @ L=24 | 43.6% / 46.4% @ L=24 | 62.1% / 63.7% @ L=24 | — | — | — |

Plan section 2 guessed U(8/16/32) ≈ 150 / 220 / 300 for same-project lanes; measured is 198 / 295 / ~370 — worse,
and the direction the plan hoped for is **not** confirmed: at L=8 same-project lanes have a *larger* union (198)
than 8 unrelated control prompts (170). Growth per added lane decays (22 → 12 → 6 /lane), so lanes do share
experts more than independent draws (independent from U(1)=43/layer would give ~258/386/481 at L=8/16/32), but
not enough.

The resident share is low because PAW-125B's usage-ranked hot set (built from general usage) does not cover
JS/HTML code: control (English prompts) sits at 61-86% resident, lane code text at 30-60%. M1's own log confirms
the engine fights this per prompt: 329,353 misses to the CPU over the run, 185.7 distinct CPU experts/pass even
after adaptation.

**Ceiling of the "pick the resident set from the lanes' routing" lever** (plan's mitigation): rank experts by
traffic over the lane corpus itself → top-185 covers 80.5% of lane traffic (min layer 71.7%), top-280 covers
92.1% (min 86.5%); chosen from the first 16 lanes only: 82.3% / 92.7%. So lane-aware residency fixes the SHARE
(≈92% at 280) but not the SIZE: U(16) = 295 experts/layer > 280 slots at the 2-slot/150K residency (#154), and
>> 185 at the 8-slot residency (#002).

## 2. M2: measured round cost on lane text + section 2 model filled

R=8 real-text passlog (P1 lane 1, drafts 7, TRUSS_BENCH_PASSLOG, 113 passes; columns rows/accepted/draft/verify/head/total):

| rows | n | draft ms | verify ms | head ms | total ms | tok/pass |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4 | 0.83 | 18.36 | 0.85 | 20.04 | 1.00 |
| 4 | 4 | 2.33 | 27.98 | 0.94 | 31.26 | 4.00 |
| 8 | 79 | 3.92 | 42.28 | 1.04 | 47.53 (median 44.5, p90 51.3) | 5.00 |
| all | 113 | — | — | — | mean 42.7 (host ms/pass from the .log) | **4.53** |

Fit: `total = 15.9 + 3.93 × rows`, `verify = 14.6 + 3.43 × rows`. Warm-up: first 20 passes 52.1 ms, mid 40.5,
last 20 41.7. This run is COLD for this text (355.3 distinct CPU experts/pass, 19.77 ms/pass CPU-tier wait).
M1's adapted lane-text run is the fair resident anchor: **31.15 ms/pass host, 3.46 tok/pass** (a = 3.46 measured,
plan estimated 3.45), CPU wait 10.48 ms, 185.7 distinct CPU experts/pass.

Filling the plan model `round_ms = F + 0.24 ms × U(L) + r × 8L` (0.24 = 48 layers × 5 us/expert-layer, #157):

- `0.24 × U(L)`: measured U(L) above — this term is now measured, not estimated.
- `F`: the plan's 21-25 ms (#157) is confirmed on lane text: M1 round 31.15 − expert term (0.24 × U≈26 @4.5 rows
  ≈ 6.2) − rows term (4.5 × r) ≈ **F ≈ 24 ms** (with r = 0.15).
- `r`: not separable from this window — the M2 slope 3.43 ms/row = resident expert-U slope (0.24 × dU/drows ≈
  1.1) + r + cold CPU-tier growth ≈ 2.2 ms/row of penalty. Keep **r = 0.15** (assumption; #157 bound
  F + 7r = 20.8-24.7).
- CPU-tier penalty (measured constant): 0.055 ms per distinct non-resident expert-layer-call/pass
  (M2: 19.77 ms / 355; M1: 10.48 ms / 185.7 — same constant, good fit).

Predicted aggregate with a = 3.46 (per-lane and aggregate together, always):

| L | round_ms (resident model, upper bound) | aggregate tok/s | per-lane tok/s | same, static usage-top185 residency (CPU-tier penalty est.) |
|---:|---:|---:|---:|---:|
| 8  | 24 + 0.24×198 + 0.15×64 = 81 ms  | 341  | 42.6  | ~64  (round ≈ 81 + 353 ms penalty) |
| 16 | 24 + 0.24×295 + 0.15×128 = 113 ms | 486 | 30.4  | ~96  (round ≈ 113 + 461 ms) |
| 32 | 24 + 0.24×370 + 0.15×256 = 151 ms | 732 | 22.9  | worse (penalty grows with L) |

Penalty column = 48 layers × distinct non-resident per layer/round (measured from the traces) × 0.055 ms — an
upper bound (static residency, no adaptation); the resident column is a lower bound on round time (assumes the
whole union fits and stays resident). Reality sits between and depends on adaptation; at 8-16 lanes the union
(198-295/layer) exceeds every residency we can hold (185-280/layer), so the working set does not fit and the
optimistic column is unreachable. **1,000 tok/s at 32 lanes needs round ≤ 111 ms; the model floor at U(32)≈370
is 151 ms — out of reach on this model even fully resident.**

## 3. G0 verdict (plan section 3): **FAIL**

Gate: Track A continues if M1 gives U(16) <= 250 with >= 85% resident. Measured: **U(16) = 295 (p90 337) > 250**,
resident share **41.0% @ top-185 / 59.8% @ top-280 < 85%**. Both conditions fail, by wide margins; even the
lane-aware residency ceiling (92.7% traffic @ 280, chosen on the lanes themselves) still leaves U(16)=295 > 280
slots. Control is smaller (170 @ L=8) but that is unrelated English text, not the workload.

## 4. m2_moetrace_R16.log: why the synthetic sweep aborted (not rerun)

`truss::moe::window: n_rows 16 (max 8), n_expert 512 (max 1024)` then `Aborted` (rc 134 = SIGABRT). The moe-trace
bench builds a `truss::moe::window` whose builder hard-caps at MAX_ROWS = 8
(`src/kernels/moe/moe_window.cu:648` prints the message and aborts). So the R = 16/64/128/256 synthetic sweep
could never run against this kernel — same 8-row ceiling as `spec.cu`'s `win[9]`, one layer down. R=8 survived:
`rows 8 K mix: 227.2 us per launch (untraced); traced span 261.1 us; blocks 164, busy 87%`. Real R>8 measurement
needs the engine change (P1), not a bench flag. No rerun attempted.

## 5. Quality: `--core-first` (one proxy fix), P2/P3 B-only re-run

Fix (flag, default off): the proxy runs lane 2 (core + `window.W`) first and alone; every other lane then gets
the core's ACTUAL code in its prompt instead of the contract text. Re-ran P2 and P3 B only (8 lanes × 4096,
greedy, thinking off) against the fixed proxy on :8116; A side untouched; E1-quality.md untouched.

| metric (B, 8 lanes) | P2 E1 | P2 --core-first | P3 E1 | P3 --core-first |
|---|---:|---:|---:|---:|
| undef W refs | 22 | **0** | 11 | **95** |
| console errors | 8 | 12 | 4 | 7 |
| tail ms | 33,094 | 1,765 | 6,556 | 20,852 |
| node --check | FAIL | ok | ok | FAIL (lane 2 truncated mid-literal) |
| B tokens | 9,478 | 4,169 | 9,008 | 16,098 |
| per-lane tok/s min/mean/max | 116.7/127.7/138.0 | 3.6/34.7/137.2 | 64.7/125.1/144.7 | 83.9/117.8/131.9 |
| e2e tok/s | 84.6 | 14.6 | 90.1 | 114.9 |
| plan / tail ms | 37,163 / 33,094 | 10,635 / 1,765 | 7,982 / 6,556 | 8,257 / 20,852 |

Reading:

- **P2 (three.js, core exports `window.W`): the fix does what it was built for** — undefined `W.<name>` refs
  22 → 0, tail 33.1 s → 1.8 s (lanes 3-8 reuse the core prefix, cheap). Console errors did NOT drop (8 → 12):
  the survivors are execution-order noise — the core is a `<script type="module">` (deferred) while plugin
  lanes are classic `<script>`, so they run before the core and see `W`/`THREE` undefined; the static fix can't
  help until the assembly defers plugins too (next lever, not tried here — one fix per the brief).
- **P3 (plain-canvas app, core exports no `window.W`): the fix backfires** — 11 → 95 undef refs. The core-first
  prompt says "use ONLY the names it puts on window.W"; when the core never builds a W, the lanes invent one
  (`W.canvas`, `W.grid`, ...). Compounding it, the P3 core lane hit its 4096 cap (finish=length, the only
  truncated lane) so the lanes copied names off a half-written core. The fix text must be conditional on the
  core actually exporting W, and the core lane needs the whole budget.
- P2's run was pathologically slow on the first four lanes (3.6-9.7 tok/s, e2e 14.6 tok/s; P3 with the same
  core-prefix shape ran 84-132 tok/s). Per-lane receipts are in `/tmp/lanes/e2/proxy-out/*-manifest.json`;
  not reproduced, flagged for the planner.
- Verdict: **keep the flag, default OFF**. It fixes contract drift for W-exporting cores (P2 class) and
  regresses non-W cores (P3 class); console-error parity shows a second, independent bug (module/classic
  script ordering) that gates the actual page quality.


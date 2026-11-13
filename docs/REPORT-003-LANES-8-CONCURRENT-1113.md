# REPORT 003: 8 concurrent lanes on PAW-125B (2x RTX 3090), 2026-11-12/13

Goal (user): "1000 tok/s code with 8, 16 or 32 concurrent with a single window", inspired by satellitedown's
cinference/fngine. Engine: TRUSS (own CUDA engine). Model: PAW-125B-FLASH-NEXT-X3.1 (Qwen3.8-Flash-Next base,
48 layers, 24,576 routed experts top-10, ~45 GB of experts). Hardware: GPUs 1+2 of the Vast host (GPU 1 x16,
GPU 2 x8), 48-core CPU, 125 GB RAM. Every number below is MEASURED unless marked "estimate".

## 1. Verdict

| step | 8-lane tok/s | correct? | where |
|---|---|---|---|
| served server, C=8 (start) | 145-148 | yes | I1/I2 |
| xrows cross-slot pass, 13 GB experts resident | 135-142 | yes (teacher gate at noise floor) | I5, I9 |
| **xrows, 18 GB experts resident, n_ctx 65536 (8 x 8K)** | **205.4** | **yes, teacher 3/512, all near-ties** | **I10b** |
| + pp2 two-group ping-pong across the two GPUs | 260.4 | **NO, teacher 49/512, margins up to 15** | I10b |
| MTP drafts instead of lanes (8 rows) | 147-160 (< lanes) | yes | I8, I8r |

- Best correct result: **205 tok/s at 8 lanes (+49% over 138)**. Cost: 8K context per lane, against 24K served.
- **1000 tok/s at 8 lanes is not reachable on this MoE with 2x3090** by scheduling, pipelining or drafts. The
  wall is the experts that do not fit in VRAM (18 of 45 GB resident). Each extra row pulls in non-resident experts
  (PCIe copy or CPU compute), so pass cost grows with rows.

## 2. Why cinference / TensorFold lab get 700-1000 tok/s and we do not

| repo | model | GPU | lanes | aggregate |
|---|---|---|---|---|
| cinference | Qwen3.8-27B **dense** NVFP4 | 1x 5090 | C=8 | 766.6 (C=1 351.5) |
| qwen-parallel-lab-rtx5090-tensorfold | Qwen3.8-27B **dense** NVFP4 + DFlash2 | 1x 5090 | 8-12 branches | 499-791 avg, 1,081 peak |
| fngine (same author) | Qwen3.8-Flash-Next **MoE** (our base) | 1x 5090 | **none** (one request at a time) | 180-210 code, 3 drafts |

Dense model in VRAM: every lane and draft reads the same resident weights, so rows are nearly free. Our MoE: each
row brings new experts, most of them not resident. The author himself uses lanes only on the dense model.
REPORT-001's prediction of "8 lanes ~1,300-1,440" was wrong: it treated expert misses as slack.

## 3. Where an 8-row pass spends its time (I8, 13 GB resident, ~60 ms/pass)

| section (both stages) | ms/pass |
|---|---|
| expert copies over PCIe (wait_copies) | ~20 (GPU 1 6.5, GPU 2 x8 13.7) |
| per-row mixer | ~13 |
| CPU-tier join | ~6.8 |
| combine | ~6.8 |
| GPU idle total (copies + cpu_join + wait_plan) | ~30 of 60 |

The two stages ran serially, so each GPU idled about half of every pass. That motivated pp2.

## 4. Experiment log (each one question, ≤6 min, one load)

| id | question | result |
|---|---|---|
| I7c-I7j | why do solo and solo runs differ (logit diff up to 20)? | Timing-dependent CPU/GPU placement (dynamic split, CPU vs GPU expert numerics ~5e-5 flip routing ties). Not corruption. Gate changed to "teacher mismatches = 0 vs the solo2 floor". |
| I8 | MTP drafts on the cross-slot pass (13 GB) | S8d0 127.1, S4d1 123.2 (accept 0.96), S2d3 124.2 (accept 0.83): **NO_BEAT** |
| I9 | turn PCIe copies off (PCIE_FRAC=0, misses to CPU)? | 64.1 ms vs 59.0: **worse**; the CPU is slower than the copies |
| I10 | pp2 (4+4 rows, GPU 1 runs B while GPU 2 runs A) | 44.4 ms, 180 tok/s vs xrows 58.0 / 137.9; **gate 330/512 wrong** |
| I11 | 20 GB experts resident | **OOM** at expert_store_util.h:61; budget = 18 GB |
| I10b | 18 GB resident + pp2 with a ring copy gate | **xrows 38.9 ms / 205.4 tok/s, correct**; pp2 30.7 ms / 260.4, still wrong (teacher 49) |
| I8r | drafts again at 18 GB | S8d0 177.9 (per-row mixer), S4d1 160.2, S2d3 147.0: drafts still lose |
| I10c | pp2 in the deterministic "hst" config (no hints/PCIe/dynamic) | single pass EXACT 0/256; pp2 35/256 (x0), 24/256 (x1 serial doorbell) |

### pp2 bug status (open)
- Single pass exact, pp2 wrong. So the bug is specific to two passes queued on one stage.
- Killed with file:line evidence: head hazard, next-token feed, hand-off order, per-row slot/pos, gate index
  (docs/lanes/i10-notes.md d).
- Top suspect: the per-stage expert ring is still written by `pin_step()/admit_step()` from both driver spin loops
  (src/runtime/moe_driver.cu:100-101, :117-118) even in hst. The fix is probably double-buffering per pp2 group.
- Expected value if fixed: 260 tok/s correct (+27% over 205).

## 5. Research read (Nov 2026)

| paper | idea | fit for us |
|---|---|---|
| Bevy, arXiv 2611.04794 | per-request layer progress, batch ready requests at the lowest layer, fetch the missing experts while the others compute; scheduling beats prefetching (1.55x) | next step after pp2; no code published |
| OSDI'26 CPU-GPU hybrid, arXiv 2606.10493 | two microbatches: GPU attention of one overlaps CPU MoE of the other, ~1.6x at batch 2-6 | the basis of pp2 |
| arXiv 2508.18983 | substitute low-importance missed experts with cached similar ones | quality risk; could cut misses |
| Harvest, arXiv 2602.00328 | serve experts from a peer GPU | needs P2P; not checked on our 3090s |
| KTransformers | hybrid MoE, built for low concurrency; per-request speed drops ~40% at batch 2 | confirms the wall |

## 6. Options past ~260

| option | idea | cost | ceiling (estimate) |
|---|---|---|---|
| A. coding-pruned 125B | drop or merge rarely-used experts until the model fits 2x24 GB; first measure the usage curve on coding traffic | quality, gated by KL + coding bench | could approach 1000 |
| B. 4 GPUs | all experts resident | lose rental of GPUs 0 and 3 | ~1000 |
| C. expert substitution | use a cached similar expert on a miss | quality | 300-400 |
| D. dense PAW-27B-X3.1 lanes | 12.3 GB fits one 3090; one copy per GPU | weaker model than the 125B | 1000 across 2 GPUs if 8 lanes give ~500 on one (not measured) |

Next (user, 09:00): the brain moves to the 1-GPU 125B on GPU 2; GPU 1 measures PAW-27B-X3.1 at 1 lane vs 8 lanes.

## 7. Host safety work done the same day (after the 11-13 05:18 near-crash)

- Cause: an uncapped executor Python gguf header scan, `f.read(u64())`, read ~50 GB of the 48 GB model. MemAvailable
  went 72 -> 20 GB, load 58, 16 min stall; the user killed it.
- Caps:
  - executor in executor.slice (28 GB, 12 cores) via ~/bin/dshline-capped;
  - server in serve.slice (44 GB, 24 cores);
  - cron jobs land in user.slice (104 GB) via pam_systemd.
- **ours-guard** (systemd, root, mlocked, realtime):
  - kills only uid 1000 processes outside /docker (never renters);
  - triggers at MemAvailable <24 GB, memory-PSI thrash, or load >64 with CPU PSI >60 for 20 s;
  - `ourskill` = emergency kill of our largest process;
  - log: /var/log/ours-guard.log.
- SSH stays reachable: ssh.service CPU/IO weight 1000, MemoryMin 512M; user@1000 background weight 20.
- Bench budget rule: one question, ≤6 min (cap 10), golden only before a shared commit. The 30-60 min tk-bench
  mega-windows are retired.
- Executor:
  - full access via DSH_PERMISSION_MODE;
  - NO subagents: three conversations on the brain's single sequence slot dropped prefix reuse to 0 and made every
    turn re-read ~90K tokens; reuse is back since;
  - the planner runs GPU windows only while the executor is idle (a window stops her brain server).

Raw data: /tmp/lanes/{i8b,i9,i10,i10b,i10c2,i11,i8r}; tables docs/lanes/i8-results.md, i10b-results.md;
notes docs/lanes/i10-notes.md.

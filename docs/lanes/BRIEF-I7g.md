# I7g (planner, 04:05 box): does the CPU/GPU split itself differ between two solo runs?

## Facts so far (all measured, solo2 = worst teacher-fed logit diff between two solo runs, 0 = good)

| Arm | Setting | solo2 |
|---|---|---|
| d0p | DYNAMIC=0 (static split) | 0 |
| h0 | HINT_K=0 | 7.33 |
| p0 | PCIE_FRAC=0 | 20.3 |
| a0 | ADMIT_IDLE=0 | 19.7 |
| hpa | HINT_K=0 + PCIE_FRAC=0 + ADMIT_IDLE=0 | 8.46 |
| ck | slot bytes at fetch | 0 bad |
| I7f | CPU tier vs fp64 reference | rel 5e-5, healthy |

Also checked: TAIL_SKIP and SKIP_WEIGHT are not set. The E7 pin fill prints no "E7 pin fill" line, so it is not active.

## ONE question

In dynamic mode, does the per-call split (which entries go to the CPU) differ between solo run 1 and solo run 2?

- **If the split differs:** find which fill made an is_cpu expert on_device in one run but not the other. With hpa, nothing should bring is_cpu experts into the ring.
- **If the split is identical but the logits differ:** the race is on the GPU side, independent of the split. Candidate: moe_serve.cu:123 calls `fetch(..., nullptr)`, so the doorbell path never calls wait_compute. `protect_` covers only the current layer, so a copy for layer l can overwrite a slot that a queued gemm of an earlier layer still reads. Compare with fetch() :319 and admit() :223.

## Do

1. Add `TRUSS_MOE_AUDIT=3`. In serve(), after the split, write one line per call to stderr: `SPLIT seq l n_cpu hash(to_cpu mask, gpu_ids)`. Print 4096 lines at most.
2. Make the bench (or the window) save each solo run's stderr to its own file (solo-a, solo-b), so the two runs' lines can be diffed.
3. Window: ONE arm, `hpa` env + `TRUSS_MOE_AUDIT=3`, `GOLDEN=0`, steps 64. Expect about 3 min. Commit, ring "I7g READY" with the launch line, then STOP. The planner launches it. Never stop pm2 yourself.
4. After the run: report the first (seq, l) where the SPLIT lines differ, and the first step where the logits differ.

Bench budget rule: docs/CODE.md "Bench budget".

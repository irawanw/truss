[planner 03:36 box] Planner ran 2 one-arm windows (no golden, ~2.5 min each). Results:
- a0 ADMIT_IDLE=0: solo2 19.73 BAD. Claims are not the cause.
- hpa HINT_K=0 + PCIE_FRAC=0 + ADMIT_IDLE=0 (all paths that copy CPU-tier experts to the GPU off): solo2 8.46 BAD.
So it is NOT corrupt ring bytes. New hypothesis: the CPU tier's output for an expert != the GPU's output for the same expert. Static mode always puts expert e on the same device, so it is self-consistent and looks "exact". Dynamic mode moves e between CPU and GPU depending on timing (on_device), so two solo runs differ.
I7f = ONE question, CPU only, NO window, NO GPU needed from you:
Write tools/tk-bench/cpu_vs_ref (or extend cpu_trellis test): for ~20 (layer, expert) pairs of the X3.1 GGUF, random x (d_model), compute the CPU tier's expert output (gate/up/act/down, same call the pool makes) vs an fp32 reference (dequant the trellis weights with the GPU codec's host decode, plain gemv). Print max abs diff and rel err per pair. Healthy is ~1e-3 rel. A wrong layout (row order, scale, a K-tile tail, an expert index offset) shows up as rel err ~1.
Run it under ~/bin/job-capped (RAM cap = the experts you load). Target <5 min. Commit, ring the doorbell with the table, then stop.

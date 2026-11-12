# I7i / I7j: the cause of the solo-vs-solo divergence (planner windows, 11-13 04:35-04:43 box)

All runs: S=8, 64 steps, teacher gate + teacher-fed solo2, one arm, one load, no golden (about 3 min each).

| Arm | Env (dynamic on) | solo2 max diff | Teacher mismatches /512 | xrows ms/pass |
|---|---|---|---|---|
| st0 | served config + TRUSS_SPLIT_T=0 | 4.61 | 0 | 57.3 |
| hst | HINT_K=0 PCIE_FRAC=0 ADMIT_IDLE=0 + TRUSS_SPLIT_T=0 | **0 (exact)** | 0 | 136.5 |

Cause: there is no corruption. Two timing-dependent placements exist:
1. **Decode:** hints, PCIe copies and claims decide whether a CPU-tier expert is already on the GPU when its layer runs.
2. **Prefill:** the E7 prompt split (moe_paths.cu:158-161) uses cpu_ms_expert_, which dynamic mode fits from measured pool time (moe_serve.cu:286).

Either way, the same expert is computed sometimes on the CPU and sometimes on the GPU. Those differ by about 5e-5 rel (I7f), and that small difference flips MoE routing ties, which grows into a logit diff of 1-20 between two runs. With both placements made timing-independent, dynamic mode is bit-exact.

Verdict: dynamic mode is correct but not bit-reproducible, by design (like batch-dependent nondeterminism in vLLM).
- **Correctness gate from now on:** the teacher gate (batched vs solo) at 0 mismatches against the solo2 floor. This is not solo2 == 0.
- **Deterministic test config:** the hst env, for bisecting only. It is 2.4x slower.

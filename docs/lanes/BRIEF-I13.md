# I13: dense hybrid family in TRUSS (PAW-27B-X3.1 now, Qwen4-27B later) - planner 11-13 09:36

User 11-13: "pick A because I will have Qwen 4 27B too later". So this is a reusable family, not a one-off.

## Design rule
- One folder `src/model/dense_hybrid/` (name it so; registry maps `paw-dense` to it now, Qwen4-27B's arch name later).
- Everything model-specific comes from GGUF keys (`<arch>.*` hparams, full_attention_interval, rope sections,
  SSM dims, x3_rewrite). No hardcoded 64 / 5120 / 17408. Unknown key or tensor = clear error naming it.
- Reuse what exists: qwen4exp attention + SSM blocks (same base family), `blocks::DenseFfn`, `blocks::Linear`
  trellis-dense, binder `X -> X.m3_trellis`. Factor shared code out of qwen4exp only if it is a clean move;
  NEVER change qwen4exp behaviour (golden gate below).
- Docs first rule: `docs/reference/model-dense-hybrid.md` (layout, tensor names, hparam keys, how to add Qwen4-27B).

## Milestones (ring each in doorbell.txt)
- **M1 (11:30)** loads, 1 lane, greedy. Gate vs tqLLM `build/tqserve` (reference, same file, GPU 1): the same 3
  prompts x 128 greedy tokens match exactly, or first divergence is a near-tie (report the top-2 margin). Ring
  `I13 M1 <commit> <match>`.
- **M2 (12:30)** lanes: `TRUSS_SLOTS=8` server at :8120 C=1/C=8, same two shapes as I12 (115-tok decode-only, and
  the I1 mix). Plus xslot S=1,8 if it runs for this family as is. Table in i13-results.md next to the tqserve
  numbers (34.1 / 173.8 decode, 28.5 / 88.1 served). Ring `I13 DONE <numbers>`.

## Gates before every commit touching shared code
- `qwen4exp` (the 125B) must still build and pass its golden - CPU/compile checks only; do NOT stop the brain
  on GPU 2. If a check needs the 125B on a GPU, list it and ring; the planner runs it.

## Rules
- GPU 1 only (`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`). Never touch GPUs 0, 2, 3.
- Builds and runs under `~/bin/job-capped 24G`, make -j8 max. Launch gate at the moment of launch:
  MemAvailable >= 40G, 1-min load < 32. Each GPU run <= 6 min; kill the server after and check GPU 1 = 1 MiB.
- Model file headers: engine parser or a capped read only. NO subagents. Stuck > 20 min: ring `I13 STUCK <question>`.

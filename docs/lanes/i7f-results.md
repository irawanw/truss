# I7f — the CPU tier's experts vs an fp32 reference decoded from the same pack bytes (CPU only, no window)

Run 2026-11-13 03:57, `build-dsv41/tk-bench-cpu-vs-ref` under `~/bin/job-capped 4G`, 11 s, exit 0.

**Verdict: the CPU tier is HEALTHY.** 20 (layer, expert) pairs of the served X3.1 pack, random x, the pool's own
call (`cpu::ExpertPool` trellis path, one slot, w=1 — what `run_doorbell` starts) against a plain fp64 gemv on the
trellis bytes host-decoded weight-by-weight with the GPU codec's formula (`cpu::trellis_weight_ref`, the exllamav3
codebook value): **worst rel err 5.18e-05, worst max |diff| 1.78e-05** — one to two orders *below* the ~1e-3 healthy
band and ~8x below the GPU's own fp16-activation distance to exact (ref16 column ~3-4e-4). No row-order / scale /
K-tile-tail / index-offset signature anywhere. So the I7f hypothesis ("the CPU tier's output for expert e != the
GPU's output for e") is **rejected for the CPU side**: whatever moves solo2 by 7-20 logits under DYNAMIC=1 is not
the CPU tier computing a wrong expert.

## Method

`tools/tk-bench/cpu_vs_ref.cc` (new target `tk-bench-cpu-vs-ref`, host-only: `truss_cpu` + `truss_formats`, no CUDA):

- Opens the served pack (`flashnext-x31-00001-of-00002.gguf` + shard 2, mmap), reads every layer's
  `ffn_{gate,up,down}_exps.m3_*` tables through `formats::read_expert_table` (itself checks meta: offsets
  contiguous and in order, total = the tensor — all 48 layers pass).
- Pair set: one pair per rate present, then deterministic spread (seed 7) to 20. The pack has exactly two rates:
  **K2.5 x37728, K3.5 x36000** over 48 layers x 512 experts x 3 projections — both covered, layers 0-47.
- A: `ExpertPool(8 threads, 2560, 640, swiglu 0).run(x, 1, {{0, w=1, view}}, y)` — the production 3-phase
  input-split items (GU_IN 256, DN 128-blocks, 640 cols), y NaN-filled first.
- B: dense decode of the same expert's gate/up/down (`trellis_weight_ref`, no fp16 rounding), then in fp64:
  a = H128(suh*x) per 128-block, c = W a, y = svh*H128(c); h = silu(g)*u; down the same. Plus the GPU-equivalent
  variant (same weights, fp16-rounded activations) as the reference floor.

## Table (the run)

```
pair         K g/u/d           pool ms    max|diff|      rel err rel vs fp16act ref16 vs exact  verdict
L0  e0       3.5/3.5/3.5          4.02    1.552e-05    4.043e-05      3.371e-04      3.355e-04  ok
L0  e2       2.5/2.5/2.5          2.87    1.531e-05    3.513e-05      3.083e-04      3.101e-04  ok
L3  e444     3.5/3.5/3.5          4.31    1.347e-05    4.159e-05      3.155e-04      3.135e-04  ok
L8  e345     2.5/2.5/2.5          2.98    1.503e-05    4.214e-05      3.294e-04      3.330e-04  ok
L11 e311     3.5/3.5/3.5          3.86    1.464e-05    4.402e-05      3.653e-04      3.628e-04  ok
L12 e191     3.5/3.5/3.5          4.20    1.061e-05    4.316e-05      3.319e-04      3.300e-04  ok
L14 e42      3.5/3.5/3.5          4.27    1.340e-05    5.178e-05      3.679e-04      3.653e-04  ok
L15 e196     2.5/2.5/2.5          3.49    1.164e-05    3.888e-05      3.396e-04      3.402e-04  ok
L19 e211     2.5/2.5/2.5          3.21    9.776e-06    3.965e-05      3.412e-04      3.379e-04  ok
L23 e103     3.5/3.5/3.5          4.08    1.163e-05    4.323e-05      3.920e-04      3.947e-04  ok
L25 e502     3.5/3.5/3.5          3.65    9.815e-06    4.364e-05      4.022e-04      3.985e-04  ok
L28 e0       2.5/2.5/2.5          2.99    1.352e-05    4.244e-05      3.662e-04      3.584e-04  ok
L28 e185     3.5/3.5/3.5          3.96    1.106e-05    3.855e-05      3.049e-04      3.007e-04  ok
L36 e432     2.5/2.5/2.5          3.06    1.031e-05    4.140e-05      3.664e-04      3.623e-04  ok
L37 e312     3.5/3.5/3.5          4.13    1.255e-05    4.635e-05      3.647e-04      3.615e-04  ok
L39 e486     3.5/3.5/3.5          4.52    1.471e-05    4.865e-05      3.823e-04      3.777e-04  ok
L42 e6       3.5/3.5/3.5          4.07    1.409e-05    4.207e-05      3.332e-04      3.287e-04  ok
L42 e392     2.5/2.5/2.5          3.48    1.344e-05    4.162e-05      3.609e-04      3.630e-04  ok
L46 e23      3.5/3.5/3.5          4.35    1.438e-05    3.954e-05      3.362e-04      3.353e-04  ok
L47 e391     2.5/2.5/2.5          3.44    1.783e-05    4.814e-05      3.541e-04      3.504e-04  ok

20 pairs (0 skipped), 8 thread(s): worst rel 5.178e-05, worst rel vs fp16act-ref 4.022e-04,
healthy band ~1e-3, threshold 0.05 -> PASS in 11.2 s
```

## Reading

- The CPU tier's per-expert output sits *closer* to exact than the fp16-activation reference (its int16 activation
  path is finer than the GPU's fp16), and the two references agree with each other at ~3.5e-4. A CPU-vs-GPU numeric
  difference for the same expert on the same bytes is therefore <= ~1e-3 REL — four orders below the observed
  max logit diff 7-20. Numerics alone cannot produce the DYNAMIC-split divergence.
- Combined with the planner's windows: corrupt ring bytes NO (hpa: all CPU->GPU copy paths off, still BAD 8.46),
  claims NO (a0 ADMIT_IDLE=0 still BAD 19.73), CPU-tier math NO (this stage). What is left of the "same expert,
  different device" story is the GPU side of the split only: the *decision* path (`on_device` flipping e between
  passes is expected and fine per se) or the GPU applying an expert whose RING content differs from what ck
  checksums (ck ran the fetch path; hpa removed copies and was still BAD — so even with NO dynamic copies at all,
  DYNAMIC=1 differs, which points at the split decision consuming something stale, not the bytes).
- Caveats: the bench views the GGUF mmap directly; production reads the pinned copy of the same byte range
  (`host_part`) — the copy itself is what ck checksummed clean. x is N(0,1) T=1 (no real activation outliers);
  the pool ran the served knobs (int16 kernel, GU_IN 256, DN 640, spin lowered only for the bench).
  Only K2.5/K3.5 exist in this pack; other rates are covered synthetically by `cpu_trellis_test`.

Next step (planner's): the divergence survives hpa (no CPU->GPU copies) — so compare, on one DYNAMIC=1 pass, the
device each expert was computed on (`on_device` at serve time) between the two solo runs: if the SETS differ, the
decision itself is timing-dependent (expected) and then the per-expert outputs on the two paths must be equal —
which I7f now says they are within 1e-3 rel. If the sets are equal, the stale thing is not bytes and not the tier.

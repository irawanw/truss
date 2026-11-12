# I3 - cross-slot batched decode passes

**Status: engine change + bench + window WRITTEN and building. NOT MEASURED - `tools/lanes/window_i3.sh`
has not been run (the executor may not touch the GPUs; the planner launches it).** When the window runs it rewrites
this file with the measured tables, so everything below is the setup the measurement will describe.

## What was built (gated, default off, golden unchanged)

One decode pass carrying **rows of several sequence slots** instead of one slot per pass (I2: at C=8 the 8 slots take
turns - 6105 passes in 112.7 s with only 2 in flight - and rows are cheap: on GPU 2 over its 24 layers rows=1 costs
moe_total 6.05 ms / mixer 2.95 while rows=8 costs 14.88 / 3.59).

| piece | file | what it does |
|---|---|---|
| `Options::xslot` (`TRUSS_XSLOT`) | `src/engine/options.h`, `options.cc` | the gate: off = nothing on this path is reachable |
| `Chunk.row_slot`, `row_pos` (device `int[T]`) + host mirrors | `src/engine/model.h` | a chunk names a slot and a position **per row**; `row_slot == nullptr` = the ordinary chunk |
| `engine::RowMap` | `src/engine/block.h` | the four pointers + T, handed to the stateful blocks |
| `Pipeline::xrows(tokens, row_slot, T, logits)` | `src/engine/pipeline.cu`, `pipeline.h` | one position per row (each slot's own `seq_pos_`), distinct-slot check, the ticket-chained `each_stage` walk, then `seq_pos_[row] += 1` per row and the head of all T rows |
| `Stage::run_rows(tokens, row_slot, row_pos, T)` | `src/engine/stage_seq.cu`, `stage.h` | the decode-size pass: `small_` buffers, MoE ring mode, the stage hand-off, the row arrays staged into the scratch, and **each row's token committed to its own slot** |
| `Dsa<S>::forward(..., rows)` | `src/blocks/attn_dsa.cu`, `.h` | quant + the five projections batched; rope / `prepare_qkv` / `prepare_index` / `select` / `attention` per row against `s_[row_slot[t]]` at `row_pos[t]` |
| `Gdn::forward(..., rows)` | `src/blocks/gdn.cu`, `.h` | the four projections and `output_norm` + the out projection batched; `prepare` (conv rows) and `delta_rule` per row on that slot's state |
| `Ple::forward(..., rows)` | `src/blocks/ple.cu`, `.h` | the n-gram gather per row (each row's window comes from **its own slot's** tail), quant/`lin_multi`/`gate` batched, `ple::apply` per row on that slot's `hist` |
| `tk-bench-xslot` | `tools/tk-bench/xslot.cu` | the measurement (docs/reference/tests-tools.md row) |
| `window_i3.sh` | `tools/lanes/window_i3.sh` | the GPU window: pm2 stop/start pair, restore trap, `wait_ram`, job-capped `CAP_GB`; **builds nothing, only runs the bench** |

## Why the state path is a per-row loop, not a batched kernel

The kernels take one base pointer per slot (`Gdn::alloc_slots` and `Ple::alloc_slots` `cudaMalloc` a state buffer per
slot, so there is no uniform stride to index by `row_slot[t]`), and the PLE n-gram window is a **host-side** window per
slot (`PleTable::tail_`), which cannot be expressed as an offset into a batched kernel at all. Calling the existing
kernels with `T = 1` per row is therefore exact by construction: row t's state math is literally the solo decode pass
on slot `row_slot[t]`, so the correctness gate compares apples to apples and the golden path is untouched.

**How to read the mixer section**: the state kernels run once per row, which is the **same number of launches** as the
S solo passes this replaces (a solo pass is T=1 too) - only the projections inside the mixer are batched. So the mixer
section should land near the sum of the S solo mixers (a wash), and the win has to come from the stateless half: the
q8 quant, the dense projections (`lin_multi`), the MoE, the HC mix/combine, embed and the head - which is where I2 put
the cost (moe_total 6.05 -> 14.88 ms for 1 -> 8 rows over 24 layers). The follow-up this measurement prices is the
batched per-row state kernel: coalesce the per-slot state allocs into uniform-stride slabs and give
`delta_rule_kernel` / the conv + hist kernels a `grid.z = T` with a per-row state offset
(`src/kernels/gdn/gdn_prefill.cu`, `gdn_prepare.cu`, `src/kernels/ple/ple_prefill.cu`), plus a
`PleTable::gather_rows` that reads several slots' tails in one round trip.

Not supported on this path (each is `require`d, never silently wrong): a verify window / drafter (per-slot
`cur` flip + per-slot snapshots), 3-D mrope positions, image rows, two rows naming the same slot, and `T >
FETCH_ROWS` (32).

## The measurement the window will produce

```
CUDA_VISIBLE_DEVICES=1,2 CUDA_DEVICE_ORDER=PCI_BUS_ID TRUSS_SLOTS=8 TRUSS_XSLOT=1 \
TRUSS_LAYER_SPLIT=24 TRUSS_LAYER_SPLIT_DEVICE=1 TRUSS_ACT=fp16 TRUSS_KV_INT8=1 TRUSS_PCIE_FRAC=0.2 \
TRUSS_EXPERT_GB=13 TRUSS_CPU_THREADS=22 TRUSS_PROFILE_SECTIONS=1 TRUSS_SECT_CSV=$LOGD/sect.csv \
build-dsv41/tk-bench-xslot $MODEL '@P1_lane_1.i32,...,@P1_lane_8.i32' 64 196608 8192 \
    data/usage_strata_rank.f32 1,2,4,8 1024 8
```

* 8 **different real prompts**: `/home/green-gpu/lanes-e2/w1/in/P1_lane_{1..8}.i32`, first 1024 ids each (the brief's
  `20260930_truss_tg/data/prompt_code4k.i32` does not exist on this machine).
* per S: the reference (each slot decoding alone, 64 steps) -> the batched arm (64 timed cross-slot passes, every row
  checked against its own reference) -> the baseline (64 x S solo passes), each arm re-prefilled so both start at the
  same positions.
* per S per arm: ms/pass mean/median/min/max, **aggregate AND per-slot tok/s**, the section split both from
  `Pipeline::section_ms`/`section_moe_ms` and from the per-stage CSVs (`sect.csv.d0` = GPU 1 / stage 0,
  `sect.csv.d1` = GPU 2 / stage 1) sliced by the line counts the bench prints at every phase boundary.
* every number is measured **with** `TRUSS_PROFILE_SECTIONS=1`, so compare against I2's profiled C=1/C=8 and not
  against the live server.

## Note for whoever relinks the server

`truss_engine` is a STATIC library: building `tk-bench-xslot` did **not** relink `build-dsv41/libtruss.so` (still the
19:44 build the live server has mapped), so `pm2 truss-x31-2gpu` is bit-identical to before this stage. The next
deliberate relink + restart picks the change up; with `TRUSS_XSLOT` unset nothing on the path runs.

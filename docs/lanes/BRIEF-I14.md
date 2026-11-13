# I14 (QUEUED - start only after I13 DONE AND I15 - user 11-13: 125B first): port the good parts of tqLLM main to TRUSS - planner 11-13 09:50

User 11-13: "take what good things on there, port to TRUSS". Source: `~/ML_projects/tqllm-main` (origin/main 98b26b1,
read-only worktree). CHANGELOG.md is the map. Every number below is tqLLM's claim, NOT measured by us yet.

## Candidates, ranked by value for our goal (lanes on one window, 3090s)
| # | feature (tqLLM) | their 3090 claim | why for TRUSS |
|---|---|---|---|
| 1 | **DFlash2 drafter** for Qwen3.8-27B (exact, greedy == plain) | 162 tok/s 1 user (code+math 227) vs ~34 plain | dense 27B: drafts on resident weights are nearly free, unlike our MoE. Biggest single-lane win. Drafter local: `/mnt/hdd/ml/tqllm/models/drafters/Qwen3.8-27B-DFlash2-TQ3.gguf` (copy to NVMe first) |
| 2 | **--mtp exact speculative sampling** (temp > 0) | 104-117 vs 50 tok/s sampled | our drafts only cover greedy |
| 3 | **multi-box router** `--np N --peer` (prefix-affinity: send a turn to the box that holds its K/V) | 2 boxes 8 users 208 vs 135 | 2 GPUs x 27B = two engines behind one address; the 2-GPU lanes path for the dense model |
| 4 | **dense/head projections read once per 32 rows** in big verify blocks | GB10 16 users +8% | applies to xrows lanes (rows > 8) on both families |
| 5 | **int8 prefill** (+SmoothQuant scales) | prefill 1739 -> 2102 at 8K | I12 showed prefill is ~half the served wall at 8 lanes |
| 6 | KV admission: queue instead of HTTP 500 when K/V does not fit; free slot on failure | - | server robustness for 8+ lanes |
| 7 | composite matrices on side streams; graph-keep-mb eviction floor | +2% | small |
| **8** | **TurboQuant KV (`--kv tq3`, also `q8k-turbo3v` / `t4k-turbo3v`; src/kv/, docs/FLAGS.md:48-54, CREDITS.md:13-14)** - user 11-13 picked this | their benchmarks run tq3 KV by default | 27B KV = 16 attn layers x 4 KV heads x 256 = ~64 KB/token fp16 (planner arithmetic): 8x8K = 4 GiB, which is why I12 needed q8 to keep the head on the card. ~3-bit -> ~1.5 GiB -> room for **16 lanes** (kernel ceiling 8.61x at 16) or 16K per lane |

### Item 8 plan (after #1's measurement, before porting #3)
a. tqserve main on GPU 1, PAW-27B-X3.1, decode-only shape of I12: `--np 8` q8 KV vs tq3 KV (speed + greedy text equal?),
   then `--np 16` with tq3 at 4K-8K per lane. Report aggregate tok/s, VRAM, and greedy agreement vs q8.
b. If 16 lanes with tq3 beat 8 lanes q8 by >= 20% aggregate: port tq3 KV into TRUSS dense_hybrid (reference = tqLLM
   src/kv/ file:line), gate = teacher-forced agreement vs fp16 KV >= tqLLM's own, numbers in i14-results.md.

## Do (one item at a time, measure first)
1. **Measure before porting**: build tqLLM main (job-capped 24G, -j8, its own build dir) and on GPU 1 run PAW-27B-X3.1
   with DFlash2 at C=1 and with `--np 8` C=8. Does DFlash2 load for paw-dense (it maps to qwen35)? Table next to I12.
   This tells us whether #1 is worth porting and what the target is.
2. Port in order #1, #3, #5, #6 (ask before #2/#4/#7). Each port: reference = tqLLM file:line, gate = greedy text
   equal to TRUSS plain decoding, numbers in i14-results.md, docs per the docs-first rule. qwen4exp golden must pass.
3. Ring `I14 <item> DONE <numbers>` per item.

Same rules as BRIEF-I13: GPU 1 only, launch gate, <= 6 min per run, no subagents, stuck > 20 min ring.

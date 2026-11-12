# W2-results — 8-lane parallel run on the 125B (measured only)

**Part 1** (Stage W2-fix, 20:55): everything below is measured from the 20:26 W2-prof run,
`/tmp/lanes/w2/` — server logs, proxy receipt, `gpu.csv` (nvidia-smi 1 s), `prof1` nsys stats.
No predictions. Part 2 (the C=8 second split into GPU-working / lock-idle / host-sync-idle) needs a
**prof8** capture, which was lost in this run — rerun prepared in `tools/lanes/window_w2.sh`
(W2-fix: `W2_ONLY=prof8`, wait for `Generated:` before stop, capture t60..150 s, `LOGD=/tmp/lanes/w2b`).

**Correction (doorbell 20:35):** that line said prof8 reps and per-GPU busy/gap/cats csvs were in
`/tmp/lanes/w2`. They are not. `prof8.nsys-rep` is missing — capture ended t=200 s (20:30:08), nsys
began writing, `stop_ours`' `pkill -TERM -f lane8w2` at 20:30:14 also matches the nsys process and
killed it mid-write (only `/tmp/nsys-report-e256.qdstrm`, 2.2 MB, "incomplete or invalid"). Second
bug found now: the offline analyzer looked for `$LOGD/<rep>_kern_sum.csv` but nsys appends the report
name (`..._kern_sum_cuda_gpu_kern_sum.csv`), so the busy/gap/cats csvs were never produced even for
prof1. Numbers below were computed directly from the surviving files (`tools/lanes/w2_part1_analysis.py`,
read-only). `prof1.nsys-rep` + its stats ARE valid.

All tok/s below were measured **inside an nsys capture** (osrt+cuda+graph-node tracing intercepts every
launch) → they are a **lower bound** on the untraced server.

## 1. C=8 — P1 B, 8 lanes x 3072, proxy `--par 8` (server8.log, receipts.txt)

Receipt: `8 lanes · 21017 tok in 149.6 s · per-lane tok/s 22.6/24.2/26.0 · e2e 140.5 tok/s · plan
22779 ms · tail 3298 ms`. **Aggregate = 21017 tok / 149.6 s lane wall = 140.5 tok/s.**
Truncated: 4/8 lanes hit `length` at 3072 (lanes 1,4,6,7; 2,3,5,8 `stop`) — reported, not model failures.

Per-slot decode lines (last cumulative line per lane request; server-avg is the server's own figure):

| slot | lane tokens | server-avg tok/s | first→last s | tok/s over wall | end |
|---|---|---|---|---|---|
| 0 | 2807 | 23.3 | 117.3 | 23.9 | 20:30:11 |
| 1 | 1616 | 26.0 | 59.0 | 27.4 | 20:29:13 |
| 2 | 2990 | 25.4 | 114.7 | 26.1 | 20:30:09 |
| 3 | 3070 | 26.8 | 111.4 | 27.6 | 20:30:05 |
| 4 | 2849 | 24.2 | 114.4 | 24.9 | 20:30:08 |
| 5 | 2180 | 23.5 | 89.9 | 24.3 | 20:29:44 |
| 6 | 2990 | 25.2 | 115.3 | 25.9 | 20:30:09 |
| 7 | 1991 | 23.6 | 81.3 | 24.5 | 20:29:35 |

Per-slot server-avg **23.3/24.8/26.8 tok/s (min/mean/max)** — tight spread; all 8 slots decode
concurrently. Slot 0 additionally served the plan call (1180 tok @ 97.7 tok/s, 20:27:48–57) and one
498-tok request @ 82.8 tok/s ending 20:28:06 inside the plan window; lanes then started ~20:28:03.

## 2. C=1 reference — P1 A alone, 3000 tokens (server1.log, quality-a meta)

* Server decode line (final): slot 0, 2932 tok @ **108.0 tok/s** (brief's 108.1 — same line, rounding).
* Client wall: 3000 tok / 28.31 s = **106.0 tok/s** (`finish=length`, truncated at 3000 by design).

**C=8 aggregate / C=1 = 140.5 / 108.0 = 1.30x.** Mean per-lane at C=8 (24.8) = **23% of solo speed**.
(Per-lane and aggregate always together, per rules: 22.6/24.2/26.0 per lane ↔ 140.5 aggregate.)

## 3. nvidia-smi util / power per GPU per phase (`gpu.csv`, 1 s, cap 250 W during the window)

| phase | wall | gpu1 util | gpu1 W (max) | gpu2 util | gpu2 W (max) |
|---|---|---|---|---|---|
| server1 warm load | 20:26:49–20:27:44 | 1.8% | 108.7 (135.9) | 1.6% | 91.3 (138.8) |
| **C=8 decode (B)** | 20:27:44–20:30:14 | **87.8%** | **242.7 (250.7)** | **85.1%** | **231.4 (245.4)** |
| gap: prof8 write + wait_rep timeout + start | 20:30:14–20:32:21 | 0.3% | 31.2 | 0.1% | 27.7 |
| server2 warm load | 20:32:21–20:33:11 | 1.6% | 105.1 (129.8) | 3.5% | 94.2 (133.4) |
| **C=1 decode (A)** | 20:33:11–20:33:41 | **40.0%** | **212.7 (231.8)** | **45.4%** | **192.2 (212.7)** |
| stop ours + pm2 restore | 20:33:41–20:34:18 | 0.0% | 36.9 | 0.0% | 26.7 |

VRAM held ~20.0 / 17.7 GiB (both servers). C=8 sits at the 250 W power cap; C=1 does not (212/192 W).
The 20:30:14–20:32:21 GPU-idle gap is the lost-prof8 window: nsys writing, then `wait_rep` spinning
120 s on the rep that never landed (its timeout is why server 2 started at 20:32:21).

## 4. prof1 (C=1, 60 s capture t50..110) — kernel time by category + GPU busy %

GPU events exist only during prefill+decode: span **27.6 s** per GPU. Kernel-time categories
(`prof1_kern_sum_cuda_gpu_kern_sum.csv`, sum 22 251 ms of kernel time):

| category | ms | share |
|---|---|---|
| dense_gemv | 6654.5 | 29.9% |
| wait_spin (wait_plan + spin kernels) | 6208.1 | 27.9% |
| expert_window (moe/window/gather/routing) | 5126.9 | 23.0% |
| other (hc/norm/silu/add_mapped/dequant...) | 2778.8 | 12.5% |
| attn_gdn | 1304.8 | 5.9% |
| head_sample | 120.3 | 0.5% |
| draft_mtp | 57.7 | 0.3% |

Waiting runs ON-GPU: `wait_plan_kernel` 5269.2 ms in 37 051 launches (med 117 us, max 9.98 ms),
`spin_kernel` 938.9 ms in 33 120 launches (med 8.3 us, max 5.13 ms) — 27.9% of all kernel time is the
GPU waiting, at C=1.

GPU busy (union of kernel/memcpy/memset intervals over streams, `prof1_gpu_trace`):

* cuda:0 = physical GPU 1: 864 635 events, busy 11 512 ms / 27.6 s = **41.7%**
* cuda:1 = physical GPU 2: 846 849 events, busy 12 582 ms / 27.6 s = **45.7%**

Cross-check against §3 C=1 phase (40.0% / 45.4% nvidia-smi util): consistent within the phase-window
difference.

## 5. What is NOT here (part 2, after the w2b rerun)

* C=8 GPU busy %, kernel categories, and the split of a C=8 second into GPU-working / GPU-idle-holding-
  lock / GPU-idle-in-host-sync — needs `prof8.nsys-rep` (lost) + `round8.rt` (kept raw; the dump needs
  engine teardown to flush — check `round8.rt` size in w2b).
* Quality checks (node --check / undef-W / Chrome) on the W2 B output — planner relaunch brief.
* Draft-acceptance behavior at C=8 vs C=1 (lines in `server8_slots.log` / `server1_slots.log`).

Sources: `/tmp/lanes/w2/{server8.log,server8_slots.log,server1.log,server1_slots.log,gpu.csv,
proxy-out/receipts.txt,quality/P1/meta.json,quality-a/P1/meta.json,prof1_*_*.csv}`; analysis
`tools/lanes/w2_part1_analysis.py` (read-only).

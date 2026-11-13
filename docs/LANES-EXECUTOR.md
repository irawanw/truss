# LANES-EXECUTOR: briefs for the executor (dshline, PAW-125B on GPUs 1+2)

Plan: `docs/PLAN-20261112-lanes-1000.md` (read sections 1, 3, 4, 4a; skim 2). Planner = Claude (tmux `claude`).
You are the executor: you code and measure; you do not change the plan's goals or gates.

## Rules (every stage)

- **CLEAN CODE GATE (user 11-13).** The pre-commit hook runs `python3 -I tools/structure_check.py` (docs/CODE.md
  "Structure check"): no new duplicate blocks, no getenv outside `src/engine/options.cc` (add an `Options` field),
  no family names in engine/runtime/blocks/api/server, no dates/step ids in comments, functions <= 120 lines,
  snake_case, every new src file on a docs/reference page. A failing commit is fixed, never `--no-verify`, never
  `--init`/hand-edited baseline.
- **NO SUBAGENTS (HARD RULE, user 11-13).** The brain server has one sequence slot. Each subagent evicts the main session's prompt cache: reuse drops to 0, every turn re-reads ~90K tokens and waits 40-100 s for the slot. Work alone in one session.
- **HOST SAFETY (HARD RULE, user 11-13). This box is a Vast host with paying renters. A stall hurts its reputation.**
  On 11-13 at 05:18 an inline `python3 - <<EOF` GGUF header scan with no cap ran `f.read(u64())` on the 48 GB model.
  It read about 50 GB into RAM, MemAvailable fell from 72 to 20 GB, load reached 58, and the host stalled for 16 min
  until the user killed it.
  - You run inside `executor.slice` (28 GB RAM, 12 cores) via `~/bin/dshline-capped`. If you hit the cap, your
    command is killed. That is the guard working: make the command smaller, never work around it.
  - Never read a model file (.gguf, .safetensors, .bin) whole. Header scans use the engine's parser
    (`src/formats/gguf.cc`) or cap every length read: `n = u64(); assert n < 1<<20`. Never `f.read()` with no size,
    and never `f.read(n)` with an unchecked n.
  - Builds run with `-j8` at most.
  - Before any command that touches more than 1 GB of data, check `free -g` and `uptime`. If MemAvailable is under
    40 GB or load is over 24, wait and ring the planner.
  - Never start anything that uses a GPU. GPU windows are launched by the planner only.

- **Bench budget (HARD RULE, user 11-13): see `docs/CODE.md` "Bench budget".** One question per window, one
  model load, only the arms that answer it, ≤6 min (cap 10). No golden unless you commit shared code, no reload
  per arm, no full 512-step teacher/solo/xslot suite except for the final gate number. The old 30-60 min
  tk-bench window is retired. Any older stage below that asks for it follows this rule instead.

- **Your own model runs on the server you test.** pm2 `truss-x31-2gpu`, :8113, GPUs 1+2. Never stop or restart it
  inside your turn (you would kill yourself). GPU work that needs the server down goes into a window script (W1)
  that the planner reviews and launches.
- GPUs 0 and 3 belong to a renter: never touch, never list them in `CUDA_VISIBLE_DEVICES`.
- Chrome, page loads and screenshots only on the 3060 box: `ssh gpurental@192.168.18.18`, under
  `flock ~/strand-golden.lock`, `timeout 60`. Never Chrome on this box.
- The tree has other people's uncommitted edits (`tools/tk-bench/spec.cu`, `src/api/truss_vision.cu`,
  `src/model/qwen4exp/vision/*`, `docs/reference/model-qwen4exp.md`). Never revert, stash or commit them.
  Put your work in new files under `tools/lanes/` and `docs/lanes/`; commit only those (`git add <paths>`).
- Every result gets a row in `TRACKER.md` (next free number) and a line in `docs/lanes/LOG.md`.
- Doorbell: when a stage ends, is blocked, or you need the planner, run
  `echo "$(date +%H:%M) <STAGE> <DONE|BLOCKED|NEED> <one line>" >> /tmp/lanes/doorbell` and stop.
- Report per-lane and aggregate tok/s together, always. Never the aggregate alone.

## Stage E1 (start 17:05, deadline 19:35): quality proxy + window prep, live server only

**E1.a Lane proxy** `tools/lanes/lane_proxy.py` (stdlib + `urllib` or `httpx` if already installed; <= 400 lines).
OpenAI `/v1/chat/completions` on 127.0.0.1:8115, model id `paw125b-lanes`, upstream :8113.
1. Plan call (non-stream, `enable_thinking:false`, temperature 0.3): ask for JSON only:
   `{"file": "...", "contract": "<code the core lane must define, incl. the registry object W and its hooks>",
   "lanes": [{"id":1,"topic":"...","spec":"...","est_tokens":N}, ...]}`. N from request field `truss_lanes`
   (default 8). Tell the model: lane 1 writes HTML + CSS shell, lane 2 the core + `window.W`, the rest are plugins
   that start `try { const T = W.THREE ... }` and use only W's hooks; balance est_tokens so no lane is > 1.5x the mean.
   Parse with a retry on bad JSON (max 2).
2. Lane calls: each gets system + user prompt + contract + "write lane k only, code only". Run with
   `--par` concurrency (default 1: the live server has one slot; prefix reuse makes later lanes cheap).
3. Stream to the client as round-robin chunks, each a fenced block headed `// -- lane k/N · topic --`.
4. Assemble the file in lane order, write it to `--out-dir`, finish with the receipt line:
   `N lanes · T tok in S s · per-lane tok/s min/mean/max · e2e tok/s · plan ms · tail ms`.
Hint: the server's SSE delta is in `choices[0].delta.content`; usage arrives in the last chunk.

**E1.b Quality suite** `tools/lanes/quality.py`. Prompts (`docs/lanes/prompts/`):
P1 verbatim "build me a html three.js website for harry potter, it should be a masterpiece."
P2 "build a single html file three.js walking demo: a meadow with grass, rocks, a few trees, WASD + pointer-lock look, day sky."
P3 "build a single html file canvas app: a pixel-art level editor with tile palette, undo, save/load to JSON."
For each prompt: A = one direct request to :8113 (serial baseline, same max tokens), B = proxy with 8 lanes.
Checks per output: `node --check` on each extracted `<script>`; static count of `W.<name>` uses that the core
lane never defines; 3060-box headless Chrome load: console errors, a screenshot after 3 s.
Publish A | B screenshots side by side under `/var/www/strand/review/lanes/<P>/` (one image each, full size).
Write `docs/lanes/E1-quality.md`: table per prompt (tokens, seconds, syntax ok, undefined W refs, console errors).

**E1.c Window W1 script** `tools/lanes/window_w1.sh` (write + `bash -n`, do NOT run). In order:
preflight (GPUs 1,2 only; `nvidia-smi` power cap 250 W on 1,2; `~/bin/job-capped`); `pm2 stop truss-x31-2gpu`;
- M1: `build-dsv41/tk-bench-moe-trace` teacher-forced over E1.b's 8-lane outputs (served tokenizer) and over 8
  unrelated prompts as control; dump per-token per-layer top-10 expert ids. Read `tools/tk-bench/moe_trace.cu`
  for its args first.
- M2: `tk-bench-spec` tentative windows R = 8, 16, 64, 128, 256 rows on the M1 lane text, log ms per pass.
- `pm2 start truss-x31-2gpu`, wait for `{"status":"ok"}` on :8113 (timeout 180 s), restore power cap 275 W,
  then `echo ... W1 DONE >> /tmp/lanes/doorbell`.
Whole window `timeout 1500`. Logs to `/tmp/lanes/w1/`.
**E1.d Offline union** `tools/lanes/union.py`: from M1's dump, distinct experts per layer for L = 8 / 16 / 32 lanes
x 8 rows, and the share inside the resident set (top 185 and top 280 per layer of `data/usage_strata_rank.f32`).
Test it now on a synthetic dump.

When E1 is done: commit (`lanes: E1 ...`), TRACKER row, doorbell `E1 DONE` + `W1 READY`, stop.

## Stage E1-fix (start 18:20, deadline 19:50): the E1 numbers are invalid, fix and re-run

Planner review of E1 (18:15): B's syntax failures are a harness bug, not the model.
- `/tmp/lanes/quality/P*/lane_k.txt` hold **one token per line** (P1 lane 1: 1,644 lines for 5,382 bytes). A.raw.txt is fine
  (562 lines / 35 KB). The proxy's own saved file (`/tmp/lanes/proxy-out/*-index.html`, path in each receipt) looks sane.
- Cause to confirm: the proxy calls `chunk_lines(d, max_lines=2)` on each **delta** (one token), so every token becomes its own
  labelled chunk, and quality.py rebuilds lane text from those chunks with a newline between them.
Fix:
1. Proxy: keep a per-lane pending buffer; append each delta, emit only complete lines from it (`chunk_lines` on the buffer,
   keep the unfinished last line), flush the rest when the lane ends. Write each lane's raw `st["text"]` to
   `<out-dir>/<ts>-lane_k.txt` and list those paths in the receipt.
2. quality.py: take B's HTML and lane texts from the proxy's saved files, never from the client stream.
3. Budgets: A `max_tokens 32768`; B 8 lanes x 4096. Record `finish_reason` per call and add a `truncated` column
   (A and each lane). Truncated outputs are reported, not counted as model failures.
4. First re-check the existing proxy-out files with the fixed checker (no generation), put that in the log, then re-run
   P1-P3 (A and B) and overwrite `docs/lanes/E1-quality.md` + the review pairs.
W1 waits for this: its M1 tokenizes lane_k.txt, so it must read the fixed files. Update window_w1.sh paths, `bash -n`.
Then commit, TRACKER row, doorbell `E1 DONE` + `W1 READY`, stop.

## Stage W1-debug (start 19:00, deadline 20:00): W1 cannot start M1

Planner ran W1 five times 18:51-18:58 (server restored each time). Fixed by the planner in window_w1.sh: `sudo -n` for
`nvidia-smi -pl`; `sys.argv[3:]` in the tokenizer heredoc; launch needs `XDG_RUNTIME_DIR` + `DBUS_SESSION_BUS_ADDRESS` set
(job-capped uses systemd-run --user); switched to the served 2-GPU split (`CUDA_VISIBLE_DEVICES=1,2 TRUSS_LAYER_SPLIT=24
TRUSS_LAYER_SPLIT_DEVICE=1`); CAP_GB 48 -> 84. Still: `tk-bench-spec` is OOM-killed by its job-capped scope within ~10 s,
before printing anything (journalctl --user: "killed by the OOM killer"). The served server runs the same model in ~8 GB RSS.
Find out why, without stopping the server:
1. Read how tk-bench-spec opens the model (mmap? read into anon memory? `cudaHostRegister` on file pages?) and compare
   with server.app's path. Hint: grep `mmap|cudaHostRegister|cudaMallocHost|read\(` in src/api and tools/tk-bench/spec.cu.
2. Measure without the GPU: if there is a load path that needs no CUDA, run it under `job-capped 84 /usr/bin/time -v`.
3. Pick the fix: a bench flag/env that loads like the server, or drive M1 through a second server instance on :8114 with
   `TRUSS_ROUTE_TRACE` (REPORT-002 ran server.app this way) plus `--n-ctx 65536`.
Write the fix into window_w1.sh, `bash -n`, doorbell `W1 READY` with one line on the cause. Do not run the window yourself.

## Stage E2 (start 19:16, deadline 21:00): W1 analysis, G0 verdict, one contract fix

W1 ran 19:08-19:14 on the served 2-GPU split (planner fixed `@` prompt prefixes). Outputs in /tmp/lanes/w1/:
`m1_lanes.trace` (24 lane texts), `m1_control.trace` (8 unrelated prompts), `m2_r8_lane0.passlog` + log.
The synthetic `tk-bench-moe-trace` sweep R=16..256 aborted (rc 134): read `m2_moetrace_R16.log`, report why, do not rerun.
1. `union.py` on both traces: distinct experts per layer for L = 8 / 16 / 32 lanes x 8 rows (lanes drawn from the same
   prompt's lanes first, then across prompts), and the share inside the resident set (top 185 / top 280 per layer of
   `data/usage_strata_rank.f32`). Control the same way. Table: L, U mean / p90, resident share, lanes vs control.
2. From the R=8 passlog: ms per pass and tokens per pass on lane text. Then fill the section 2 model of
   `docs/PLAN-20261112-lanes-1000.md` with the measured U(L) and give the predicted aggregate at 8 / 16 / 32 lanes.
3. G0 (plan section 3): Track A go if U(16) <= 250 with >= 85% resident. State PASS / FAIL with the numbers.
4. Quality: E1 B pages break on undefined W hooks (P2: 22 refs, 8 console errors). Try ONE fix in the proxy, behind a flag
   `--core-first`: lane 2 (core + `window.W`) runs first and alone; the other lanes get the core's actual code in their prompt
   instead of the contract text, then run. Re-run P2 and P3 B only; table undef refs / console errors / tail ms vs E1.
Write `docs/lanes/E2-results.md`, TRACKER row, commit, doorbell `E2 DONE <G0 verdict> <quality one line>`, stop.

## Stage W2 (start 19:50, deadline 20:40): real 8-lane parallel run on the 125B (user: "try 8 lane first")

Write `tools/lanes/window_w2.sh` (same safety frame as W1: canary `job-capped 24G`, caps with a `G` suffix, `sudo -n` for
`nvidia-smi -pl`, trap restores pm2 `truss-x31-2gpu` + 275 W on every exit, whole window `timeout 1800`, GPUs 1,2 only).
Inside: `pm2 stop truss-x31-2gpu`; start an 8-slot server on :8113 with the served settings of
`~/ML_projects/flashnext/20261004_selfopt/scripts/selfopt_brain_2gpu.sh` except `TRUSS_SLOTS=8 --n-ctx 65536`
(8 x 8192 positions; REPORT-002 section 8 has a working command line); wait for health; start the proxy on :8115 with
`--par 8`; run P1-P3 B (8 lanes x 3072 so prompt + plan + lane fit in 8K) and, for comparison, P1-P3 A (one request,
max_tokens 6000); collect receipts, per-lane and aggregate tok/s, the server's per-slot decode lines, nvidia-smi util/power
every 2 s; stop the 8-slot server; restore. Logs and outputs under /tmp/lanes/w2/.
Then STOP: `bash -n`, doorbell `W2 READY`. The planner launches it and relaunches you afterwards to write
`docs/lanes/W2-results.md` (quality checks like E1: node --check, undef W refs, 3060 Chrome load, review pairs).

## Stage W2-prof (start 20:20, deadline 21:00): measure where the 8-lane time goes (user: no more assumptions)

Change `tools/lanes/window_w2.sh` (keep its safety frame and restore trap):
1. 8-slot server as now, but run it under `nsys profile --trace=cuda,nvtx,osrt --cuda-graph-trace=node --capture-range=none
   --duration=150 -o /tmp/lanes/w2/prof8` (check `which nsys` first; if missing, ring BLOCKED).
2. Load during the capture: proxy `--par 8`, P1 B only (8 x 3072). Then 1 request alone (A, 3000 tokens) as the C=1
   reference, also inside the capture window or a second 60 s capture `prof1`.
3. Keep the server log (per-slot decode lines, rounds, longest gap) and nvidia-smi util/power every 1 s.
4. After restore, offline: `nsys stats` per GPU: GPU-busy ms per second of wall, kernel time by category (expert window,
   dense gemv, attention/GDN, draft/MTP, head), host-side gaps between kernels, and the time slots spend waiting for the
   last-stage lock (NVTX `kRound`/`kPick` ranges if present; else measure from `pipeline_slots.cu` timestamps in the log).
Report ONLY measured numbers in `docs/lanes/W2-results.md`: C=1 vs C=8 per-lane and aggregate tok/s, GPU busy %, and the
measured split of a C=8 second into: GPU working / GPU idle while a slot holds the lock / GPU idle in host sync. No
predictions. `bash -n`, doorbell `W2 READY`, stop; the planner launches.

## Stage W2-fix (start 20:40, deadline 21:05): prof8 was lost, rerun it only
Measured (planner, from /tmp/lanes/w2): prof1 ok. prof8.nsys-rep missing: capture ended at t=200 s (20:30:08), nsys
began writing, then stop_ours at 20:30:14 ran `pkill -TERM -f lane8w2`, which also matches the nsys process, so it
died mid-write (/tmp/nsys-report-e256.qdstrm 2.2 MB, QdstrmImporter: "incomplete or invalid").
Fix in `tools/lanes/window_w2.sh`:
1. Add `W2_ONLY=prof8` (env) to skip server 2 / prof1 (we have it).
2. Before stop_ours after the B load: wait (timeout 400 s) for `Generated:` in server8.log, or for the .nsys-rep to be
   non-empty AND no `nsys` writing; only then stop. Hint: `timeout 400 tail -n +1 -F "$LOGD/server8.log" | grep -m1 -q 'Generated:'`.
3. Make the capture end before the load ends: `--delay 60 --duration 90` (decode is in full swing at t=60..150 s).
4. Do not overwrite the old run: LOGD=/tmp/lanes/w2b.
Then write `docs/lanes/W2-results.md` part 1 from /tmp/lanes/w2 (prof1 + server logs + gpu.csv), measured only:
C=8 per-slot tok/s (server lines), aggregate = tokens / lane wall, C=1 108.1 tok/s, nvidia-smi util/W per GPU per phase,
prof1 kernel time by category and GPU busy %. Fix your doorbell: the 20:35 W2 DONE said prof8 reps exist; they did not.
`bash -n`, doorbell `W2 READY`, stop.

## Stage I1 (start 21:05, deadline 21:35): served-config sweep at 8 slots, real speed (no nsys)
Measured by the planner from /tmp/lanes/w2b/prof8.sqlite (C=8, 90 s capture; dev0 = GPU 1 x16, dev1 = GPU 2 x8):
| | GPU 1 | GPU 2 |
|---|---|---|
| kernel time / wall | 89.0% | 81.6% |
| wait_plan_kernel (GPU spins on host expert plan/copy, runtime/doorbell.cu:30) | 32.7 s (36% of wall) | 36.8 s (41%) |
| spin_kernel (waits on CPU expert result) | 5.7 s (6%) | 5.8 s (6%) |
| real kernels (window, gemv, attn, ...) | ~41.7 s (46%) | ~30.9 s (34%) |
| H2D copies | 337 GB, link busy 24%, 15.3 GB/s | 835 GB, link busy 78%, 12.0 GB/s |
So at C=8 the GPUs wait on the host cold-expert path about half the time; GPU 2's x8 link is 78% busy.
Also: per-slot 21-27 tok/s, longest gap between rounds 777-784 ms (was 285 ms in the 20:26 run).
Task: `tools/lanes/window_i1.sh` (copy the w2 safety frame: GPUs 1,2 only, pm2 stop/start pair, restore trap,
job-capped `${CAP_GB}G`, sudo -n -pl, doorbell). One script, one server load per arm, NO nsys. Arms (all TRUSS_SLOTS=8,
served env from selfopt_brain_2gpu.sh otherwise):
  a0 base: --n-ctx 196608 (same total ctx as served; 8 x 24576)
  a1 TRUSS_LAYER_SPLIT=20   a2 TRUSS_LAYER_SPLIT=28   (layers [0,N) are on GPU 2, the x8 link)
  a3 TRUSS_PCIE_FRAC=0.1    a4 TRUSS_PCIE_FRAC=0.4
  a5 --n-ctx 262144 (only record load log lines + a0-style load; ring NEED if it fails to load, do not retry)
Load per arm: (1) C=1: one request, 1500 tokens, temp 0; (2) C=8: 8 different plain requests sent at once straight
to :8113 (no proxy; mix: 4 code, 4 prose, e.g. "write a 1500-word essay on ..."), max_tokens 2048, temp 0.
Record per arm: C=1 tok/s; C=8 per-slot tok/s (server lines) and aggregate = sum generated / wall from first send to
last finish; `nvidia-smi dmon -i 1,2 -s ut -d 1` (sm %, rx MB/s) during C=8; the load-log lines `expert store: ring
... (hot X GiB)` and `sequence slots`. Keep each arm's logs in /tmp/lanes/i1/<arm>/. Write a table to
docs/lanes/I1-results.md (measured only) + TRACKER row. Order arms a0,a1,a2,a3,a4,a5; total timeout 1800.
`bash -n`, doorbell `I1 READY`, stop. The planner launches.

## Stage I1b (start 21:40, deadline 21:55): rerun the 4 arms that never started
I1 a1,a2,a4,a5 did NOT fail on their settings: job-capped REFUSED them ("cap 84 GiB does not fit in 59.8 GiB") because
the previous arm's server RAM was not yet freed (see /tmp/lanes/i1/a1/server.log). a5 is not a 262144 result.
Fix `tools/lanes/window_i1.sh`: before each start_server, wait (timeout 180 s, poll 2 s) until MemAvailable - 12 GiB
>= 84 GiB; then recompute CAP_GB=$(cap_gib) per arm; if still < 56 after the wait, mark that arm SKIP_RAM (not FAIL_LOAD).
Add `ARMS=a1,a2,a4,a5` (env, default all) and LOGD=/tmp/lanes/i1b; keep a0/a3 rows from /tmp/lanes/i1 in the table.
Status words: FAIL_LOAD only when the server itself exits (not job-capped refusal). `bash -n`, doorbell `I1 READY`, stop.

## Stage I2 (start 22:22, deadline 22:50): split the C=8 MoE wait with the engine's own section profile
I1+I1b measured (C=8 agg): a0 196k 147.9, a5 256k 149.6, a4 pcie0.4 144.0, a3 pcie0.1 141.3, split20 132.2, split28 124.9.
256k costs ~0.07 GiB hot per GPU. Config is not the lever; the engine is. Keep 24 / 0.2.
DOORBELL CHANGE: your sandbox /tmp is private; ring by appending to `$HOME/trellis-kernel/docs/lanes/doorbell.txt`.
Task: `tools/lanes/window_i2.sh` (copy the I1b frame incl. wait_ram + per-arm cap). One server, a5 settings
(--n-ctx 262144, TRUSS_SLOTS=8, split 24, pcie 0.2), plus `TRUSS_PROFILE_SECTIONS=1 TRUSS_SECT_CSV=$LOGD/sect.csv`
(src/engine/profile.h: sections 7..12 = router+publish, wait host plan, wait copies, expert kernel, CPU join, peer join;
Host t[] = driver timeline). Load: C=1 x3 (1500 tok, temp 0, three different prompts) then the I1 C=8 mix (2048 tok).
Mark the CSV row ranges per phase (log the line count at each phase start/end).
Offline (after restore): per GPU (stage) and per phase, ms per pass summed over layers for sections 7..12 and 0..6,
mean host t[] values, ncpu mean; passes/s; plus C=1 tok/s mean/min/max of the 3. Also a 3rd arm load-only test:
--n-ctx 524288 (load log `hot` + `sequence slots`, no traffic; mark FAIL_LOAD only if the server exits).
Write docs/lanes/I2-results.md (measured only) + TRACKER row. `bash -n`, ring `I2 READY`, stop.

## Stage I3 (start 22:45, deadline 00:15): cross-slot batched pass, measure first (the real engine change)
Measured (I2, /tmp/lanes/i2/sect.csv.*): `Pipeline::round(slot)` (pipeline_slots.cu:286) runs ONE slot per pass; at C=8
the 8 slots take turns (6105 passes in 112.7 s), only 2 in flight (one per stage). Per-pass cost on GPU 2, summed over
its 24 layers: rows=1 moe_total 6.05 ms, mixer 2.95; rows=8 moe_total 14.88, mixer 3.59. So rows are cheap, passes are
expensive -> one pass must carry rows of SEVERAL slots.
Step 1 (this stage, offline, no server, no pm2): a bench `tk-bench-xslot` (tools/tk-bench/xslot.cu, CMake target,
docs/reference/tests-tools.md row) that loads the model on GPUs 1,2 with the served split (TRUSS_LAYER_SPLIT=24 device 1)
and S sequence slots, prefills each slot with a different real prompt (@ids from tools/lanes P1/P2 inputs or
20260930_truss_tg/data/prompt_code4k.i32 offsets), then times decode passes where ONE pass holds 1 row per slot for
S = 1, 2, 4, 8 (greedy argmax, no drafts). Needed engine change, gated by a new option (default off, golden unchanged):
`Chunk.slot` scalar -> per-row slot index (`Chunk.row_slot`, device int[T]); attention reads/writes each row's KV at its
own slot + position; GDN/conv state per row's slot; RoPE position per row. Find every kernel that takes `slot` /
`seq_pos` (grep `ctx().slot`, `seq_pos_`, `kv_` in src/kernels/attn*, src/kernels/gdn*, src/model/*flashnext*).
Correctness gate: for each S, row r's argmax token at each step == the token the same slot gives alone (S=1 run on that
slot), 64 steps; print first mismatch. Report: ms per pass and tok/s aggregate for S = 1,2,4,8, per stage, plus the
section split (TRUSS_PROFILE_SECTIONS) per S. Measured only; TRACKER row; docs/lanes/I3-results.md.
RUNNING IT NEEDS THE GPUs: write `tools/lanes/window_i3.sh` (I2 frame: pm2 stop/start pair, restore trap, wait_ram,
job-capped G cap) that builds nothing and only runs the bench. Build with `cmake --build build-dsv41 --target
tk-bench-xslot -j 8` (CPU only; check `nproc` load, leave cores for the live server). Ring `I3 READY` in
docs/lanes/doorbell.txt; ring `I3 NEED <question>` if a kernel's slot handling is unclear - the planner answers with hints.

## Stage I4 (start 23:35, deadline 00:45): make xslot exact, then batch the mixer
I3 measured: S=8 one pass 60.3 ms vs 8 solo passes 172.1 ms (2.85x), agg 132.6 vs 46.5 tok/s (no drafts).
Per pass GPU 1 at S=8 xrows: mixer 6.23 ms (S=1: 2.58) because attn/gdn/ple run per row; moe_total 13.64 =
wait_copies 5.68 + window 4.95 + cpu_join 3.03 + wait_plan 1.70.
Gate FAILED: S2 1, S4 1, S8 29 mismatching tokens. Is it a bug or reduction order? Find out first:
1. Gate mode `--teacher`: every step feeds BOTH arms the solo arm's token (so one mismatch cannot cascade). Per row and
   step log: argmax both arms, top1-top2 logit margin (solo), max |logit diff|. Report: count of mismatches, and how many
   have solo margin < 0.05. A mismatch with a margin > 0.5 is a bug.
2. If a bug: bisect by layer. `TRUSS_XSLOT_DUMP=<layer>` writes each row's hidden state after that layer in both arms;
   compare row r of xrows vs slot r solo; first layer with max-abs diff > 1e-2 (fp16 act) names the block. Usual suspects:
   a per-row position (RoPE/KV write index) taken from row 0; GDN conv state of row_slot[t] not advanced per row; the
   MoE CPU tier (cpu_join) mapping rows to experts when rows from different slots share an expert; the hint/prefetch
   path (TRUSS_HINT_K=3) keyed on a single slot.
3. Only when the gate is exact (or every mismatch has margin < 0.05): batch the GDN decode across rows (one launch,
   per-row state pointer array `state[row_slot[t]]`) and attention decode (per-row KV base + length). Measure mixer
   ms at S=8 again.
Window: reuse window_i3.sh (add the `--teacher` flag). Measured only, TRACKER row, docs/lanes/I4-results.md.
Ring `I4 READY` (window needed) or `I4 NEED` in docs/lanes/doorbell.txt.

## Stage I5 (start 00:45, deadline 02:00): commit I4, noise floor, batch the mixer
Planner verdict on I4 (/tmp/lanes/i4/xslot-gate.csv): all 4 teacher mismatches have solo margin <= 0.076 (near-ties),
none > 0.5; max_logit_diff median is 1.28 already at S=1 (xrows vs solo, ONE row) vs 0.86 at S=8, and the first
diverging layer moves (19..29). Not a cross-slot bug; run-to-run noise. Gate rule from now: teacher mismatches allowed
only with solo margin < 0.1, and max_logit_diff distribution at S=8 must not exceed solo-vs-solo's.
1. Commit I4 now: ONLY your files (pipeline.*, stage.h, stage_seq.cu, xslot.cu, window_i3.sh, docs/lanes/I3/I4,
   LOG). NOT truss_vision.cu, vision/*, spec.cu, model-qwen4exp.md, window_w1/i1 (others'/older). `git diff --cached
   --stat` before commit.
2. Bench arm `solo2`: the solo arm run twice -> solo-vs-solo max_logit_diff (the noise floor), same CSV columns.
3. Batch the mixer under TRUSS_XSLOT: GDN decode one launch for T rows with per-row state pointer (`state + row_slot[t] *
   state_stride`), conv state likewise; attention decode one launch with per-row KV base + length (row_pos[t]+1); PLE
   per row index. Keep the per-row path behind TRUSS_XSLOT_MIXER=0 for A/B.
4. Window (reuse window_i3.sh): S=1,2,4,8 x {solo, xrows mixer-per-row, xrows mixer-batched} + solo2; teacher gate.
Measured only; TRACKER row; docs/lanes/I5-results.md. Ring `I5 READY` / `I5 NEED` in docs/lanes/doorbell.txt.

## Stage I6 (start 01:40, deadline 02:40): one real bug at S=8 + a broken noise floor
Planner read of /tmp/lanes/i5/{m1,m0}/xslot-{gate,solo2}.csv:
- Speed: batched mixer S=8 56.4 ms/pass, 141.8 tok/s vs per-row mixer 60.5 ms, 132.2 (solo 172.0 ms, 46.5).
- BUG: S=8 row 5 step 4: batched 2198 vs alone 7734, solo margin 13.2 (m1) / 13.5 (m0). Same row+step in BOTH mixer
  arms -> not the batched mixer; I4 (6ea23c8) had no margin>0.5 mismatch -> likely a regression in code both arms run
  since 6ea23c8 (dsa_prefill/dsa_select/dsa_prepare/model.cu/stage changes in f8dabea), or a race.
- solo2 is NOT a floor: it is free-running (one near-tie at step 26 then x_tok(t) == solo_tok(t-1), a cascade).
Do:
1. solo2 must be teacher-fed exactly like the gate (run 2 fed run 1's token every step). Rerun = the true floor.
2. Reproduce the S=8 bug twice in one window (same build) -> deterministic or race. Then the layer dump
   (TRUSS_XSLOT_DUMP) for S=8 step 4 row 5: first layer > 1e-2 vs solo. Also run the same S=8 gate on a build of 6ea23c8
   (git worktree in /tmp, build-dsv41-i4, CPU build) in the same window: present there or not.
3. Fix it; gate rule unchanged (every mismatch solo margin < 0.1, floor-comparable diff). No perf work this stage.
Window: window_i3.sh with LOGD=/tmp/lanes/i6 (set LOWER/TAG i6). Ring `I6 READY` / `I6 NEED` in docs/lanes/doorbell.txt.

## Stage I7 (start 02:12, deadline 03:12): the race is in the CPU expert tier - it hits solo (= served) decode too
Measured I6 (/tmp/lanes/i6, docs/lanes/i6-results.md):
- r1 vs r2 same build: margin>0.5 mismatch MOVED (r1 row5 step4, r2 row5 step45) -> timing-dependent.
- 6ea23c8 has it too -> not an I5 regression.
- cp0 (TRUSS_CPU_TRELLIS=0): 512/512 rows EXACT, max logit diff 0 (bit-identical). But 108.3 ms/pass vs 56.4.
- teacher-fed solo2 floor with CPU tier on: max logit diff 7.5 at solo margin 15 (row4 step47) -> SOLO vs SOLO
  differs by far more than rounding. So the served path (solo, CPU_TRELLIS=1 CPU_DYNAMIC=1) is affected too.
Hint: a 7.5-20 logit jump is a wrong/partial expert result, not fp order. Suspects, in order:
 a) spin_kernel / cpu_join releasing before the CPU wrote ALL rows' outputs (flag written before data, missing
    __threadfence_system / volatile read / std::atomic release on the host side; mapped memory write ordering).
 b) the host CPU buffer reused for the next layer/pass while the GPU still reads it (add_mapped racing the next plan).
 c) CPU_DYNAMIC moving an expert between CPU and PCIe mid-pass so one expert is counted twice or zero times.
Do: 1. Read the CPU-tier handshake (moe_paths.cu run_doorbell, doorbell.cu spin_kernel, the CPU worker that fills
the mapped output) and write in docs/lanes/i7-notes.md which suspect the code allows, with file:line.
2. Window arms (S=8, teacher, solo2, same as I6 r1): d0 = CPU_TRELLIS=1 CPU_DYNAMIC=0; fix = your fix; fix2 = fix rerun.
Gate to pass: fix and fix2 both EXACT-or-floor with solo2 max logit diff < 0.1, ms/pass reported. 3. No perf work.
Window: extend window_i3.sh with MODE=I7 (LOGD /tmp/lanes/i7, report docs/lanes/i7-results.md). Engine fix must
keep golden 7/7. Ring `I7 READY` / `I7 NEED` in docs/lanes/doorbell.txt; never stop pm2 truss-x31-2gpu.

## Stage I7b (start 02:35, deadline 03:35): the race is in TRUSS_CPU_DYNAMIC, not the join
Measured I7 (/tmp/lanes/i7): solo2 max logit diff d0 (CPU_TRELLIS=1 CPU_DYNAMIC=0) = 0 EXACT but 112.6 ms/pass;
fix = 6.92, fix2 = 19.66 at 57.1 ms. So the dfee772 join fix is not it (keep it, it is correct), and the static
CPU tier is exact: the bug is the DYNAMIC split. Golden in-window was INVALID (env, not code): it ran with
20.78 GiB already in use on its GPU (pm2 back or wrong device) and mtp_slice8.gguf is missing at
ML_projects/flashnext/20261014_engine_refactor/data/ -> find where golden normally gets it (docs/reference tests).
Hint: same math on CPU or GPU gives ~1e-2 differences, not 7-20. A jump that size = an expert counted twice or
zero times, or with the wrong weight/input row. Look for: the host changing an expert's CPU/GPU assignment AFTER
the GPU read the plan (wait_plan_kernel copies the plan once; anything the host edits later is not seen), a
need_copy/go flag set from a stale plan, or the CPU tier using the slot's x row before publish wrote it.
Do: 1. Debug mode TRUSS_MOE_AUDIT=1: per (layer, pass) record the expert ids + weights the GPU applied and the ones
the CPU applied; assert each routed expert appears exactly once with its weight (sum of weights == router sum).
Print the first violation. 2. Window MODE=I7b (LOGD /tmp/lanes/i7b): a1 = audit on, solo2 (find the violation);
fix, fix2 = your fix with DYNAMIC=1, gate solo2 max logit diff < 0.1 both, ms/pass reported. 3. Golden: run it
FIRST in the window, while pm2 is stopped, on GPU 1 only, twice + byte compare; fix the mtp slice path.
Ring `I7b READY` / `I7b NEED` in docs/lanes/doorbell.txt; never stop pm2 truss-x31-2gpu; no GPU work by you.

## Stage I7c (start 03:06, deadline 03:50): the bookkeeping is right, the DATA is not - isolate by A/B, no theory first
Measured I7b (/tmp/lanes/i7b): audit a1 = 0 violations in 20480 checks (every expert applied exactly once, right
weight) yet solo2 diff 20.24; META_ORDER fix 6.96 / 20.33. Golden 4/4 identical (base q8 cold cold_q8; say why
3 configs did not run). Known exact: CPU_TRELLIS=0 (I6 cp0), CPU_TRELLIS=1 CPU_DYNAMIC=0 (I7 d0).
So a correct plan applies an expert whose BYTES or INPUT are wrong: e.g. a ring slot read before its copy landed
(a claim on a copy issued by an earlier hint/prefetch, TRUSS_HINT_K=3, that this pass's go flag does not cover),
a ring slot overwritten (evicted/re-filled) while a gemm still reads it, or the CPU worker reading x before publish.
Do (window first, theory after - this window is cheap, all arms S=8 teacher solo2, the served env):
 h0 = HINT_K=0 (DYNAMIC=1)   p0 = PCIE_FRAC=0 (DYNAMIC=1)   d0p = DYNAMIC=0 (re-confirm exact)
 ck = TRUSS_MOE_AUDIT=2: before each GPU expert gemm, checksum the slot's first+last 4 KiB vs the host copy of that
      expert (host-side, sampled: every pass on 1 layer per stage is enough) and print the first mismatch
      with slot/expert/seq/how the slot was filled (claim, hint, admit).
Then fix what the A/B points at; arm fix + fix2 in the SAME window only if you have it before 03:30, else ring
after the A/B. Gate stays: fix & fix2 solo2 max logit diff < 0.1, pass_ms reported.
MODE=I7c, LOGD /tmp/lanes/i7c, golden first as in I7b. Ring `I7c READY`/`I7c NEED`; never stop pm2; no GPU work.
I7c addendum (03:10): ONE model load for all A/B arms. HINT_K, PCIE_FRAC, CPU_DYNAMIC, MOE_AUDIT are host-side
knobs: make tk-bench-xslot take --arms "h0:TRUSS_HINT_K=0;p0:TRUSS_PCIE_FRAC=0;..." and re-read those knobs between
arms (setter or re-parse, no reload), each arm writing its own CSV dir. Target window <= 6 min. If a knob truly
needs a reload, say which and why in the doorbell.

### I7c planner code hints (03:25) - from reading moe_serve.cu + expert_store_ring.cu
1. The ONLY code that runs with CPU_DYNAMIC=1 and never with DYNAMIC=0 is the admission CLAIM path:
   moe_serve.cu:194 `if (admit_idle_ > 0 && n_cpu > 0 ...)` - n_cpu is set only in the dynamic branch (:99); the static
   branch (:102-104) leaves n_cpu = 0, so static never claims. Served env has TRUSS_ADMIT_IDLE=64.
   -> add arm a0 = DYNAMIC=1 TRUSS_ADMIT_IDLE=0. If a0 is exact, the bug is in claim/admit_step.
2. claim() (expert_store_ring.cu:391) reserves via ring_put(l,e,hint=true,copy=false): eviction checked against
   protect_ at CLAIM time only. Its bytes are written LATER by admit_step()->claim_issue() (:403, driver idle loop
   moe_driver.cu:101/118) with NO wait_compute - unlike admit() (:223) which waits because "copies overwrite ring
   slots that queued kernels may still read". Check: can a slot a claim owns still be read by a queued/ running
   gemm when claim_issue writes it? (e.g. the gemm of the NEXT pass reads e at that slot while pieces still land:
   on_device() = ring_at>=0 && !pend, pend cleared at landing :454 - but is pend cleared by a landing event of an
   EARLIER claim at the same off?  `Y.ring_at == off` only checks the offset, not which claim.)
3. Also suspect: claims run AFTER prefetch_hint(l) (serve :192 then :208): a claim may evict a just-hinted l+1
   expert whose copy is still queued; check hinted_[l+1] / pend handling for that case.
4. Your ck arm checks slot bytes at fetch time - it misses an overwrite DURING the gemm. Also checksum the same
   slot after the layer's compute event (cudaEventSynchronize on a recorded event, audit mode only) and print if
   it changed between fetch and after-gemm.

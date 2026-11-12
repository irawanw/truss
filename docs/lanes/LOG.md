# Lanes execution log (executor side)

- 17:02 E1 started (brief: docs/LANES-EXECUTOR.md).
- 17:19 E1.a lane_proxy.py live on 127.0.0.1:8115 (model paw125b-lanes); 2-lane smoke ok (653 tok, receipt line emitted).
- 17:51 E1.b suite done: P1/P2/P3, A serial vs B 8 lanes @12288 tok; A truncates on all 3 (0 closed scripts),
  B yields 7 individually-checkable scripts; W registry holds (undef W refs 0 everywhere); screenshots
  published /var/www/strand/review/lanes/{P1,P2,P3}/ (A|B side by side).
- 18:07 E1.b supplementary P3 B @24576: 15337 tok, 4/7 scripts parse, 2 lanes hit 3072 cap, 1 global name
  collision (`selected`); shell lane still overflowed -> Chrome swallowed scripts (blank). Budget/contract
  issue, not fan-out. docs/lanes/E1-quality.md.
- 18:10 E1.c window_w1.sh written (bash -n ok, NOT run — planner launches). Deviations documented in header:
  M1 = TRUSS_ROUTE_TRACE + tk-bench-spec over tokenized lane text (decode routing only); M2 real R=8 via
  PASSLOG + synthetic moe-trace sweep 16..256 (spec.cu verifies <=9 rows/pass).
- 18:12 E1.d union.py works on synthetic dump: U/layer mean L8 244 / L16 366 / L32 464; resident shares track
  rank fractions as expected (sanity). Real numbers need the W1 window.
- 18:13 E1 DONE committed; W1 READY (planner to run: timeout 1500 bash tools/lanes/window_w1.sh).
- 18:20 E1-fix: confirmed the planner's cause + two more harness bugs. (1) proxy ran chunk_lines on each delta (one
  token) -> every token its own labelled chunk AND throughput capped at the client drain rate (~19 tok/s/lane vs
  serial 105); quality.py then rebuilt lane text from those chunks (one token per line). (2) assemble() doubled
  <script> when the shell wrapped /* LANES */ in its own script tag. (3) lanes that self-wrap in <script>/fences got
  a second wrapper -> node --check failed on the wrapper, not the model's JS. Fixes: per-lane pending buffer, emit
  only complete lines + tail flush; raw lane texts saved to <out-dir>/<ts>-lane_k.txt + <ts>-manifest.json
  (finish_reason per lane), paths listed in the receipt; quality.py takes B's HTML/lane texts from the proxy's saved
  files only; budgets A 32768 / B 8 x 4096; `truncated` column (finish_reason=length), truncated not counted as model
  failure; assemble strips dangling open/close tags + outer fences/wrappers (raw lane files stay raw).
- 18:21 Re-check of EXISTING proxy-out files with the fixed checker (no generation, chrome on, /tmp/lanes/recheck.json):
  P1 1794479325 (34.8 KB): node 0/8, undef W 32, console 0 -- core lane truncated at the old 1536 cap, real model-side
  breakage; P2 1794480173 (3.6 KB): node 5/7 (2 FAILs are the old double-<script> artifact), console errors 7;
  P3 1794480319 (22.6 KB): node 5/7, undef W 0, console 0; P3supp 1794480782 (45.2 KB): node 3/7, undef W 3.
  So the old "B fails everywhere" table was mostly harness; real defects concentrate in truncated lanes.
- 18:22 E1-fix re-run launched: P1-P3 A (32768) + B (8 x 4096), chrome + publish on; log /tmp/lanes/quality-run2.log.
- 18:49 E1-fix re-run done (27 min, live server only; per-lane tok/s min/mean/max + e2e always together).
  P1: A 18955 tok 198 s (95.6 tok/s, finish=stop, 1 script node-ok); B 28503 tok 442 s, per-lane 42.3/78.7/136.8,
  e2e 64.5 tok/s, 8 scripts, node FAIL 4, undef W 3, console 0, truncated 5/8 (4096 cap still binds on masterpiece).
  P2: A 32768 tok 360 s (91.0 tok/s, truncated, 0 closed scripts); B 9478 tok 112 s, per-lane 116.7/127.7/138.0,
  e2e 84.6 tok/s, 8 scripts, node FAIL 2, undef W 22, console errors 8, truncated 1/8.
  P3: A 15825 tok 149 s (106.1 tok/s, stop, node-ok); B 9008 tok 100 s, per-lane 64.7/125.1/144.7, e2e 90.1 tok/s,
  7 scripts ALL node-ok, undef W 11, console errors 4, truncated 0/8.
  Harness fix confirmed: B e2e 64.5-90.1 tok/s (was 17.9-30.4, the drain cap); P3 B clean parse end to end.
  Remaining B defects are real model/contract issues: lanes use W hooks the core never exports (P2 THREE/hooks/mats,
  P3 future/cleanup), one P2 lane emitted a whole HTML doc inside its script, P1 core truncated at 4096.
  Review pairs republished /var/www/strand/review/lanes/{P1,P2,P3}/; docs/lanes/E1-quality.md + out/ overwritten
  with the fixed run; report() node-failure side label bug fixed too (B script 0 was printed as A).
- 19:10 W1-debug (window_w1.sh cannot start M1; live server untouched, window not run). Cause = a unit bug, not RAM:
  job-capped passes its first arg straight to `systemd-run --user --scope -p MemoryMax=$MAX`, and systemd reads a
  bare number as BYTES -> `job-capped 84` set MemoryMax=84 bytes -> the scope is memcg-OOM-killed on its first page
  fault (<1 s, before any output). Kernel log names the victim as the 14 MB systemd-run (total-vm 14716 kB), and the
  planner's m1_lanes.log shows the preflight passing ("MemAvailable 100.4 GiB ... cap 84 GiB") then "Killed".
  Reproduced without GPU: `job-capped 40 /bin/true` rc 137 instant, `job-capped 40G /bin/true` rc 0.
  Load path checked as asked: bench = server path (expert_store.cu anonymous cold copy, pread-filled, cudaHostRegister
  per layer => pinned); live server 33.4 GiB RSS / 29.7 anon (14.2 + 12.8 GiB stage copies) with 102.9 GB pack vs
  37.8 GB of VRAM on GPUs 1+2, so no bench flag and no second :8114 server is needed. No-CUDA measurement
  (job-capped + /usr/bin/time -v, /tmp/lanes/w1-debug-dd.txt): pack via read() = 1.3 GB/s, max RSS 10 MiB (file pages
  are reclaimable cache, not RSS) => hard need ~35 GiB (the pinned copy), #72's 47 GB load peak is reclaimable.
  Fix: `${CAP_GB}G` everywhere, a 24G canary BEFORE pm2 stop (137=unit, 75=no room), and cap = min(84, MemAvailable-16)
  recomputed after the stop, refused below 56G. bash -n ok. Doorbell W1-debug DONE + W1 READY.
- 19:20 E2 started. union.py fixed (header L=25 vs keys 24..48 + drafter layer 48: iterate real model layers,
  map usage rows by model layer, skip 48) and run over /tmp/lanes/w1 traces: lanes U(8/16/24)=198/295/341
  (p90 230/337/390), resident @185 32.8/41.0/43.6%, @280 52.3/59.8/62.1%; control U(8)=170 @185 61.2%.
  G0 FAIL (U(16)=295>250 and share<85%). Lane-corpus-chosen residency tops out at 80.5%@185 / 92.1%@280 traffic
  but the set itself is 295 wide. m2_r8 passlog: 42.7 ms/pass host, 4.53 tok/pass, rows=8 47.5 ms mean,
  total=15.9+3.93x rows (cold; M1 adapted 31.15 ms and 3.46 tok/pass), CPU-tier 0.055 ms per distinct
  non-resident expert-layer-call. rc 134: moe_window.cu:648 caps the traced window at n_rows 8 (16 -> abort);
  R=8 synthetic 227.2 us/launch. --core-first added to lane_proxy.py (flag, off), P2/P3 B-only re-run on :8116:
  P2 undef W 22->0, tail 33.1->1.8 s, console 8->12; P3 undef W 11->95 (core exports no W + core lane hit
  4096=length). Flag kept off; second bug found: module core vs classic plugin lanes = execution order.
  Docs: docs/lanes/E2-results.md, out/e2_union_{lanes,control}.csv.
- 20:05 W2 started (script only, not run). tools/lanes/window_w2.sh: W1 safety frame (24G canary, G-suffix caps,
  sudo -n -pl, trap restores pm2 truss-x31-2gpu + 275 W on every exit, self timeout 1800, GPUs 1,2 only). Inside:
  stop the :8115 proxy (exact PIDs) -> pm2 stop -> 8-slot server :8113 = served settings of selfopt_brain_2gpu.sh
  except TRUSS_SLOTS=8 --n-ctx 65536 (8x8192 pos, REPORT-002 s8; --name lane8w2 so pkill can never hit the pm2
  server; job-capped ${CAP_GB}G ceiling, cap>=56G gate after the stop) -> health 300s -> proxy :8115 --par 8 ->
  P1-P3 B 8x3072 (quality.py --b-only) -> P1-P3 A one call 6000 (quality.py NEW --a-only: --max-tokens is the
  shared budget, A must not split 8x750) -> per-slot decode lines + nvidia-smi --loop=2 util/power -> restore
  (ours down, pm2 start, health, 275 W, served --par 1 proxy back) -> W2 DONE. bash -n ok; a-only path dry-ran
  live with max_tokens 8 (A.html/meta.json written, proxy untouched). Not executed - planner launches.
- 20:28 W2-prof started (script edit only, not run). window_w2.sh now: both 8-slot servers run under nsys
  (/usr/local/cuda/bin/nsys 2024.4.2 - not on PATH; BLOCKED only if neither which-nsys nor that path exists):
  prof8 = --trace=cuda,nvtx,osrt --cuda-graph-trace=node --capture-range=none --duration=150 (+--delay=50,
  verified 20:18: duration counts from process start and nsys DETACHES at end, target lives - delay keeps the
  ~50s warm load out of the window), load during capture = proxy --par 8 + P1 B only 8x3072; prof1 = second
  60 s capture (+delay 50) with P1 A alone 3000 tok as C=1 reference (brief's offered alternative; A-after-B
  does not fit prof8's window). Lock-wait: engine has NO NVTX kRound/kPick - same pipeline_slots.cu sites write
  TRUSS_ROUND_TRACE binary (round_trace.h v6); both servers get TRUSS_ROUND_TRACE=$LOGD/round{8,1}.rt, offline
  pass runs u_trace_report.py --sites --visible 1,2; fallback = line-timestamped server log (%H:%M:%S.%3N) +
  slot_gaps_{C8,C1}.csv (rounds, longest gap per slot). nvidia-smi --loop=1. Offline AFTER restore (CPU only):
  nsys stats kern_sum/gpu_trace/nvtx_sum/api_sum per rep + inline analyzer -> per-GPU busy-ms-per-wall-second
  (union over streams), gap lists, kernel cats csv (expert_window/dense_gemv/attn_gdn/draft_mtp/head_sample),
  slot gaps; analyzer smoke-tested on synthetic nsys-shaped csvs (caught busy%% 1000x bug). Safety frame
  untouched: 24G canary, G caps, trap restores pm2+275W+served --par 1 proxy, self timeout 1800, GPUs 1,2.
  bash -n ok. Not executed - planner launches. Note: window_w2.sh had lost its owner read bit (0711) - fixed 755.
- 20:58 W2-fix (script edit + part 1 only; window NOT run; pm2 truss-x31-2gpu untouched - online, :8113 health ok).
  prof8 loss cause (planner): capture ended t=200 (20:30:08), nsys began writing, stop_ours' pkill -TERM -f lane8w2
  at 20:30:14 also matches the nsys process -> died mid-write. window_w2.sh fixes: (1) W2_ONLY=prof8 skips server 2
  /prof1; (2) wait_nsys_report before stop_ours (<=400 s for `Generated:` in server8.log - prof1 proved the signal -
  or non-empty rep with no nsys writer); (3) prof8 capture --delay 60 --duration 90 (ends ~60 s before load end);
  (4) LOGD=/tmp/lanes/w2b. Also: nsys appends report names to -o (..._cuda_gpu_kern_sum.csv) but the analyzer looked
  for ..._kern_sum.csv -> the 20:35 doorbell's busy/gap/cats csvs never existed even for prof1; cpath() fixed.
  docs/lanes/W2-results.md part 1 (measured only, tools/lanes/w2_part1_analysis.py read-only): C=8 per-slot server
  lines 23.3/24.8/26.8 tok/s, aggregate 21017/149.6 = 140.5; C=1 108.0 server / 106.0 wall -> 1.30x; C=8 phase
  87.8/85.1% util 242.7/231.4 W (250 W cap), C=1 40.0/45.4% 212.7/192.2 W; prof1 busy 41.7/45.7% (= smi), cats
  dense_gemv 29.9 / wait_spin 27.9 / expert_window 23.0%, wait_plan_kernel 5269 ms over 37051 launches = GPU waits
  on-GPU. bash -n ok. Doorbell: correction of the 20:35 W2 DONE + W2 READY. Launch: W2_ONLY=prof8 timeout 1800
  bash tools/lanes/window_w2.sh.
- 21:12 I1 (script only; window NOT run; pm2 truss-x31-2gpu untouched - online): `tools/lanes/window_i1.sh` -
  served-config sweep at 8 slots, real speed, no nsys. Arms a0 196608 base / a1 split 20 / a2 split 28 /
  a3 pcie 0.1 / a4 pcie 0.4 / a5 262144 (NEED + no retry if load fails); one server load per arm; per arm
  C=1 1500 tok temp 0 + C=8 8 plain (4 code + 4 prose) 2048 tok straight to :8113; record C1 tok/s, C8
  per-slot (server lines) + agg (sum/first-send..last-finish), dmon -s ut during C=8, load lines. W2 safety
  frame (24G canary, ${CAP_GB}G, trap restores pm2 + 275 W, 1800 s self timeout, GPUs 1,2, budget guard).
  Window writes I1-results.md + TRACKER + LOG at run end (measured only). bash -n ok; analyzer smoke-tested
  on synthetic arms; load driver live-tested vs fake threaded server. dmon -s ut has no rx col (flagged).
  Launch: timeout 1800 bash tools/lanes/window_i1.sh.
- 21:35 I1 window run (planner launched): a0, a3 measured (C1 a0=121.4 a3=117.8 / C8 agg a0=147.9 a3=141.3 tok/s); a5 (--n-ctx 262144) failed to load, not retried (brief); a0-a4 kept; table docs/lanes/I1-results.md.
- 22:20 I1 window run (planner launched): a1, a2, a4, a5 measured (C1 a1=89.5 a2=110.9 a4=91.0 a5=91.1 / C8 agg a1=132.2 a2=124.9 a4=144.0 a5=149.6 tok/s); rows a0,a3 kept from /tmp/lanes/i1; table docs/lanes/I1-results.md.
- 22:3x I2 (script only; window NOT run; pm2 truss-x31-2gpu untouched - online, :8113 health ok):
  `tools/lanes/window_i2.sh` - engine section profile at C=8. One server, a5 settings (262144/8 slots/
  split 24/pcie 0.2) + TRUSS_PROFILE_SECTIONS=1 TRUSS_SECT_CSV=$LOGD/sect.csv (profile.cc -> sect.csv.d0/.d1,
  dev0=GPU 1, dev1=GPU 2). Load: C=1 x3 (1500 tok, temp 0, three different prompts) then the I1 C=8 mix
  (2048 tok); wc -l marks of both CSVs at every phase start/end. Arm l524: 524288 load-only (hot GiB +
  sequence slots; FAIL_LOAD only if the server exits). I1b frame (wait_ram + per-arm cap + restore trap,
  24G canary, 1800 s self timeout). Offline after restore: ms/pass summed over layers for sections 7..12
  and 0..6 per GPU per phase, mean host t[] + ncpu, passes/s, C=1 mean/min/max, C=8 per-slot + agg ->
  docs/lanes/I2-results.md (measured only). Doorbell now via docs/lanes/doorbell.txt (brief line 194).
  bash -n ok; analyzer smoke-tested on synthetic data (exact phase ranges); load driver live-tested.
  Launch: timeout 1800 bash tools/lanes/window_i2.sh.
- 22:33 I2 window run (planner launched): main=OK l524=OK; C=1 x3 tok/s 86.9 / 85.5 / 88.5, C=8 agg 145.4 tok/s (per-slot 18.5/20.2/23.3); section split per phase/GPU in docs/lanes/I2-results.md; raw /tmp/lanes/i2.
- 23:2x I3 (engine change + bench + window; window NOT run; pm2 truss-x31-2gpu untouched - online, :8113 health ok):
  cross-slot batched pass behind `TRUSS_XSLOT` (Options::xslot, default off). `Pipeline::xrows` + `Stage::run_rows`
  (one pass, row t = one step of slot row_slot[t] at that slot's position; per-row commit; T<=32, distinct slots,
  no verify window / drafter / pos3 - require()d). Chunk.row_slot/row_pos + engine::RowMap; attn_dsa / gdn / ple
  batch the stateless half and call the existing kernels per row (T=1) against that row's slot + position, so the
  correctness gate is exact and the mixer section reads as a pessimistic bound. `tk-bench-xslot` (target built OK;
  libtruss.so NOT relinked - truss_engine is static, so the served .so is unchanged) measures S=1,2,4,8 with 8
  different real prompts (lanes-e2/w1/in/P1_lane_*.i32, 1024 ids), gate = row r vs slot r alone x64 steps, ms/pass +
  aggregate AND per-slot tok/s + section split per stage. `tools/lanes/window_i3.sh` (I2 frame: pm2 stop/start pair,
  restore trap, wait_ram, job-capped cap, 24G canary, 1800 s self timeout) BUILDS NOTHING and only runs the bench;
  bash -n ok, analyzer py_compile ok. Doorbell via docs/lanes/doorbell.txt. Launch: cmake --build build-dsv41
  --target tk-bench-xslot -j 8 (CPU, done 23:19) then timeout 1800 bash tools/lanes/window_i3.sh.
- 23:27 I3 window run (planner launched): bench=OK; one cross-slot pass vs S solo passes at S=1,2,4,8, S=8 speedup 2.85x (agg 132.6 vs 46.5 tok/s, per slot 16.6 vs 46.5 tok/s); gate S1:OK(0), S2:FIRST(1), S4:FIRST(1), S8:FIRST(29); sections per stage in docs/lanes/I3-results.md; raw /tmp/lanes/i3.
- 00:33 I4 executor: teacher gate + layer bisect in place, no numbers (no window run). `tk-bench-xslot --teacher` feeds both arms the solo token every step and logs per row/step both argmax ids, the solo top1-top2 margin and the max |logit diff| (mismatches, margin<0.05, margin>0.5 = BUG, host-argmax-agree, verdict EXACT/REDUCTION ORDER/MIXED/BUG); `TRUSS_XSLOT_DUMP=all|none|<layers>` replays both arms to the gate's first mismatch step k and k-1 and captures each row's residual after every layer through the new `LayerHook` on `Pipeline::xrows` -> `Stage::run_rows` -> `Model::layers` (engine-only, default nullptr, TRUSS_XSLOT still off, golden unchanged, libtruss.so not relinked) - the first layer over 1e-2 names the block. `tools/lanes/window_i3.sh` defaults to I4 (TEACHER=1 DUMP=all, raw /tmp/lanes/i4, report docs/lanes/I4-results.md so the I3 run survives) and gained CPU_TRELLIS/CPU_DYNAMIC for the tier A/B. Static findings from two read-only audits in docs/lanes/I4-results.md: the per-row slot/pos/state loops and the T<=8 dense/MoE math are ruled out with file:line evidence; the leading suspect is the whole-window CPU-tier/GPU expert split (moe_serve.cu:63-95, best_m = pcie_frac*ne over the T*K window; CPU vs GPU not bit-equal by design) - A/B with CPU_TRELLIS=0; off-path real bugs noted (row-0-only settle/open-guard, PLE single read-ahead ticket, route tail skip). Step 3 (batch the GDN/attention decode across rows) stays blocked until the gate reads EXACT or all-margin<0.05. Built OK 00:14; window NOT run.
- 00:39 I4 window run (planner launched): bench=OK; one cross-slot pass vs S solo passes at S=1,2,4,8, S=8 speedup 2.83x (agg 131.6 vs 46.5 tok/s, per slot 16.5 vs 46.5 tok/s); free gate S1:OK(0), S2:OK(0), S4:FIRST(1), S8:FIRST(39); teacher S1:0bad/0lt.05/0gt.5, S2:1bad/1lt.05/0gt.5, S4:1bad/0lt.05/0gt.5, S8:2bad/1lt.05/0gt.5; first layer over 1e-2 S2step14:layer21, S2step15:layer29, S4step25:layer24, S4step26:layer23, S8step52:layer22, S8step53:layer19; sections per stage in docs/lanes/i4-results.md; raw /tmp/lanes/i4.
- 01:20 I5 executor: batched mixer + noise-floor arm in place, no numbers (no window run). Step 1 done (I4 committed as 6ea23c8, my files only). Step 2: `tk-bench-xslot --solo2` (implies `--teacher`) runs the SOLO arm a second time, self-fed, and compares run 2 vs run 1 per row/step - both argmax ids, both top1-top2 margins, max |logit diff| - in the teacher gate's columns (`xslot-solo2.csv`): that is the bench's own run-to-run floor, which I4 could not separate (max_logit_diff median 1.28 already at S=1, one row). Step 3: `Options::xslot_mixer` (`TRUSS_XSLOT_MIXER`, default 1, `0` keeps the I3 per-row path) -> `RowMap::batched` (block.h), plumbed in qwen4exp/model.cu; the stateful blocks now run ONE launch per chunk and pick each row's slot state on the device from a slot table (`src/blocks/slot_ptrs.h`: `SlotPtrs<T>` for pointers, `SlotTable<T>` for `dsa::KvCache`; staged once, re-copied only when a pointer moves - per-slot buffers are separate `cudaMalloc`s, so base+stride is not an option). Kernels: GDN `gdn::prepare_rows` + `delta_rule_rows` (grid (Hv, C/COLS, T), `state_by_slot[row_slot[t]]`); PLE `ple::apply_rows` (conv taps read `hist[k*dil*C+c]` of the row's own slot, hist shift per row; the gather stays per row - host-side O_DIRECT table read); DSA `rope_table` with `RopePos::pos_arr`, `prepare_qkv_rows` (per-row `KvCache` + `cell_row = (pos[t]-t)*HKV + row`), `prepare_index_rows` (each row's completed block pooled from ITS slot's partial and written to ITS slot's block cache + `partial_rows_kernel`), `select_rows` (identity for rows <= TOP_BLOCKS in one launch, one-row `select` per long row - the score kernel shares one idx_k tile across 16 queries so it cannot cross slots), `attention_rows` (split path, grid.z = the longest row's split count, a row's extra splits iterate zero cells and store m = -INFINITY which `combine_kernel` skips, so every row's merge order is its one-row order; `attn_mq_kernel` is never used cross-slot - one base + one tail range + fixed union bitmap). Step 4: `tools/lanes/window_i3.sh` defaults to I5 (`TEACHER=1 DUMP=none`, raw /tmp/lanes/i5, report docs/lanes/I5-results.md), runs one bench per mixer arm (`MIXERS="1 0"` -> `/tmp/lanes/i5/m{1,0}`, same served env/prompts/steps/sizes, `--solo2`) and merges the two reports; the parser gained the noise-floor table. Built `build-dsv41/tk-bench-xslot` 01:16 CPU only; `libtruss.so` NOT relinked (truss_engine static) so pm2 truss-x31-2gpu (:8113 healthy) untouched; no GPU touched this turn. Window NOT run: `TEACHER=1 timeout 1800 bash tools/lanes/window_i3.sh`.
- 01:51 I6 executor: teacher-fed noise floor + the S=8 bug-hunt window in place, no numbers (no window run). Step 1 fixed: `tk-bench-xslot --solo2` run 2 is now TEACHER-FED exactly like the gate - step i consumes run 1's token `ref[r][i-1]` (`i==0`: the prompt's next token), never its own; the I5 floor was wrong because a self-fed run 2 diverges on its own INPUT after the first near-tie and prices the cascade (that is why it showed first-mismatch step 26 then x_tok==solo_tok(t-1)); the dump now targets the first mismatch with solo margin > 0.5 (the BUG step - a step-0 near-tie cannot hide the step-4 bug), logging both step numbers. Static finding (drives the whole stage): in a mixer=0 process the engine runs behaviorally identical to 6ea23c8 - every f8dabea batched branch is gated on `RowMap::batched` and the per-row kernels only gained nullptr args (attn_dsa.cu `else if (rows)`, qkv/attn `kvs ? kvs[t] : kv_all` with kvs=null, rope `pos_arr ? : pos3 ? :`, index/partial/select untouched) and the teacher gate itself is unchanged since I4 - so a deterministic regression in code BOTH arms run is ruled out; the remaining theories are a RACE (shared async MoE plan/copies is the standing suspect) or latent data-dependent divergence, and I4's clean S=8 only proves the trajectory never hit it. Step 2 prepared: `window_i3.sh MODE=I6` (TAG/LOWER=i6, raw /tmp/lanes/i6, SIZES=8 - the bug is S=8-only), five arms `name:mixer:dump:solo2:bench:cpu_trellis`: r1 = current build teacher gate + the fixed floor, r2 = the IDENTICAL rerun (offline python compares the margin>0.5 sets of r1/r2 - near-ties are noise and do NOT decide: same rows/steps/tokens => DETERMINISTIC (race ruled out), moved/one-sided => race), dmp = `TRUSS_XSLOT_DUMP=all` layer bisect at the first margin>0.5 step (row 5 step 4), i4 = the same S=8 gate on a 6ea23c8 build (present there or not; binary prebuilt CPU-only 01:42 at `build-dsv41-i4/tk-bench-xslot` from worktree `.i6-wt-i4` - untracked; the window falls back to its own background worktree+cmake build if the binary is missing), cp0 = `CPU_TRELLIS=0` A/B (the I4-audit suspect, already floated in the I4 doorbell). The window writes the determinism section + merged `docs/lanes/i6-results.md` + its own TRACKER/LOG lines, then rings `I6 DONE bench=... det=... i4_6ea23c8=... first_over=...`; finish() still restores pm2+power on every path and now also kills the fallback build group. Built `build-dsv41/tk-bench-xslot` 01:47 CPU only (warnings predate I4); libtruss.so NOT relinked (truss_engine static) so pm2 truss-x31-2gpu (:8113) untouched, no GPU touched this turn. Window NOT run: `MODE=I6 timeout 1800 bash tools/lanes/window_i3.sh`.
- 02:06 I6 window run (planner launched): bench=OK at S=8 x64 teacher gate; r1 vs r2 (same build twice) = **MOVED**; r1: S=8 teacher rows=512 mismatches=2 margin_lt_0.05=1 margin_gt_0.5=1 host_argmax_agree=0 max_solo_margin_of_mismatch=15.0402 max_logit_diff_all=20.3902 max_logit_diff_of_mismatch=20.3902; dmp: S=8 dump step=3 FIRST LAYER OVER 1e-2: layer=29 row=4 diff=0.0136503;S=8 dump step=4 FIRST LAYER OVER 1e-2: layer=24 row=2 diff=0.0101629;S=8 dump step=1 FIRST LAYER OVER 1e-2: layer=22 row=7 diff=0.0180873;S=8 dump step=2 FIRST LAYER OVER 1e-2: layer=22 row=7 diff=0.013858; i4 (6ea23c8) OK; cp0 (CPU_TRELLIS=0) OK; table docs/lanes/i6-results.md; raw /tmp/lanes/i6.
- 02:20 I7 executor: the CPU-tier join race fixed + the MODE=I7 gate window in place, no numbers (no window run). Step 1: docs/lanes/i7-notes.md - suspect (a) confirmed from the code: the join was spin_until (a DEVICE-scope __threadfence after spinning the HOST-written cpu_done) followed by a SEPARATE add_mapped kernel reading the reused mapped b.y; kernel-boundary order is device-scope/device-memory only and Volta+ caches sysmem reads in L2, so the reader could add the PREVIOUS pass's CPU rows while the flag already read seq (the moved 7.5-20 logit jumps; cp0 exact because cpu_rows_ stays 0 without the CPU tier). (b) ruled out: the next writer starts only after this pass's doorbell (stream-ordered after the add) and the fetch/split join host-waits the pool before its memcpy; (c) ruled out: one loop derives the GPU mask and the CPU slots from the same to_cpu[]. Step 2 fix (unconditional - it must fix the served path too; golden is its gate): spin_add_mapped - every block spins cpu_done volatile, __threadfence_system(), __syncthreads(), THEN adds the float4 rows, all in ONE kernel (the wait_plan_kernel pattern); spin_kernel's own fence fixed too. Built CPU-only: build-dsv41/tk-bench-xslot relinked (static truss_engine), engine_golden prebuilt in build-i7g (its OWN libtruss.so - build-dsv41's live one, the pm2 :8113 server, never touched). Step 3: window MODE=I7 arms d0 (CPU_DYNAMIC=0 control) / fix / fix2, S=8 teacher + teacher-fed solo2, gate = fix AND fix2 solo2 max_logit_diff < 0.1, pass_ms reported, golden 7 configs twice + byte-compare in-window (GOLDEN=1 default).
- 02:31 I7 window run (planner launched): bench=OK at S=8 x64 teacher gate; solo2 max_logit_diff d0=0 fix=6.91787 fix2=19.6597 -> gate FAIL; fix vs fix2 pair ONE_SIDED; pass_ms xrows d0=112.630 fix=57.080 fix2=57.170; golden 0 identical, 1 differ, ok 0/0 (configs: base q8 cold cold_q8 cpu kv8_slots split mtp mtp_cold mtp_split ); table docs/lanes/i7-results.md; raw /tmp/lanes/i7.
- 02:48 I7b setup+fix landed (8746115): the dynamic split's stale-meta bug - claim()/admit land an expert, fetch() reported no copies, the gemm read the old table (zero/garbage term; static split never reads claimed experts on GPU -> d0 exact). Fix: Layer::meta_up - an unordered meta upload makes fetch() report a copy (TRUSS_META_ORDER=0 = old answer); TRUSS_MOE_AUDIT=1 exactly-once + meta-order audit in serve(); window MODE=I7b (golden FIRST on GPU 1, mtp slice regenerated; a1/fix/fix2, gate fix&fix2 solo2 < 0.1); builds OK CPU-only; docs/lanes/i7b-notes.md; gate NOT yet measured.
- 03:02 I7b window run (planner launched): bench=OK at S=8 x64 teacher gate, DYNAMIC=1; solo2 max_logit_diff a1=20.2424 fix=6.96119 fix2=20.3307 -> gate FAIL; fix vs fix2 pair NO_BUG_CLASS; pass_ms xrows a1=57.244 fix=57.190 fix2=57.211; a1 audit 40 violations (first: MOE_AUDIT: checks 2048 violations 0;MOE_AUDIT: checks 4096 violations 0;MOE_AUDIT: checks 6144 violations 0;); golden 4 identical, 0 differ, ok 4/7 (configs: base q8 cold cold_q8 ); table docs/lanes/i7b-results.md; raw /tmp/lanes/i7b.
- 03:09 I7c setup landed (2b1a033): the bookkeeping is clean (audit 0/20480) but DYNAMIC=1 solo2 ~20 -> wrong BYTES, A/B first: window MODE=I7c h0 HINT_K=0 / p0 PCIE_FRAC=0 / d0p DYNAMIC=0 control / ck AUDIT=2 (ring slot first+last 4KiB read on the copy stream vs the pinned host copy before the plan, prints the first bad slot with fill=claim/hint/adapt/fetch; Layer::fill tracks it). I7b golden's 3 missing configs = GT 120s floor killed the pass after 4 configs, budget fixed. Gate not measured; docs/lanes/i7c-notes.md.
- 03:23 I7c window run (planner launched): bench=OK at S=8 x64 teacher gate; solo2 max_logit_diff h0=7.33441 p0=20.3094 d0p=0 ck=19.7028; pass_ms xrows h0=59.179 p0=62.226 d0p=110.029 ck=58.227; ck bad slots 0 ; d0p EXACT (A/B window - no fix arm yet); golden 7 identical, 0 differ, ok 7/7 (configs: base q8 cold cold_q8 cpu kv8_slots split mtp mtp_cold mtp_split ); table docs/lanes/i7c-results.md; raw /tmp/lanes/i7c.
- 03:30 I7c window run (planner launched): bench=OK at S=8 x64 teacher gate; solo2 max_logit_diff h0=n/a p0=n/a d0p=n/a a0=19.7349 ck=n/a; pass_ms xrows h0=n/a p0=n/a d0p=n/a a0=56.346 ck=n/a; ck bad slots 0 ; d0p NOT exact () - control broken, re-check the binary; golden n/a; table docs/lanes/i7c-results.md; raw /tmp/lanes/i7d.
- 03:35 I7c window run (planner launched): bench=OK at S=8 x64 teacher gate; solo2 max_logit_diff h0=n/a p0=n/a d0p=n/a a0=n/a ck=n/a; pass_ms xrows h0=n/a p0=n/a d0p=n/a a0=n/a ck=n/a; ck bad slots 0 ; d0p NOT exact () - control broken, re-check the binary; golden n/a; table docs/lanes/i7c-results.md; raw /tmp/lanes/i7e.
- 03:59 I7f executor: CPU-only, no window, no GPU. New host-only bench tk-bench-cpu-vs-ref (tools/tk-bench/cpu_vs_ref.cc, truss_cpu+truss_formats, new CMake target): 20 (layer,expert) pairs of the served X3.1 pack, one per rate + spread; the pack has exactly K2.5 x37728 / K3.5 x36000 over 48x512x3, both covered L0-L47. A = cpu::ExpertPool trellis path (the run_doorbell call, 1 slot w=1, NaN-filled y); B = fp64 gemv on the same bytes host-decoded weight-by-weight with the GPU codec (trellis_weight_ref). VERDICT PASS (exit 0): worst rel 5.178e-05, worst max|diff| 1.78e-05, fp16act-reference floor ~3-4e-4 - the CPU tier computes the RIGHT expert; CPU-vs-GPU numerics for one expert <= ~1e-3 rel, four orders below the 7-20 logit diff. Combined with the planner windows (hpa no-copies still BAD 8.46, a0 no-claims still BAD 19.73): not bytes, not claims, not the tier math. Built + ran under ~/bin/job-capped (16G build, 4G run, nice 19, renters first), 11 s; libtruss.so NOT touched, pm2 truss-x31-2gpu (:8113) untouched, GPUs untouched. Table docs/lanes/i7f-results.md; TRACKER #334.
- 04:15 I7g executor: code + window script only, no window run, no GPU. TRUSS_MOE_AUDIT=3 (src/runtime/moe_serve.cu): after the split every MoE call prints `SPLIT seq l n_cpu mask0 mask1 hash` (FNV-1a over to_cpu+gpu_ids) to stderr, at most TRUSS_MOE_AUDIT_LINES (4096) lines per reset; xslot.cu points fd 2 at solo-a.stderr (solo run 1) / solo-b.stderr (run 2) next to the solo2 CSV and resets the budget between the runs (extern "C" truss_moe_split_audit_reset). window_i3.sh MODE=I7g: ONE arm hpa (HINT_K=0 PCIE_FRAC=0 ADMIT_IDLE=0, DYNAMIC=1) + AUDIT=3, GOLDEN=0, SIZES=8 x64; the report diffs the two runs' SPLIT lines aligned per layer by CALL ORDINAL (seq is per-layer since process start - shifted between the runs, display only) and prints the first differing call plus the first step with max_logit_diff != 0 from xslot-solo2.csv. Diff logic tested offline on synthetic logs (seq-shifted -> SPLIT_IDENTICAL; one moved split -> SPLIT_MOVED first=(layer 7, call 3)). Built tk-bench-xslot in build-dsv41 under job-capped 24G (truss_engine is STATIC - served libtruss.so NOT touched, pm2 truss-x31-2gpu untouched). Ringing I7g READY; planner launches. TRACKER #335.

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

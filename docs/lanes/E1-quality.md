# E1 quality: serial answer (A) vs 8-lane proxy (B)

Run 2026-11-12 18:08 · budget 12288 tokens (A: one call, B: 8 lanes × 1536) · greedy (temperature 0), thinking off on both sides · checks: node --check per <script>, static `W.<name>` uses the core never defines, headless Chrome on the 3060 box (virtual-time 3 s, 1920x1080).

## P1

> build me a html three.js website for harry potter, it should be a masterpiece.

| run | tok | s | tok/s | scripts | node --check | undef W refs | console errors |
|---|---:|---:|---:|---:|---|---:|---:|
| A serial | 12288 | 117 | 105.0 | 0 | FAIL | 0 | 0 |
| B 8 lanes | 12288 | 686 | 17.9 | 7 | FAIL | 0 | 0 |

B receipt: `2026-11-12 17:40:11 · 8 lanes · 12288 tok in 686.1 s · per-lane tok/s 13.7/19.2/19.9 · e2e 17.9 tok/s · plan 33975 ms · tail 77118 ms · file /tmp/lanes/proxy-out/1794479325-index.html`

node --check failures: B script 0: /tmp/lanes/quality/P1/chk_0.js:1670 /  / ; B script 1: /tmp/lanes/quality/P1/chk_1.js:1201 / 0 / ^; B script 2: /tmp/lanes/quality/P1/chk_2.js:70 /  ' /  ^; B script 3: /tmp/lanes/quality/P1/chk_3.js:155 / 0 / ^

## P2

> build a single html file three.js walking demo: a meadow with grass, rocks, a few trees, WASD + pointer-lock look, day sky.

| run | tok | s | tok/s | scripts | node --check | undef W refs | console errors |
|---|---:|---:|---:|---:|---|---:|---:|
| A serial | 12288 | 104 | 118.4 | 0 | FAIL | 0 | 0 |
| B 8 lanes | 1037 | 34 | 30.4 | 7 | FAIL | 0 | 7 |

B receipt: `2026-11-12 17:43:27 · 8 lanes · 1037 tok in 34.1 s · per-lane tok/s 53.6/74.7/90.1 · e2e 30.4 tok/s · plan 20450 ms · tail 1097 ms · file /tmp/lanes/proxy-out/1794480173-index.html`

node --check failures: B script 0: /tmp/lanes/quality/P2/chk_0.js:15 / 0 / ^; B script 1: /tmp/lanes/quality/P2/chk_1.js:24 / 0 / ^; B script 2: /tmp/lanes/quality/P2/chk_2.js:28 / 2 / ^; B script 3: /tmp/lanes/quality/P2/chk_3.js:28 / 0 / ^
B console errors: Uncaught SyntaxError: missing ) after argument list | Uncaught SyntaxError: missing ) after argument list | Uncaught SyntaxError: missing ) after argument list

## P3

> build a single html file canvas app: a pixel-art level editor with tile palette, undo, save/load to JSON.

| run | tok | s | tok/s | scripts | node --check | undef W refs | console errors |
|---|---:|---:|---:|---:|---|---:|---:|
| A serial | 12288 | 109 | 112.5 | 0 | FAIL | 0 | 0 |
| B 8 lanes | 7063 | 342 | 20.6 | 7 | FAIL | 0 | 0 |

B receipt: `2026-11-12 17:51:02 · 8 lanes · 7063 tok in 342.3 s · per-lane tok/s 11.7/44.3/122.0 · e2e 20.6 tok/s · plan 7335 ms · tail 77061 ms · file /tmp/lanes/proxy-out/1794480319-index.html`

node --check failures: B script 0: /tmp/lanes/quality/P3/chk_0.js:1723 /  / ; B script 6: /tmp/lanes/quality/P3/chk_6.js:676 /  `${ /   ^

### Supplementary: P3 · B at 2x budget (8 lanes x 3072, greedy)

| run | tok | s | tok/s | scripts | node --check | undef W refs | console errors |
|---|---:|---:|---:|---:|---|---:|---:|
| B 8 lanes @24576 | 15337 | 841 | 18.2 | 7 | FAIL (4/7 ok) | 0 | 0 |

Receipt: `8 lanes · 15337 tok in 840.6 s · per-lane tok/s 17.7/19.7/20.0 · e2e 18.2 tok/s · plan 51.3 s · tail 154.2 s`

- 4/7 scripts parse; two lanes hit the 3,072 cap mid-function ("Unexpected end of input"); one pair of plugin
  lanes collides on a global `selected` (`Identifier 'selected' has already been declared`) — independent lanes
  need reserved names in the contract.
- The shell lane still truncated mid-`<style>` (lane 1 CSS > 3,072 tok on P3), so the assembled page leaves
  `<style>` unclosed and Chrome swallows every lane script: 0 console lines, blank render. Not a fan-out
  failure — a budget/contract failure; the W registry itself is intact (12 hooks defined, 0 undefined uses).

### Notes for the planner

- W-registry check (brace-matched): P2 B core defines 3 hooks, P3 B 11 (12 at 2x); **undefined `W.<name>` uses
  are 0 everywhere** — the contract+registry convention holds even when budgets fail.
- The serial baseline (A) also truncates at 12,288 on all three prompts, so E1.b's A-vs-B is "two truncated
  artifacts vs eight parseable ones"; the next budget step should be per-lane, not total (lane 1 needs ~4-5K).
- Contention: this box's executor agent shares the single serve slot; P2's B (53.6/74.7/90.1 per-lane,
  30.4 e2e) is the cleanest number; treat 100-120 tok/s as the serial reference.
- E1.c deviation (documented in tools/lanes/window_w1.sh): M1 uses TRUSS_ROUTE_TRACE + tk-bench-spec over
  tokenized lane text (tk-bench-moe-trace is a synthetic kernel bench, cannot take text); decode routing only,
  prefill not instrumented. M2 real windows exist only at R=8 (spec.cu verifies <=9 rows/pass); R=16..256 are
  measured with moe-trace (real kernel, synthetic routing).

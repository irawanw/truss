# E1 quality: serial answer (A) vs 8-lane proxy (B)

Run 2026-11-12 18:50 (E1-fix rerun) · budget 32768 tokens (A: one call, B: 8 lanes × 4096) · greedy (temperature 0), thinking off on both sides · checks: node --check per <script>, static `W.<name>` uses the core never defines, headless Chrome on the 3060 box (virtual-time 3 s, 1920x1080). B's HTML and lane texts are read from the proxy's saved files, not the client stream. Truncated outputs (finish_reason=length) are reported, not counted as model failures.

## P1

> build me a html three.js website for harry potter, it should be a masterpiece.

| run | tok | s | tok/s | scripts | node --check | undef W refs | console errors | truncated |
|---|---:|---:|---:|---:|---|---:|---:|---|
| A serial | 18955 | 198 | 95.6 | 1 | ok | 0 | 0 | no |
| B 8 lanes | 28503 | 442 | 64.5 | 8 | FAIL | 3 | 0 | 5/8 |

B receipt: `2026-11-12 18:32:42 · 8 lanes · 28503 tok in 441.8 s · per-lane tok/s 42.3/78.7/136.8 · e2e 64.5 tok/s · plan 37612 ms · tail 28388 ms · lanes 1=/tmp/lanes/proxy-out/1794482720-lane_1.txt 2=/tmp/lanes/proxy-out/1794482720-lane_2.txt 3=/tmp/lanes/proxy-out/1794482720-lane_3.txt 4=/tmp/lanes/proxy-out/1794482720-lane_4.txt 5=/tmp/lanes/proxy-out/1794482720-lane_5.txt 6=/tmp/lanes/proxy-out/1794482720-lane_6.txt 7=/tmp/lanes/proxy-out/1794482720-lane_7.txt 8=/tmp/lanes/proxy-out/1794482720-lane_8.txt · file /tmp/lanes/proxy-out/1794482720-index.html`
B lane finish_reason: 1=length 2=stop 3=length 4=stop 5=length 6=length 7=length 8=stop

node --check failures: B script 0: /tmp/lanes/quality/P1/chk_0.js:4 /   "imports": { /            ^; B script 2: /tmp/lanes/quality/P1/chk_2.js:210 /  / ; B script 4: /tmp/lanes/quality/P1/chk_4.js:239 /  / ; B script 5: /tmp/lanes/quality/P1/chk_5.js:345 /  / 
B undefined W refs: {"lights": 1, "palette": 1, "houseColors": 1}

## P2

> build a single html file three.js walking demo: a meadow with grass, rocks, a few trees, WASD + pointer-lock look, day sky.

| run | tok | s | tok/s | scripts | node --check | undef W refs | console errors | truncated |
|---|---:|---:|---:|---:|---|---:|---:|---|
| A serial | 32768 | 360 | 91.0 | 0 | FAIL | 0 | 0 | yes |
| B 8 lanes | 9478 | 112 | 84.6 | 8 | FAIL | 22 | 8 | 1/8 |

B receipt: `2026-11-12 18:41:18 · 8 lanes · 9478 tok in 112.0 s · per-lane tok/s 116.7/127.7/138.0 · e2e 84.6 tok/s · plan 37163 ms · tail 33094 ms · lanes 1=/tmp/lanes/proxy-out/1794483566-lane_1.txt 2=/tmp/lanes/proxy-out/1794483566-lane_2.txt 3=/tmp/lanes/proxy-out/1794483566-lane_3.txt 4=/tmp/lanes/proxy-out/1794483566-lane_4.txt 5=/tmp/lanes/proxy-out/1794483566-lane_5.txt 6=/tmp/lanes/proxy-out/1794483566-lane_6.txt 7=/tmp/lanes/proxy-out/1794483566-lane_7.txt 8=/tmp/lanes/proxy-out/1794483566-lane_8.txt · file /tmp/lanes/proxy-out/1794483566-index.html`
B lane finish_reason: 1=stop 2=stop 3=stop 4=stop 5=stop 6=stop 7=stop 8=length

node --check failures: B script 6: /tmp/lanes/quality/P2/chk_6.js:3 / <!DOCTYPE html> / ^; B script 7: /tmp/lanes/quality/P2/chk_7.js:29 /     renderer.setSize(window.innerWidth, window.innerHeight /                                                ^^^^^^^^^^^
B undefined W refs: {"THREE": 5, "scene": 5, "camera": 1, "renderer": 1, "clock": 1, "hooks": 4, "mats": 4, "skyColor": 1}
B console errors: Uncaught TypeError: Cannot read properties of undefined (reading 'Scene') | Uncaught TypeError: Cannot read properties of undefined (reading 'THREE') | Uncaught ReferenceError: W is not defined

## P3

> build a single html file canvas app: a pixel-art level editor with tile palette, undo, save/load to JSON.

| run | tok | s | tok/s | scripts | node --check | undef W refs | console errors | truncated |
|---|---:|---:|---:|---:|---|---:|---:|---|
| A serial | 15825 | 149 | 106.1 | 1 | ok | 0 | 0 | no |
| B 8 lanes | 9008 | 100 | 90.1 | 7 | ok | 11 | 4 | 0/8 |

B receipt: `2026-11-12 18:45:30 · 8 lanes · 9008 tok in 99.9 s · per-lane tok/s 64.7/125.1/144.7 · e2e 90.1 tok/s · plan 7982 ms · tail 6556 ms · lanes 1=/tmp/lanes/proxy-out/1794483831-lane_1.txt 2=/tmp/lanes/proxy-out/1794483831-lane_2.txt 3=/tmp/lanes/proxy-out/1794483831-lane_3.txt 4=/tmp/lanes/proxy-out/1794483831-lane_4.txt 5=/tmp/lanes/proxy-out/1794483831-lane_5.txt 6=/tmp/lanes/proxy-out/1794483831-lane_6.txt 7=/tmp/lanes/proxy-out/1794483831-lane_7.txt 8=/tmp/lanes/proxy-out/1794483831-lane_8.txt · file /tmp/lanes/proxy-out/1794483831-index.html`
B lane finish_reason: 1=stop 2=stop 3=stop 4=stop 5=stop 6=stop 7=stop 8=stop
B undefined W refs: {"future": 5, "cleanup": 2, "_finalized": 2, "renderLoop": 1, "clearGrid": 1}
B console errors: Uncaught TypeError: Cannot read properties of null (reading 'getContext') | Uncaught TypeError: Cannot read properties of undefined (reading 'hooks') | Uncaught ReferenceError: W is not defined


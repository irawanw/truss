#!/usr/bin/env python3
"""M2 lane probe: fire C concurrent greedy completions at a TRUSS (or reference) server and report the wall,
the per-request wall and the aggregate decode rate. One shape per invocation so each run asks one question.

  m2_probe.py --url URL --texts F1 F2 ... [--lanes N] [--max-tokens 256] [--out FILE]

With --lanes N < the number of texts, the first N are used. Aggregate tok/s counts generated tokens over the wall
of the whole batch, which is what the lane gain is measured in; per-request tokens come back in the JSON lines
written to --out.
"""
import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor


def one(url, text, max_tokens, name):
    body = json.dumps({"model": "paw-27b", "prompt": text, "max_tokens": max_tokens,
                       "temperature": 0}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/v1/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        out = json.load(r)
    w = time.time() - t0
    u = out.get("usage", {})
    return {"name": name, "wall": round(w, 2), "prompt_tokens": u.get("prompt_tokens"),
            "completion_tokens": u.get("completion_tokens")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--texts", nargs="+", required=True)
    ap.add_argument("--lanes", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    texts = [(p, open(p).read()) for p in a.texts]
    if a.lanes:
        texts = texts[: a.lanes]
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=len(texts)) as pool:
        res = list(pool.map(lambda t: one(a.url, t[1], a.max_tokens, t[0]), texts))
    wall = time.time() - t0
    gen = sum(r["completion_tokens"] or 0 for r in res)
    pre = sum(r["prompt_tokens"] or 0 for r in res)
    print(f"lanes {len(texts)}  wall {wall:.2f} s  generated {gen}  aggregate {gen / wall:.2f} tok/s"
          f"  prompt tokens {pre}  prefill+decode {pre / wall:.0f} tok/s total")
    for r in res:
        print(f"  {r['name'].split('/')[-1]:20s} wall {r['wall']:7.2f} s  prompt {r['prompt_tokens']:6d}"
              f"  gen {r['completion_tokens']:4d}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"wall": wall, "lanes": len(texts), "gen": gen, "prompt": pre, "rows": res}, f, indent=1)


if __name__ == "__main__":
    main()

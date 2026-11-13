#!/usr/bin/env python3
"""M2/I16 lane probe: fire C concurrent greedy completions at a TRUSS (or reference) server and report the wall, the
per-request wall and rate, the aggregate decode rate, and - with --stream - the time to the first token. One shape per
invocation so each run asks one question.

  m2_probe.py --url URL --texts F1 F2 ... [--lanes N] [--max-tokens 256] [--out FILE] [--stream]

With --lanes N < the number of texts, the first N are used. Aggregate tok/s counts generated tokens over the wall of
the whole batch, which is what the lane gain is measured in. --out keeps one JSON record per request including its
text, so two runs can be compared byte for byte. --stream asks for the reply as it is produced and reports each
lane's time to first token; the usage block arrives in the stream's last event, so the token counts are the same.
"""
import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor


def one(url, text, max_tokens, name, stream, chat=False, delay=0.0):
    """One greedy completion: its wall, token counts, text, and with --stream its time to first token. `delay` starts
    this lane later than the others, so a run can ask whether overlapping prompt reads are what it saw."""
    if delay:
        time.sleep(delay)
    body = {"model": "paw-27b", "max_tokens": max_tokens, "temperature": 0}
    body["messages" if chat else "prompt"] = [{"role": "user", "content": text}] if chat else text
    path = "/v1/chat/completions" if chat else "/v1/completions"
    if stream:
        body["stream"] = True
        body["stream_options"] = {"include_usage": True}   # the reply's last event then carries the token counts
    req = urllib.request.Request(url.rstrip("/") + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0, ttft, out_text, usage = time.time(), None, "", {}
    with urllib.request.urlopen(req, timeout=900) as r:
        if not stream:
            out = json.load(r)
            ch = out["choices"][0]
            out_text = ch.get("text") or (ch.get("message") or {}).get("content", "")
            usage = out.get("usage") or {}
        else:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                o = json.loads(payload)
                ch = (o.get("choices") or [{}])[0]
                d = ch.get("delta") or {}
                # both endpoint shapes, and a thinking template streams its thinking as reasoning_content
                piece = ch.get("text") or d.get("content") or d.get("reasoning_content") or ""
                if piece and ttft is None:
                    ttft = time.time() - t0   # the prompt is read, and the first token is here
                out_text += piece
                if o.get("usage"):
                    usage = o["usage"]
    w = time.time() - t0
    return {"name": name, "wall": round(w, 2), "ttft": round(ttft, 2) if ttft is not None else None,
            "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
            "text": out_text}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--texts", nargs="+", required=True)
    ap.add_argument("--lanes", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--out", default=None)
    ap.add_argument("--stream", action="store_true", help="ask for the reply as it is produced, to time first token")
    ap.add_argument("--chat", action="store_true", help="post each text as one user message to /v1/chat/completions "
                    "(the endpoint that streams); the default posts the raw text to /v1/completions")
    ap.add_argument("--stagger", type=float, default=0.0, help="start lane i i*SECONDS seconds after lane 0")
    a = ap.parse_args()
    texts = [(p, open(p).read()) for p in a.texts]
    if a.lanes:
        texts = texts[: a.lanes]
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=len(texts)) as pool:
        res = list(pool.map(lambda it: one(a.url, it[1][1], a.max_tokens, it[1][0], a.stream, a.chat,
                                           it[0] * a.stagger), enumerate(texts)))
    wall = time.time() - t0
    gen = sum(r["completion_tokens"] or 0 for r in res)
    pre = sum(r["prompt_tokens"] or 0 for r in res)
    tt = [r["ttft"] for r in res if r["ttft"] is not None]
    print(f"lanes {len(texts)}  wall {wall:.2f} s  generated {gen}  aggregate {gen / wall:.2f} tok/s"
          f"  prompt tokens {pre}" + (f"  ttft mean {sum(tt) / len(tt):.2f} s max {max(tt):.2f} s" if tt else ""))
    for r in res:
        n, pre_r = r["completion_tokens"] or 0, r["prompt_tokens"] or 0
        print(f"  {r['name'].split('/')[-1]:20s} wall {r['wall']:7.2f} s  prompt {pre_r:6d}"
              f"  gen {n:4d}  {n / r['wall']:6.2f} tok/s"
              + (f"  ttft {r['ttft']:5.2f} s" if r["ttft"] is not None else ""))
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"wall": wall, "lanes": len(texts), "gen": gen, "prompt": pre, "rows": res}, f, indent=1)


if __name__ == "__main__":
    main()

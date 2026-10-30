"""Live A/B of the prompt cache against a cold read on a running server (greedy, text only).

Question (10-30): does a reused prompt (the slot's sequence, or the checkpoint restored when the client re-sends a turn
without its reply's reasoning) give the model the same past as reading the same tokens cold? A greedy reply that
differs early would mean the cache feeds the model a different past (the suspect for the executor's loops).
Arms, each a greedy reply of N tokens to the same final prompt:
  seq   turn 2 after turn 1 on the same slot (reuses the sequence: prompt 1 + the reply as generated)
  ck    turn 2 with turn 1's reply edited (reuse fails at the reply, the checkpoint before it is restored)
  cold  the same turn-2 prompt with cache_prompt false (read from position 0)
Speculative decode and chunked vs incremental prompt reads may round differently, so a late divergence is noise; an
early one (first ~10 tokens) on every trial is the signal.

  python3 tests/server/cache_ab_live.py [--port 8113] [--ctx-chars 60000] [--trials 3]
"""
import argparse
import json
import pathlib
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8113)
ap.add_argument("--ctx-chars", type=int, default=60000)
ap.add_argument("--trials", type=int, default=3)
ap.add_argument("--tokens", type=int, default=48)
a = ap.parse_args()

ROOT = pathlib.Path(__file__).resolve().parents[2]
doc = "".join(p.read_text(errors="ignore") for p in sorted((ROOT / "server").glob("*.py")))[: a.ctx_chars]


def chat(messages, cache=True):
    body = {"messages": messages, "temperature": 0, "max_tokens": a.tokens, "cache_prompt": cache,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"content-type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=900))["choices"][0]["message"]["content"] or ""


def first_diff(x, y):
    return next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))


for t in range(a.trials):
    sys_msg = {"role": "system", "content": f"You review Python code. Trial {t}. Source follows.\n\n{doc}"}
    q1 = {"role": "user", "content": "In one sentence: what does generate() reuse between requests?"}
    r1 = chat([sys_msg, q1])
    q2 = {"role": "user", "content": "List three risks of that reuse, one short line each."}
    seq = chat([sys_msg, q1, {"role": "assistant", "content": r1}, q2])
    ck = chat([sys_msg, q1, {"role": "assistant", "content": r1 + " "}, q2])
    cold = chat([sys_msg, q1, {"role": "assistant", "content": r1}, q2], cache=False)
    cold_ck = chat([sys_msg, q1, {"role": "assistant", "content": r1 + " "}, q2], cache=False)
    print(json.dumps({"trial": t, "seq_vs_cold": first_diff(seq, cold), "ck_vs_cold": first_diff(ck, cold_ck),
                      "len": [len(seq), len(cold), len(ck), len(cold_ck)],
                      "seq": seq[:120], "cold": cold[:120], "ck": ck[:120], "cold_ck": cold_ck[:120]},
                     ensure_ascii=False), flush=True)

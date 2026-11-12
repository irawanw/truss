#!/usr/bin/env python3
"""E1.a lane proxy (docs/LANES-EXECUTOR.md): one OpenAI model id, N lanes behind it.

Serves POST /v1/chat/completions on 127.0.0.1:8115 as model `paw125b-lanes`; every request fans out on the
single-slot TRUSS server at :8113 (model flashnext-x31):

  1. plan  - one non-stream call (enable_thinking false, temperature 0.3) returning a JSON manifest:
             {"file": "...", "contract": "<code defining the registry object W and its hooks>",
              "lanes": [{"id":1,"topic":"...","spec":"...","est_tokens":N}, ...]}.
             N comes from the request field `truss_lanes` (default 8). Bad JSON retries the call (max 2).
  2. lanes - one streamed call per lane: system + user prompt + contract + "write lane k only, code only".
             All lanes share the prompt+contract prefix so the server's prompt cache makes lanes 2..N cheap.
             --par concurrent (default 1: the live server has one slot).
  3. stream - round-robin chunks to the client, each a fenced js block headed `// -- lane k/N · topic --`.
             E1-fix: deltas accumulate in a per-lane buffer and only COMPLETE lines are chunked out
             (unfinished tail flushed when the lane ends); the old per-delta chunking made every token
             its own chunk -- mangled client-side rebuilds and capped throughput at the client drain rate.
  4. join  - the file is assembled in lane order into --out-dir; each lane's raw text is additionally
             saved to <out-dir>/<ts>-lane_k.txt and <ts>-manifest.json records per-lane tok/secs/finish.
             Receipt line:
             `N lanes · T tok in S s · per-lane tok/s min/mean/max · e2e tok/s · plan ms · tail ms`
             followed by `· lanes k=path ...` (per-lane and aggregate always together, per the rules).
  E2 --core-first: the core lane (2) runs first and alone; the other lanes then get the core's ACTUAL code
             in their prompt instead of the contract text (E1's undefined `W.<name>` refs came from lanes
             inventing hooks the core never exported).

The server's SSE delta is choices[0].delta.content; usage arrives in the last chunk. stdlib only, <= 400 lines.
"""
import argparse
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

AP = argparse.ArgumentParser(description=__doc__)
AP.add_argument("--port", type=int, default=8115)
AP.add_argument("--upstream", default="http://127.0.0.1:8113/v1/chat/completions")
AP.add_argument("--upstream-model", default="flashnext-x31")
AP.add_argument("--model", default="paw125b-lanes")
AP.add_argument("--par", type=int, default=1, help="concurrent lane calls (the live server has one slot)")
AP.add_argument("--out-dir", default="/tmp/lanes/proxy-out")
AP.add_argument("--max-tokens", type=int, default=32768, help="total budget; each lane gets budget // N (E1-fix: 32768 = 8 x 4096)")
AP.add_argument("--plan-max-tokens", type=int, default=1400)
AP.add_argument("--core-first", action="store_true",
                help="E2 quality fix: the core lane (2) runs first and alone; every other lane gets the "
                     "core's ACTUAL code in its prompt instead of the contract text (undefined W hooks in "
                     "E1 came from lanes inventing names the core never exported)")
A = None   # filled in main(); keeps the module importable (quality.py imports assemble)

PLAN_SYSTEM = ("You are the planner of a parallel code generator. You output a build plan as one strict JSON "
               "object and nothing else: no prose, no markdown fences.")

PLAN_RULES = """Rules for the plan:
- lane 1 writes the HTML + CSS shell: the full document head, styles, and body markup; it ends the body with the
  comment /* LANES */ on its own line just before </body>.
- lane 2 writes the core: the THREE setup (scene, camera, renderer, lights, clock, materials/palette) and ends with
  `const W = {THREE, scene, camera, renderer, ...hooks...}; window.W = W;` listing every hook a plugin may use.
- lanes 3..N are plugins: each starts `try { const T = W.THREE, scene = W.scene, mats = W.mats;` and uses ONLY what
  W defines, registering through W's hooks (onFrame, addSpell, places, onHouse, ...). No lane reads another's code.
- the contract field repeats the exact hook names and signatures the core will export, as a code comment block.
- est_tokens per lane ~$PER tokens; balance so no lane is more than 1.5x the mean (split the core if it is long).
Reply JSON only, exactly: {"file":"index.html","contract":"...","lanes":[{"id":1,"topic":"...","spec":"...","est_tokens":$PER}, ...]} with $N lanes."""


def upstream(payload, timeout=1800.0):
    req = urllib.request.Request(A.upstream, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def upstream_once(payload, timeout=1800.0):
    with upstream(payload, timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def sse_events(resp):
    """yield parsed JSON objects from an upstream SSE stream; stop at [DONE]."""
    for raw in resp:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        body = line[5:].strip()
        if body == "[DONE]":
            return
        try:
            yield json.loads(body)
        except json.JSONDecodeError:
            pass


def plan_call(task, n, budget, log):
    """the manifest, with up to 2 retries on bad JSON. Returns dict or None."""
    per = max(256, budget // n)
    user = task + "\n\n" + PLAN_RULES.replace("$N", str(n)).replace("$PER", str(per))
    msgs = [{"role": "system", "content": PLAN_SYSTEM}, {"role": "user", "content": user}]
    for attempt in range(3):
        payload = {"model": A.upstream_model, "messages": msgs, "temperature": 0.3,
                   "max_tokens": A.plan_max_tokens, "stream": False,
                   "chat_template_kwargs": {"enable_thinking": False}}
        try:
            body = upstream_once(payload)
        except (urllib.error.URLError, OSError, json.JSONDecodeError) as e:
            log(f"plan attempt {attempt}: upstream error {e}")
            continue
        text = ((body.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        plan = parse_plan(text, n)
        if plan is not None:
            return plan, body.get("usage") or {}
        log(f"plan attempt {attempt}: bad JSON ({len(text)} chars, tail {text[-60:]!r})")
        msgs = [{"role": "system", "content": PLAN_SYSTEM},
                {"role": "user", "content": user + "\n\nYour last reply was not complete valid JSON. Reply with "
                 "the complete JSON object only, one line, short spec fields."}]
    return None, {}


def parse_plan(text, n):
    t = re.sub(r"^```[a-z]*\s*|\s*```\s*$", "", text.strip())
    i, j = t.find("{"), t.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        plan = json.loads(t[i:j + 1], strict=False)   # strict=False: tolerate raw newlines inside strings
    except json.JSONDecodeError:
        return None
    lanes = plan.get("lanes")
    if not isinstance(lanes, list) or len(lanes) != n:
        return None
    for k, ln in enumerate(lanes):
        if not isinstance(ln, dict) or not str(ln.get("topic", "")) or not str(ln.get("spec", "")):
            return None
        ln["id"] = k + 1
        ln["est_tokens"] = int(ln.get("est_tokens") or 0)
    if not str(plan.get("contract", "")).strip():
        return None
    return plan


LANE_SYSTEM = ("You write exactly one lane of a multi-lane HTML build. Follow the contract exactly: define only "
               "what your lane owns, use only the contract's names. Output only code: no prose, no markdown "
               "fences, no commentary.")


def lane_messages(task, contract, k, n, lane):
    user = (task + "\n\n# Contract (every lane follows it exactly)\n" + contract
            + f"\n\n# Your lane\nWrite lane {k} of {n} only: {lane['topic']}. {lane['spec']}\n"
              f"Write lane {k} only, code only.")
    return [{"role": "system", "content": LANE_SYSTEM}, {"role": "user", "content": user}]


def chunk_lines(text, max_lines=6, max_chars=360):
    """split generated text into streamable chunks at newline boundaries."""
    out, buf, bl = [], [], 0
    for ln in text.splitlines(keepends=True):
        buf.append(ln)
        bl += len(ln)
        if ln.endswith("\n") and (len(buf) >= max_lines or bl >= max_chars):
            out.append("".join(buf))
            buf, bl = [], 0
    if buf:
        out.append("".join(buf))
    return out


def strip_lane_wrappers(text):
    """E1-fix: lanes sometimes fence (```js) or wrap themselves in <script>; assemble() adds its own wrapper,
    so strip those outer layers -- otherwise node --check fails on the wrapper, not on the model's JS."""
    t = text.strip()
    t = re.sub(r"^```[a-zA-Z]*\s*", "", t)
    t = re.sub(r"\s*```\s*$", "", t)
    t = re.sub(r"^<script\b[^>]*>\s*", "", t, flags=re.I)
    t = re.sub(r"\s*</script>\s*$", "", t, flags=re.I)
    return t


def assemble(lanes):
    """lanes: [(k, topic, text)] in lane order -> the single HTML file."""
    if not lanes:
        return ""
    head_shell = re.sub(r"^\s*```[a-zA-Z]*\s*", "", lanes[0][2])   # E1-fix: shell lane may open with a fence
    m = re.search(r"/\*\s*LANES\s*\*/", head_shell)
    if m:
        head, tail = head_shell[:m.start()], head_shell[m.end():]
    else:
        i = head_shell.rfind("</body>")
        head, tail = (head_shell[:i], head_shell[i:]) if i >= 0 else (head_shell, "")
    # E1-fix: if the shell wrapped the LANES marker inside its own <script>, drop that dangling open/close
    # tag -- otherwise the first lane part becomes `<script><script>` and every node --check fails on it.
    head = re.sub(r"<script\b[^>]*>\s*$", "", head, flags=re.I)
    tail = re.sub(r"^\s*</script>", "", tail, count=1, flags=re.I)
    parts = []
    for k, topic, text in lanes[1:]:
        parts.append(f"<script>\n// -- lane {k} · {topic} --\n{strip_lane_wrappers(text)}\n</script>\n")
    tail = re.sub(r"\s*```\s*$", "", tail)   # E1-fix: shell lane may close with a fence
    return head + "".join(parts) + tail


def run_lanes(task, plan, budget, emit, log, stop):
    """run the lane calls (--par at a time), streaming round-robin fenced chunks through emit(text).
    Returns (assembled, stats)."""
    n = len(plan["lanes"])
    per_max = max(256, budget // n)
    state = {}   # k -> {q, done, topic, text, pend, tok, t0, t1, usage, finish}
    for ln in plan["lanes"]:
        state[ln["id"]] = {"q": deque(), "done": False, "topic": ln["topic"], "text": "", "pend": "", "tok": 0,
                           "t0": 0.0, "t1": 0.0, "finish": ""}

    # E2 --core-first: lane 2 (the core + window.W) runs first and alone; the other lanes then write against
    # the core's REAL code (its exported names), not the plan's contract text.
    core_k = 2 if (A.core_first and n >= 2 and any(ln["id"] == 2 for ln in plan["lanes"])) else None
    core_text = [""]
    core_done = threading.Event()

    def contract_for(ln):
        if core_k is None or ln["id"] == core_k or not core_text[0].strip():
            return plan["contract"]   # contract mode (also the fallback if the core produced nothing)
        return (f"The core lane (lane {core_k}) is ALREADY WRITTEN -- its actual code follows. Use ONLY the "
                f"names it puts on window.W, exactly as spelled there; register through its hooks; never "
                f"redefine the core.\n\n{core_text[0]}")

    def worker(ln):
        st = state[ln["id"]]
        payload = {"model": A.upstream_model, "messages": lane_messages(task, contract_for(ln), ln["id"], n, ln),
                   "temperature": 0.0, "max_tokens": per_max, "stream": True,
                   "stream_options": {"include_usage": True},
                   "chat_template_kwargs": {"enable_thinking": False}}
        st["t0"] = time.time()
        try:
            with upstream(payload) as resp:
                for ev in sse_events(resp):
                    if stop.is_set():
                        break
                    if ev.get("usage"):
                        st["tok"] = int((ev["usage"] or {}).get("completion_tokens") or 0)
                    for ch in (ev.get("choices") or []):
                        fr = ch.get("finish_reason")
                        if fr:
                            st["finish"] = fr          # stop | length: length -> lane truncated (E1-fix)
                        d = (ch.get("delta") or {}).get("content")
                        if not d:
                            continue
                        st["text"] += d
                        # E1-fix: buffer deltas per lane and emit only COMPLETE lines. The old code ran
                        # chunk_lines on each delta (one token), so every token became its own labelled
                        # chunk -- which mangled client-side rebuilds and capped throughput at the client
                        # drain rate (~20 chunks/s).
                        st["pend"] += d
                        i = st["pend"].rfind("\n")
                        if i >= 0:
                            complete, st["pend"] = st["pend"][:i + 1], st["pend"][i + 1:]
                            for c in chunk_lines(complete, max_lines=2):   # small blocks: the demo's "a few lines"
                                st["q"].append(c)
                        while len(st["q"]) > 400:               # client gone / far ahead: hold, do not drop
                            time.sleep(0.02)
        except (urllib.error.URLError, OSError) as e:
            st["q"].append(f"\n// lane {ln['id']} upstream error: {e}\n")
        if st["pend"]:                     # flush the unfinished last line when the lane ends
            st["q"].append(st["pend"])
            st["pend"] = ""
        st["t1"] = time.time()
        st["done"] = True

    workers = []
    sem = threading.Semaphore(max(1, A.par))

    def guarded(ln):
        if core_k is not None and ln["id"] != core_k:
            core_done.wait()          # E2: no lane starts against a core that is not finished yet
        with sem:
            worker(ln)
        if ln["id"] == core_k:
            core_text[0] = state[core_k]["text"]
            core_done.set()

    order = ([ln for ln in plan["lanes"] if ln["id"] == core_k]
             + [ln for ln in plan["lanes"] if ln["id"] != core_k])
    for ln in order:
        w = threading.Thread(target=guarded, args=(ln,), daemon=True)
        w.start()
        workers.append(w)
        if A.par <= 1:   # keep the queue depth at one lane: the server has a single slot
            while not state[ln["id"]]["done"] and not stop.is_set():
                time.sleep(0.05)
                drain_one(state, plan, emit)   # keep streaming while the next lane waits its turn

    def drain_all():
        moved = False
        for ln in plan["lanes"]:
            st = state[ln["id"]]
            while st["q"]:
                emit(f"```js\n// -- lane {ln['id']}/{n} · {st['topic']} --\n{st['q'].popleft()}\n```\n\n")
                moved = True
        return moved

    while not stop.is_set():
        alive = any(not state[ln["id"]]["done"] for ln in plan["lanes"])
        moved = drain_all()
        if not moved:
            if not alive:
                break
            time.sleep(0.05)
    drain_all()
    for w in workers:
        w.join(timeout=60)

    lanes = [(ln["id"], ln["topic"], state[ln["id"]]["text"]) for ln in plan["lanes"]]
    file_html = assemble(lanes)
    ends = sorted(state[ln["id"]]["t1"] for ln in plan["lanes"])
    rate = []
    for ln in plan["lanes"]:
        st = state[ln["id"]]
        dur = max(1e-6, st["t1"] - st["t0"])
        rate.append((st["tok"] or len(st["text"].split())) / dur)
    stats = {"lanes": n, "tok": sum(s["tok"] or len(s["text"].split()) for s in state.values()),
             "rate": rate, "tail_ms": (ends[-1] - ends[-2]) * 1e3 if n > 1 else 0.0,
             "per_lane": [(ln["id"], ln["topic"], ln["est_tokens"], state[ln["id"]]["tok"])
                          for ln in plan["lanes"]],
             "lane_finish": {ln["id"]: state[ln["id"]]["finish"] for ln in plan["lanes"]},
             "lane_secs": {ln["id"]: state[ln["id"]]["t1"] - state[ln["id"]]["t0"] for ln in plan["lanes"]}}
    return file_html, lanes, stats


def drain_one(state, plan, emit):
    for ln in plan["lanes"]:
        st = state[ln["id"]]
        if st["q"]:
            emit(f"```js\n// -- lane {ln['id']}/{len(plan['lanes'])} · {st['topic']} --\n{st['q'].popleft()}\n```\n\n")
            return True
    return False


def receipt(stats, secs, plan_ms):
    r = stats["rate"]
    lo, hi = min(r), max(r)
    mean = sum(r) / len(r)
    return (f"{stats['lanes']} lanes · {stats['tok']} tok in {secs:.1f} s · per-lane tok/s "
            f"{lo:.1f}/{mean:.1f}/{hi:.1f} · e2e {stats['tok'] / max(1e-6, secs):.1f} tok/s · "
            f"plan {plan_ms:.0f} ms · tail {stats['tail_ms']:.0f} ms")


class Handler(BaseHTTPRequestHandler):
    def log(self, s):
        print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)

    def do_GET(self):
        if self.path in ("/health", "/v1/models"):
            body = {"object": "list", "data": [{"id": A.model, "object": "model", "owned_by": "lanes-proxy"}]} \
                if self.path == "/v1/models" else {"status": "ok"}
            self._send(json.dumps(body).encode(), "application/json")
        else:
            self._send(b'{"error":"not found"}', "application/json", 404)

    def _send(self, data, ctype, code=200):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self._send(b'{"error":"not found"}', "application/json", 404)
            return
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))).decode("utf-8"))
        except (json.JSONDecodeError, ValueError):
            self._send(b'{"error":"bad json"}', "application/json", 400)
            return
        msgs = body.get("messages") or []
        task = "\n".join(m.get("content", "") if isinstance(m.get("content"), str) else ""
                         for m in msgs if m.get("role") != "system")
        n = int(body.get("truss_lanes") or 8)
        budget = int(body.get("max_tokens") or A.max_tokens)
        t0 = time.time()
        plan, _ = plan_call(task, n, budget, self.log)
        plan_ms = (time.time() - t0) * 1e3
        if plan is None:
            self._send(json.dumps({"error": {"message": "plan failed (bad JSON x3)", "type": "proxy_error"}})
                       .encode(), "application/json", 502)
            return
        self.log(f"plan ok: {plan.get('file')} · {n} lanes · {plan_ms:.0f} ms")
        stop = threading.Event()
        rid = "chatcmpl-lanes-" + str(int(t0 * 1000))
        out = []
        first = [True]

        def emit(text):
            out.append(text)
            if body.get("stream"):
                if first[0]:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    first[0] = False
                    self._sse({"role": "assistant", "content": ""})
                self._sse({"content": text})

        self._rid = rid
        try:
            file_html, lanes, stats = run_lanes(task, plan, budget, emit, self.log, stop)
        except (BrokenPipeError, ConnectionResetError):
            stop.set()
            return
        os.makedirs(A.out_dir, exist_ok=True)
        name = re.sub(r"[^A-Za-z0-9._-]", "_", str(plan.get("file") or "index.html")) or "index.html"
        path = os.path.join(A.out_dir, f"{int(t0)}-{name}")
        with open(path, "w", encoding="utf-8") as f:
            f.write(file_html)
        lane_paths = {}   # E1-fix: each lane's RAW text is saved too; consumers must read these, not the stream
        for k, topic, text in lanes:
            lp = os.path.join(A.out_dir, f"{int(t0)}-lane_{k}.txt")
            with open(lp, "w", encoding="utf-8") as f:
                f.write(text)
            lane_paths[k] = lp
        secs = time.time() - t0
        line = receipt(stats, secs, plan_ms)
        line += " · lanes " + " ".join(f"{k}={lane_paths[k]}" for k in sorted(lane_paths))
        manifest = {"ts": t0, "file": path, "receipt": line, "plan_ms": plan_ms, "secs": secs,
                    "core_first": bool(A.core_first),
                    "lane_finish": stats["lane_finish"],
                    "lanes": [{"k": k, "topic": t, "path": lane_paths[k], "tok": stats["per_lane"][i][3],
                               "est_tokens": stats["per_lane"][i][2], "secs": stats["lane_secs"][k],
                               "finish": stats["lane_finish"][k]}
                              for i, (k, t) in enumerate((x[0], x[1]) for x in lanes)]}
        with open(os.path.join(A.out_dir, f"{int(t0)}-manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=1, ensure_ascii=False)
        with open(os.path.join(A.out_dir, "receipts.txt"), "a") as f:
            f.write(f"{time.strftime('%F %T')} · {line} · file {path}\n")
        self.log(line)
        emit("\n" + line + "\n")
        if body.get("stream"):
            self._sse({}, finish="stop")
            self._raw("data: " + json.dumps({"id": rid, "object": "chat.completion.chunk", "created": int(t0),
                                             "model": A.model, "choices": [],
                                             "usage": {"prompt_tokens": 0, "completion_tokens": stats["tok"],
                                                       "total_tokens": stats["tok"]}}) + "\n\n")
            self._raw("data: [DONE]\n\n")
            try:
                self.wfile.flush()
            except OSError:
                pass
        else:
            data = json.dumps({"id": rid, "object": "chat.completion", "created": int(t0), "model": A.model,
                               "choices": [{"index": 0, "message": {"role": "assistant",
                                                                    "content": "".join(out)},
                                            "finish_reason": "stop"}],
                               "usage": {"prompt_tokens": 0, "completion_tokens": stats["tok"],
                                         "total_tokens": stats["tok"]}}).encode()
            self._send(data, "application/json")

    def _sse(self, delta, finish=None):
        self._raw("data: " + json.dumps({"id": getattr(self, "_rid", "chatcmpl-lanes"),
                                         "object": "chat.completion.chunk", "created": int(time.time()),
                                         "model": A.model,
                                         "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
                  + "\n\n")

    def _raw(self, s):
        try:
            self.wfile.write(s.encode("utf-8"))
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            raise


def main():
    global A
    A = AP.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", A.port), Handler)
    print(f"lane proxy {A.model} on http://127.0.0.1:{A.port} -> {A.upstream} ({A.upstream_model}) "
          f"par={A.par} out={A.out_dir}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()

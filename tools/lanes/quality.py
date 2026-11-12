#!/usr/bin/env python3
"""E1.b quality suite (docs/LANES-EXECUTOR.md): serial answer A vs 8-lane proxy answer B, per prompt.

For each prompt in docs/lanes/prompts/ (P1..P3):
  A = one direct request to :8113 (serial baseline, same max token budget, greedy, thinking off)
  B = the lane proxy on :8115 with truss_lanes=8 (greedy lanes, thinking off, budget split per lane)
Checks per output: node --check on every extracted <script>; static count of `W.<name>` uses the core lane never
defines; a headless-Chrome load on the 3060 box (ssh gpurental@192.168.18.18, flock ~/strand-golden.lock,
timeout 60): console errors + a screenshot after 3 s (--virtual-time-budget=3000).
Publishes A|B screenshots side by side (one full-size image each) under /var/www/strand/review/lanes/<P>/ and
writes docs/lanes/E1-quality.md. Lane texts go to /tmp/lanes/quality/<P>/lane_k.txt (W1's M1 inputs).
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lane_proxy  # assemble()

AP = argparse.ArgumentParser(description=__doc__)
AP.add_argument("--repo", default="/home/green-gpu/trellis-kernel")
AP.add_argument("--prompts", default="P1,P2,P3")
AP.add_argument("--lanes", type=int, default=8)
AP.add_argument("--max-tokens", type=int, default=12288, help="budget: A gets it in one call, B splits it per lane")
AP.add_argument("--out-root", default="/tmp/lanes/quality")
AP.add_argument("--proxy-dir", default="/tmp/lanes/proxy-out", help="the proxy's --out-dir (receipts.txt, files)")
AP.add_argument("--publish-root", default="/var/www/strand/review/lanes")
AP.add_argument("--no-chrome", action="store_true")
AP.add_argument("--no-publish", action="store_true")
AP.add_argument("--report-only", action="store_true", help="rebuild E1-quality.md from saved meta.json files")
A = AP.parse_args()

DIRECT = "http://127.0.0.1:8113/v1/chat/completions"
PROXY = "http://127.0.0.1:8115/v1/chat/completions"
BOX = "gpurental@192.168.18.18"
REMOTE_DIR = "/tmp/lanes-q"
CHROME = ("google-chrome --headless=new --no-sandbox --enable-unsafe-swiftshader --disable-gpu "
          "--enable-logging=stderr --v=0 --hide-scrollbars --window-size=1920,1080 "
          "--virtual-time-budget=3000")


def sh(cmd, timeout=120):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout, p.stderr


def post_stream(url, payload, accept="*/*"):
    """POST and stream SSE; returns (text, usage, seconds)."""
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0, text, usage = time.time(), [], {}
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                ev = json.loads(body)
            except json.JSONDecodeError:
                continue
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                d = (ch.get("delta") or {}).get("content")
                if d:
                    text.append(d)
    return "".join(text), usage or {}, time.time() - t0


def run_a(prompt):
    payload = {"model": "flashnext-x31", "messages": [{"role": "user", "content": prompt}],
               "temperature": 0.0, "max_tokens": A.max_tokens, "stream": True,
               "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
    text, usage, secs = post_stream(DIRECT, payload)
    return {"text": text, "tok": int(usage.get("completion_tokens") or 0), "secs": secs}


def run_b(prompt):
    payload = {"model": "paw125b-lanes", "messages": [{"role": "user", "content": prompt}],
               "truss_lanes": A.lanes, "temperature": 0.0, "max_tokens": A.max_tokens, "stream": True}
    text, usage, secs = post_stream(PROXY, payload)
    blocks = re.findall(r"```js\n// -- lane (\d+)/(\d+) · (.+?) --\n(.*?)```(?:\n\n|$)", text, re.S)
    lanes = {}
    order = []
    for k, n, topic, chunk in blocks:
        k = int(k)
        if k not in lanes:
            lanes[k] = {"topic": topic.strip(), "text": ""}
            order.append(k)
        lanes[k]["text"] += chunk
    ordered = [(k, lanes[k]["topic"], lanes[k]["text"]) for k in sorted(lanes)]
    html = lane_proxy.assemble(ordered)
    receipt = ""
    rp = os.path.join(A.proxy_dir, "receipts.txt")
    if os.path.exists(rp):
        with open(rp) as f:
            lines = [x for x in f.read().splitlines() if " lanes · " in x]
            receipt = lines[-1] if lines else ""
    return {"text": text, "tok": int(usage.get("completion_tokens") or 0), "secs": secs,
            "lanes": ordered, "html": html, "receipt": receipt}


def extract_html(text):
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else t
        if t.rstrip().endswith("```"):
            t = t.rstrip()[:-3]
    m = re.search(r"<!doctype html|<html\b", t, re.I)
    if m:
        end = t.rfind("</html>")
        return t[m.start():end + 7] if end > m.start() else t[m.start():]
    return t


def extract_scripts(html):
    out = []
    for attrs, body in re.findall(r"<script\b([^>]*)>(.*?)</script>", html, re.I | re.S):
        if re.search(r"\bsrc\s*=", attrs, re.I):
            continue
        if re.search(r"type\s*=\s*['\"](application/json|importmap)['\"]", attrs, re.I):
            continue
        if body.strip():
            out.append(("module" if re.search(r"type\s*=\s*['\"]module", attrs, re.I) else "classic", body))
    return out


def node_check(scripts, tagdir):
    res = []
    for i, (kind, body) in enumerate(scripts):
        path = os.path.join(tagdir, f"chk_{i}.{'mjs' if kind == 'module' else 'js'}")
        with open(path, "w") as f:
            f.write(body)
        rc, out, err = sh(f"node --check {path}", timeout=60)
        res.append({"script": i, "kind": kind, "ok": rc == 0, "err": (err or out).strip().splitlines()[:3]})
    return res


def w_refs(scripts):
    defined, used = set(), {}
    for _, body in scripts:
        for m in re.finditer(r"(?:const|let|var)\s+W\s*=\s*\{", body):
            depth, j = 0, m.end() - 1
            while j < len(body):                       # brace-match the W literal (may nest)
                if body[j] == "{":
                    depth += 1
                elif body[j] == "}":
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            for part in body[m.end():j].split(","):
                mm = re.match(r"\s*([A-Za-z_$][\w$]*)\s*(:|$)", part.strip())
                if mm:
                    defined.add(mm.group(1))
        for name in re.findall(r"\bW\.([A-Za-z_$][\w$]*)", body):
            used[name] = used.get(name, 0) + 1
    undef = {n: c for n, c in used.items() if n not in defined}
    return defined, used, undef


def chrome_load(html_path, png_path, tag):
    """load html on the 3060 box; returns (console_lines, error_lines, ok)."""
    remote = f"{REMOTE_DIR}/{tag}"
    sh(f"ssh -o BatchMode=yes -o ConnectTimeout=8 {BOX} 'mkdir -p {REMOTE_DIR}'")
    rc, _, err = sh(f"timeout 60 scp -q -o BatchMode=yes {html_path} {BOX}:{remote}.html")
    if rc:
        return [], [f"scp in failed: {err}"], False
    rc, out, err = sh(f"timeout 90 ssh -o BatchMode=yes {BOX} "
                      f"'flock ~/strand-golden.lock timeout 60 {CHROME} "
                      f"--screenshot={remote}.png file://{remote}.html 2>&1 || true'", timeout=120)
    logs, errs = [], []
    for line in (out or "").splitlines():
        m = re.search(r"CONSOLE:\d+\] \"(.*)\", source", line)
        if not m:
            continue
        msg = m.group(1)
        logs.append(msg)
        if "CONTEXT_LOST_WEBGL" in msg or "GPU stall" in msg:
            continue
        if "Uncaught" in msg or "ERROR" in msg or "Error" in msg:
            errs.append(msg)
    rc, _, err = sh(f"timeout 60 scp -q -o BatchMode=yes {BOX}:{remote}.png {png_path}")
    return logs, errs, rc == 0 and os.path.getsize(png_path) > 0


def publish(pdir, p):
    dst = os.path.join(A.publish_root, p)
    os.makedirs(dst, exist_ok=True)
    for side in ("A", "B"):
        src = os.path.join(pdir, f"{side}.png")
        if os.path.exists(src):
            with open(src, "rb") as f, open(os.path.join(dst, f"{side}.png"), "wb") as g:
                g.write(f.read())
    meta = json.load(open(os.path.join(pdir, "meta.json")))
    with open(os.path.join(dst, "index.html"), "w") as f:
        f.write(f"""<!doctype html><meta charset="utf-8"><title>{p} lanes A|B</title>
<style>body{{background:#111;color:#ddd;font:14px system-ui}}h2{{margin:8px}}.row{{display:flex;gap:12px}}
img{{border:1px solid #444;max-width:calc(50vw - 12px)}}</style>
<h2>{p} — A serial vs B {A.lanes} lanes (Chrome headless, 3 s)</h2>
<div class="row"><div><h3>A serial · {meta['A']['tok']} tok · {meta['A']['secs']:.0f} s ·
{meta['A']['errors']} console errors</h3><img src="A.png"></div>
<div><h3>B lanes · {meta['B']['tok']} tok · {meta['B']['secs']:.0f} s ·
{meta['B']['errors']} console errors</h3><img src="B.png"></div></div>""")


def main():
    os.makedirs(A.out_root, exist_ok=True)
    rows = {}
    if A.report_only:
        for p in A.prompts.split(","):
            f = os.path.join(A.out_root, p, "meta.json")
            if os.path.exists(f):
                rows[p] = json.load(open(f))
        report(rows)
        return
    for p in A.prompts.split(","):
        prompt = open(os.path.join(A.repo, "docs", "lanes", "prompts", f"{p}.txt")).read().strip()
        pdir = os.path.join(A.out_root, p)
        os.makedirs(pdir, exist_ok=True)
        print(f"== {p}: A serial (budget {A.max_tokens})", flush=True)
        try:
            a = run_a(prompt)
        except Exception as e:   # keep the suite going; the row records the failure
            a = {"text": "", "tok": 0, "secs": 0.0, "error": repr(e)}
        a_html = extract_html(a["text"])
        open(os.path.join(pdir, "A.raw.txt"), "w").write(a["text"])
        open(os.path.join(pdir, "A.html"), "w").write(a_html)
        print(f"== {p}: B proxy {A.lanes} lanes", flush=True)
        try:
            b = run_b(prompt)
        except Exception as e:
            b = {"text": "", "tok": 0, "secs": 0.0, "lanes": [], "html": "", "receipt": "", "error": repr(e)}
        open(os.path.join(pdir, "B.raw.txt"), "w").write(b["text"])
        open(os.path.join(pdir, "B.html"), "w").write(b["html"])
        for k, topic, text in b["lanes"]:
            open(os.path.join(pdir, f"lane_{k}.txt"), "w").write(text)
        row = {"prompt": prompt}
        for side, html, res in (("A", a_html, a), ("B", b["html"], b)):
            scripts = extract_scripts(html)
            chk = node_check(scripts, pdir)
            defined, used, undef = w_refs(scripts)
            logs, errs = [], []
            if not A.no_chrome and html.strip():
                logs, errs, ok = chrome_load(os.path.join(pdir, f"{side}.html"), os.path.join(pdir, f"{side}.png"),
                                             f"{p}_{side}")
            row[side] = {"tok": res["tok"], "secs": res["secs"], "scripts": len(scripts),
                         "syntax_ok": all(c["ok"] for c in chk) and bool(chk), "chk": chk,
                         "W_defined": sorted(defined), "W_undef": undef,
                         "undef_count": sum(undef.values()),
                         "console": len(logs), "errors": len(errs), "error_lines": errs[:6],
                         "receipt": res.get("receipt", "")}
            print(f"   {side}: {res['tok']} tok {res['secs']:.0f}s scripts={len(scripts)} "
                  f"syntax_ok={row[side]['syntax_ok']} undefW={row[side]['undef_count']} errors={len(errs)}",
                  flush=True)
        json.dump(row, open(os.path.join(pdir, "meta.json"), "w"), indent=1)
        if not A.no_publish:
            publish(pdir, p)
        rows[p] = row
    report(rows)


def report(rows):
    out = ["# E1 quality: serial answer (A) vs 8-lane proxy (B)", "",
           f"Run {time.strftime('%F %H:%M')} · budget {A.max_tokens} tokens (A: one call, B: {A.lanes} lanes × "
           f"{A.max_tokens // A.lanes}) · greedy (temperature 0), thinking off on both sides · checks: "
           "node --check per <script>, static `W.<name>` uses the core never defines, headless Chrome on the "
           "3060 box (virtual-time 3 s, 1920x1080).", ""]
    for p, r in rows.items():
        out += [f"## {p}", "", f"> {r['prompt']}", "",
                "| run | tok | s | tok/s | scripts | node --check | undef W refs | console errors |",
                "|---|---:|---:|---:|---:|---|---:|---:|"]
        for side, label in (("A", "A serial"), ("B", f"B {A.lanes} lanes")):
            s = r[side]
            tps = s["tok"] / max(0.01, s["secs"])
            out.append(f"| {label} | {s['tok']} | {s['secs']:.0f} | {tps:.1f} | {s['scripts']} | "
                       f"{'ok' if s['syntax_ok'] else 'FAIL'} | {s['undef_count']} | {s['errors']} |")
        if r["B"].get("receipt"):
            out += ["", f"B receipt: `{r['B']['receipt']}`"]
        for side in "AB":
            if r[side].get("error"):
                out.append(f"{side} run failed: {r[side]['error']}")
        bad = [c for c in r["A"]["chk"] + r["B"]["chk"] if not c["ok"]]
        if bad:
            na = len(r["A"]["chk"])
            out += ["", "node --check failures: " + "; ".join(
                f"{'A' if c['script'] < na else 'B'} script {c['script']}: {' / '.join(c['err'])[:160]}"
                for c in bad[:4])]
        if r["B"]["W_undef"]:
            out.append(f"B undefined W refs: {json.dumps(r['B']['W_undef'])}")
        for side in "AB":
            if r[side]["error_lines"]:
                out.append(f"{side} console errors: " + " | ".join(x[:120] for x in r[side]["error_lines"][:3]))
        out.append("")
    path = os.path.join(A.repo, "docs", "lanes", "E1-quality.md")
    open(path, "w").write("\n".join(out) + "\n")
    print("wrote", path)


if __name__ == "__main__":
    main()

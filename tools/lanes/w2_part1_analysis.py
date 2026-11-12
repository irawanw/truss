#!/usr/bin/env python3
"""W2-results.md part 1 numbers, measured only (docs/LANES-EXECUTOR.md Stage W2-fix).

Read-only pass over the 20:26 W2-prof run in /tmp/lanes/w2: per-slot decode lines (C=8 and C=1),
proxy receipt, gpu.csv util/power per phase, prof1 kernel categories + GPU busy %.
Prints tables; writes nothing.
"""
import csv, os, re, sys
from datetime import datetime

L = os.environ.get("W2DIR", "/tmp/lanes/w2")

def ts(hms):  # all logs are same-day 2026-11-12
    return datetime.strptime("2026-11-12 " + hms, "%Y-%m-%d %H:%M:%S.%f")

# ---------- 1. per-slot decode lines ----------
pat = re.compile(r"(\d\d:\d\d:\d\d\.\d+) truss serve: slot (\d+) decode (\d+) tokens, ([\d.]+) tok/s")
def slot_requests(path):
    per = {}
    if not os.path.exists(path):
        return per
    for line in open(path, errors="replace"):
        m = pat.search(line)
        if not m:
            continue
        t, s, tok, tps = ts(m.group(1)), int(m.group(2)), int(m.group(3)), float(m.group(4))
        reqs = per.setdefault(s, [])
        # cumulative tokens reset -> a new request on this slot
        if reqs and reqs[-1][-1][0] > tok:
            reqs.append([])
        elif not reqs:
            reqs.append([])
        reqs[-1].append((tok, tps, t))
    return per

def report_slots(tag, path):
    print(f"== {tag} per-slot decode ({path}) ==")
    per = slot_requests(path)
    finals = []
    for s in sorted(per):
        for i, req in enumerate(per[s]):
            tok, tps, t0 = req[-1][0], req[-1][1], req[0][2]
            wall = (req[-1][2] - req[0][2]).total_seconds()
            kind = "solo" if len(per) == 1 else ("plan?" if (s == 0 and i == 0 and len(per[s]) > 1) else "lane")
            rate = tok / wall if wall > 2 else float("nan")
            print(f"  slot {s} req {i} [{kind}]: {tok} tok, server-avg {tps} tok/s, "
                  f"first->last {wall:.1f}s = {rate:.1f} tok/s, end {req[-1][2]:%H:%M:%S.%f}"[:-4])
            finals.append((s, i, tps, rate, tok))
    if finals:
        tpsv = sorted(f[2] for f in finals)
        print(f"  {tag}: {len(finals)} requests, server-avg tok/s min/mean/max = "
              f"{tpsv[0]:.1f}/{sum(tpsv)/len(tpsv):.1f}/{tpsv[-1]:.1f}")
    return finals

f8 = report_slots("C=8", f"{L}/server8_slots.log")
print()
f1 = report_slots("C=1", f"{L}/server1_slots.log")

# ---------- 2. receipt ----------
print("\n== receipt (B) ==")
rec = open(f"{L}/proxy-out/receipts.txt").read().strip()
print("  " + rec)
m = re.search(r"(\d+) tok in ([\d.]+) s", rec)
if m:
    print(f"  aggregate = {m.group(1)} tok / {m.group(2)} s lane wall = {int(m.group(1))/float(m.group(2)):.1f} tok/s")

# ---------- 3. gpu.csv per phase ----------
print("\n== gpu.csv util/power per phase ==")
gpat = re.compile(r"(\d{4}/\d\d/\d\d \d\d:\d\d:\d\d\.\d+), (\d), (\d+) %, ([\d.]+) W, ([\d.]+) (MiB|GiB)")
rows = []
for line in open(f"{L}/gpu.csv", errors="replace"):
    m = gpat.match(line)
    if not m:
        continue
    t = datetime.strptime(m.group(1), "%Y/%m/%d %H:%M:%S.%f")
    mem = float(m.group(5)) * (1024 if m.group(6) == "GiB" else 1)
    rows.append((t, int(m.group(2)), int(m.group(3)), float(m.group(4)), mem))

def first_ts(path, rx):
    for line in open(path, errors="replace"):
        m = re.search(r"(\d\d:\d\d:\d\d\.\d+).*(" + rx + r")", line)
        if m:
            return ts(m.group(1))
    return None

srv2_start = first_ts(f"{L}/server1.log", r"truss|expert|serve|load")
srv2_ready = first_ts(f"{L}/server1.log", r"sequence slots")
b_end = ts("20:30:14.000")  # receipt timestamp
b_secs = 149.6
b_start = b_end.replace(microsecond=0)
b_start = datetime.fromtimestamp(b_end.timestamp() - b_secs)
# C=1 window: last decode line minus meta secs (A), + ~2 s of stop
a_end = max((req[-1][2] for per in slot_requests(f"{L}/server1_slots.log").values() for req in per), default=None)
a_secs = 28.31
a_start = datetime.fromtimestamp(a_end.timestamp() - a_secs) if a_end else None
t0, tend = rows[0][0], rows[-1][0]
phases = [
    ("server1 warm load", t0, min(b_start, tend)),
    ("C=8 decode (B, 8 lanes)", b_start, min(b_end, tend)),
    ("gap: prof8 write + wait_rep timeout + start", b_end, srv2_start or tend),
    ("server2 warm load", srv2_start or tend, min(a_start or tend, tend)),
    ("C=1 decode (A, 1 req)", a_start or tend, min(datetime.fromtimestamp(a_end.timestamp() + 1.5), tend) if a_end else tend),
    ("stop ours + pm2 restore", datetime.fromtimestamp(a_end.timestamp() + 1.5) if a_end else tend, tend),
]
print(f"  window {t0:%H:%M:%S} .. {tend:%H:%M:%S}; srv2 start {srv2_start:%H:%M:%S}, ready {srv2_ready:%H:%M:%S}")
for name, lo, hi in phases:
    if hi <= lo:
        continue
    for gpu in (1, 2):
        sel = [r for r in rows if r[1] == gpu and lo <= r[0] < hi]
        if not sel:
            continue
        u = sum(r[2] for r in sel) / len(sel)
        p = sum(r[3] for r in sel) / len(sel)
        pm = max(r[3] for r in sel)
        mm = max(r[4] for r in sel) / 1024
        print(f"  {name:42s} gpu{gpu}: n={len(sel):4d} util {u:5.1f}%  W {p:6.1f} (max {pm:6.1f})  mem max {mm:.1f} GiB")

# ---------- 4. prof1 kernel categories ----------
print("\n== prof1 kernel time by category (kern_sum) ==")
cats = [("expert_window", r"moe|window|expert|gather|scatter|dispatch|routing"),
        ("dense_gemv", r"gemv|gemm|nvjet|cutlass|matmul|sgemm|w8a16|w4a16"),
        ("attn_gdn", r"gdn|attn|attention|chunk|scan|conv|rope"),
        ("draft_mtp", r"mtp|draft|eagle"),
        ("head_sample", r"head|logit|pick|argmax|sample|softmax|topk|renorm|penalt"),
        ("wait_spin", r"wait_plan_kernel|spin_kernel")]
tot, tot_all = {}, 0
with open(f"{L}/prof1_kern_sum_cuda_gpu_kern_sum.csv", newline="") as f:
    rd = csv.DictReader(f)
    for row in rd:
        t = int(row["Total Time (ns)"]); nm = row["Name"] or ""
        tot_all += t
        for c, rx in cats:
            if re.search(rx, nm, re.I):
                tot[c] = tot.get(c, 0) + t
                break
        else:
            tot["other"] = tot.get("other", 0) + t
for c, t in sorted(tot.items(), key=lambda x: -x[1]):
    print(f"  {c:14s} {t/1e6:9.1f} ms  {100*t/tot_all:5.1f}%")
print(f"  {'TOTAL':14s} {tot_all/1e6:9.1f} ms (sum of kernel times; overlap across streams possible)")
for nm in ("wait_plan_kernel", "spin_kernel"):
    with open(f"{L}/prof1_kern_sum_cuda_gpu_kern_sum.csv", newline="") as f:
        for row in csv.DictReader(f):
            if nm in (row["Name"] or ""):
                print(f"  wait-kernel {nm}: {int(row['Total Time (ns)'])/1e6:.1f} ms in {row['Instances']} launches "
                      f"(med {float(row['Med (ns)'])/1e3:.1f} us, max {float(row['Max (ns)'])/1e6:.2f} ms)")

# ---------- 5. prof1 GPU busy % (gpu_trace union) ----------
print("\n== prof1 GPU busy (gpu_trace, union of kernel/memcpy/memset intervals) ==")
per = {}
with open(f"{L}/prof1_gpu_trace_cuda_gpu_trace.csv", newline="") as f:
    rd = csv.DictReader(f)
    for row in rd:
        try:
            s, d = int(row["Start (ns)"]), int(row["Duration (ns)"])
        except (TypeError, ValueError):
            continue
        per.setdefault(row["Device"], []).append((s, s + d))
for dev, ivs in sorted(per.items()):
    ivs.sort()
    merged = []
    for a, b in ivs:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    span = (merged[-1][1] - merged[0][0]) / 1e9
    busy = sum(b - a for a, b in merged)
    print(f"  {dev}: events {len(ivs)}, span {span:.1f}s, busy {busy/1e6:.0f} ms = {100*busy/(span*1e9):.1f}%")
    if a_end and srv2_start:
        # map wall times to trace ns (nsys origin = process start; ms-level skew acceptable)
        base = srv2_start
        lo = int((a_start - base).total_seconds() * 1e9)
        hi = int((datetime.fromtimestamp(a_end.timestamp() + 1.5) - base).total_seconds() * 1e9)
        bb = sum(min(hi, b) - max(lo, a) for a, b in merged if max(lo, a) < min(hi, b))
        secs = (hi - lo) / 1e9
        print(f"      during A decode ({secs:.1f}s): busy {bb/1e6:.0f} ms = {100*bb/((hi-lo)):.1f}%")
        gaps = [(merged[i][1], merged[i + 1][0] - merged[i][1]) for i in range(len(merged) - 1)
                if lo <= merged[i][1] < hi]
        gaps_s = sum(g for _, g in gaps)
        big = sorted(gaps, key=lambda x: -x[1])[:5]
        print(f"      idle gaps in window: {gaps_s/1e6:.0f} ms total; top ms: "
              + ", ".join(f"{g/1e6:.1f}@+{(e-lo)/1e9:.1f}s" for e, g in big))
print("\ndone")

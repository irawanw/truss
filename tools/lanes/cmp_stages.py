#!/usr/bin/env python3
"""Stage-by-stage comparison of one Gated DeltaNet mixer, TRUSS against the reference engine (I13 M1).

Both dumps are text, "<stage> <row> v0 v1 ...". TRUSS writes stages 2 (qkv projection), 3 (gate z), 41/42/43 (the
causal conv + SiLU output as q, k, v), 6 (delta-rule core), 7 (gated RMSNorm output), 8 (mixer output before the
residual). The reference writes 1 (normed input), 2 (its FUSED projection, one row of [qkv | z | b | a]), 4 (its conv
output, one row of [q | k | v] - the order is what we are checking), 6 (core), 7 (gated RMSNorm), 8 (mixer output).
A pass is every stage of one forward; a new pass starts where a stage id repeats.

The q/k/v order is tested rather than assumed: TRUSS's q and k are matched against BOTH candidate slices of the
reference's conv row and the better one is reported, so a swapped split shows up as "q matches the second slice".

Usage: cmp_stages.py --truss FILE --tqllm FILE [--pass 0] [--cos 0.999]
"""
import argparse
import math
import sys

# What to compare: (name, truss stage, tqllm stage, kind). "proj" pairs read a slice of the reference's fused
# projection row, whose layout is [qkv | z | b | a]; "conv" pairs read a slice of its conv row, [q | k | v]; the rest
# are whole rows. Offsets and widths come from the dumps' own widths, not constants: TRUSS's qkv row is conv_dim =
# 2*key_dim + value_dim, so the reference's z starts where TRUSS's qkv ends and its v starts after two key_dim slices.
PAIRS = [
    ("qkv proj", 2, 2, "proj_qkv"),
    ("gate z", 3, 2, "proj_z"),
    ("conv q", 41, 4, "conv_qk"),
    ("conv k", 42, 4, "conv_qk"),
    ("conv v", 43, 4, "conv_v"),
    ("core", 6, 6, "row"),
    ("gated rms", 7, 7, "row"),
    ("mixer out", 8, 8, "row"),
]


def passes(path):
    """Group a dump into one list per forward. The first stage of the file's sequence (1 in the reference dump, 2 in
    ours) opens a pass, but only at the start of its run - a stage carrying several rows (the projection and the conv
    pairs keep the last four rows of the pass) is one stage, not several passes."""
    rows, first = [], None
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) < 3:
                continue
            st = int(p[0])
            first = st if first is None else min(first, st)
            rows.append((st, int(p[1]), [float(x) for x in p[2:]]))
    out, cur, prev = [], {}, None
    for st, row, vals in rows:
        if st == first and prev is not None and prev != first:
            out.append(cur)
            cur = {}
        cur[st] = (row, vals)   # last row wins: the dumps keep the last rows of the pass
        prev = st
    if cur:
        out.append(cur)
    return out


def cos(a, b, off_a=0, off_b=0, w=None):
    w = min(len(a) - off_a, len(b) - off_b) if w is None else w
    a, b = a[off_a:off_a + w], b[off_b:off_b + w]
    if len(a) != len(b) or not a:
        return None, None, 0
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0 or nb == 0:
        return 0.0, 0.0, w
    return sum(x * y for x, y in zip(a, b)) / (na * nb), math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b))) / nb, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--truss", required=True)
    ap.add_argument("--tqllm", required=True)
    ap.add_argument("--pass", dest="pass_", type=int, default=0)
    ap.add_argument("--cos", type=float, default=0.999)
    args = ap.parse_args()

    tp, xp = passes(args.truss), passes(args.tqllm)
    if len(tp) <= args.pass_ or len(xp) <= args.pass_:
        sys.exit(f"pass {args.pass_} not in both dumps (truss {len(tp)}, tqllm {len(xp)})")
    t, x = tp[args.pass_], xp[args.pass_]
    print(f"pass {args.pass_}: truss stages {sorted(t)}, tqllm stages {sorted(x)}")
    kd = len(t[41][1]) if 41 in t else 0      # one of q / k: key_dim
    qkv_w = len(t[2][1]) if 2 in t else 0     # TRUSS's conv_dim: where the reference's z slice starts
    first_bad = None
    for name, ts, xs, kind in PAIRS:
        if ts not in t or xs not in x:
            print(f"  {name:11s}  (no dump on one side)")
            continue
        tv, xv = t[ts][1], x[xs][1]
        note = ""
        if kind == "proj_qkv":
            c, r, n = cos(tv, xv, 0, 0, min(len(tv), len(xv)))
        elif kind == "proj_z":
            c, r, n = cos(tv, xv, 0, qkv_w, len(tv))
        elif kind == "conv_qk" and kd:
            best = max(((cos(tv, xv, 0, o, kd)[0] or 0.0, o) for o in (0, kd)))
            c, r, n = cos(tv, xv, 0, best[1], kd)
            note = f"  (matched reference column {best[1]})"
        elif kind == "conv_v" and kd:
            c, r, n = cos(tv, xv, 0, 2 * kd, len(tv))
        else:
            c, r, n = cos(tv, xv)
        if c is None:
            print(f"  {name:11s}  width mismatch ({len(tv)} vs {len(xv)})")
            continue
        bad = c < args.cos
        if bad and first_bad is None:
            first_bad = name
        print(f"  {name:11s}  cos {c:9.6f}  rel-L2 {r * 100:8.3f}%  w={n}{note}{'  <-- under gate' if bad else ''}")
    print("first stage under the gate:", "none - the mixer agrees stage by stage" if first_bad is None else first_bad)


if __name__ == "__main__":
    main()

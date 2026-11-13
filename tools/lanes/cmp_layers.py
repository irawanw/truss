#!/usr/bin/env python3
"""Per-layer hidden-state comparison for I13 M1: TRUSS's LayerHook dump against tqLLM's TQLLM_LAYER_DUMP.

Both dumps are text, one line per (pass, layer): "<layer> <row> v0 v1 ...". tqLLM writes the residual at the INPUT of
layer l and one extra line at layer n_layer (the stream the head reads); TRUSS writes it at the OUTPUT of layer l. So
TRUSS's layer l is tqLLM's layer l+1, and TRUSS's last layer is tqLLM's n_layer line. A pass is one forward: the
prompt, then one line set per decoded token, in order, in both files.

Usage: cmp_layers.py --truss FILE --tqllm FILE [--pass N] [--cos 0.999] [--head]
  --pass 0 is the prompt pass, 1.. are the decoded tokens (both engines count the same way).
  --head compares the final line of each (the stream the head reads) as well.
Prints one row per layer and stops summarising at the first layer under the cosine gate.
"""
import argparse
import math
import sys


def passes(path, nlines, cols):
    """Group a dump into passes of nlines lines each (a pass = every layer of one forward). `cols` is how many
    leading fields to skip: TRUSS writes "layer T row v...", tqLLM writes "layer row v..."."""
    out, cur = [], []
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) < cols + 1:
                continue
            cur.append((int(p[0]), [float(x) for x in p[cols:]]))
            if len(cur) == nlines:
                out.append(cur)
                cur = []
    if cur:
        print(f"{path}: {len(cur)} trailing lines (an incomplete pass) ignored", file=sys.stderr)
    return out


def cmp(a, b):
    dot = na = nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    d = math.sqrt(na) * math.sqrt(nb)
    return (dot / d if d else 0.0), (math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b))) / math.sqrt(nb) if nb else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--truss", required=True)
    ap.add_argument("--tqllm", required=True)
    ap.add_argument("--layers", type=int, default=64)
    ap.add_argument("--truss-lines", type=int, default=64, help="lines per pass in the TRUSS dump (one per layer)")
    ap.add_argument("--tqllm-lines", type=int, default=65, help="lines per pass in the tqLLM dump (layer inputs + 1)")
    ap.add_argument("--pass", dest="pass_", type=int, default=1)
    ap.add_argument("--cos", type=float, default=0.999)
    args = ap.parse_args()

    tp, xp = passes(args.truss, args.truss_lines, 3), passes(args.tqllm, args.tqllm_lines, 2)
    if len(tp) <= args.pass_ or len(xp) <= args.pass_:
        sys.exit(f"pass {args.pass_} not in both dumps (truss {len(tp)}, tqllm {len(xp)})")
    t, x = tp[args.pass_], xp[args.pass_]
    print(f"pass {args.pass_}: {args.layers} layers, {len(t[0][1])} wide; TRUSS output of layer l vs tqLLM input of l+1")
    first_bad = None
    for l in range(args.layers):
        cos, rel = cmp(t[l][1], x[l + 1][1])
        if first_bad is None:
            print(f"  layer {l:2d}  cos {cos:.6f}  rel-L2 {rel * 100:7.3f}%")
        if cos < args.cos and first_bad is None:
            first_bad = l
            print(f"  layer {l:2d}  cos {cos:.6f}  rel-L2 {rel * 100:7.3f}%   <-- first under {args.cos}")
    cos, rel = cmp(t[-1][1], x[-1][1])
    print(f"  head input   cos {cos:.6f}  rel-L2 {rel * 100:7.3f}%")
    print("first layer under the gate:", "none - the streams agree everywhere" if first_bad is None else first_bad)


if __name__ == "__main__":
    main()

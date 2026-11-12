#!/usr/bin/env python3
"""E1.d offline union (docs/LANES-EXECUTOR.md): distinct experts per layer for merged rounds of L lanes.

Reads TRUSS_ROUTE_TRACE dumps (src/runtime/moe_exec.cu, moe_serve.cu). Format: int32 header {layers, experts,
K}; then per (layer, expert) an int32 byte count + uint8 host flag; then per decode pass an int32 pair
{model_layer, rows} followed by rows*K int32 expert ids; a {-1, 0} pair separates sequences (one per prompt
run in the bench process). Each sequence = one lane.

For L in --sizes, a merged round = --rows rows of each of the first L lanes at the same round index. Per
model layer this reports |union of distinct experts| over rounds (mean / p90-of-rounds / max) and the share
of the union (distinct, and traffic-weighted) that sits inside the resident set = top --top experts per
layer of the usage file (data/usage_strata_rank.f32: layer-major float32, higher = more used).
G0 reads this as: U(16) <= 250 with >= 85% resident.

  usage: union.py TRACE... [--rows 8] [--sizes 8,16,32] [--usage FILE] [--top 185,280] [--csv out.csv]
                           [--selftest]     # --selftest: build + parse + union a synthetic dump
"""
import argparse
import numpy as np

AP = argparse.ArgumentParser(description=__doc__)
AP.add_argument("traces", nargs="*", help="TRUSS_ROUTE_TRACE files (each may hold several lane sequences)")
AP.add_argument("--rows", type=int, default=8, help="rows per lane in one merged round")
AP.add_argument("--sizes", default="8,16,32")
AP.add_argument("--usage", default="/home/green-gpu/trellis-kernel/data/usage_strata_rank.f32")
AP.add_argument("--top", default="185,280")
AP.add_argument("--csv", default=None)
AP.add_argument("--selftest", action="store_true")


def parse_trace(path):
    """-> (layers, experts, K, lanes); lane = dict layer -> (rows, K) int32 array of expert ids."""
    raw = np.fromfile(path, dtype=np.uint8)
    h = raw[:12].view(np.int32)
    L, E, K = int(h[0]), int(h[1]), int(h[2])
    if not (0 < L <= 128 and 0 < E <= 4096 and 0 < K <= 64):
        raise SystemExit(f"{path}: bad header {h}")
    table = 12 + L * E * 5   # int32 bytes + uint8 host flag per (layer, expert)
    rec = raw[table:].view(np.int32)
    lanes, cur, i = [], {}, 0
    while i + 2 <= len(rec):
        ml, rows = int(rec[i]), int(rec[i + 1])
        i += 2
        if ml == -1:   # sequence marker: the next pass starts the next lane
            if cur:
                lanes.append({l: np.asarray(v, np.int32) for l, v in cur.items()})
            cur = {}
            continue
        n = rows * K
        if ml < 0 or rows <= 0 or i + n > len(rec):
            break   # truncated tail (a killed run): keep what parsed
        ids = rec[i:i + n].astype(np.int32)
        i += n
        cur.setdefault(ml, []).extend(ids.reshape(rows, K).tolist())
    if cur:
        lanes.append({l: np.asarray(v, np.int32) for l, v in cur.items()})
    return L, E, K, lanes


def main():
    A = AP.parse_args()
    sizes = [int(x) for x in A.sizes.split(",")]
    tops = [int(x) for x in A.top.split(",")]
    paths = list(A.traces)
    if A.selftest:
        paths = [synthetic("/tmp/lanes/union_synth.trace", 32, 240, 48, 512, 10)]
    if not paths:
        raise SystemExit("no traces given (see --selftest)")
    usage = np.fromfile(A.usage, dtype=np.float32)
    nlayers_u = usage.size // 512
    usage = usage.reshape(nlayers_u, 512)
    rank_lists = {T: [np.sort(np.argsort(usage[l])[::-1][:T]) for l in range(nlayers_u)] for T in tops}
    all_lanes, L, E, K = [], None, None, None
    for p in paths:
        L, E, K, lanes = parse_trace(p)
        all_lanes += [(f"{p.split('/')[-1]}#{i}", lane) for i, lane in enumerate(lanes)]
    if not all_lanes:
        raise SystemExit("no lane sequences found")
    print(f"{len(all_lanes)} lanes · {L} layers · {E} experts · K={K} · round = {A.rows} rows/lane · "
          f"usage {A.usage.split('/')[-1]}")
    # E2: with TRUSS_LAYER_SPLIT the header counts only the last stage's layers and records carry the true
    # model layer as model_layer (24..47 here). A layer with no usage row (ml >= nlayers_u, e.g. the MTP
    # drafter's layer, resident 512/512) is not part of the target model's round cost: skip it, do not wrap.
    layers = sorted({l for _, lane in all_lanes for l in lane})
    skipped = [l for l in layers if l >= nlayers_u]
    layers = [l for l in layers if l < nlayers_u]
    if skipped:
        print(f"skipping layers without a usage row (not target-model MoE): {skipped}")
    csv_rows = []
    for Ln in sizes:
        use = all_lanes[:min(Ln, len(all_lanes))]
        note = "" if len(use) == Ln else f" (only {len(use)} lanes available)"
        layer_stats, u_all = [], []
        share = {T: {"d": [], "t": []} for T in tops}
        for l in layers:
            arrs = [lane[l] for _, lane in use if l in lane]
            if not arrs or len(arrs) < min(2, len(use)):
                continue
            rounds = min(a.shape[0] for a in arrs) // A.rows
            if rounds == 0:
                continue
            us = []
            traffic = {T: 0 for T in tops}
            union_in = {T: 0 for T in tops}
            union_n = 0
            for j in range(rounds):
                u = set()
                for a in arrs:
                    u.update(a[j * A.rows:(j + 1) * A.rows].reshape(-1).tolist())
                us.append(len(u))
                union_n += len(u)
                for T in tops:
                    rs = set(rank_lists[T][l].tolist())
                    union_in[T] += sum(1 for x in u if x in rs)
                    for a in arrs:
                        traffic[T] += sum(1 for x in a[j * A.rows:(j + 1) * A.rows].reshape(-1).tolist()
                                          if x in rs)
            u_all += us
            tot_entries = rounds * A.rows * len(arrs) * arrs[0].shape[1]
            layer_stats.append((l, int(max(us))))
            for T in tops:
                share[T]["d"].append(union_in[T] / max(1, union_n))
                share[T]["t"].append(traffic[T] / max(1, tot_entries))
            csv_rows.append({"L": len(use), "layer": l, "U_mean": np.mean(us), "U_p90": np.percentile(us, 90),
                             "U_max": max(us),
                             **{f"union_share_top{T}": union_in[T] / max(1, union_n) for T in tops},
                             **{f"traffic_share_top{T}": traffic[T] / max(1, tot_entries) for T in tops}})
        worst = max(layer_stats, key=lambda s: s[1]) if layer_stats else None
        line = (f"L={len(use):2d}{note}: U/layer mean {np.mean(u_all):.0f} · p90 {np.percentile(u_all, 90):.0f}"
                f" · max {int(max(u_all))} (layer {worst[0]})")
        for T in tops:
            line += f" · inside top{T}: union {100*np.mean(share[T]['d']):.1f}%" \
                    f" traffic {100*np.mean(share[T]['t']):.1f}%"
        print(line)
    if A.csv:
        import csv as _csv
        keys = sorted({k for r in csv_rows for k in r})
        with open(A.csv, "w", newline="") as f:
            w = _csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(csv_rows)
        print("csv ->", A.csv)


def synthetic(path, nlanes, rows, nlayers, E, K):
    """a route trace like one project's lanes: a shared core, per-lane affinity, a random tail."""
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rng = np.random.default_rng(7)
    core = rng.choice(E, size=30, replace=False)
    with open(path, "wb") as f:
        f.write(np.array([nlayers, E, K], dtype=np.int32).tobytes())
        f.write((np.int32(3_000_000).tobytes() + b"\x01") * (nlayers * E))
        aff = [rng.choice(E, size=60, replace=False) for _ in range(nlanes)]
        for li in range(nlanes):
            pool = np.concatenate([core, aff[li], np.arange(E)])
            w = np.concatenate([np.full(len(core), 0.4), np.full(len(aff[li]), 0.4),
                                np.full(E, 0.2 / E)])
            for l in range(nlayers):
                for r0 in range(0, rows, 8):
                    t = min(8, rows - r0)
                    pick = rng.choice(pool, size=t * K, replace=True, p=w / w.sum())
                    f.write(np.array([l, t], dtype=np.int32).tobytes())
                    f.write(pick.astype(np.int32).tobytes())
            f.write(np.array([-1, 0], dtype=np.int32).tobytes())   # lane boundary
    return path


if __name__ == "__main__":
    main()

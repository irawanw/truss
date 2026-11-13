#!/usr/bin/env bash
# E1.c W1 GPU window (docs/LANES-EXECUTOR.md). Planner reviews, then launches:
#     timeout 1500 bash tools/lanes/window_w1.sh          (the script self-wraps the timeout too)
# Never touches GPUs 0,3; never touches pm2 outside the stop/start pair below.
#
# Order: preflight -> pm2 stop -> M1 routing dumps (lane texts + control prompts) -> M2 window timings
#        -> pm2 start + health -> power cap back to 275 W -> doorbell W1 DONE. finish() re-runs the
#        restore on any exit path so the server never stays down.
#
# DEVIATIONS from the brief (flagged to the planner in the doorbell line):
#  * M1: the brief names build-dsv41/tk-bench-moe-trace, but reading its source (tools/tk-bench/moe_trace.cu)
#    it is a synthetic kernel bench with random routing; it cannot take text. The real per-token per-layer
#    top-10 dump is TRUSS_ROUTE_TRACE (src/runtime/moe_exec.cu), driven over tokenized text with
#    tk-bench-spec, as documented in docs/reference/tests-tools.md (TRACKER #90). Teacher forcing is
#    approximated: the lane text is the prompt and the bench GENERATES 256 continuation tokens; the trace
#    records decode-pass routing only (prefill routing is not instrumented by the engine).
#  * M2: tk-bench-spec verifies at most 9 rows per pass (int32_t win[9] in spec.cu, which is off-limits to
#    me), so real-text windows exist only for R=8 (drafts=7). R=16..256 are measured with
#    tk-bench-moe-trace <rows> 0 0 96: real kernel, real shapes, but synthetic routing.
#  * E1-fix: M1 tokenizes the proxy's RAW lane texts <out-dir>/<ts>-lane_k.txt (resolved through
#    $QD/$P/manifest.json, which quality.py copies there; falls back to the byte-identical copies in
#    $QD/$P/lane_k.txt). The old per-token-per-line lane files are overwritten by the E1-fix re-run.

set -euo pipefail
REPO=/home/green-gpu/trellis-kernel
LOGD=/tmp/lanes/w1
QD=/tmp/lanes/quality
DB=/tmp/lanes/doorbell
D=$HOME/ML_projects/flashnext
MODEL=$D/20261003_x31/data/flashnext-x31-00001-of-00002.gguf
MTP=$D/20260930_truss_tg/data/mtp_x3/flashnext-mtp-x3k3.gguf
TOK=/mnt/hdd/ml/flashnext/20261003_x31/data/x31_work/stage/tokenizer.json
CTRL=/mnt/hdd/ml/flashnext/20260930_truss_tg/data/profile_prompts
USAGE=data/usage_strata_rank.f32
# W1-debug (19:10). CAUSE of "tk-bench-spec is OOM-killed by its job-capped scope within ~10 s, before printing
# anything": job-capped passes $1 verbatim to `systemd-run --user --scope -p MemoryMax=$MAX`, and systemd parses a
# BARE NUMBER AS BYTES. `job-capped 84` => MemoryMax=84 bytes => the scope is memcg-OOM-killed on its first page
# fault, in the same second it starts (kernel: "oom-kill:constraint=CONSTRAINT_MEMCG ... task=systemd-run
# total-vm:14716kB, anon-rss:804kB, file-rss:5500kB" -- the victim is the 14 MB systemd-run, not a 84 GB job).
# Tested 19:10: `job-capped 40 /bin/true` -> rc 137 (Killed, instant); `job-capped 40G /bin/true` -> rc 0.
# Nothing to do with the load path or the GPU count: the served server is 33.4 GiB RSS (29.7 anon = the host expert
# tier; the pack is 102.9 GB and only 37.8 GB of it fits in the two cards), so the cap is a CEILING for the load
# peak (~47 GB of shard pages faulted during upload on top of the tier, TRACKER #72), not an estimate of the need.
# It is recomputed from MemAvailable after the server is stopped, and the G suffix is checked by a canary BEFORE
# the server goes down (a bad cap must never take the server with it).
CAP_GB_MAX=84
cap_gib() {   # ceiling from the RAM free right now (job-capped refuses above MemAvailable - 12 GiB)
    local av=$(( $(awk '/MemAvailable/{print $2}' /proc/meminfo) / 1048576 ))
    local c=$(( av - 16 ))   # keep the guard margin (12 GiB) + room for a renter
    [ "$c" -gt "$CAP_GB_MAX" ] && c=$CAP_GB_MAX
    echo "$c"
}

mkdir -p "$LOGD" "$LOGD/in"
exec 2>&1
say() { echo "[$(date +%H:%M:%S)] $*"; }
ring() { RANG=1; echo "$(date +%H:%M) $*" >> "$DB"; say "rang: $*"; }

# whole-window timeout (self re-exec once)
if [ -z "${W1_NO_SELF_TIMEOUT:-}" ]; then
    export W1_NO_SELF_TIMEOUT=1
    exec timeout --preserve-status 1500 bash "$0" "$@"
fi

RANG=0
STOPPED=0
finish() {
    local rc=$?
    if [ "$STOPPED" = 1 ]; then
        pm2 start truss-x31-2gpu >>"$LOGD/pm2.log" 2>&1 || true
        for _ in $(seq 1 90); do
            curl -s -m 2 http://127.0.0.1:8113/health 2>/dev/null | grep -q '"status": *"ok"' && break
            sleep 2
        done
    fi
    sudo -n nvidia-smi -i 1 -pl 275 >/dev/null 2>&1 || true
    sudo -n nvidia-smi -i 2 -pl 275 >/dev/null 2>&1 || true
    if [ "$RANG" = 0 ]; then
        RANG=1
        ring "W1 BLOCKED rc=$rc see $LOGD (window aborted)"
    fi
}
trap finish EXIT
trap 'exit 143' TERM INT

# ---- preflight: GPUs 1,2 only; cap 250 W; job-capped present ----------------------------------------
nvidia-smi -L | grep -q "GPU 1" && nvidia-smi -L | grep -q "GPU 2" || { ring "W1 BLOCKED nvidia-smi cannot see GPUs 1,2"; exit 1; }
test -x "$HOME/bin/job-capped" || { ring "W1 BLOCKED ~/bin/job-capped missing"; exit 1; }
# canary (19:10, W1-debug): a 24G scope must actually run a trivial command. rc 137 here = the cap reached systemd
# as bytes (missing G); rc 75 = job-capped refused (not enough MemAvailable). Checked here so the server is never
# stopped for a cap that cannot start.
~/bin/job-capped 24G /bin/true || { ring "W1 BLOCKED job-capped canary rc=$? (137=cap unit, 75=not enough RAM free)"; exit 1; }
say "job-capped canary ok (cap unit is G, not a bare byte count)"
test -f "$MODEL" && test -f "$MTP" && test -f "$TOK" || { ring "W1 BLOCKED model/mtp/tokenizer missing"; exit 1; }
test -x "$REPO/build-dsv41/tk-bench-spec" || { ring "W1 BLOCKED tk-bench-spec missing"; exit 1; }
sudo -n nvidia-smi -i 1 -pl 250 | tail -1
sudo -n nvidia-smi -i 2 -pl 250 | tail -1
export CUDA_VISIBLE_DEVICES=1,2 CUDA_DEVICE_ORDER=PCI_BUS_ID TRUSS_LAYER_SPLIT=24 TRUSS_LAYER_SPLIT_DEVICE=1   # served 2-GPU split (planner 18:56); never 0, never 3

# ---- tokenize the E1.b lane outputs with the served tokenizer (no GPU, no server) ---------------------
# E1-fix: lane texts are the proxy's RAW <ts>-lane_k.txt files. quality.py copies them to
# $QD/$P/lane_k.txt and records the originals in $QD/$P/manifest.json; prefer the originals.
LANES=$(python3 - "$QD" <<'PY'
import json, os, sys
qd = sys.argv[1]
paths = []
for p in ("P1", "P2", "P3"):
    mf, srcs = os.path.join(qd, p, "manifest.json"), {}
    if os.path.exists(mf):
        for L in json.load(open(mf))["lanes"]:
            if os.path.exists(L["path"]) and os.path.getsize(L["path"]) > 0:
                srcs[int(L["k"])] = L["path"]
    for k in range(1, 9):
        s = srcs.get(k) or os.path.join(qd, p, f"lane_{k}.txt")
        if not (os.path.exists(s) and os.path.getsize(s) > 0):
            sys.exit(f"missing lane text for {p} lane {k}")
        paths.append(f"{p}:{k}:{s}")
print(" ".join(paths))
PY
) || { ring "W1 NEED E1-fix lane texts missing under $QD"; exit 1; }
timeout 120 python3 - "$TOK" "$LOGD/in" $LANES <<'PY'
import sys
from pathlib import Path
from tokenizers import Tokenizer
tk = Tokenizer.from_file(sys.argv[1])
for spec in sys.argv[3:]:
    p, k, src = spec.split(":", 2)
    ids = tk.encode(Path(src).read_text(), add_special_tokens=False).ids
    out = Path(sys.argv[2]) / f"{p}_lane_{k}.i32"
    out.write_bytes(b"".join(i.to_bytes(4, "little", signed=True) for i in ids))
    print(out.name, len(ids), src)
PY
[ -n "$(ls -A "$LOGD/in")" ] || { ring "W1 BLOCKED tokenization produced nothing"; exit 1; }

# engine env mirroring the live serve (realistic routing); single GPU, no layer split
export TRUSS_LIB=$REPO/build-dsv41/libtruss.so
export TRUSS_CPU_TRELLIS=1 TRUSS_CPU_DYNAMIC=1 TRUSS_PCIE_FRAC=0.2 TRUSS_HINT_K=3 TRUSS_CPU_THREADS=22 TRUSS_CPU_PIN=1
export TRUSS_ACT=fp16 TRUSS_KV_INT8=1 TRUSS_FETCH_PROMPT=96 TRUSS_SPLIT_ROWS=2048 TRUSS_EXPERT_GB=13
export TRUSS_BENCH_PLAIN=0
cd "$REPO"

# ---- pm2 stop (the only window allowed to) -----------------------------------------------------------
pm2 stop truss-x31-2gpu >>"$LOGD/pm2.log" 2>&1; STOPPED=1
sleep 5   # the server's ~33 GiB of anon goes back to the pool before the bench preflight reads MemAvailable
CAP_GB=$(cap_gib)
[ "$CAP_GB" -ge 56 ] || { ring "W1 NEED host RAM too tight for M1: cap would be ${CAP_GB}G (<56G) after the server stop; M1 not started"; exit 1; }
say "M1/M2 job-capped ceiling ${CAP_GB}G (MemAvailable $(awk '/MemAvailable/{printf "%.0f", $2/1048576}' /proc/meminfo) GiB now)"

# ---- M1: per-token per-layer top-10 expert ids over the 8-lane outputs + control ---------------------
LANE_LIST=$(ls "$LOGD"/in/P*_lane_*.i32 | sed "s|^|@|" | paste -sd, -)
TRUSS_ROUTE_TRACE=$LOGD/m1_lanes.trace \
timeout 600 ~/bin/job-capped ${CAP_GB}G nice -n 10 build-dsv41/tk-bench-spec "$MODEL" "$MTP" "$LANE_LIST" \
    256 7 "$USAGE" 65536 8192 data/draft_vocab_en.bin - 0.5 >"$LOGD/m1_lanes.log" 2>&1 || say "M1 lanes rc=$?"
CTRL_LIST=$(for i in 0 1 2 3 4 5 6 7; do printf '@%s,' "$CTRL/p$i.i32"; done | sed 's/,$//')
TRUSS_ROUTE_TRACE=$LOGD/m1_control.trace \
timeout 420 ~/bin/job-capped ${CAP_GB}G nice -n 10 build-dsv41/tk-bench-spec "$MODEL" "$MTP" "$CTRL_LIST" \
    256 7 "$USAGE" 65536 8192 data/draft_vocab_en.bin - 0.5 >"$LOGD/m1_control.log" 2>&1 || say "M1 control rc=$?"
ls -la "$LOGD"/m1_*.trace 2>/dev/null || say "a route trace is missing (see m1 logs)"
[ -s "$LOGD/m1_lanes.trace" ] || { ring "W1 BLOCKED m1_lanes.trace empty/missing"; exit 1; }

# ---- M2: real routing windows (R=8 rows/pass) + synthetic kernel sweep R=8..256 ----------------------
FIRST_LANE=@$(ls "$LOGD"/in/P1_lane_1.i32)
TRUSS_BENCH_PASSLOG=$LOGD/m2_r8_lane0.passlog \
timeout 180 ~/bin/job-capped ${CAP_GB}G nice -n 10 build-dsv41/tk-bench-spec "$MODEL" "$MTP" "$FIRST_LANE" \
    512 7 "$USAGE" 65536 8192 data/draft_vocab_en.bin - 0.5 >"$LOGD/m2_r8_lane0.log" 2>&1 || say "M2 R8 rc=$?"
for R in 8 16 64 128 256; do
    timeout 90 ~/bin/job-capped ${CAP_GB}G nice -n 10 build-dsv41/tk-bench-moe-trace "$R" 0 0 96 \
        >"$LOGD/m2_moetrace_R$R.log" 2>&1 || say "M2 moe-trace R=$R rc=$?"
done

# ---- restore: pm2 start, health, power cap 275 W ------------------------------------------------------
RANG=1   # normal path rings below; keep finish() from double-ringing
pm2 start truss-x31-2gpu >>"$LOGD/pm2.log" 2>&1; STOPPED=0
for i in $(seq 1 90); do
    curl -s -m 2 http://127.0.0.1:8113/health 2>/dev/null | grep -q '"status": *"ok"' && break
    sleep 2
done
curl -s -m 2 http://127.0.0.1:8113/health | grep -q '"status": *"ok"' || ring "W1 BLOCKED server not healthy 180s"
sudo -n nvidia-smi -i 1 -pl 275 | tail -1
sudo -n nvidia-smi -i 2 -pl 275 | tail -1
ring "W1 DONE m1_lanes+m1_control traces + m2 passlog(R8)+moetrace sweep(16-256 synthetic, spec rows<=9) logs $LOGD"
trap - EXIT

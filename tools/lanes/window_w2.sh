#!/usr/bin/env bash
# W2 GPU window (docs/LANES-EXECUTOR.md Stage W2, 11-12): real 8-lane parallel run on the 125B
# (user: "try 8 lane first"). THE EXECUTOR ONLY WRITES THIS; the planner launches it:
#     timeout 1800 bash tools/lanes/window_w2.sh        (the script self-wraps the timeout too)
# Never touches GPUs 0,3. The only pm2 action is the stop/start pair for truss-x31-2gpu; finish()
# re-runs the restore on every exit path so the live server never stays down.
#
# Inside: preflight (GPUs 1,2; job-capped 24G canary; every cap carries the G suffix, W1-debug rule)
#   -> pm2 stop truss-x31-2gpu -> 8-slot server on :8113 with the SERVED settings of
#   ~/ML_projects/flashnext/20261004_selfopt/scripts/selfopt_brain_2gpu.sh EXCEPT TRUSS_SLOTS=8 and
#   --n-ctx 65536 (8 x 8192 positions; REPORT-002 section 8 has the working command line) -> health
#   -> lane proxy on :8115 with --par 8 -> P1-P3 B (8 lanes x 3072 so prompt+plan+lane fit the 8K slot)
#   -> P1-P3 A for comparison (one request, max_tokens 6000) -> collect receipts, per-lane + aggregate
#   tok/s, the server's per-slot decode lines, nvidia-smi util/power every 2 s -> stop ours -> pm2
#   start + health + 275 W -> served proxy back -> doorbell W2 DONE. Logs/outputs: /tmp/lanes/w2/.
#
# DEVIATIONS from the brief (flagged in the doorbell line):
#  * The served proxy on :8115 (`lane_proxy.py --par 1`) must stop for the window's --par 8 instance.
#    The window kills exactly the PIDs found on :8115 before it starts, and finish() restarts
#    `python3 tools/lanes/lane_proxy.py --par 1` (the observed served command line) after health.
#  * quality.py runs with --no-chrome inside the window (30-min budget); the planner's W2-results pass
#    runs the E1-style checks (node --check, undef W refs, 3060 Chrome) over the saved files after.
#  * A side runs through a NEW quality.py flag --a-only: --max-tokens is the shared budget (A gets it in
#    one call, B splits per lane), so A at 6000 must NOT go through the B path (8 x 750). Artifacts:
#    B -> $LOGD/quality, A -> $LOGD/quality-a, proxy receipts -> $LOGD/proxy-out/receipts.txt.
#  * The server runs under `job-capped ${CAP_GB}G` (G suffix, recomputed after the pm2 stop, canary
#    first) as a CEILING only, same frame as W1's benches; REPORT-002 ran it uncapped.
#  * --chunk 8192 kept from the served settings (REPORT-002's :8114 repro used 4096; the brief says
#    served settings except TRUSS_SLOTS/--n-ctx, and 8192 <= 8192/slot). mmproj kept (served setting).

set -euo pipefail
REPO=/home/green-gpu/trellis-kernel
LOGD=/tmp/lanes/w2
DB=/tmp/lanes/doorbell
D=$HOME/ML_projects/flashnext
MODEL=$D/20261003_x31/data/flashnext-x31-00001-of-00002.gguf
MTP=$D/20260930_truss_tg/data/mtp_x3/flashnext-mtp-x3k3.gguf
TOK=/mnt/hdd/ml/flashnext/20261003_x31/data/x31_work/stage/tokenizer.json
MMPROJ=$D/20261022_vision/data/flashnext-mmproj-f16.gguf
SRV_NAME=lane8w2          # unique --name: pkill -f "$SRV_NAME" can NEVER match the pm2 server (flashnext-x31)
CAP_GB_MAX=84
cap_gib() {   # ceiling from the RAM free right now (job-capped refuses above MemAvailable - 12 GiB)
    local av=$(( $(awk '/MemAvailable/{print $2}' /proc/meminfo) / 1048576 ))
    local c=$(( av - 16 ))   # keep the guard margin (12 GiB) + room for a renter
    [ "$c" -gt "$CAP_GB_MAX" ] && c=$CAP_GB_MAX
    echo "$c"
}

mkdir -p "$LOGD"
exec 2>&1
say() { echo "[$(date +%H:%M:%S)] $*"; }
ring() { RANG=1; echo "$(date +%H:%M) $*" >> "$DB"; say "rang: $*"; }

# whole-window timeout (self re-exec once)
if [ -z "${W2_NO_SELF_TIMEOUT:-}" ]; then
    export W2_NO_SELF_TIMEOUT=1
    exec timeout --preserve-status 1800 bash "$0" "$@"
fi

RANG=0
STOPPED=0
OURS=0        # our 8-slot server is up
PROXY8=0      # our --par 8 proxy is up
GPUPID=""
finish() {
    local rc=$?
    [ -n "$GPUPID" ] && { kill "$GPUPID" 2>/dev/null || true; GPUPID=""; }
    if [ "$PROXY8" = 1 ]; then            # ours only: the pattern cannot match the served --par 1 line
        pkill -TERM -f "lane_proxy.py --port 8115" 2>/dev/null || true
        sleep 2
        PROXY8=0
    fi
    if [ "$OURS" = 1 ]; then              # ours only: --name lane8w2, never the pm2 server's cmdline
        pkill -TERM -f "$SRV_NAME" 2>/dev/null || true
        for _ in $(seq 1 30); do
            curl -s -m 2 http://127.0.0.1:8113/health >/dev/null 2>&1 || break
            sleep 1
        done
        OURS=0
    fi
    if [ "$STOPPED" = 1 ]; then
        pm2 start truss-x31-2gpu >>"$LOGD/pm2.log" 2>&1 || true
        for _ in $(seq 1 90); do
            curl -s -m 2 http://127.0.0.1:8113/health 2>/dev/null | grep -q '"status": *"ok"' && break
            sleep 2
        done
    fi
    sudo -n nvidia-smi -i 1 -pl 275 >/dev/null 2>&1 || true
    sudo -n nvidia-smi -i 2 -pl 275 >/dev/null 2>&1 || true
    if ! pgrep -f "lane_proxy.py" >/dev/null 2>&1; then   # served proxy back, as found (--par 1, default out dir)
        cd "$REPO" && nohup python3 tools/lanes/lane_proxy.py --par 1 >>"$LOGD/proxy-restore.log" 2>&1 &
    fi
    if [ "$RANG" = 0 ]; then
        RANG=1
        ring "W2 BLOCKED rc=$rc see $LOGD (window aborted; server restored)"
    fi
}
trap finish EXIT
trap 'exit 143' TERM INT

# ---- preflight: GPUs 1,2 only; job-capped canary with G; files; pm2 app present ----------------------
nvidia-smi -L | grep -q "GPU 1" && nvidia-smi -L | grep -q "GPU 2" || { ring "W2 BLOCKED nvidia-smi cannot see GPUs 1,2"; exit 1; }
test -x "$HOME/bin/job-capped" || { ring "W2 BLOCKED ~/bin/job-capped missing"; exit 1; }
~/bin/job-capped 24G /bin/true || { ring "W2 BLOCKED job-capped canary rc=$? (137=cap unit, 75=not enough RAM free, 1=launch it from a systemd user session - a bare shell has no bus)"; exit 1; }
say "job-capped canary ok (cap unit is G, not a bare byte count)"
test -f "$MODEL" && test -f "$MTP" && test -f "$TOK" && test -f "$MMPROJ" || { ring "W2 BLOCKED model/mtp/tokenizer/mmproj missing"; exit 1; }
test -f "$REPO/data/usage_strata_rank.f32" && test -f "$REPO/data/draft_vocab_en.bin" || { ring "W2 BLOCKED usage/draft-vocab missing"; exit 1; }
for P in P1 P2 P3; do test -s "$REPO/docs/lanes/prompts/$P.txt" || { ring "W2 BLOCKED prompt $P missing"; exit 1; }; done
test -f "$REPO/tools/lanes/quality.py" && test -f "$REPO/tools/lanes/lane_proxy.py" || { ring "W2 BLOCKED tools/lanes missing"; exit 1; }
pm2 list | grep -q "truss-x31-2gpu" || { ring "W2 BLOCKED pm2 app truss-x31-2gpu not listed"; exit 1; }
curl -s -m 3 http://127.0.0.1:8113/health | grep -q '"status": *"ok"' && say "live server healthy before the window" \
    || say "WARNING: :8113 not healthy before the window (proceeding; finish() still restores via pm2)"
sudo -n nvidia-smi -i 1 -pl 250 | tail -1
sudo -n nvidia-smi -pl 250 -i 2 | tail -1
cd "$REPO"

# ---- stop the served proxy on :8115 for the window (exact PIDs; finish() brings it back) --------------
OLD_PROXY_PIDS=$(pgrep -f "lane_proxy.py" || true)
if [ -n "$OLD_PROXY_PIDS" ]; then
    kill -TERM $OLD_PROXY_PIDS 2>/dev/null || true
    sleep 2
    say "stopped the served proxy (pids: $(echo $OLD_PROXY_PIDS | tr '\n' ' ')); finish() restarts --par 1"
fi

# ---- pm2 stop (the only window allowed to) + RAM ceiling for the 8-slot load --------------------------
pm2 stop truss-x31-2gpu >>"$LOGD/pm2.log" 2>&1; STOPPED=1
sleep 5   # the server's ~33 GiB of anon goes back to the pool before the cap is read from MemAvailable
CAP_GB=$(cap_gib)
[ "$CAP_GB" -ge 56 ] || { ring "W2 NEED host RAM too tight: cap would be ${CAP_GB}G (<56G) after the server stop; window aborted"; exit 1; }
say "8-slot server ceiling ${CAP_GB}G (MemAvailable $(awk '/MemAvailable/{printf "%.0f", $2/1048576}' /proc/meminfo) GiB now)"

# ---- gpu util/power every 2 s for the whole window -----------------------------------------------------
nvidia-smi --loop=2 -i 1,2 --format=csv,noheader \
    --query-gpu=timestamp,index,utilization.gpu,power.draw,memory.used >>"$LOGD/gpu.csv" &
GPUPID=$!

# ---- 8-slot server on :8113: served settings except TRUSS_SLOTS=8 --n-ctx 65536 -----------------------
export CUDA_VISIBLE_DEVICES=1,2 CUDA_DEVICE_ORDER=PCI_BUS_ID
export TRUSS_SLOTS=8 TRUSS_LAYER_SPLIT=24 TRUSS_LAYER_SPLIT_DEVICE=1
export TRUSS_LIB=$REPO/build-dsv41/libtruss.so
export TRUSS_CPU_TRELLIS=1 TRUSS_CPU_DYNAMIC=1 TRUSS_PCIE_FRAC=0.2 TRUSS_HINT_K=3 TRUSS_CPU_THREADS=22 TRUSS_CPU_PIN=1
export TRUSS_KV_LEND=1 TRUSS_ADMIT_IDLE=64
export TRUSS_ACT=fp16 TRUSS_KV_INT8=1 TRUSS_FETCH_PROMPT=96 TRUSS_SPLIT_ROWS=2048 TRUSS_LOAD_TIMES=1
export TRUSS_EXPERT_GB=13
~/bin/job-capped ${CAP_GB}G python3 -m server.app \
    --model "$MODEL" --tokenizer "$TOK" \
    --n-ctx 65536 --chunk 8192 \
    --mmproj "$MMPROJ" --mmproj-device 0 \
    --expert-usage data/usage_strata_rank.f32 \
    --mtp "$MTP" --drafts 7 --draft-vocab data/draft_vocab_en.bin --draft-min-p 0.5 \
    --host 127.0.0.1 --port 8113 --name "$SRV_NAME" \
    --log "$LOGD/server8-requests.log" >"$LOGD/server8.log" 2>&1 &
SRV_PID=$!
OURS=1
say "8-slot server starting (job-capped ${CAP_GB}G, pid $SRV_PID wrapper; warm page cache: dense ~3 s + expert store ~47 s)"
HEALTHY=0
for i in $(seq 1 150); do
    curl -s -m 2 http://127.0.0.1:8113/health 2>/dev/null | grep -q '"status": *"ok"' && { HEALTHY=1; break; }
    kill -0 "$SRV_PID" 2>/dev/null || { say "server process died early; see server8.log"; break; }
    sleep 2
done
[ "$HEALTHY" = 1 ] || { ring "W2 BLOCKED 8-slot server not healthy in 300 s (see $LOGD/server8.log); server restored"; exit 1; }
grep -m1 "sequence slots" "$LOGD/server8.log" || say "no 'sequence slots' line in server8.log"
say "8-slot server healthy on :8113"

# ---- lane proxy :8115 --par 8 ---------------------------------------------------------------------------
mkdir -p "$LOGD/proxy-out"
nohup python3 tools/lanes/lane_proxy.py --port 8115 --par 8 --out-dir "$LOGD/proxy-out" >"$LOGD/proxy8.log" 2>&1 &
PROXY8=1
for _ in $(seq 1 20); do
    curl -s -m 2 http://127.0.0.1:8115/v1/models 2>/dev/null | grep -q "paw125b-lanes" && break
    sleep 1
done
curl -s -m 3 http://127.0.0.1:8115/v1/models | grep -q "paw125b-lanes" || { ring "W2 BLOCKED proxy :8115 --par 8 did not come up (see $LOGD/proxy8.log)"; exit 1; }
say "proxy :8115 --par 8 up (out $LOGD/proxy-out)"

# ---- B: P1-P3 through the proxy, 8 lanes x 3072 (budget 24576: prompt+plan+lane fit 8K/slot) ----------
timeout 780 python3 tools/lanes/quality.py --prompts P1,P2,P3 --lanes 8 --max-tokens 24576 \
    --b-only --proxy-url http://127.0.0.1:8115/v1/chat/completions --proxy-dir "$LOGD/proxy-out" \
    --out-root "$LOGD/quality" --no-chrome --no-publish >"$LOGD/quality_b.log" 2>&1 \
    || say "B run rc=$? (partial results kept; see quality_b.log)"
NB=$(grep -c " lanes · " "$LOGD/proxy-out/receipts.txt" 2>/dev/null || true); NB=${NB:-0}
say "B receipts: $NB/3"
[ "$NB" -ge 1 ] || { ring "W2 BLOCKED no B receipts (proxy died? see $LOGD/proxy8.log, quality_b.log); restored"; exit 1; }

# ---- A: P1-P3 direct on :8113, one request, max_tokens 6000 (fits 8192/slot with the prompt) ----------
timeout 420 python3 tools/lanes/quality.py --prompts P1,P2,P3 --lanes 8 --max-tokens 6000 \
    --a-only --out-root "$LOGD/quality-a" --proxy-dir "$LOGD/proxy-out" \
    --no-chrome --no-publish >"$LOGD/quality_a.log" 2>&1 \
    || say "A run rc=$? (partial results kept; see quality_a.log)"

# ---- collect: per-slot decode lines + receipts summary --------------------------------------------------
grep -E "slot [0-9]+ (decode|prefill)" "$LOGD/server8.log" >"$LOGD/server8_slots.log" 2>/dev/null || true
say "per-slot decode lines: $(wc -l <"$LOGD/server8_slots.log") in server8_slots.log"
say "receipts:"
cat "$LOGD/proxy-out/receipts.txt" 2>/dev/null || true

# ---- restore: our server down, pm2 start, health, 275 W, served proxy back -----------------------------
RANG=1   # normal path rings below; keep finish() from double-ringing
pkill -TERM -f "lane_proxy.py --port 8115" 2>/dev/null || true; PROXY8=0
pkill -TERM -f "$SRV_NAME" 2>/dev/null || true; OURS=0
sleep 2
for _ in $(seq 1 30); do
    curl -s -m 2 http://127.0.0.1:8113/health >/dev/null 2>&1 || break
    sleep 1
done
kill "$GPUPID" 2>/dev/null || true; GPUPID=""
pm2 start truss-x31-2gpu >>"$LOGD/pm2.log" 2>&1; STOPPED=0
for i in $(seq 1 90); do
    curl -s -m 2 http://127.0.0.1:8113/health 2>/dev/null | grep -q '"status": *"ok"' && break
    sleep 2
done
curl -s -m 2 http://127.0.0.1:8113/health | grep -q '"status": *"ok"' || ring "W2 BLOCKED live server not healthy 180 s after restore"
sudo -n nvidia-smi -i 1 -pl 275 | tail -1
sudo -n nvidia-smi -i 2 -pl 275 | tail -1
if ! pgrep -f "lane_proxy.py" >/dev/null 2>&1; then
    nohup python3 tools/lanes/lane_proxy.py --par 1 >>"$LOGD/proxy-restore.log" 2>&1 &
    say "served proxy :8115 --par 1 restarted"
fi
ring "W2 DONE 8-slot :8113 + proxy par8: P1-P3 B 8x3072 + A 6000; receipts+per-slot decode lines+gpu.csv in $LOGD (chrome/undef-W checks are the planner's W2-results pass)"
trap - EXIT

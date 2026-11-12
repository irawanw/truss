#!/usr/bin/env bash
# W2-prof GPU window (docs/LANES-EXECUTOR.md Stage W2-prof 127-140 + Stage W2-fix 142-155): measure
# where the 8-lane time goes (user: no more assumptions). prof8 was lost in the 20:26 run - W2-fix
# reruns ONLY prof8. THE EXECUTOR ONLY WRITES THIS; the planner launches it:
#     W2_ONLY=prof8 timeout 1800 bash tools/lanes/window_w2.sh   (W2_ONLY=prof8: skip server 2/prof1)
# Never touches GPUs 0,3. The only pm2 action is the stop/start pair for truss-x31-2gpu; finish()
# re-runs the restore on every exit path so the live server never stays down.
#
# Flow: preflight (GPUs 1,2; job-capped 24G canary; `which nsys` -> BLOCKED if missing) -> stop the
# served :8115 proxy (exact PIDs) -> pm2 stop -> cap_gib >= 56 gate -> nvidia-smi util/power every 1 s
# -> SERVER 1 under `nsys profile --trace=cuda,nvtx,osrt --cuda-graph-trace=node --capture-range=none
# --duration=150 -o $LOGD/prof8` (the 8-slot served settings, unchanged) -> health -> proxy --par 8 ->
# load during the capture: P1 B only (8 x 3072) -> teardown ours -> SERVER 2 under nsys 60 s capture
# -o $LOGD/prof1 -> P1 A alone (1 request, 3000 tokens) as the C=1 reference -> teardown ours -> pm2
# start + health + 275 W + served --par 1 proxy back -> OFFLINE (after restore, CPU only): nsys stats
# per GPU (kern_sum, gpu_trace -> busy ms per wall second + host-side gaps, nvtx_sum, api_sum) +
# kernel categories + per-slot round gaps from the timestamped server log -> doorbell W2 DONE.
# Logs/outputs: /tmp/lanes/w2b/ (W2-fix(4): the 20:26 run stays untouched under /tmp/lanes/w2).
#
# W2-fix (20:40, prof8 lost): cause per planner - capture ended t=200 (20:30:08), nsys began writing,
# stop_ours' `pkill -TERM -f lane8w2` at 20:30:14 ALSO matches the nsys process (the target cmdline is
# inside its profile args) and killed it mid-write. Changes: (1) W2_ONLY=prof8 skips server 2/prof1;
# (2) wait_nsys_report before stop_ours after the B load (<=400 s for "Generated:" in server8.log, or
# non-empty rep with no `nsys profile.*lane8w2` writer); (3) prof8 capture --delay 60 --duration 90 so
# it ends ~60 s before the load does; (4) LOGD=/tmp/lanes/w2b. Also fixed: the offline analyzer looked
# for $LOGD/<rep>_kern_sum.csv but nsys writes <stem>_cuda_gpu_kern_sum.csv - the 20:26 run therefore
# never produced the cats/busy/gap csvs; cpath() now resolves the real names.
#
# DEVIATIONS from the brief (flagged in the doorbell line):
#  * nsys is not on PATH; the script uses /usr/local/cuda/bin/nsys (2024.4.2) and rings BLOCKED only
#    if neither `which nsys` nor that path exists.
#  * `--delay` on both captures (+ `-f true` for re-run safety). Verified 20:18 on this box:
#    --duration ends collection at t=duration from PROCESS start and nsys then DETACHES (target keeps
#    running) - a warm load takes ~50-60 s, so without delay most of the window is model load.
#    prof8 captures t60..150 (B starts ~t62, ends ~t210: the load outlives the capture on purpose,
#    W2-fix(3) - decode is in full swing inside; stats normalize over what was captured);
#    prof1 captures t50..110 (health ~t55, A 3000 tok ~t57..85, fully inside).
#  * C=1 reference = the second 60 s capture prof1 (the brief's offered alternative): A after B does
#    not fit prof8's window.
#  * Lock-wait measurement: the engine has NO NVTX kRound/kPick ranges - the same pipeline_slots.cu
#    record sites write the TRUSS_ROUND_TRACE binary trace (round_trace.h: kRound/kPick/kLockLast...).
#    Both servers run with TRUSS_ROUND_TRACE=$LOGD/round{8,1}.rt and the offline pass runs
#    scripts/u_trace_report.py (20261014_multistream) with --sites --visible 1,2 on each. If a file
#    comes back empty (the dump needs the engine teardown to run), the fallback stands: the server log
#    is line-timestamped (%H:%M:%S.%3N) and slot_gaps_{C8,C1}.csv give rounds + longest gap per slot
#    straight from the decode lines.
#  * tok/s measured inside an nsys capture (osrt+cuda+graph-node tracing intercepts every launch) is a
#    LOWER BOUND; the receipts are measured values but the results write-up must label them so.
#  * stats export on an 8-slot 150 s capture (millions of kernel records) can take minutes; it runs
#    AFTER restore, so a self-timeout mid-stats still leaves the server healthy and the .nsys-rep
#    files on disk for the W2-results pass to re-run stats from.
#  * Carried from W2: served proxy stopped for the window (finish() restarts --par 1); --no-chrome;
#    A side via quality.py --a-only; server under job-capped ${CAP_GB}G as a ceiling; chunk 8192 and
#    mmproj kept (served settings per brief).

set -euo pipefail
REPO=/home/green-gpu/trellis-kernel
LOGD=/tmp/lanes/w2b          # W2-fix(4): new dir - do not overwrite the 20:26 run (/tmp/lanes/w2 keeps prof1 + logs)
DB=/tmp/lanes/doorbell
D=$HOME/ML_projects/flashnext
MODEL=$D/20261003_x31/data/flashnext-x31-00001-of-00002.gguf
MTP=$D/20260930_truss_tg/data/mtp_x3/flashnext-mtp-x3k3.gguf
TOK=/mnt/hdd/ml/flashnext/20261003_x31/data/x31_work/stage/tokenizer.json
MMPROJ=$D/20261022_vision/data/flashnext-mmproj-f16.gguf
UTR=$D/20261014_multistream/scripts/u_trace_report.py
SRV_NAME=lane8w2          # unique --name: pkill -f "$SRV_NAME" can NEVER match the pm2 server (flashnext-x31)
W2_ONLY="${W2_ONLY:-}"     # W2-fix(1): W2_ONLY=prof8 -> server 1 + prof8 capture only (prof1 exists from the 20:26 run in /tmp/lanes/w2)
ONLY_PROF8=0
if [ "$W2_ONLY" = "prof8" ]; then ONLY_PROF8=1; fi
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
OURS=0        # one of our nsys-wrapped 8-slot servers is up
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
    if [ "$OURS" = 1 ]; then              # ours only: --name lane8w2 (also in the nsys wrapper's cmdline)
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

# ---- preflight: GPUs 1,2; job-capped canary with G; nsys; files; pm2 app present -----------------------
nvidia-smi -L | grep -q "GPU 1" && nvidia-smi -L | grep -q "GPU 2" || { ring "W2 BLOCKED nvidia-smi cannot see GPUs 1,2"; exit 1; }
test -x "$HOME/bin/job-capped" || { ring "W2 BLOCKED ~/bin/job-capped missing"; exit 1; }
~/bin/job-capped 24G /bin/true || { ring "W2 BLOCKED job-capped canary rc=$? (137=cap unit, 75=not enough RAM free, 1=launch it from a systemd user session - a bare shell has no bus)"; exit 1; }
say "job-capped canary ok (cap unit is G, not a bare byte count)"
NSYS=$(command -v nsys || true)
[ -n "$NSYS" ] || NSYS=/usr/local/cuda/bin/nsys
test -x "$NSYS" || { ring "W2 BLOCKED nsys not found (which nsys empty and $NSYS missing)"; exit 1; }
say "nsys: $NSYS ($("$NSYS" --version | head -1))"
test -f "$MODEL" && test -f "$MTP" && test -f "$TOK" && test -f "$MMPROJ" || { ring "W2 BLOCKED model/mtp/tokenizer/mmproj missing"; exit 1; }
test -f "$REPO/data/usage_strata_rank.f32" && test -f "$REPO/data/draft_vocab_en.bin" || { ring "W2 BLOCKED usage/draft-vocab missing"; exit 1; }
test -s "$REPO/docs/lanes/prompts/P1.txt" || { ring "W2 BLOCKED prompt P1 missing"; exit 1; }
test -f "$REPO/tools/lanes/quality.py" && test -f "$REPO/tools/lanes/lane_proxy.py" || { ring "W2 BLOCKED tools/lanes missing"; exit 1; }
test -f "$UTR" && say "u_trace_report: $UTR" || say "WARNING: $UTR missing - round traces kept raw for the results pass"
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

# ---- gpu util/power every 1 s for the whole window -----------------------------------------------------
nvidia-smi --loop=1 -i 1,2 --format=csv,noheader \
    --query-gpu=timestamp,index,utilization.gpu,power.draw,memory.used >>"$LOGD/gpu.csv" &
GPUPID=$!

# ---- the 8-slot server, wrapped in nsys (served settings except TRUSS_SLOTS=8 --n-ctx 65536) ----------
export CUDA_VISIBLE_DEVICES=1,2 CUDA_DEVICE_ORDER=PCI_BUS_ID
export TRUSS_SLOTS=8 TRUSS_LAYER_SPLIT=24 TRUSS_LAYER_SPLIT_DEVICE=1
export TRUSS_LIB=$REPO/build-dsv41/libtruss.so
export TRUSS_CPU_TRELLIS=1 TRUSS_CPU_DYNAMIC=1 TRUSS_PCIE_FRAC=0.2 TRUSS_HINT_K=3 TRUSS_CPU_THREADS=22 TRUSS_CPU_PIN=1
export TRUSS_KV_LEND=1 TRUSS_ADMIT_IDLE=64
export TRUSS_ACT=fp16 TRUSS_KV_INT8=1 TRUSS_FETCH_PROMPT=96 TRUSS_SPLIT_ROWS=2048 TRUSS_LOAD_TIMES=1
export TRUSS_EXPERT_GB=13

start_server() {   # $1=round-trace file $2=stdout/stderr log $3=nsys output stem $4=capture delay s $5=duration s
    TRUSS_ROUND_TRACE="$1" ~/bin/job-capped ${CAP_GB}G "$NSYS" profile \
        --trace=cuda,nvtx,osrt --cuda-graph-trace=node --capture-range=none \
        --delay="$4" --duration="$5" -f true -o "$3" \
        python3 -u -m server.app \
            --model "$MODEL" --tokenizer "$TOK" \
            --n-ctx 65536 --chunk 8192 \
            --mmproj "$MMPROJ" --mmproj-device 0 \
            --expert-usage data/usage_strata_rank.f32 \
            --mtp "$MTP" --drafts 7 --draft-vocab data/draft_vocab_en.bin --draft-min-p 0.5 \
            --host 127.0.0.1 --port 8113 --name "$SRV_NAME" \
            --log "$1.requests.log" 2>&1 \
      | while IFS= read -r l; do printf '%s %s\n' "$(date +%H:%M:%S.%3N)" "$l"; done > "$2" &
    SRV_PID=$!
    OURS=1
}
wait_health() {   # $1=log
    local i
    for i in $(seq 1 150); do
        curl -s -m 2 http://127.0.0.1:8113/health 2>/dev/null | grep -q '"status": *"ok"' && return 0
        kill -0 "$SRV_PID" 2>/dev/null || { say "server pipeline died early; see $1"; return 1; }
        sleep 2
    done
    return 1
}
stop_ours() {     # TERM reaches python (uvicorn shuts down cleanly -> engine teardown flushes the round trace)
    pkill -TERM -f "$SRV_NAME" 2>/dev/null || true
    for _ in $(seq 1 30); do
        curl -s -m 2 http://127.0.0.1:8113/health >/dev/null 2>&1 || break
        sleep 1
    done
    OURS=0
}
wait_rep() {      # nsys finalizes the .nsys-rep on target exit (or at --duration); give it room
    for _ in $(seq 1 60); do
        [ -s "$1" ] && ! pgrep -x nsys >/dev/null 2>&1 && return 0
        sleep 2
    done
    [ -s "$1" ]
}
wait_nsys_report() {   # W2-fix(2): $1=server log, $2=expected .nsys-rep. nsys writes the rep AFTER the
    # capture ends and DETACHES; pkill -f "$SRV_NAME" also matches the nsys process (the server cmdline
    # is inside its profile args), so stopping before the write finishes kills it mid-write (20:26 run:
    # capture ended 20:30:08, stop_ours 20:30:14 -> prof8 rep lost, only a 2.2 MB .qdstrm). Wait up to
    # 400 s for nsys to print "Generated:" into the server log (stdout flows through the timestamp pipe)
    # or for the rep to be non-empty with no nsys writer left; only then may stop_ours run.
    local deadline=$(( $(date +%s) + 400 ))
    while [ "$(date +%s)" -lt "$deadline" ]; do
        if grep -q 'Generated:' "$1" 2>/dev/null; then say "nsys report finished (Generated: in $1)"; return 0; fi
        if [ -s "$2" ] && ! pgrep -f "nsys profile.*$SRV_NAME" >/dev/null 2>&1; then
            say "nsys writer gone and $2 non-empty"; return 0
        fi
        sleep 2
    done
    return 1
}

start_server "$LOGD/round8.rt" "$LOGD/server8.log" "$LOGD/prof8" 60 90   # W2-fix(3): capture t60..150s ends BEFORE the B load ends (~t210), so nsys is done writing long before any stop
say "server 1 (prof8 capture t60..150s) starting (job-capped ${CAP_GB}G, pid $SRV_PID pipeline; warm load ~50 s)"
wait_health "$LOGD/server8.log" || { ring "W2 BLOCKED server 1 not healthy in 300 s (see $LOGD/server8.log); server restored"; exit 1; }
grep -m1 "sequence slots" "$LOGD/server8.log" || say "no 'sequence slots' line in server8.log"
say "server 1 healthy on :8113 (8 slots)"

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

# ---- load during the capture: P1 B only, 8 lanes x 3072 --------------------------------------------------
timeout 400 python3 tools/lanes/quality.py --prompts P1 --lanes 8 --max-tokens 24576 \
    --b-only --proxy-url http://127.0.0.1:8115/v1/chat/completions --proxy-dir "$LOGD/proxy-out" \
    --out-root "$LOGD/quality" --no-chrome --no-publish >"$LOGD/quality_b.log" 2>&1 \
    || say "B run rc=$? (partial results kept; see quality_b.log)"
NB=$(grep -c " lanes · " "$LOGD/proxy-out/receipts.txt" 2>/dev/null || true); NB=${NB:-0}
say "B receipts: $NB/1"
[ "$NB" -ge 1 ] || { ring "W2 BLOCKED no B receipts (proxy died? see $LOGD/proxy8.log, quality_b.log); restored"; exit 1; }

# ---- teardown ours, then server 2 for the C=1 reference ---------------------------------------------------
pkill -TERM -f "lane_proxy.py --port 8115" 2>/dev/null || true; sleep 2; PROXY8=0
P8REP=incomplete
if wait_nsys_report "$LOGD/server8.log" "$LOGD/prof8.nsys-rep"; then
    P8REP=written
else
    say "WARNING: no 'Generated:' in server8.log within 400 s - stopping anyway; prof8.nsys-rep may be lost/incomplete (W2-fix(2) wait timed out)"
fi
stop_ours
wait_rep "$LOGD/prof8.nsys-rep" && say "prof8.nsys-rep on disk" || say "WARNING: prof8.nsys-rep missing/empty"
grep -E "slot [0-9]+ (decode|prefill)" "$LOGD/server8.log" >"$LOGD/server8_slots.log" 2>/dev/null || true
say "C=8 per-slot decode lines: $(wc -l <"$LOGD/server8_slots.log") in server8_slots.log"

if [ "$ONLY_PROF8" = 0 ]; then
start_server "$LOGD/round1.rt" "$LOGD/server1.log" "$LOGD/prof1" 50 60
say "server 2 (prof1 capture t50..110s) starting"
wait_health "$LOGD/server1.log" || { ring "W2 BLOCKED server 2 not healthy in 300 s (see $LOGD/server1.log); server restored"; exit 1; }
say "server 2 healthy; C=1 reference (one request, 3000 tokens) inside the capture"

# ---- C=1 reference: P1 A alone, 3000 tokens ----------------------------------------------------------------
timeout 240 python3 tools/lanes/quality.py --prompts P1 --lanes 8 --max-tokens 3000 \
    --a-only --out-root "$LOGD/quality-a" --proxy-dir "$LOGD/proxy-out" \
    --no-chrome --no-publish >"$LOGD/quality_a.log" 2>&1 \
    || say "A run rc=$? (partial results kept; see quality_a.log)"
fi

# ---- restore: ours down, pm2 start, health, 275 W, served proxy back ------------------------------------
RANG=1   # normal path rings below; keep finish() from double-ringing
stop_ours
if [ "$ONLY_PROF8" = 0 ]; then
    wait_rep "$LOGD/prof1.nsys-rep" && say "prof1.nsys-rep written" || say "WARNING: prof1.nsys-rep missing/empty"
    grep -E "slot [0-9]+ (decode|prefill)" "$LOGD/server1.log" >"$LOGD/server1_slots.log" 2>/dev/null || true
fi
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

# ---- offline, AFTER restore (CPU only): nsys stats per GPU + round traces + slot gaps ---------------------
for R in prof8 prof1; do
    REP="$LOGD/$R.nsys-rep"
    [ -s "$REP" ] || { say "no $REP - skipping its stats"; continue; }
    "$NSYS" stats --force-export=true -r cuda_gpu_kern_sum --format csv -o "$LOGD/${R}_kern_sum" "$REP" >/dev/null 2>&1 || say "stats kern_sum $R rc=$?"
    "$NSYS" stats -r cuda_gpu_trace --format csv -o "$LOGD/${R}_gpu_trace" "$REP" >/dev/null 2>&1 || say "stats gpu_trace $R rc=$?"
    "$NSYS" stats -r nvtx_sum --format csv -o "$LOGD/${R}_nvtx_sum" "$REP" >/dev/null 2>&1 || true
    "$NSYS" stats -r cuda_api_sum --format csv -o "$LOGD/${R}_api_sum" "$REP" >/dev/null 2>&1 || true
    say "$R stats exported (kern_sum/gpu_trace/nvtx_sum/api_sum)"
done
for RT in round8 round1; do
    [ -s "$LOGD/$RT.rt" ] || { say "$RT.rt empty/missing (engine teardown may not have run; log-timestamp fallback stands)"; continue; }
    if [ -f "$UTR" ]; then
        python3 "$UTR" --sites --visible 1,2 "$LOGD/$RT.rt" > "$LOGD/${RT}_report.txt" 2>&1 \
            && say "$RT report: $(wc -l <"$LOGD/${RT}_report.txt") lines" || say "$RT report rc=$? (raw file kept)"
    fi
done
LOGD="$LOGD" python3 - <<'PY' || say "offline analyzer rc=$?"
import csv, datetime, os, re
LOGD = os.environ["LOGD"]
def col(fields, *keys):
    for f in fields or ():
        fl = f.lower().replace(" ", "").strip("()")
        if all(k in fl for k in keys):
            return f
def cpath(rep, stem):
    # nsys appends the report name to -o: prof1_kern_sum -> prof1_kern_sum_cuda_gpu_kern_sum.csv
    for suffix in ("", "_cuda_gpu_trace", "_cuda_gpu_kern_sum"):
        p = f"{LOGD}/{rep}_{stem}{suffix}.csv"
        if os.path.exists(p):
            return p
    return f"{LOGD}/{rep}_{stem}.csv"
for rep in ("prof8", "prof1"):
    p = cpath(rep, "gpu_trace")
    if os.path.exists(p):
        per = {}
        with open(p, newline="") as f:
            rd = csv.DictReader(f)
            cs, cd = col(rd.fieldnames, "start"), col(rd.fieldnames, "duration")
            cv = col(rd.fieldnames, "dev", "id") or col(rd.fieldnames, "ctx", "id")
            if not (cs and cd and cv):
                print(f"{rep}: gpu_trace columns not found: {rd.fieldnames}"); continue
            for row in rd:
                try: s, d = int(row[cs]), int(row[cd])
                except (TypeError, ValueError): continue
                per.setdefault(row[cv] or "0", []).append((s, s + d))
        for dev, ivs in sorted(per.items()):
            if not ivs: continue
            ivs.sort(); merged = []
            for a, b in ivs:
                if merged and a <= merged[-1][1]: merged[-1][1] = max(merged[-1][1], b)
                else: merged.append([a, b])
            t0 = merged[0][0]
            span = (merged[-1][1] - t0) / 1e9
            busy = sum(b - a for a, b in merged)
            gaps = [(merged[i][1], merged[i + 1][0] - merged[i][1]) for i in range(len(merged) - 1)]
            big = sorted(gaps, key=lambda x: -x[1])[:8]
            print(f"{rep} gpu{dev}: wall {span:.1f}s busy {busy/1e6:.0f}ms = {100*busy/(span*1e9):.1f}% "
                  f"(union over streams); top gaps ms: " + ", ".join(f"{g/1e6:.1f}@+{(e-t0)/1e9:.1f}s" for e, g in big))
            with open(f"{LOGD}/{rep}_busy_gap_dev{dev}.csv", "w", newline="") as o:
                w = csv.writer(o); w.writerow(["sec", "busy_ms", "gap_ms_ending_in_sec"])
                for s0 in range(int(span) + 1):
                    lo, hi = t0 + s0 * 10**9, t0 + (s0 + 1) * 10**9
                    bb = sum(min(hi, b) - max(lo, a) for a, b in merged if max(lo, a) < min(hi, b))
                    gg = sum(g for e, g in gaps if lo <= e < hi)
                    w.writerow([s0, round(bb / 1e6, 1), round(gg / 1e6, 1)])
            with open(f"{LOGD}/{rep}_gaps_dev{dev}.csv", "w", newline="") as o:
                w = csv.writer(o); w.writerow(["gap_end_ns_rel", "gap_ms"])
                for e, g in sorted(gaps): w.writerow([e - t0, round(g / 1e6, 3)])
    pk = cpath(rep, "kern_sum")
    if os.path.exists(pk):
        cats = [("expert_window", r"moe|window|expert|gather|scatter|dispatch|routing"),
                ("dense_gemv", r"gemv|gemm|nvjet|cutlass|matmul|sgemm|w8a16|w4a16"),
                ("attn_gdn", r"gdn|attn|attention|chunk|scan|conv|rope"),
                ("draft_mtp", r"mtp|draft|eagle"),
                ("head_sample", r"head|logit|pick|argmax|sample|softmax|topk|renorm|penalt")]
        tot = {}
        with open(pk, newline="") as f:
            rd = csv.DictReader(f)
            ct, cn = col(rd.fieldnames, "total"), col(rd.fieldnames, "name")
            for row in rd:
                try: t = int(row[ct])
                except (TypeError, ValueError): continue
                nm = row[cn] or ""
                for c, rx in cats:
                    if re.search(rx, nm, re.I): tot[c] = tot.get(c, 0) + t; break
                else: tot["other"] = tot.get("other", 0) + t
        s = sum(tot.values()) or 1
        with open(f"{LOGD}/{rep}_cats.csv", "w", newline="") as o:
            w = csv.writer(o); w.writerow(["category", "ms", "share_pct"])
            for c, t in sorted(tot.items(), key=lambda x: -x[1]):
                w.writerow([c, round(t / 1e6, 1), round(100 * t / s, 1)])
        print(f"{rep} kernel cats (ms):", {c: round(t / 1e6, 1) for c, t in sorted(tot.items(), key=lambda x: -x[1])})
for tag, log in (("C8", f"{LOGD}/server8.log"), ("C1", f"{LOGD}/server1.log")):
    if not os.path.exists(log): continue
    last, rows = {}, []
    for line in open(log, errors="replace"):
        m = re.match(r"(\d\d:\d\d:\d\d\.\d+) .*slot (\d+) (decode|prefill)", line)
        if not m: continue
        t = datetime.datetime.strptime("2026-01-01 " + m.group(1), "%Y-%m-%d %H:%M:%S.%f").timestamp()
        s = m.group(2)
        if s in last: rows.append((s, round(t - last[s], 4)))
        last[s] = t
    with open(f"{LOGD}/slot_gaps_{tag}.csv", "w", newline="") as o:
        w = csv.writer(o); w.writerow(["slot", "gap_s"]); w.writerows(rows)
    if rows:
        by = {}
        for s, g in rows: by.setdefault(s, []).append(g)
        med = lambda v: sorted(v)[len(v) // 2]
        print(f"{tag} slot rounds: " + ", ".join(
            f"s{s}:n={len(v)},med={med(v)*1000:.0f}ms,max={max(v)*1000:.0f}ms"
            for s, v in sorted(by.items(), key=lambda x: int(x[0]))))
PY

say "receipts:"; cat "$LOGD/proxy-out/receipts.txt" 2>/dev/null || true
RUN="prof8(8x3072 par8, rep $P8REP)"
if [ "$ONLY_PROF8" = 0 ]; then RUN="$RUN + prof1(A 3000)"; else RUN="$RUN; prof1 reused from /tmp/lanes/w2"; fi
ring "W2 DONE $RUN, per-GPU busy/gap/cats csvs, round traces+reports, slot decode lines+gaps, gpu.csv in $LOGD (nsys tok/s = lower bound; W2-results.md = planner relaunch)"
trap - EXIT

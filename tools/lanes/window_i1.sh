#!/usr/bin/env bash
# I1 GPU window (docs/LANES-EXECUTOR.md Stage I1, lines 157-181): served-config sweep at 8 slots,
# real speed, NO nsys. THE EXECUTOR ONLY WRITES THIS; the planner launches it:
#     timeout 1800 bash tools/lanes/window_i1.sh
# Never touches GPUs 0,3. The only pm2 action is the stop/start pair for truss-x31-2gpu; finish()
# re-runs the restore on every exit path so the live server never stays down.
#
# Stage I1b (docs/LANES-EXECUTOR.md lines 183-189): rerun the 4 arms that never started. In the first
# run a1,a2,a4,a5 were NOT setting failures - job-capped REFUSED them ("cap 84 GiB does not fit in
# 59.8 GiB", exit 75) because the previous arm's server RAM was not back in the pool yet. Changes:
#  * wait_ram: before EVERY start_server, poll 2 s (timeout 180 s) until MemAvailable - 12 GiB >= 84 GiB
#    (12 GiB = job-capped's guard margin), then recompute CAP_GB=$(cap_gib) for that arm; if the cap is
#    still < 56 after the wait, that arm is SKIP_RAM (not FAIL_LOAD).
#  * ARMS=a1,a2,a4,a5 (env; default all six) picks the arms to run, always in canonical a0..a5 order.
#    LOGD (env) is the raw dir; it defaults to /tmp/lanes/i1b when ARMS is set so a rerun never
#    overwrites the first run. BASE (env I1_BASE, default /tmp/lanes/i1) = first run's dir: rows for
#    arms not run in this window are kept in the table from there (brief: keep a0/a3 rows).
#  * Status words: FAIL_LOAD only when the server process itself exits; FAIL_HEALTH when it stays up
#    but never answers /health within 300 s; SKIP_RAM for a job-capped refusal or cap < 56 after wait.
# Launch the I1b rerun with:
#     ARMS=a1,a2,a4,a5 LOGD=/tmp/lanes/i1b timeout 1800 bash tools/lanes/window_i1.sh
#
# Why: w2b/prof8.sqlite (C=8) - GPUs wait on the host cold-expert path ~half the time
# (wait_plan_kernel 36%/41% of wall), GPU 2's x8 link 78% busy; per-slot 21-27 tok/s, longest round
# gap 777-784 ms. I1 sweeps the served knobs that steer that path and measures real tok/s.
#
# Flow: preflight (GPUs 1,2; job-capped 24G canary; files; pm2 app; no stale lanei1srv) -> pm2 stop
# -> per arm in ARMS, canonical order a0..a5 (I1b: wait_ram (2 s poll, 180 s timeout) -> CAP_GB=cap_gib,
#   SKIP_RAM if < 56 -> ONE server load per arm):
#   start 8-slot server (served env of selfopt_brain_2gpu.sh + TRUSS_SLOTS=8, per-arm overrides)
#   under job-capped ${CAP_GB}G -> health -> save load-log lines (expert store ring / sequence slots)
#   -> C=1: one request, 1500 tok, temp 0 -> `nvidia-smi dmon -i 1,2 -s ut -d 1` up -> C=8: 8 plain
#   requests (4 code + 4 prose) sent at once straight to :8113 (no proxy), max_tokens 2048, temp 0
#   -> dmon down -> serve-lines extracted -> stop ours.
# Then restore (pm2 start + health + 275 W) and OFFLINE (CPU only): parse c1/c8 json + serve lines +
# dmon per arm -> $LOGD/summary.csv, docs/lanes/I1-results.md (measured only), TRACKER row
# (next free number), docs/lanes/LOG.md line -> doorbell I1 DONE.
#
# Arms (all TRUSS_SLOTS=8; served env otherwise; layers [0,N) live on GPU 2 = the x8 link):
#   a0 base          --n-ctx 196608  (same total ctx as served; 8 x 24576)
#   a1 split 20      TRUSS_LAYER_SPLIT=20
#   a2 split 28      TRUSS_LAYER_SPLIT=28
#   a3 pcie 0.1      TRUSS_PCIE_FRAC=0.1
#   a4 pcie 0.4      TRUSS_PCIE_FRAC=0.4
#   a5 big ctx       --n-ctx 262144  (load log lines + a0-style load; if it fails to LOAD: ring NEED,
#                                     do NOT retry, keep a0-a4 results)
#
# DEVIATIONS from the brief (flagged in the doorbell line):
#  * `nvidia-smi dmon -s ut` on this driver prints sm/mem/enc/dec + pwr/gtemp/mtemp - there is NO
#    "rx MB/s" column (rx is NVLink/NIC-only, -s n, not present on these GPUs). The raw dmon output
#    is kept per arm as the brief commands; the results table fills rx only if the driver emits it.
#  * Served :8115 lane proxy is NOT touched (I1 loads go straight to :8113, no proxy in the loop);
#    it just 502s upstream while the window runs. W2 stopped it because W2 ran the proxy itself.
#  * Load failure per arm: a0 fails -> abort window (base config is the reference); a1-a4 fail ->
#    record FAIL_LOAD (server process itself exited) / FAIL_HEALTH (up but not healthy in 300 s) /
#    SKIP_RAM (job-capped refused, or cap < 56 after the 180 s wait - I1b), continue; a5 fails to
#    load -> NEED + stop, no retry (brief); a5 SKIP_RAM is a row, not NEED (RAM timing, not the ctx).
#  * Budget guard: an arm starts only if >= 300 s remain of the 1800 s window; the rest are marked
#    SKIPPED in the table (protects the restore path).
#  * XDG_RUNTIME_DIR / DBUS_SESSION_BUS_ADDRESS are exported if unset (W1-debug: job-capped uses
#    systemd-run --user and dies without them in a bare shell).
#  * Requests are plain non-stream /v1/chat/completions (no ignore_eos); finish_reason + usage
#    recorded per request; truncation shows as finish_reason=length and is reported, not hidden.
#  * The window itself writes I1-results.md + TRACKER + LOG at the end (measured values only),
#    since the planner launches it and no executor is live at that hour.

set -euo pipefail
REPO=/home/green-gpu/trellis-kernel
# I1b: ARMS (env) selects which arms to run (default all six). LOGD (env) defaults to /tmp/lanes/i1
# for a full run and to /tmp/lanes/i1b when ARMS is set, so a rerun never overwrites the first run.
# BASE = the first run's raw dir; rows for arms not run in this window are kept from there.
ARMS_ENV=${ARMS:-}
if [ -n "$ARMS_ENV" ]; then LOGD=${LOGD:-/tmp/lanes/i1b}; else LOGD=${LOGD:-/tmp/lanes/i1}; fi
BASE=${I1_BASE:-/tmp/lanes/i1}
DB=/tmp/lanes/doorbell
D=$HOME/ML_projects/flashnext
MODEL=$D/20261003_x31/data/flashnext-x31-00001-of-00002.gguf
MTP=$D/20260930_truss_tg/data/mtp_x3/flashnext-mtp-x3k3.gguf
TOK=/mnt/hdd/ml/flashnext/20261003_x31/data/x31_work/stage/tokenizer.json
MMPROJ=$D/20261022_vision/data/flashnext-mmproj-f16.gguf
SRV=lanei1srv            # --name lanei1srv-<arm>: pkill -f "$SRV" can NEVER match the pm2 server (flashnext-x31)
CAP_GB_MAX=84

mkdir -p "$LOGD"          # also creates /tmp/lanes for the doorbell
exec 2>&1
say() { echo "[$(date +%H:%M:%S)] $*"; }
ring() { RANG=1; mkdir -p "$(dirname "$DB")" 2>/dev/null || true; echo "$(date +%H:%M) $*" >> "$DB"; say "rang: $*"; }

cap_gib() {   # ceiling from the RAM free right now (job-capped refuses above MemAvailable - 12 GiB)
    local av=$(( $(awk '/MemAvailable/{print $2}' /proc/meminfo) / 1048576 ))
    local c=$(( av - 16 ))   # keep the guard margin (12 GiB) + room for a renter
    [ "$c" -gt "$CAP_GB_MAX" ] && c=$CAP_GB_MAX
    echo "$c"
}

# ---- I1b: arm selection + the RAM wait -------------------------------------------------------------------
ALL_ARMS=(a0 a1 a2 a3 a4 a5)      # canonical run + table order (brief)
RUN_ARMS=("${ALL_ARMS[@]}")       # ARMS=a1,a2,a4,a5 reruns only the selected arms
if [ -n "$ARMS_ENV" ]; then
    IFS=',' read -r -a RUN_ARMS <<< "$ARMS_ENV"
    for a in "${RUN_ARMS[@]}"; do
        printf '%s\n' "${ALL_ARMS[@]}" | grep -qx "$a" || { ring "I1 BLOCKED ARMS=$ARMS_ENV has unknown arm '$a'"; exit 1; }
    done
fi
say "arms this run: ${RUN_ARMS[*]} (LOGD=$LOGD; rows of arms not run kept from BASE=$BASE)"

wait_ram() {   # I1b: job-capped's preflight REFUSES (exit 75, "cap X GiB does not fit in Y GiB") when the
    # PREVIOUS arm's server RAM is not back in the pool: its room = MemAvailable - 12 GiB guard margin.
    # Poll 2 s up to 180 s until MemAvailable - 12 GiB >= 84 GiB. rc 1 = timed out; the caller still
    # recomputes cap_gib and SKIP_RAMs the arm only if that cap would be < 56.
    local t0 av now
    t0=$(date +%s)
    while :; do
        av=$(( $(awk '/MemAvailable/{print $2}' /proc/meminfo) / 1048576 ))
        [ $(( av - 12 )) -ge 84 ] && { say "RAM ready: MemAvailable ${av} GiB (room $(( av - 12 )) GiB) after $(( $(date +%s) - t0 )) s"; return 0; }
        now=$(date +%s)
        [ $(( now - t0 )) -ge 180 ] && { say "RAM wait timed out (180 s): MemAvailable ${av} GiB, room $(( av - 12 )) GiB < 84"; return 1; }
        sleep 2
    done
}

# whole-window timeout (self re-exec once)
if [ -z "${I1_NO_SELF_TIMEOUT:-}" ]; then
    export I1_NO_SELF_TIMEOUT=1
    exec timeout --preserve-status 1800 bash "$0" "$@"
fi
DEADLINE=$(( $(date +%s) + 1700 ))   # leave ~100 s of slack under the 1800 s timeout for restore
remain() { echo $(( DEADLINE - $(date +%s) )); }

RANG=0
STOPPED=0
OURS=0        # one of our 8-slot servers is up
DMONPID=""
finish() {
    local rc=$?
    [ -n "$DMONPID" ] && { kill "$DMONPID" 2>/dev/null || true; DMONPID=""; }
    if [ "$OURS" = 1 ]; then              # ours only: --name lanei1srv-<arm> (never the pm2 server)
        pkill -TERM -f "$SRV" 2>/dev/null || true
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
    if [ "$RANG" = 0 ]; then
        RANG=1
        ring "I1 BLOCKED rc=$rc see $LOGD (window aborted; server restored)"
    fi
}
trap finish EXIT
trap 'exit 143' TERM INT

# ---- W1-debug lesson: job-capped uses systemd-run --user; a bare shell has no bus ------------------------
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=$XDG_RUNTIME_DIR/bus}"

# ---- preflight: GPUs 1,2; job-capped canary with G; files; pm2 app present; no stale ours ---------------
nvidia-smi -L | grep -q "GPU 1" && nvidia-smi -L | grep -q "GPU 2" || { ring "I1 BLOCKED nvidia-smi cannot see GPUs 1,2"; exit 1; }
test -x "$HOME/bin/job-capped" || { ring "I1 BLOCKED ~/bin/job-capped missing"; exit 1; }
~/bin/job-capped 24G /bin/true || { ring "I1 BLOCKED job-capped canary rc=$? (137=cap unit, 75=not enough RAM free, 75/1=launch from a systemd user session - no bus)"; exit 1; }
say "job-capped canary ok (cap unit is G, not a bare byte count)"
test -f "$MODEL" && test -f "$MTP" && test -f "$TOK" && test -f "$MMPROJ" || { ring "I1 BLOCKED model/mtp/tokenizer/mmproj missing"; exit 1; }
test -f "$REPO/data/usage_strata_rank.f32" && test -f "$REPO/data/draft_vocab_en.bin" || { ring "I1 BLOCKED usage/draft-vocab missing"; exit 1; }
pm2 list | grep -q "truss-x31-2gpu" || { ring "I1 BLOCKED pm2 app truss-x31-2gpu not listed"; exit 1; }
pgrep -f "$SRV" >/dev/null 2>&1 && { ring "I1 BLOCKED stale lanei1srv process still running"; exit 1; }
curl -s -m 3 http://127.0.0.1:8113/health | grep -q '"status": *"ok"' && say "live server healthy before the window" \
    || say "WARNING: :8113 not healthy before the window (proceeding; finish() still restores via pm2)"
sudo -n nvidia-smi -i 1 -pl 250 | tail -1
sudo -n nvidia-smi -pl 250 -i 2 | tail -1
cd "$REPO"

# ---- pm2 stop (the only window allowed to) + RAM ceiling for the 8-slot loads ----------------------------
pm2 stop truss-x31-2gpu >>"$LOGD/pm2.log" 2>&1; STOPPED=1
sleep 5   # the server's ~33 GiB of anon goes back to the pool before the cap is read from MemAvailable
# I1b: no whole-window RAM gate here - every arm waits for RAM (wait_ram) and recomputes its own cap
# right before start_server; an arm whose cap is still < 56 becomes SKIP_RAM instead of killing the window.
CAP_GB=$(cap_gib)
say "8-slot ceiling right now ${CAP_GB}G (MemAvailable $(awk '/MemAvailable/{printf "%.0f", $2/1048576}' /proc/meminfo) GiB); recomputed per arm after wait_ram"

# ---- the load driver (stdlib only; config via env - heredoc argv was a W1-debug trap) --------------------
cat > "$LOGD/i1_load.py" <<'PY'
#!/usr/bin/env python3
# I1 load driver. Env: I1_MODE=c1|c8, I1_URL, I1_OUT, I1_MAXTOK.
# c1: one request, measure wall tok/s. c8: 8 different plain requests fired at once; aggregate =
# sum(completion_tokens) / (last finish - first send).
import json, os, threading, time, urllib.request

URL = os.environ["I1_URL"]
OUT = os.environ["I1_OUT"]
MODE = os.environ["I1_MODE"]
MAXTOK = int(os.environ.get("I1_MAXTOK", "1500" if MODE == "c1" else "2048"))

C1_PROMPT = "Write a 1500-word essay on the history of cartography."
C8_PROMPTS = [   # 4 code + 4 prose, all different (brief: mix, e.g. "write a 1500-word essay on ...")
    "Write a single-file Python program: a text adventure with rooms, items, inventory and scoring, with comments and a small self-test.",
    "Write a JavaScript implementation of a red-black tree with insert, delete, rotation and in-order traversal, plus usage examples.",
    "Write a Python script that reads a CSV of sales data and prints a report with per-region totals, top products and month-over-month growth, standard library only.",
    "Write a C program implementing a bounded ring buffer shared by producer and consumer threads with pthreads and mutexes, with a demo main.",
    "Write a 1500-word essay on the history of the bicycle and how it changed cities.",
    "Write a 1500-word essay on the exploration of the deep sea.",
    "Write a 1500-word essay on why bridges collapse, with famous examples.",
    "Write a 1500-word essay on the development of vaccines from Jenner to mRNA.",
]

def one(prompt):
    body = json.dumps({
        "model": "flashnext-x31",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": MAXTOK, "temperature": 0.0, "stream": False,
    }).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    t_send = time.time()
    try:
        with urllib.request.urlopen(req, timeout=360) as r:
            data = json.loads(r.read().decode())
        t_end = time.time()
        ch = (data.get("choices") or [{}])[0]
        return {"prompt": prompt[:60], "ok": True, "t_send": t_send, "t_end": t_end,
                "completion_tokens": (data.get("usage") or {}).get("completion_tokens"),
                "finish_reason": ch.get("finish_reason")}
    except Exception as e:
        return {"prompt": prompt[:60], "ok": False, "t_send": t_send, "t_end": time.time(),
                "completion_tokens": None, "finish_reason": None, "error": f"{type(e).__name__}: {e}"}

rows = []
if MODE == "c1":
    rows = [one(C1_PROMPT)]
    r = rows[0]
    wall = r["t_end"] - r["t_send"] if r["ok"] else None
else:
    got = [None] * len(C8_PROMPTS)
    def work(i):
        got[i] = one(C8_PROMPTS[i])
    ths = [threading.Thread(target=work, args=(i,)) for i in range(len(C8_PROMPTS))]
    for t in ths: t.start()
    for t in ths: t.join()
    rows = [dict(g, i=i) for i, g in enumerate(got)]
    ok = [g for g in rows if g["ok"]]
    wall = (max(g["t_end"] for g in ok) - min(g["t_send"] for g in ok)) if ok else None

toks = sum(g["completion_tokens"] or 0 for g in rows if g["ok"])
out = {"mode": MODE, "max_tokens": MAXTOK, "sum_completion_tokens": toks, "wall_s": wall,
       "wall_tok_s": (toks / wall) if wall else None,
       "ok_n": sum(1 for g in rows if g["ok"]), "requests": rows}
with open(OUT, "w") as f:
    json.dump(out, f, indent=1)
print(f"{MODE}: ok={out['ok_n']}/{len(rows)} tokens={toks} wall={'%.1f' % wall if wall else 'n/a'}s "
      f"tok/s={'%.1f' % (toks / wall) if wall else 'n/a'}")
PY

# ---- served 8-slot env (selfopt_brain_2gpu.sh + TRUSS_SLOTS=8); per-arm overrides at the call ------------
export CUDA_VISIBLE_DEVICES=1,2 CUDA_DEVICE_ORDER=PCI_BUS_ID
export TRUSS_SLOTS=8 TRUSS_LAYER_SPLIT=24 TRUSS_LAYER_SPLIT_DEVICE=1
export TRUSS_LIB=$REPO/build-dsv41/libtruss.so
export TRUSS_CPU_TRELLIS=1 TRUSS_CPU_DYNAMIC=1 TRUSS_PCIE_FRAC=0.2 TRUSS_HINT_K=3 TRUSS_CPU_THREADS=22 TRUSS_CPU_PIN=1
export TRUSS_KV_LEND=1 TRUSS_ADMIT_IDLE=64
export TRUSS_ACT=fp16 TRUSS_KV_INT8=1 TRUSS_FETCH_PROMPT=96 TRUSS_SPLIT_ROWS=2048 TRUSS_LOAD_TIMES=1
export TRUSS_EXPERT_GB=13

start_server() {   # $1=arm $2=n-ctx $3=layer-split $4=pcie-frac $5=log
    TRUSS_LAYER_SPLIT="$3" TRUSS_PCIE_FRAC="$4" ~/bin/job-capped ${CAP_GB}G python3 -u -m server.app \
        --model "$MODEL" --tokenizer "$TOK" \
        --n-ctx "$2" --chunk 8192 \
        --mmproj "$MMPROJ" --mmproj-device 0 \
        --expert-usage data/usage_strata_rank.f32 \
        --mtp "$MTP" --drafts 7 --draft-vocab data/draft_vocab_en.bin --draft-min-p 0.5 \
        --host 127.0.0.1 --port 8113 --name "$SRV-$1" \
        --log "$LOGD/$1/requests.log" 2>&1 \
      | while IFS= read -r l; do printf '%s %s\n' "$(date +%H:%M:%S.%3N)" "$l"; done > "$5" &
    SRV_PID=$!
    OURS=1
}
WAIT_HOW=""
wait_health() {   # $1=log ; 300 s cap (warm load ~60 s). I1b: sets WAIT_HOW=died|timeout for the status word.
    local i
    WAIT_HOW=timeout
    for i in $(seq 1 150); do
        curl -s -m 2 http://127.0.0.1:8113/health 2>/dev/null | grep -q '"status": *"ok"' && { WAIT_HOW=ok; return 0; }
        kill -0 "$SRV_PID" 2>/dev/null || { WAIT_HOW=died; say "server pipeline died early; see $1"; return 1; }
        sleep 2
    done
    return 1
}
stop_ours() {
    pkill -TERM -f "$SRV" 2>/dev/null || true
    for _ in $(seq 1 30); do
        curl -s -m 2 http://127.0.0.1:8113/health >/dev/null 2>&1 || break
        sleep 1
    done
    wait "$SRV_PID" 2>/dev/null || true
    OURS=0
}

# ---- arms: a0,a1,a2,a3,a4,a5 (order fixed by the brief) --------------------------------------------------
ARM_STATUS=()
run_arm() {   # $1=arm $2=n-ctx $3=split $4=pcie-frac ; sets ARM_STATUS entry
    local arm=$1 nctx=$2 split=$3 frac=$4
    local ARMDIR=$LOGD/$arm
    mkdir -p "$ARMDIR"
    if [ "$(remain)" -lt 300 ]; then
        say "$arm SKIPPED (only $(remain)s left of the window budget)"
        ARM_STATUS+=("$arm=SKIPPED"); return 0
    fi
    say "$arm starting (n-ctx $nctx split $split pcie_frac $frac; $(remain)s budget left)"
    # I1b: the previous arm's server RAM must be back in the pool BEFORE asking job-capped for 84 G;
    # then this arm's cap is recomputed from the RAM free right now.
    wait_ram || true
    CAP_GB=$(cap_gib)
    if [ "$CAP_GB" -lt 56 ]; then
        say "$arm SKIP_RAM (cap ${CAP_GB}G < 56G even after the 180 s RAM wait; not a load failure)"
        ARM_STATUS+=("$arm=SKIP_RAM"); return 0
    fi
    say "$arm cap ${CAP_GB}G"
    start_server "$arm" "$nctx" "$split" "$frac" "$ARMDIR/server.log"
    if ! wait_health "$ARMDIR/server.log"; then
        say "$arm did not come up ($WAIT_HOW; see $ARMDIR/server.log)"
        grep -m20 -E "error|Error|cannot|fail|exceed|REFUSED" "$ARMDIR/server.log" | tail -5 || true
        stop_ours
        # I1b status words: a job-capped REFUSAL is RAM timing, never FAIL_LOAD.
        if grep -q "job-capped: REFUSED" "$ARMDIR/server.log" 2>/dev/null; then
            say "$arm SKIP_RAM (job-capped refused to launch despite the wait; not a load failure)"
            ARM_STATUS+=("$arm=SKIP_RAM"); return 0
        fi
        local st=FAIL_HEALTH; [ "$WAIT_HOW" = died ] && st=FAIL_LOAD   # FAIL_LOAD only when the server itself exits
        if [ "$arm" = a0 ]; then ring "I1 BLOCKED a0 (base, n-ctx 196608, 8 slots) failed to load ($st); see $ARMDIR/server.log; restored"; exit 1; fi
        if [ "$arm" = a5 ]; then ARM_STATUS+=("$arm=$st"); return 2; fi   # caller rings NEED (brief: no retry), keeps other arms
        ARM_STATUS+=("$arm=$st"); return 0
    fi
    grep -E "expert store: ring|sequence slots" "$ARMDIR/server.log" > "$ARMDIR/load_lines.txt" 2>/dev/null || true
    say "$arm healthy: $(tr '\n' ' ' < "$ARMDIR/load_lines.txt" | cut -c1-140)"

    # C=1: one request, 1500 tokens, temp 0
    I1_MODE=c1 I1_MAXTOK=1500 I1_URL=http://127.0.0.1:8113/v1/chat/completions \
        I1_OUT="$ARMDIR/c1.json" timeout 300 python3 "$LOGD/i1_load.py" | sed "s/^/[$arm C1] /" \
        || say "$arm C1 run rc=$? (partial kept)"
    grep -E "truss serve:" "$ARMDIR/server.log" > "$ARMDIR/c1_serve_lines.log" 2>/dev/null || true
    N1=$(wc -l < "$ARMDIR/server.log")   # C8's serve lines = everything after this point (keeps the per-slot set clean)

    # C=8: 8 plain requests at once straight to :8113, dmon -s ut during the load
    nvidia-smi dmon -i 1,2 -s ut -d 1 > "$ARMDIR/dmon.csv" 2>&1 & DMONPID=$!
    sleep 1
    I1_MODE=c8 I1_MAXTOK=2048 I1_URL=http://127.0.0.1:8113/v1/chat/completions \
        I1_OUT="$ARMDIR/c8.json" timeout 420 python3 "$LOGD/i1_load.py" | sed "s/^/[$arm C8] /" \
        || say "$arm C8 run rc=$? (partial kept)"
    kill "$DMONPID" 2>/dev/null || true; wait "$DMONPID" 2>/dev/null || true; DMONPID=""

    tail -n +"$((N1 + 1))" "$ARMDIR/server.log" | grep -E "truss serve:" > "$ARMDIR/serve_lines.log" 2>/dev/null || true
    say "$arm C8 serve lines: $(wc -l < "$ARMDIR/serve_lines.log")"
    stop_ours
    ARM_STATUS+=("$arm=OK")
    say "$arm done in $((1700 - $(remain)))s-ish window time ($(remain)s budget left)"
}

arm_cfg() {   # arm -> "n-ctx split pcie-frac" (the brief's arm table)
    case $1 in
        a0) echo "196608 24 0.2" ;;
        a1) echo "196608 20 0.2" ;;
        a2) echo "196608 28 0.2" ;;
        a3) echo "196608 24 0.1" ;;
        a4) echo "196608 24 0.4" ;;
        a5) echo "262144 24 0.2" ;;
    esac
}
A5_NEED=0
NEED_NOTE=""
for arm in "${ALL_ARMS[@]}"; do    # canonical order a0..a5 whatever ARMS= lists; skipped arms are absent
    printf '%s\n' "${RUN_ARMS[@]}" | grep -qx "$arm" || continue
    read -r nctx split frac <<< "$(arm_cfg "$arm")"
    if [ "$arm" = a5 ]; then
        run_arm a5 "$nctx" "$split" "$frac" || A5_NEED=1
        [ "$A5_NEED" = 1 ] && NEED_NOTE="a5 (--n-ctx 262144) failed to load (${WAIT_HOW:-?}), not retried (brief); other arms kept"
    else
        run_arm "$arm" "$nctx" "$split" "$frac"
    fi
done

# ---- restore: ours down, pm2 start, health, 275 W --------------------------------------------------------
RANG=1   # normal path rings below; keep finish() from double-ringing
stop_ours
pm2 start truss-x31-2gpu >>"$LOGD/pm2.log" 2>&1; STOPPED=0
for i in $(seq 1 90); do
    curl -s -m 2 http://127.0.0.1:8113/health 2>/dev/null | grep -q '"status": *"ok"' && break
    sleep 2
done
curl -s -m 2 http://127.0.0.1:8113/health | grep -q '"status": *"ok"' && say "live server healthy after restore" \
    || ring "I1 BLOCKED live server not healthy 180 s after restore"
sudo -n nvidia-smi -i 1 -pl 275 | tail -1
sudo -n nvidia-smi -i 2 -pl 275 | tail -1

# ---- offline, AFTER restore (CPU only): per-arm parse -> summary.csv + I1-results.md + TRACKER + LOG -----
ARM_STATUS_STR=$(IFS=';'; echo "${ARM_STATUS[*]:-}")
LOGD="$LOGD" BASE="$BASE" REPO="$REPO" ARM_STATUS_STR="$ARM_STATUS_STR" RUN_ARMS_STR="${RUN_ARMS[*]}" NEED_NOTE="$NEED_NOTE" python3 - <<'PY' || say "offline analyzer rc=$? (raw data still in $LOGD)"
import csv, json, os, re, datetime

LOGD, REPO = os.environ["LOGD"], os.environ["REPO"]
BASE = os.environ.get("BASE", "/tmp/lanes/i1")
status = dict(p.split("=") for p in os.environ.get("ARM_STATUS_STR", "").split(";") if "=" in p)
ARMS = ["a0", "a1", "a2", "a3", "a4", "a5"]
RUN = [a for a in os.environ.get("RUN_ARMS_STR", "").split() if a] or ARMS   # arms measured in THIS run (I1b)
kept, st_map = [], {}
CFG = {"a0": (196608, 24, 0.2), "a1": (196608, 20, 0.2), "a2": (196608, 28, 0.2),
       "a3": (196608, 24, 0.1), "a4": (196608, 24, 0.4), "a5": (262144, 24, 0.2)}
FINAL = re.compile(r"(\d+) generated in \d+ ms \(([\d.]+) tok/s\).*?, slot (\d+),.*?longest gap between rounds (\d+) ms")
LIVE = re.compile(r"slot (\d+) decode (\d+) tokens, ([\d.]+) tok/s")

def load_json(p):
    try:
        with open(p) as f: return json.load(f)
    except Exception:
        return None

def dmon_stats(p):
    """mean/max sm % per gpu idx from `dmon -s ut`; rx mean if the driver prints an rx column."""
    if not os.path.exists(p): return {}
    cols, out = None, {}
    for line in open(p, errors="replace"):
        line = line.strip()
        if line.startswith("# gpu"):
            cols = [c.lower() for c in line[1:].split()]
        elif line.startswith("#") or not line:
            continue
        if not cols: continue
        f = line.split()
        try: idx = int(f[0])
        except ValueError: continue
        d = out.setdefault(idx, {"sm": [], "rx": []})
        for name, key in (("sm", "sm"), ("rx", "rx")):
            if name in cols:
                try: d[key].append(float(f[cols.index(name)]))
                except (ValueError, IndexError): pass
    return {i: {"sm_mean": sum(v["sm"]) / len(v["sm"]) if v["sm"] else None,
                "sm_max": max(v["sm"]) if v["sm"] else None,
                "rx_mean": sum(v["rx"]) / len(v["rx"]) if v["rx"] else None,
                "n": len(v["sm"])} for i, v in out.items()}

def serve_slot_tok_s(p):
    """per-slot decode tok/s from the per-request final lines (fallback: last live 'slot N decode' line)."""
    fin, live = {}, {}
    if not os.path.exists(p): return fin
    for line in open(p, errors="replace"):
        m = FINAL.search(line)
        if m:
            fin[int(m.group(3))] = {"tok_s": float(m.group(2)), "gen": int(m.group(1)), "gap_ms": int(m.group(4))}
            continue
        m = LIVE.search(line)
        if m: live[int(m.group(1))] = float(m.group(3))
    for s, v in live.items():
        fin.setdefault(s, {"tok_s": v, "gen": None, "gap_ms": None})
    return fin

def load_lines(p):
    hot = slots = ""
    if not os.path.exists(p): return hot, slots
    t = open(p, errors="replace").read()
    m = re.search(r"hot ([\d.]+) GiB", t)
    if m: hot = m.group(1)
    m = re.search(r"sequence slots: (\d+ x \d+ positions)", t)
    if m: slots = m.group(1)
    return hot, slots

rows, summary = [], []
for arm in ARMS:
    if arm in RUN:
        ad, st = f"{LOGD}/{arm}", status.get(arm, "NOT_RUN")
    else:   # I1b: not re-run in this window - keep the row from the first run (brief: a0/a3 from /tmp/lanes/i1)
        ad = f"{BASE}/{arm}"
        st = "OK (kept i1)" if os.path.exists(f"{ad}/c8.json") else "NO_DATA"
        if st.startswith("OK"):
            kept.append(arm)
    st_map[arm] = st
    nctx, split, frac = CFG[arm]
    c1, c8 = load_json(f"{ad}/c1.json"), load_json(f"{ad}/c8.json")
    sl1 = serve_slot_tok_s(f"{ad}/c1_serve_lines.log")
    sl = serve_slot_tok_s(f"{ad}/serve_lines.log")
    dm = dmon_stats(f"{ad}/dmon.csv")
    hot, slots = load_lines(f"{ad}/load_lines.txt")
    c1_wall = c1_wall_s = c1_srv = None
    if c1:
        c1_wall = c1.get("wall_tok_s"); c1_wall_s = c1.get("wall_s")
        v = sorted(sl1.items())
        c1_srv = v[0][1]["tok_s"] if v and c1.get("ok_n") else None
    per = sorted(sl.items()) if c8 else []
    toks = [v["tok_s"] for _, v in per if v["tok_s"]]
    c8_list = "/".join(f"{v['tok_s']:.1f}" for _, v in per)
    c8_min = min(toks) if toks else None; c8_max = max(toks) if toks else None
    c8_mean = sum(toks) / len(toks) if toks else None
    c8_agg = c8.get("wall_tok_s") if c8 else None
    c8_wall_s = c8.get("wall_s") if c8 else None
    c8_toks = c8.get("sum_completion_tokens") if c8 else None
    fr = ",".join(str(r.get("finish_reason")) for r in (c8 or {}).get("requests", []) if r.get("ok"))
    fmt = lambda x, n=1: ("-" if x is None else f"{x:.{n}f}")
    rows.append({"arm": arm, "status": st, "n_ctx": nctx, "split": split, "pcie_frac": frac,
                 "c1_wall_tok_s": fmt(c1_wall), "c1_server_tok_s": fmt(c1_srv),
                 "c8_per_slot_tok_s": c8_list or "-", "c8_min_mean_max": f"{fmt(c8_min)}/{fmt(c8_mean)}/{fmt(c8_max)}" if toks else "-",
                 "c8_agg_tok_s": fmt(c8_agg), "c8_wall_s": fmt(c8_wall_s), "c8_tokens": c8_toks if c8_toks is not None else "-",
                 "c8_finish": fr or "-", "sm1_mean": fmt(dm.get(1, {}).get("sm_mean")), "sm1_max": fmt(dm.get(1, {}).get("sm_max")),
                 "sm2_mean": fmt(dm.get(2, {}).get("sm_mean")), "sm2_max": fmt(dm.get(2, {}).get("sm_max")),
                 "rx1": fmt(dm.get(1, {}).get("rx_mean")), "rx2": fmt(dm.get(2, {}).get("rx_mean")),
                 "hot_gib": hot or "-", "seq_slots": slots or "-"})
    summary.append([arm, st, nctx, split, frac, c1_wall, c1_srv, c8_list, c8_min, c8_mean, c8_max,
                    c8_agg, c8_wall_s, c8_toks, dm.get(1, {}).get("sm_mean"), dm.get(2, {}).get("sm_mean"),
                    hot, slots])

with open(f"{LOGD}/summary.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["arm", "status", "n_ctx", "split", "pcie_frac", "c1_wall_tok_s", "c1_server_tok_s",
                "c8_per_slot_tok_s", "c8_min", "c8_mean", "c8_max", "c8_agg_tok_s", "c8_wall_s",
                "c8_tokens", "sm1_mean_pct", "sm2_mean_pct", "hot_gib", "seq_slots"])
    w.writerows(summary)

hdr = ["arm", "status", "n-ctx", "split", "pcie", "C1 wall tok/s", "C1 srv tok/s", "C8 per-slot tok/s",
       "C8 min/mean/max", "C8 agg tok/s", "C8 wall s", "C8 tok", "sm% g1 mean/max", "sm% g2 mean/max",
       "rx g1/g2", "hot GiB", "seq slots"]
intro = ("Window `tools/lanes/window_i1.sh`, run by the planner; raw per arm under `%s/<arm>/` "
         "(server.log, c1.json, c8.json, dmon.csv, serve_lines.log, load_lines.txt). "
         "C=1: one request 1500 tok temp 0. C=8: 8 plain requests (4 code + 4 prose) at once, 2048 tok, temp 0; "
         "aggregate = sum completion_tokens / (last finish - first send). "
         "dmon `-s ut` prints no rx column on this driver (rx shown if present). Power cap 250 W during arms.") % LOGD
if RUN != ARMS:   # I1b rerun
    intro += (" I1b rerun (arms %s in this window): the first run's a1/a2/a4/a5 were job-capped REFUSALS "
              "(the previous arm's RAM was not freed yet), not setting failures. Rows kept from the first "
              "run (%s): %s. Status words: FAIL_LOAD = server process exited, FAIL_HEALTH = up but never "
              "healthy in 300 s, SKIP_RAM = job-capped refusal or cap < 56 after the 180 s RAM wait."
              % (",".join(RUN), BASE, ",".join(kept) or "none"))
lines = ["# I1 - served-config sweep at 8 slots (measured only)", "", intro, "",
         "| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
for r in rows:
    lines.append("| " + " | ".join([r["arm"], r["status"], str(r["n_ctx"]), str(r["split"]), str(r["pcie_frac"]),
                                    r["c1_wall_tok_s"], r["c1_server_tok_s"], r["c8_per_slot_tok_s"],
                                    r["c8_min_mean_max"], r["c8_agg_tok_s"], r["c8_wall_s"], str(r["c8_tokens"]),
                                    f"{r['sm1_mean']}/{r['sm1_max']}", f"{r['sm2_mean']}/{r['sm2_max']}",
                                    f"{r['rx1']}/{r['rx2']}", r["hot_gib"], r["seq_slots"]]) + " |")
lines += ["", "Arm status: " + ", ".join(f"{a}={st_map[a]}" for a in ARMS) + "."]
need = os.environ.get("NEED_NOTE", "")
if need: lines.append(f"NOTE: {need}")
with open(f"{REPO}/docs/lanes/I1-results.md", "w") as f:
    f.write("\n".join(lines) + "\n")

# TRACKER row (next free number) + docs/lanes/LOG.md line - append only
tp = f"{REPO}/TRACKER.md"
txt = open(tp, errors="replace").read()
nums = [int(m) for m in re.findall(r"^\| (\d+) \|", txt, re.M)]
n = (max(nums) + 1) if nums else 1
done = [a for a in RUN if status.get(a) == "OK"]
skipped = [a for a in RUN if status.get(a) in ("SKIP_RAM", "SKIPPED")]
kept_note = ("; rows " + ",".join(kept) + f" kept from {BASE}" if kept else "")
agg = {r["arm"]: r["c8_agg_tok_s"] for r in rows}
c1s = {r["arm"]: r["c1_wall_tok_s"] for r in rows}
row = (f"| {n} | 11-12 | Lanes I1: 8-slot served-config sweep window run (measured) | "
       f"arms {','.join(done)}: C1 wall tok/s " + " ".join(f"{a}={c1s[a]}" for a in done) +
       "; C8 agg " + " ".join(f"{a}={agg[a]}" for a in done) +
       kept_note +
       ("; " + need if need else "") +
       ("; skipped " + ",".join(skipped) if skipped else "") +
       f"; dmon sm% + load lines per arm; table docs/lanes/I1-results.md; raw {LOGD} |")
with open(tp, "a") as f:
    f.write(row + "\n")
now = datetime.datetime.now().strftime("%H:%M")
with open(f"{REPO}/docs/lanes/LOG.md", "a") as f:
    f.write(f"- {now} I1 window run (planner launched): {', '.join(done)} measured "
            f"(C1 " + " ".join(f"{a}={c1s[a]}" for a in done) + " / C8 agg " +
            " ".join(f"{a}={agg[a]}" for a in done) + " tok/s)"
            + kept_note + ("; " + need if need else "")
            + ("; skipped " + ",".join(skipped) if skipped else "") + "; table docs/lanes/I1-results.md.\n")

with open(f"{LOGD}/done_line.txt", "w") as f:
    extra = ((" kept: " + ",".join(kept) + f" from {BASE}") if kept else "") + \
            ((" skipped: " + ",".join(skipped)) if skipped else "")
    dl = ("I1 DONE " + " ".join(f"{a}:C1={c1s[a]}:C8={agg[a]}" for a in done) + extra +
          (" " + need if need else "") + "; table docs/lanes/I1-results.md")
    f.write(dl + "\n")
print("summary.csv + I1-results.md + TRACKER row", n, "written")
PY

DONE_LINE=$(cat "$LOGD/done_line.txt" 2>/dev/null || echo "I1 DONE arms in $LOGD; table parse failed, raw data kept")
if [ -n "$NEED_NOTE" ]; then DONE_LINE="I1 NEED $NEED_NOTE; other arms' table docs/lanes/I1-results.md, raw $LOGD"; fi
ring "$DONE_LINE"
trap - EXIT

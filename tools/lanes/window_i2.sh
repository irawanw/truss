#!/usr/bin/env bash
# I2 GPU window (docs/LANES-EXECUTOR.md Stage I2, lines 191-203): split the C=8 MoE wait with the
# engine's own section profile. THE EXECUTOR ONLY WRITES THIS; the planner launches it:
#     timeout 1800 bash tools/lanes/window_i2.sh
# Never touches GPUs 0,3. The only pm2 action is the stop/start pair for truss-x31-2gpu; finish()
# re-runs the restore on every exit path so the live server never stays down.
#
# DOORBELL CHANGE (brief line 194): the executor's /tmp is private to its sandbox - this window
# rings by appending to $REPO/docs/lanes/doorbell.txt (the new path), NOT /tmp/lanes/doorbell.
#
# Why: I1+I1b measured C=8 agg (a0 196k 147.9, a5 256k 149.6, a4 pcie0.4 144.0, a3 pcie0.1 141.3,
# split20 132.2, split28 124.9) - config is not the lever; the engine is. Keep split 24 / pcie 0.2.
# W2b/prof8 showed the GPUs wait on the host cold-expert path ~half the time (wait_plan_kernel
# 36%/41% of wall). This window turns on the engine's layer-chain section profile (src/engine/
# profile.h: 13 events per layer; sections 7..12 split the doorbell MoE path - router+publish,
# wait host plan, wait copies, expert kernel, CPU join, peer join; sections 0..6 bracket the layer;
# Host t[] = the driver timeline in us) and measures the per-pass split at C=1 and C=8.
#
# Flow: preflight (GPUs 1,2; job-capped 24G canary; files; pm2 app; no stale lanei2srv) -> pm2 stop
# -> arm MAIN (I1b frame: wait_ram -> CAP_GB=cap_gib, abort if < 56): ONE server load, a5 settings
#   (--n-ctx 262144, TRUSS_SLOTS=8, TRUSS_LAYER_SPLIT=24, TRUSS_PCIE_FRAC=0.2, served env of
#   selfopt_brain_2gpu.sh otherwise) + TRUSS_PROFILE_SECTIONS=1 TRUSS_SECT_CSV=$LOGD/sect.csv,
#   under job-capped ${CAP_GB}G -> health -> load lines -> mark CSV line counts ->
#   C=1 x3 (1500 tok, temp 0, three DIFFERENT prompts; mark before/after each) ->
#   the I1 C=8 mix (8 plain requests, 4 code + 4 prose, 2048 tok, temp 0; mark before/after) ->
#   stop ours.
# -> arm L524 (load-only, no traffic): wait_ram -> cap -> same server --n-ctx 524288, profile OFF
#   -> health -> record load lines (`expert store: ring ... (hot X GiB)`, `sequence slots`) -> stop.
#   FAIL_LOAD ONLY when the server process itself exits (brief); FAIL_HEALTH / SKIP_RAM per I1b.
# -> restore (pm2 start + health + 275 W) -> OFFLINE (CPU only): parse phase line-ranges of
#   sect.csv.d0/.d1 -> per GPU (stage) and per phase: ms per pass summed over layers for the seven
#   doorbell sections (7..12) and the six layer sections (0..6), mean host t[] (us) + pool stats +
#   ncpu, passes/s; C=1 tok/s mean/min/max of the 3; C=8 per-slot + aggregate ->
#   $LOGD/sections.csv, docs/lanes/I2-results.md (measured only), TRACKER row, docs/lanes/LOG.md
#   -> doorbell I2 DONE.
#
# DEVIATIONS from the brief (flagged in the doorbell line):
#  * profile.cc writes ONE FILE PER STAGE: TRUSS_SECT_CSV=.../sect.csv becomes sect.csv.d0 and
#    sect.csv.d1 (dev0 = GPU 1 (x16), dev1 = GPU 2 (x8), same mapping as w2b/prof8). Phase
#    line-count marks are taken per file (phase_marks.tsv). A rerun into the same LOGD re-appends
#    the '#' header per server start; the analyzer skips '#' lines by content, not position.
#  * Every tok/s measured in this window is WITH TRUSS_PROFILE_SECTIONS=1 (event record + one sync
#    + CSV per chunk per stage): compare against I1b a5 (C1 91.1 / C8 agg 149.6, profile OFF) to
#    judge the profiling overhead; the section ratios are the deliverable, absolute tok/s secondary.
#  * C=1 prompts: #1 = I1's c1 prompt (comparability with a5 91.1), #2/#3 different prose prompts
#    (brief only says "three different prompts").
#  * l524 health timeout 300 s like the other arms; it does NOT get the section profile (load-only
#    test, and a second profiled start would append a second header to the main arm's CSV).
#  * Budget guard: an arm starts only if >= 300 s remain of the 1800 s window (protects restore).
#  * XDG_RUNTIME_DIR / DBUS_SESSION_BUS_ADDRESS exported if unset (W1-debug: job-capped uses
#    systemd-run --user and dies without them in a bare shell).
#  * The window itself writes I2-results.md + TRACKER + LOG after restore (measured values only),
#    since the planner launches it and no executor is live at that hour.
#  * Served :8115 lane proxy is NOT touched (loads go straight to :8113); it just 502s upstream.

set -euo pipefail
REPO=/home/green-gpu/trellis-kernel
LOGD=${LOGD:-/tmp/lanes/i2}
DB=$REPO/docs/lanes/doorbell.txt      # NEW doorbell path (brief line 194): the executor's /tmp is private
D=$HOME/ML_projects/flashnext
MODEL=$D/20261003_x31/data/flashnext-x31-00001-of-00002.gguf
MTP=$D/20260930_truss_tg/data/mtp_x3/flashnext-mtp-x3k3.gguf
TOK=/mnt/hdd/ml/flashnext/20261003_x31/data/x31_work/stage/tokenizer.json
MMPROJ=$D/20261022_vision/data/flashnext-mmproj-f16.gguf
SRV=lanei2srv            # --name lanei2srv-<arm>: pkill -f "$SRV" can NEVER match the pm2 server (flashnext-x31)
CAP_GB_MAX=84
SECT0=$LOGD/sect.csv.d0  # profile.cc appends .d<device>: stage 0 = GPU 1 (x16)
SECT1=$LOGD/sect.csv.d1  # stage 1 = GPU 2 (x8)

mkdir -p "$LOGD"
exec 2>&1
say() { echo "[$(date +%H:%M:%S)] $*"; }
ring() { RANG=1; mkdir -p "$(dirname "$DB")" 2>/dev/null || true; echo "$(date +%H:%M) $*" >> "$DB"; say "rang: $*"; }

cap_gib() {   # ceiling from the RAM free right now (job-capped refuses above MemAvailable - 12 GiB)
    local av=$(( $(awk '/MemAvailable/{print $2}' /proc/meminfo) / 1048576 ))
    local c=$(( av - 16 ))   # keep the guard margin (12 GiB) + room for a renter
    [ "$c" -gt "$CAP_GB_MAX" ] && c=$CAP_GB_MAX
    echo "$c"
}

wait_ram() {   # I1b: job-capped's preflight REFUSES (exit 75) while the PREVIOUS server's RAM is not
    # back in the pool: its room = MemAvailable - 12 GiB guard margin. Poll 2 s up to 180 s until
    # MemAvailable - 12 GiB >= 84 GiB. rc 1 = timed out; the caller still recomputes cap_gib and
    # SKIP_RAMs the arm only if that cap would be < 56.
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

lines_of() { local f=$1; [ -f "$f" ] && wc -l < "$f" || echo 0; }

# whole-window timeout (self re-exec once)
if [ -z "${I2_NO_SELF_TIMEOUT:-}" ]; then
    export I2_NO_SELF_TIMEOUT=1
    exec timeout --preserve-status 1800 bash "$0" "$@"
fi
DEADLINE=$(( $(date +%s) + 1700 ))   # leave ~100 s of slack under the 1800 s timeout for restore
remain() { echo $(( DEADLINE - $(date +%s) )); }

RANG=0
STOPPED=0
OURS=0        # one of our 8-slot servers is up
SRVLOG=""     # current arm's server log, for the per-phase serve-line slicing
PREVN=0       # lines of SRVLOG already claimed by earlier phases
finish() {
    local rc=$?
    if [ "$OURS" = 1 ]; then              # ours only: --name lanei2srv-<arm> (never the pm2 server)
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
        ring "I2 BLOCKED rc=$rc see $LOGD (window aborted; server restored)"
    fi
}
trap finish EXIT
trap 'exit 143' TERM INT

# ---- W1-debug lesson: job-capped uses systemd-run --user; a bare shell has no bus ------------------------
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=$XDG_RUNTIME_DIR/bus}"

# ---- preflight: GPUs 1,2; job-capped canary with G; files; pm2 app present; no stale ours ---------------
nvidia-smi -L | grep -q "GPU 1" && nvidia-smi -L | grep -q "GPU 2" || { ring "I2 BLOCKED nvidia-smi cannot see GPUs 1,2"; exit 1; }
test -x "$HOME/bin/job-capped" || { ring "I2 BLOCKED ~/bin/job-capped missing"; exit 1; }
~/bin/job-capped 24G /bin/true || { ring "I2 BLOCKED job-capped canary rc=$? (137=cap unit, 75=not enough RAM free, 75/1=launch from a systemd user session - no bus)"; exit 1; }
say "job-capped canary ok (cap unit is G, not a bare byte count)"
test -f "$MODEL" && test -f "$MTP" && test -f "$TOK" && test -f "$MMPROJ" || { ring "I2 BLOCKED model/mtp/tokenizer/mmproj missing"; exit 1; }
test -f "$REPO/data/usage_strata_rank.f32" && test -f "$REPO/data/draft_vocab_en.bin" || { ring "I2 BLOCKED usage/draft-vocab missing"; exit 1; }
test -f "$REPO/src/engine/profile.cc" || { ring "I2 BLOCKED src/engine/profile.cc missing - the running lib may predate the section profile"; exit 1; }
pm2 list | grep -q "truss-x31-2gpu" || { ring "I2 BLOCKED pm2 app truss-x31-2gpu not listed"; exit 1; }
pgrep -f "$SRV" >/dev/null 2>&1 && { ring "I2 BLOCKED stale lanei2srv process still running"; exit 1; }
curl -s -m 3 http://127.0.0.1:8113/health | grep -q '"status": *"ok"' && say "live server healthy before the window" \
    || say "WARNING: :8113 not healthy before the window (proceeding; finish() still restores via pm2)"
sudo -n nvidia-smi -i 1 -pl 250 | tail -1
sudo -n nvidia-smi -pl 250 -i 2 | tail -1
cd "$REPO"

# ---- pm2 stop (the only window allowed to) + RAM ceiling for the 8-slot loads ----------------------------
pm2 stop truss-x31-2gpu >>"$LOGD/pm2.log" 2>&1; STOPPED=1
sleep 5   # the server's ~33 GiB of anon goes back to the pool before the cap is read from MemAvailable
CAP_GB=$(cap_gib)
say "8-slot ceiling right now ${CAP_GB}G (MemAvailable $(awk '/MemAvailable/{printf "%.0f", $2/1048576}' /proc/meminfo) GiB); recomputed per arm after wait_ram"

# ---- the load driver (stdlib only; config via env - heredoc argv was a W1-debug trap) --------------------
cat > "$LOGD/i2_load.py" <<'PY'
#!/usr/bin/env python3
# I2 load driver. Env: I2_MODE=c1|c8, I2_URL, I2_OUT, I2_MAXTOK, I2_PROMPT (c1 only).
# c1: one request, measure wall tok/s. c8: the I1 mix - 8 different plain requests fired at once;
# aggregate = sum(completion_tokens) / (last finish - first send).
import json, os, threading, time, urllib.request

URL = os.environ["I2_URL"]
OUT = os.environ["I2_OUT"]
MODE = os.environ["I2_MODE"]
MAXTOK = int(os.environ.get("I2_MAXTOK", "1500" if MODE == "c1" else "2048"))

C1_PROMPT = os.environ.get("I2_PROMPT", "Write a 1500-word essay on the history of cartography.")
C8_PROMPTS = [   # the I1 C=8 mix: 4 code + 4 prose, all different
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

# ---- served 8-slot env (selfopt_brain_2gpu.sh + TRUSS_SLOTS=8); I2 keeps a5: split 24, pcie 0.2 ----------
export CUDA_VISIBLE_DEVICES=1,2 CUDA_DEVICE_ORDER=PCI_BUS_ID
export TRUSS_SLOTS=8 TRUSS_LAYER_SPLIT=24 TRUSS_LAYER_SPLIT_DEVICE=1
export TRUSS_LIB=$REPO/build-dsv41/libtruss.so
export TRUSS_CPU_TRELLIS=1 TRUSS_CPU_DYNAMIC=1 TRUSS_PCIE_FRAC=0.2 TRUSS_HINT_K=3 TRUSS_CPU_THREADS=22 TRUSS_CPU_PIN=1
export TRUSS_KV_LEND=1 TRUSS_ADMIT_IDLE=64
export TRUSS_ACT=fp16 TRUSS_KV_INT8=1 TRUSS_FETCH_PROMPT=96 TRUSS_SPLIT_ROWS=2048 TRUSS_LOAD_TIMES=1
export TRUSS_EXPERT_GB=13

start_server() {   # $1=arm $2=n-ctx $3=profile(1|0) $4=log ; profile=1 -> TRUSS_PROFILE_SECTIONS + CSV
    local prof_env=()
    if [ "$3" = 1 ]; then
        rm -f "$SECT0" "$SECT1"          # fresh CSVs for THIS window (marks count from 0)
        prof_env=(TRUSS_PROFILE_SECTIONS=1 "TRUSS_SECT_CSV=$LOGD/sect.csv")
    fi
    env "${prof_env[@]}" ~/bin/job-capped ${CAP_GB}G python3 -u -m server.app \
        --model "$MODEL" --tokenizer "$TOK" \
        --n-ctx "$2" --chunk 8192 \
        --mmproj "$MMPROJ" --mmproj-device 0 \
        --expert-usage data/usage_strata_rank.f32 \
        --mtp "$MTP" --drafts 7 --draft-vocab data/draft_vocab_en.bin --draft-min-p 0.5 \
        --host 127.0.0.1 --port 8113 --name "$SRV-$1" \
        --log "$LOGD/$1/requests.log" 2>&1 \
      | while IFS= read -r l; do printf '%s %s\n' "$(date +%H:%M:%S.%3N)" "$l"; done > "$4" &
    SRV_PID=$!
    SRVLOG="$4"
    PREVN=0
    OURS=1
}
WAIT_HOW=""
wait_health() {   # $1=log ; 300 s cap (warm load ~60-90 s at 262144). Sets WAIT_HOW=died|timeout.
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

mark() {   # $1=phase $2=start|end : the brief's "log the line count at each phase start/end", per stage file
    echo -e "$1\t$2\t$(lines_of "$SECT0")\t$(lines_of "$SECT1")\t$(date +%s)" >> "$LOGD/phase_marks.tsv"
    say "mark $1 $2: sect d0=$(lines_of "$SECT0") d1=$(lines_of "$SECT1")"
}
serve_slice() {   # $1=outfile : serve lines of SRVLOG since the previous slice (per-slot decode lines)
    tail -n +"$((PREVN + 1))" "$SRVLOG" | grep -E "truss serve:" > "$1" 2>/dev/null || true
    PREVN=$(wc -l < "$SRVLOG")
}

ST_MAIN=NOT_RUN
ST_524=NOT_RUN

# ---- arm MAIN: a5 settings + section profile; C=1 x3 then the I1 C=8 mix ---------------------------------
MAIN=$LOGD/main
mkdir -p "$MAIN"
if [ "$(remain)" -lt 300 ]; then
    ST_MAIN=SKIPPED
    say "main SKIPPED (only $(remain)s left of the window budget)"
else
    wait_ram || true
    CAP_GB=$(cap_gib)
    if [ "$CAP_GB" -lt 56 ]; then
        ST_MAIN=SKIP_RAM
        say "main SKIP_RAM (cap ${CAP_GB}G < 56G even after the 180 s RAM wait; not a load failure)"
    else
        say "main starting (--n-ctx 262144 split 24 pcie 0.2 TRUSS_SLOTS=8 + section profile; cap ${CAP_GB}G; $(remain)s budget left)"
        start_server main 262144 1 "$MAIN/server.log"
        if ! wait_health "$MAIN/server.log"; then
            say "main did not come up ($WAIT_HOW; see $MAIN/server.log)"
            grep -m20 -E "error|Error|cannot|fail|exceed|REFUSED" "$MAIN/server.log" | tail -5 || true
            stop_ours
            if grep -q "job-capped: REFUSED" "$MAIN/server.log" 2>/dev/null; then
                ST_MAIN=SKIP_RAM
                ring "I2 BLOCKED main arm SKIP_RAM (job-capped refused despite the RAM wait); restored"
                exit 1
            fi
            # the single profiled arm IS the measurement: no main arm = no window
            ring "I2 BLOCKED main arm (--n-ctx 262144 + TRUSS_PROFILE_SECTIONS, $WAIT_HOW) failed to load; see $MAIN/server.log; restored"
            exit 1
        fi
        grep -E "expert store: ring|sequence slots" "$MAIN/server.log" > "$MAIN/load_lines.txt" 2>/dev/null || true
        say "main healthy: $(tr '\n' ' ' < "$MAIN/load_lines.txt" | cut -c1-140)"

        : > "$LOGD/phase_marks.tsv"
        C1_PROMPTS=(
            "Write a 1500-word essay on the history of cartography."
            "Write about 1500 words explaining how GPS positioning works, from satellite signals to the map on a phone."
            "Write about 1500 words on the invention of the transistor and how it led to the microprocessor."
        )
        names=(c1a c1b c1c)
        for i in 0 1 2; do
            ph=${names[$i]}
            mark "$ph" start
            I2_MODE=c1 I2_MAXTOK=1500 I2_PROMPT="${C1_PROMPTS[$i]}" I2_URL=http://127.0.0.1:8113/v1/chat/completions \
                I2_OUT="$MAIN/$ph.json" timeout 300 python3 "$LOGD/i2_load.py" | sed "s/^/[$ph] /" \
                || say "$ph run rc=$? (partial kept)"
            mark "$ph" end
            serve_slice "$MAIN/${ph}_serve.log"
        done

        mark c8 start
        I2_MODE=c8 I2_MAXTOK=2048 I2_URL=http://127.0.0.1:8113/v1/chat/completions \
            I2_OUT="$MAIN/c8.json" timeout 420 python3 "$LOGD/i2_load.py" | sed "s/^/[c8] /" \
            || say "c8 run rc=$? (partial kept)"
        mark c8 end
        serve_slice "$MAIN/c8_serve.log"
        say "main c8 serve lines: $(wc -l < "$MAIN/c8_serve.log")"
        stop_ours
        ST_MAIN=OK
        say "main done ($(remain)s budget left)"
    fi
fi

# ---- arm L524: --n-ctx 524288 load-only (no traffic); FAIL_LOAD only if the server exits -----------------
L524=$LOGD/l524
mkdir -p "$L524"
if [ "$ST_MAIN" != OK ]; then
    ST_524=SKIPPED
    say "l524 SKIPPED (main arm not OK or window budget)"
elif [ "$(remain)" -lt 300 ]; then
    ST_524=SKIPPED
    say "l524 SKIPPED (only $(remain)s left of the window budget)"
else
    wait_ram || true
    CAP_GB=$(cap_gib)
    if [ "$CAP_GB" -lt 56 ]; then
        ST_524=SKIP_RAM
        say "l524 SKIP_RAM (cap ${CAP_GB}G < 56G even after the 180 s RAM wait; not a load failure)"
    else
        say "l524 starting (--n-ctx 524288 load-only, profile OFF; cap ${CAP_GB}G; $(remain)s budget left)"
        start_server l524 524288 0 "$L524/server.log"
        if ! wait_health "$L524/server.log"; then
            say "l524 did not come up ($WAIT_HOW; see $L524/server.log)"
            grep -m20 -E "error|Error|cannot|fail|exceed|REFUSED" "$L524/server.log" | tail -5 || true
            stop_ours
            if grep -q "job-capped: REFUSED" "$L524/server.log" 2>/dev/null; then
                ST_524=SKIP_RAM
            elif [ "$WAIT_HOW" = died ]; then
                ST_524=FAIL_LOAD       # brief: FAIL_LOAD only when the server process itself exits
            else
                ST_524=FAIL_HEALTH    # up but never healthy in 300 s (I1b vocabulary)
            fi
        else
            grep -E "expert store: ring|sequence slots" "$L524/server.log" > "$L524/load_lines.txt" 2>/dev/null || true
            say "l524 healthy (load-only): $(tr '\n' ' ' < "$L524/load_lines.txt" | cut -c1-140)"
            stop_ours
            ST_524=OK
        fi
    fi
fi

# ---- restore: ours down, pm2 start, health, 275 W --------------------------------------------------------
RANG=1   # normal path rings below; keep finish() from double-ringing
stop_ours
pm2 start truss-x31-2gpu >>"$LOGD/pm2.log" 2>&1; STOPPED=0
for i in $(seq 1 90); do
    curl -s -m 2 http://127.0.0.1:8113/health 2>/dev/null | grep -q '"status": *"ok"' && break
    sleep 2
done
curl -s -m 2 http://127.0.0.1:8113/health | grep -q '"status": *"ok"' && say "live server healthy after restore" \
    || ring "I2 BLOCKED live server not healthy 180 s after restore"
sudo -n nvidia-smi -i 1 -pl 275 | tail -1
sudo -n nvidia-smi -i 2 -pl 275 | tail -1

# ---- offline, AFTER restore (CPU only): phase ranges of sect.csv -> I2-results.md + TRACKER + LOG --------
python3 - "$LOGD" "$REPO" "$ST_MAIN" "$ST_524" <<'PY' || say "offline analyzer rc=$? (raw data still in $LOGD)"
import csv, json, os, re, sys, datetime

LOGD, REPO = sys.argv[1], sys.argv[2]
ST_MAIN, ST_524 = sys.argv[3], sys.argv[4]

DOOR = ["route_publish", "wait_plan", "wait_copies", "window", "cpu_join", "helper_join", "tail"]   # sections 7..12
LAYER = ["ple_attn_mix", "mixer", "hc_mix", "moe_total", "shared", "combine"]                        # sections 0..6
HOST = ["host_split", "host_pool_start", "host_plan", "host_hint_admit", "host_publish"]             # t[0..4], us
POOL = ["pool_span", "pool_wake", "pool_compute", "pool_longest"]
PHASES = ["c1a", "c1b", "c1c", "c8"]
DEV = [("d0", "GPU 1 (stage dev0, x16)"), ("d1", "GPU 2 (stage dev1, x8)")]

def load_json(p):
    try:
        with open(p) as f: return json.load(f)
    except Exception:
        return None

# phase_marks.tsv: phase  start|end  lines_d0  lines_d1  epoch
marks = {}
try:
    for line in open(f"{LOGD}/phase_marks.tsv", errors="replace"):
        ph, pos, n0, n1, ep = line.rstrip("\n").split("\t")
        d = marks.setdefault(ph, {})
        d[pos] = (int(n0), int(n1), int(ep))
except FileNotFoundError:
    pass

def read_csv(p):
    """-> (col->idx from the '#' header, [(lineno, fields)]) skipping '#' headers (a rerun appends one)."""
    if not os.path.exists(p): return None, []
    cols, rows = None, []
    with open(p, errors="replace") as f:
        for i, line in enumerate(f, 1):
            if line.startswith("#"):
                if cols is None:
                    cols = {name: j for j, name in enumerate(line[1:].split())}
                continue
            f_ = line.split()
            if cols and len(f_) >= len(cols):
                rows.append((i, f_))
    return cols, rows

def analyze(dev):
    """per phase: ms/pass summed over layers (mean over passes) for DOOR+LAYER, host means, ncpu, passes/s."""
    cols, rows = read_csv(f"{LOGD}/sect.csv.{dev}")
    out = {}
    if not cols: return out
    def g(f_, name):
        try: return float(f_[cols[name]])
        except (ValueError, KeyError, IndexError): return None
    for ph in PHASES:
        m = marks.get(ph)
        if not m or "start" not in m or "end" not in m: continue
        i0, i1 = (m["start"][0], m["end"][0]) if dev == "d0" else (m["start"][1], m["end"][1])
        sub = [(ln, f_) for ln, f_ in rows if i0 < ln <= i1]
        per_pass = {}   # pass -> {section: sum}
        host_sum, host_n, ncpu_sum, ncpu_n, pool_sum, pool_n = {k: 0.0 for k in HOST + POOL}, 0, 0.0, 0, {k: 0.0 for k in POOL}, 0
        for _, f_ in sub:
            p = f_[0]
            d = per_pass.setdefault(p, {k: 0.0 for k in DOOR + LAYER})
            for k in DOOR + LAYER:
                v = g(f_, k)
                if v is not None: d[k] += v
            for k in HOST + POOL:
                v = g(f_, k)
                if v is not None:
                    host_sum[k] += v; host_n += 1
            v = g(f_, "ncpu")
            if v is not None: ncpu_sum += v; ncpu_n += 1
        passes = len(per_pass)
        # wall: the load driver's json if present, else the mark epochs
        js = load_json(f"{LOGD}/main/{ph}.json")
        wall = (js or {}).get("wall_s")
        if not wall:
            wall = max(m["end"][2] - m["start"][2], 1)
        r = {"rows": len(sub), "passes": passes, "passes_s": passes / wall if wall else None,
             "ms_pass": {k: (sum(d[k] for d in per_pass.values()) / passes if passes else None) for k in DOOR + LAYER},
             "host": {k: host_sum[k] / host_n if host_n else None for k in HOST + POOL},
             "ncpu": ncpu_sum / ncpu_n if ncpu_n else None}
        out[ph] = r
    return out

def fmt(x, n=2): return "-" if x is None else f"{x:.{n}f}"

res = {dev: analyze(dev) for dev, _ in DEV}

# C=1 x3 + C=8 from the load jsons
c1_rows, c1_rates = [], []
for ph in ["c1a", "c1b", "c1c"]:
    js = load_json(f"{LOGD}/main/{ph}.json")
    if not js or not js.get("requests"):
        c1_rows.append([ph, "-", "-", "-", "-", "-"]); continue
    rq = js["requests"][0]
    tps = (rq["completion_tokens"] / js["wall_s"]) if rq.get("ok") and js.get("wall_s") and rq.get("completion_tokens") else None
    if tps: c1_rates.append(tps)
    c1_rows.append([ph, rq.get("prompt", "-"), rq.get("completion_tokens") or "-", fmt(js.get("wall_s"), 1),
                    fmt(tps, 1), rq.get("finish_reason") or "-"])
c1_stats = (f"{sum(c1_rates)/len(c1_rates):.1f} / {min(c1_rates):.1f} / {max(c1_rates):.1f}" if c1_rates else "-")

c8 = load_json(f"{LOGD}/main/c8.json")
FINAL = re.compile(r"(\d+) generated in \d+ ms \(([\d.]+) tok/s\).*?, slot (\d+),.*?longest gap between rounds (\d+) ms")
LIVE = re.compile(r"slot (\d+) decode (\d+) tokens, ([\d.]+) tok/s")
def serve_slot_tok_s(p):
    fin, live = {}, {}
    if not os.path.exists(p): return fin
    for line in open(p, errors="replace"):
        m = FINAL.search(line)
        if m: fin[int(m.group(3))] = float(m.group(2)); continue
        m = LIVE.search(line)
        if m: live[int(m.group(1))] = float(m.group(3))
    for s, v in live.items(): fin.setdefault(s, v)
    return fin
sl = serve_slot_tok_s(f"{LOGD}/main/c8_serve.log")
slot_list = "/".join(f"{sl[s]:.1f}" for s in sorted(sl)) or "-"
vals = sorted(sl.values())
slot_mmm = f"{vals[0]:.1f}/{sum(vals)/len(vals):.1f}/{vals[-1]:.1f}" if vals else "-"
c8_agg = fmt((c8 or {}).get("wall_tok_s"), 1)

def load_lines(p):
    hot = slots = ""
    if not os.path.exists(p): return hot, slots
    t = open(p, errors="replace").read()
    m = re.search(r"hot ([\d.]+) GiB", t)
    if m: hot = m.group(1)
    m = re.search(r"sequence slots: (\d+ x \d+ positions)", t)
    if m: slots = m.group(1)
    return hot, slots
hot_m, slots_m = load_lines(f"{LOGD}/main/load_lines.txt")
hot_5, slots_5 = load_lines(f"{LOGD}/l524/load_lines.txt")

# machine-readable per-phase per-device table
with open(f"{LOGD}/sections.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["device", "phase", "rows", "passes", "passes_per_s"] + DOOR + LAYER + HOST + POOL + ["ncpu"])
    for dev, _ in DEV:
        for ph in PHASES:
            r = res[dev].get(ph)
            if not r: continue
            w.writerow([dev, ph, r["rows"], r["passes"], fmt(r["passes_s"], 2)] +
                       [fmt(r["ms_pass"][k]) for k in DOOR + LAYER] +
                       [fmt(r["host"][k], 1) for k in HOST + POOL] + [fmt(r["ncpu"], 1)])

md = ["# I2 - C=8 MoE wait split from the engine's section profile (measured only)", "",
      "Window `tools/lanes/window_i2.sh`, run by the planner; raw under `%s/` (main/server.log, main/c1*.json, "
      "main/c8.json, main/*_serve.log, main+main/l524 load_lines.txt, sect.csv.d0/.d1, phase_marks.tsv, sections.csv). "
      "One server, a5 settings (--n-ctx 262144, TRUSS_SLOTS=8, split 24, pcie 0.2) + TRUSS_PROFILE_SECTIONS=1 "
      "(src/engine/profile.h: 7..12 = the doorbell MoE split, 0..6 = the layer bracket, Host t[] = driver timeline, us). "
      "Load: C=1 x3 (1500 tok, temp 0, three different prompts) then the I1 C=8 mix (2048 tok, temp 0). "
      "Sections table: ms per pass summed over layers, mean over the passes whose CSV rows fall in the phase's "
      "line range (phase_marks.tsv). dev0 = GPU 1 (x16), dev1 = GPU 2 (x8). ALL tok/s here are WITH the section "
      "profile ON (I1b a5 without it: C1 91.1, C8 agg 149.6). Status words: FAIL_LOAD = server process exited, "
      "FAIL_HEALTH = up but never healthy in 300 s, SKIP_RAM = job-capped refusal or cap < 56 after the wait." % LOGD, "",
      "| arm | status | n-ctx | hot GiB | sequence slots |", "|---|---|---|---|---|",
      f"| main | {ST_MAIN} | 262144 | {hot_m or '-'} | {slots_m or '-'} |",
      f"| l524 (load-only, no traffic) | {ST_524} | 524288 | {hot_5 or '-'} | {slots_5 or '-'} |", "",
      "## C=1 (three different prompts, 1500 tok, temp 0)", "",
      "| phase | prompt | completion tok | wall s | tok/s | finish |", "|---|---|---|---|---|---|"]
md += ["| " + " | ".join(str(x) for x in r) + " |" for r in c1_rows]
md += ["", f"C=1 tok/s mean/min/max of the 3: **{c1_stats}**.", "",
       "## C=8 (the I1 mix: 4 code + 4 prose, 2048 tok, temp 0)", "",
       "| per-slot tok/s (server lines) | min/mean/max | aggregate tok/s | wall s | tokens | finish reasons |",
       "|---|---|---|---|---|---|",
       f"| {slot_list} | {slot_mmm} | {c8_agg} | {fmt((c8 or {}).get('wall_s'), 1)} | "
       f"{(c8 or {}).get('sum_completion_tokens', '-')} | "
       f"{','.join(str(r.get('finish_reason')) for r in (c8 or {}).get('requests', []) if r.get('ok')) or '-'} |", ""]
for dev, label in DEV:
    md += [f"## {label} - sections 7..12, doorbell MoE path (ms per pass summed over layers)", "",
           "| phase | passes | passes/s | " + " | ".join(DOOR) + " |",
           "|" + "---|" * (3 + len(DOOR))]
    for ph in PHASES:
        r = res[dev].get(ph)
        if not r:
            md.append(f"| {ph} | - | - | " + " | ".join(["-"] * len(DOOR)) + " |"); continue
        md.append(f"| {ph} | {r['passes']} | {fmt(r['passes_s'], 1)} | " +
                  " | ".join(fmt(r["ms_pass"][k]) for k in DOOR) + " |")
    md += ["", f"### {label} - sections 0..6, the layer bracket (ms per pass summed over layers)", "",
           "| phase | " + " | ".join(LAYER) + " |", "|" + "---|" * (1 + len(LAYER))]
    for ph in PHASES:
        r = res[dev].get(ph)
        if not r:
            md.append("| " + ph + " | " + " | ".join(["-"] * len(LAYER)) + " |"); continue
        md.append(f"| {ph} | " + " | ".join(fmt(r["ms_pass"][k]) for k in LAYER) + " |")
    md += ["", f"### {label} - host timeline means (us; t[] = after the driver saw the doorbell) + ncpu", "",
           "| phase | " + " | ".join(HOST + POOL) + " | ncpu |", "|" + "---|" * (2 + len(HOST) + len(POOL))]
    for ph in PHASES:
        r = res[dev].get(ph)
        if not r:
            md.append("| " + ph + " | " + " | ".join(["-"] * (len(HOST) + len(POOL) + 1)) + " |"); continue
        md.append(f"| {ph} | " + " | ".join(fmt(r["host"][k], 1) for k in HOST + POOL) +
                  f" | {fmt(r['ncpu'], 1)} |")
    md.append("")
md += ["CSV row ranges per phase (line counts of sect.csv.d0 / .d1 at start/end):", "",
       "| phase | d0 start | d0 end | d1 start | d1 end |", "|---|---|---|---|---|"]
for ph in PHASES:
    m = marks.get(ph)
    if not m: md.append(f"| {ph} | - | - | - | - |"); continue
    s0, s1 = m["start"][0], m["start"][1]
    e0, e1 = m["end"][0], m["end"][1]
    md.append(f"| {ph} | {s0} | {e0} | {s1} | {e1} |")
with open(f"{REPO}/docs/lanes/I2-results.md", "w") as f:
    f.write("\n".join(md) + "\n")

# TRACKER row (next free number) + docs/lanes/LOG.md line - append only
tp = f"{REPO}/TRACKER.md"
txt = open(tp, errors="replace").read()
nums = [int(m) for m in re.findall(r"^\| (\d+) \|", txt, re.M)]
n = (max(nums) + 1) if nums else 1
wp = {dev: (res[dev].get("c8") or {}).get("ms_pass", {}).get("wait_plan") for dev, _ in DEV}
row = (f"| {n} | 11-12 | Lanes I2: C=8 MoE wait split from the engine section profile (measured) | "
       f"262144/8 slots split24 pcie0.2 + TRUSS_PROFILE_SECTIONS; C=1 x3 tok/s {c1_stats} (mean/min/max, profile ON); "
       f"C=8 agg {c8_agg} tok/s per-slot {slot_mmm}; wait_plan ms/pass summed over layers g1={fmt(wp['d0'])} g2={fmt(wp['d1'])}; "
       f"l524 524288 load-only {ST_524} hot {hot_5 or '-'} GiB; table docs/lanes/I2-results.md; raw {LOGD} |")
with open(tp, "a") as f:
    f.write(row + "\n")
now = datetime.datetime.now().strftime("%H:%M")
with open(f"{REPO}/docs/lanes/LOG.md", "a") as f:
    f.write(f"- {now} I2 window run (planner launched): main={ST_MAIN} l524={ST_524}; C=1 x3 tok/s {c1_stats}, "
            f"C=8 agg {c8_agg} tok/s (per-slot {slot_mmm}); section split per phase/GPU in docs/lanes/I2-results.md; "
            f"raw {LOGD}.\n")

with open(f"{LOGD}/done_line.txt", "w") as f:
    dl = (f"I2 DONE main={ST_MAIN} l524={ST_524} C1={c1_stats} C8agg={c8_agg} "
          f"wait_plan_ms_pass g1={fmt(wp['d0'])} g2={fmt(wp['d1'])}; table docs/lanes/I2-results.md")
    f.write(dl + "\n")
print("sections.csv + I2-results.md + TRACKER row", n, "written")
PY

DONE_LINE=$(cat "$LOGD/done_line.txt" 2>/dev/null || echo "I2 DONE arms main=$ST_MAIN l524=$ST_524; table parse failed, raw data in $LOGD")
ring "$DONE_LINE"
trap - EXIT

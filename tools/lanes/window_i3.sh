#!/usr/bin/env bash
# I3..I6 GPU window (docs/LANES-EXECUTOR.md Stages I3-I6). THE EXECUTOR ONLY WRITES THIS; the planner launches it:
#     timeout 1800 bash tools/lanes/window_i3.sh              I5 (default): mixer A/B, teacher gate + solo2, per arm
#     TEACHER=0 timeout 1800 bash tools/lanes/window_i3.sh    the I3 rerun (free gate only)
#     MODE=I6 timeout 1800 bash tools/lanes/window_i3.sh      I6: the S=8 bug hunt - FIVE arms, SIZES=8 only:
#         r1  current build teacher gate + teacher-fed solo2 (the true floor)      -> /tmp/lanes/i6/r1
#         r2  the SAME build+env again - the determinism pair (r1 vs r2 gate CSVs) -> /tmp/lanes/i6/r2
#         dmp TRUSS_XSLOT_DUMP=all: layer bisect at the first margin>0.5 step      -> /tmp/lanes/i6/dmp
#         i4  the 6ea23c8 bench (build-dsv41-i4, executor-prebuilt; else built here, CPU, background) - same gate
#         cp0 CPU_TRELLIS=0 - the I4-audit suspect (CPU-tier expert serving) A/B
#     report docs/lanes/i6-results.md (determinism verdict + per-arm sections); TRACKER/LOG written by the window.
#     MODE=I7 timeout 1800 bash tools/lanes/window_i3.sh      I7: the CPU-tier join FIX gate - three arms, SIZES=8,
#     MODE=I7b timeout 2100 bash tools/lanes/window_i3.sh      I7b: golden FIRST (GPU 1) + the DYNAMIC-split fix gate
#                                                              (a1 audit on the old meta ordering, fix, fix2), SIZES=8,
#     MODE=I7c timeout 2600 bash tools/lanes/window_i3.sh      I7c: golden FIRST + the DATA A/B (h0 HINT_K=0,
#     MODE=I7g GOLDEN=0 timeout 900 bash tools/lanes/window_i3.sh  I7g: the SPLIT A/B - ONE arm (hpa env + TRUSS_MOE_AUDIT=3): do the two solo runs' SPLIT lines differ?
#     MODE=I7h GOLDEN=0 timeout 900 bash tools/lanes/window_i3.sh  I7h: the ORDERING A/B - ONE arm (hpa env + TRUSS_DOORBELL_SERIAL=1): does forcing full ordering make dynamic exact?
#     MODE=I8 GOLDEN=0 timeout 600 bash tools/lanes/window_i3.sh   I8: MTP drafts on the cross-slot pass - ONE arm, ONE
#                                                             load: S=8 d=0 (baseline), S=4 d=1, S=2 d=3 (rows total 8
#                                                             each, MIXER=0, served env): per config pass_ms, tok/s,
#                                                             accept rate and the teacher gate -> does drafting beat 142?
#                                                              p0 PCIE_FRAC=0, d0p DYNAMIC=0, ck AUDIT=2), SIZES=8,
#         d0 (CPU_DYNAMIC=0 control), fix and fix2 (the fixed build twice). Gate: fix AND fix2 solo2
#         max_logit_diff < 0.1; then golden 7 configs twice + byte-compare on build-i7g/engine_golden (GOLDEN=1
#         default; its OWN libtruss.so - build-dsv41's live one is never touched). report docs/lanes/i7-results.md.
#
# I4 (the default here): the bench runs the NON-CASCADING gate - every step feeds BOTH arms the solo arm's token - and
#   logs per row and step both argmax ids, the solo top1-top2 margin and the max |logit diff| ($LOGD/xslot-gate.csv).
#   DUMP=all then replays BOTH arms to the gate's first mismatching step k (and k-1 as the control) and captures each
#   row's residual after EVERY layer: the bench prints max |solo - batched| per layer (the first layer over 1e-2 names
#   the block) and writes the raw rows to $LOGD/dump/. Raw data /tmp/lanes/i4, report docs/lanes/I4-results.md, so the
#   I3 run in /tmp/lanes/i3 is never overwritten (the W2-fix lesson).
#
# IT BUILDS NOTHING AND ONLY RUNS THE BENCH. Build first, on CPU, while the server is live:
#     cmake --build build-dsv41 --target tk-bench-xslot -j 8      (check `nproc` load; leave cores for the server)
#
# Never touches GPUs 0,3 (rented): CUDA_VISIBLE_DEVICES=1,2 and nothing else. The only pm2 action is the stop/start
# pair for truss-x31-2gpu; finish() runs on EVERY exit path so the live server never stays down.
#
# DOORBELL CHANGE (as in I2): the executor's /tmp is private to its sandbox, so this window rings by appending to
# $REPO/docs/lanes/doorbell.txt, NOT /tmp/lanes/doorbell.
#
# Why: I2 measured that at C=8 a slot's pass costs the same as at C=1 (GPU 2 over its 24 layers: rows=1 moe_total
# 6.05 ms / mixer 2.95; rows=8 moe_total 14.88 / mixer 3.59) - rows are cheap, passes are expensive (6105 passes in
# 112.7 s with only 2 in flight). So the engine change is: one pass carrying rows of SEVERAL slots. That is
# Pipeline::xrows + Options::xslot (TRUSS_XSLOT, default off, golden unchanged) and the per-row slot/position path in
# the three stateful blocks (attn_dsa.cu, gdn.cu, ple.cu). This window MEASURES it: S = 1, 2, 4, 8 slots, one real
# prompt each, greedy argmax, NO drafts and no MTP.
#
# Flow: preflight (GPUs 1,2 visible; job-capped canary; model + 8 prompt .i32 files; the bench binary EXISTS - this
#   window never compiles; pm2 app listed; no stale tk-bench-xslot) -> pm2 stop truss-x31-2gpu -> wait_ram +
#   CAP_GB=cap_gib (abort the arm below 56) -> ONE bench process under job-capped ${CAP_GB}G with the SERVED env
#   (split 24 on device 1, pcie 0.2, act fp16, kv int8, expert 13 GB, 22 CPU threads, n-ctx 196608, chunk 8192,
#   TRUSS_SLOTS=8) plus TRUSS_XSLOT=1 and TRUSS_PROFILE_SECTIONS=1 TRUSS_SECT_CSV=$LOGD/sect.csv ->
#   restore (pm2 start + health + 275 W) -> OFFLINE (CPU only): parse the bench's stdout and the per-stage CSV line
#   ranges it marked -> docs/lanes/I3-results.md + TRACKER row + docs/lanes/LOG.md -> doorbell I3 DONE.
#
# READ THE MIXER NUMBER THIS WAY: the state-touching kernels (DSA rope/prepare/select/attention, GDN conv/delta-rule,
# PLE gather/hist) run once PER ROW inside a cross-slot pass (existing kernels at T=1, bit-exact against the solo
# path), so the mixer section at S=8 carries S x the launches of a solo pass. The batched half - quant, the dense
# projections, the MoE, the HC mixes and the head - is where I2 put the cost, and that half is genuinely batched.
#
# DEVIATIONS from the brief (all flagged in the doorbell line):
#  * The brief's data/prompt_code4k.i32 does not exist; the 8 DIFFERENT REAL prompts are the E2/W1 stage-1 ids
#    /home/green-gpu/lanes-e2/w1/in/P1_lane_{1..8}.i32, truncated to the first 1024 ids each (plen).
#  * The correctness gate is row r's token at each step vs the SAME SLOT decoding alone from the same prompt - 64
#    steps per slot, printed as "gate rows=... mismatches=..." plus the first mismatch's row/step/tokens.
#  * profile.cc writes ONE FILE PER STAGE: TRUSS_SECT_CSV=.../sect.csv becomes sect.csv.d0 = GPU 1 (x16, 24 layers)
#    and sect.csv.d1 = GPU 2 (x8, the rest), same mapping as I2. The bench prints the line count of both at every
#    phase boundary, which is what slices the per-stage, per-S, per-arm sections.
#  * Every tok/s here is measured WITH TRUSS_PROFILE_SECTIONS=1 (event record + one sync + CSV per pass per stage);
#    compare against I2's C=1/C=8 (profile ON) and I1b a5 (profile OFF), not against the live server.
#  * The window itself writes I3-results.md + TRACKER + LOG after the restore (measured values only).

set -euo pipefail
REPO=/home/green-gpu/trellis-kernel
TEACHER=${TEACHER:-1}                    # I4/I5: the non-cascading teacher gate (0 reruns the I3 free gate)
DUMP=${DUMP:-none}                       # TRUSS_XSLOT_DUMP: none (I5 default) | all | a comma list of GLOBAL layers
# I6: MODE=I6 runs the S=8 bug hunt - the same gate TWICE (determinism or race), the layer dump at the first
# margin>0.5 step, the SAME gate on a 6ea23c8 build (present there or not) and a CPU_TRELLIS=0 A/B. Everything
# else (restore, budget, report machinery) is shared with I5 mode, which stays the default.
# I7: MODE=I7 gates the CPU-tier handshake FIX (docs/lanes/i7-notes.md): d0 (CPU_DYNAMIC=0, the suspect-(c)
# control), fix and fix2 (the fixed build twice). Gate: fix AND fix2 solo2 max_logit_diff < 0.1; golden 7/7
# (GOLDEN=1 default, engine_golden from build-i7g - its OWN libtruss.so, build-dsv41's live one is never touched).
# I8: MODE=I8 runs the MTP-drafts-on-the-cross-slot-pass question (BRIEF-I8): ONE arm, ONE load, SIZES=8,4,2 with
# DRAFTS=0,1,3 (8 rows every pass), MIXER=0, served env, no golden.
# I10: MODE=I10 runs the TWO-GROUP PING-PONG (BRIEF-I10): ONE arm, ONE load, SIZES=8, served env, MIXER=1. The bench
# measures arm=xrows (one 8-row pass) and arm=pp2 (groups of 4 rows on two threads, so stage 0 of B overlaps stage 1
# of A) in the SAME process, both teacher-gated. GPU budget: the bench is capped to ARM_TMAX (default 330 s <= 6 min).
MODE=${MODE:-I5}
if [ "$MODE" = I6 ]; then TAG=I6; LOWER=i6; elif [ "$MODE" = I7 ]; then TAG=I7; LOWER=i7; elif [ "$MODE" = I7b ]; then TAG=I7b; LOWER=i7b; elif [ "$MODE" = I7c ]; then TAG=I7c; LOWER=i7c; elif [ "$MODE" = I7g ]; then TAG=I7g; LOWER=i7g; elif [ "$MODE" = I7h ]; then TAG=I7h; LOWER=i7h; elif [ "$MODE" = I8 ]; then TAG=I8; LOWER=i8; elif [ "$MODE" = I10 ]; then TAG=I10; LOWER=i10; elif [ "$MODE" = I10b ]; then TAG=I10b; LOWER=i10b; elif [ "$MODE" = I10c ]; then TAG=I10c; LOWER=i10c; else
    if [ "$TEACHER" = 1 ]; then TAG=I5; LOWER=i5; else TAG=I3; LOWER=i3; fi
fi
LOGD=${LOGD:-/tmp/lanes/$LOWER}          # one directory per run; each arm gets $LOGD/<arm-name>
RESULTS=${RESULTS:-$REPO/docs/lanes/$LOWER-results.md}
# I5: the mixer A/B. TRUSS_XSLOT_MIXER=1 is the batched mixer (one launch per kernel for the whole chunk, each row
# indexing its own slot's state on the device); 0 is the I3 path (one kernel call per row). Both arms run the SAME
# bench, sizes and env, so the only difference between the two logs is the mixer. MIXERS="1" runs one arm only.
MIXERS=${MIXERS:-"1 0"}
SOLO2=${SOLO2:-1}                        # I5 step 2: the solo arm a second time = the noise floor (needs --teacher)
# I6: the 6ea23c8 bench (the I4 build). The executor prebuilds it CPU-only at build-dsv41-i4; if it is missing the
# window builds it itself, in the background, from a worktree under $LOGD (CPU only - the window still runs no GPU work).
BENCH_I4=${BENCH_I4:-$REPO/build-dsv41-i4/tk-bench-xslot}
if [ "$MODE" = I6 ] || [ "$MODE" = I7 ] || [ "$MODE" = I7b ] || [ "$MODE" = I7c ] || [ "$MODE" = I7g ] || [ "$MODE" = I7h ]; then SIZES_DEFAULT=8; elif [ "$MODE" = I8 ]; then SIZES_DEFAULT=8,4,2; elif [ "$MODE" = I10 ] || [ "$MODE" = I10b ] || [ "$MODE" = I10c ]; then SIZES_DEFAULT=8; else SIZES_DEFAULT=1,2,4,8; fi
DRAFTS=${DRAFTS:-0,1,3}                    # I8: drafts per size (parallel to SIZES): S=8 d=0, S=4 d=1, S=2 d=3
GOLDEN=${GOLDEN:-1}                        # I7: run tests/golden/run.sh twice with the fixed build and compare (7 configs)
BENCH_GOLDEN=${BENCH_GOLDEN:-$REPO/build-i7g/engine_golden}   # links its OWN libtruss.so (build-i7g), never build-dsv41's
# I8 paths (BRIEF-I8-mtp-paths, 11-13 05:55). GOLDEN (run.sh MTP=): the restored Oct 14 original at
# 20261014_engine_refactor/data/mtp_slice8.gguf (cp'd back from /mnt/hdd, cmp identical; the run.sh default).
# The regenerated .i7b-data/mtp_slice8.gguf was BROKEN (header first string length = garbage) and is deleted.
# I8/xslot runs the FULL 48-layer model, so its --mtp drafter is the live server's x3k3 file: the slice is
# renumbered blk.8 (truss.mtp.layer 8) for the 8-layer golden test model and is wrong for the full model.
MTP_SLICE=${MTP:-$HOME/ML_projects/flashnext/20261014_engine_refactor/data/mtp_slice8.gguf}
MTP_FULL=${MTP_FULL:-$HOME/ML_projects/flashnext/20260930_truss_tg/data/mtp_x3/flashnext-mtp-x3k3.gguf}
export TEACHER DUMP LOGD RESULTS
DB=$REPO/docs/lanes/doorbell.txt      # the NEW doorbell path (the executor's /tmp is private)
D=$HOME/ML_projects/flashnext
MODEL=$D/20261003_x31/data/flashnext-x31-00001-of-00002.gguf
USAGE=$REPO/data/usage_strata_rank.f32
PIND=/home/green-gpu/lanes-e2/w1/in
BENCH=$REPO/build-dsv41/tk-bench-xslot
STEPS=${STEPS:-$([ "${MODE:-}" = I10c ] && echo 32 || echo 64)}   # I10c: 32 steps x 8 rows = 256 teacher rows per arm, and the hst config is ~2.4x slower (docs/lanes/i7ij-results.md)
NCTX=${NCTX:-$([ "${MODE:-}" = I10b ] || [ "${MODE:-}" = I10c ] && echo 65536 || echo 196608)}   # I10b/I10c: the shorter context is what pays for the bigger expert budget (i10-notes.md (e))
CHUNK=${CHUNK:-8192}
PLEN=${PLEN:-1024}
WARM=${WARM:-8}
SIZES=${SIZES:-$SIZES_DEFAULT}
SECT0=$LOGD/sect.csv.d0               # stage 0 = GPU 1 (x16): layers 0-23
SECT1=$LOGD/sect.csv.d1               # stage 1 = GPU 2 (x8): layers 24.., head
CAP_GB_MAX=${CAP_GB_MAX:-84}   # I10: env-overridable (it was hard-wired, so CAP_GB_MAX=... had no effect)

mkdir -p "$LOGD"
exec 2>&1
say() { echo "[$(date +%H:%M:%S)] $*"; }
ring() { RANG=1; mkdir -p "$(dirname "$DB")" 2>/dev/null || true; echo "$(date +%H:%M) $*" >> "$DB"; say "rang: $*"; }
lines_of() { local f=$1; [ -f "$f" ] && wc -l < "$f" || echo 0; }

cap_gib() {   # ceiling from the RAM free right now (job-capped refuses above MemAvailable - 12 GiB)
    local av=$(( $(awk '/MemAvailable/{print $2}' /proc/meminfo) / 1048576 ))
    local c=$(( av - 16 ))   # the guard margin (12 GiB) plus room for a renter
    [ "$c" -gt "$CAP_GB_MAX" ] && c=$CAP_GB_MAX
    echo "$c"
}

wait_ram() {   # I1b/I2: job-capped's preflight REFUSES (exit 75) while the PREVIOUS server's RAM is not back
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
if [ -z "${I3_NO_SELF_TIMEOUT:-}" ]; then
    export I3_NO_SELF_TIMEOUT=1
    exec timeout --preserve-status 1800 bash "$0" "$@"
fi
DEADLINE=$(( $(date +%s) + 1700 ))
remain() { echo $(( DEADLINE - $(date +%s) )); }

RANG=0
STOPPED=0
BENCH_PID=""
BUILD_I4_PID=""          # I6: the background 6ea23c8 CPU build (its own process group, killed on any exit path)
finish() {
    local rc=$?
    if [ -n "$BENCH_PID" ]; then           # our own bench only; NEVER the pm2 server
        kill -TERM "$BENCH_PID" 2>/dev/null || true
        for _ in $(seq 1 20); do kill -0 "$BENCH_PID" 2>/dev/null || break; sleep 1; done
        BENCH_PID=""
    fi
    if [ -n "$BUILD_I4_PID" ]; then        # I6: the CPU-only cmake/ninja group, never anything on the GPU
        kill -TERM -- "-$BUILD_I4_PID" 2>/dev/null || kill -TERM "$BUILD_I4_PID" 2>/dev/null || true
        BUILD_I4_PID=""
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
        ring "$TAG BLOCKED rc=$rc see $LOGD (window aborted; server restored)"
    fi
}
trap finish EXIT
trap 'exit 143' TERM INT

# ---- W1-debug lesson: job-capped uses systemd-run --user; a bare shell has no bus ------------------------
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=$XDG_RUNTIME_DIR/bus}"

# ---- preflight ------------------------------------------------------------------------------------------
nvidia-smi -L | grep -q "GPU 1" && nvidia-smi -L | grep -q "GPU 2" || { ring "$TAG BLOCKED nvidia-smi cannot see GPUs 1,2"; exit 1; }
test -x "$HOME/bin/job-capped" || { ring "$TAG BLOCKED ~/bin/job-capped missing"; exit 1; }
~/bin/job-capped 24G /bin/true || { ring "$TAG BLOCKED job-capped canary rc=$? (75 = not enough RAM free; 137 = cap unit; 1/75 = no systemd user bus)"; exit 1; }
say "job-capped canary ok"
test -f "$MODEL" || { ring "$TAG BLOCKED model $MODEL missing"; exit 1; }
test -f "$USAGE" || { ring "$TAG BLOCKED usage file $USAGE missing"; exit 1; }
test -x "$BENCH" || { ring "$TAG NEED tk-bench-xslot is not built (run: cmake --build build-dsv41 --target tk-bench-xslot -j 8) - this window builds nothing"; exit 1; }
if [ "$MODE" = I8 ]; then test -f "$MTP_FULL" || { ring "$TAG BLOCKED mtp drafter $MTP_FULL missing"; exit 1; }; fi
PROMPTS=""
for i in 1 2 3 4 5 6 7 8; do
    f=$PIND/P1_lane_$i.i32
    test -f "$f" || { ring "$TAG BLOCKED prompt $f missing"; exit 1; }
    PROMPTS="$PROMPTS${PROMPTS:+,}@$f"
done
pm2 list | grep -q "truss-x31-2gpu" || { ring "$TAG BLOCKED pm2 app truss-x31-2gpu not listed"; exit 1; }
pgrep -f "tk-bench-xslot" >/dev/null 2>&1 && { ring "$TAG BLOCKED a stale tk-bench-xslot is still running"; exit 1; }
curl -s -m 3 http://127.0.0.1:8113/health | grep -q '"status": *"ok"' && say "live server healthy before the window" \
    || say "WARNING: :8113 not healthy before the window (proceeding; finish() still restores via pm2)"
sudo -n nvidia-smi -i 1 -pl 250 | tail -1
sudo -n nvidia-smi -pl 250 -i 2 | tail -1
cd "$REPO"

# ---- pm2 stop (the only window allowed to) + the RAM ceiling --------------------------------------------
pm2 stop truss-x31-2gpu >>"$LOGD/pm2.log" 2>&1; STOPPED=1
sleep 5   # the server's ~33 GiB of anon goes back to the pool before the cap is read from MemAvailable
CAP_GB=$(cap_gib)
say "ceiling right now ${CAP_GB}G (MemAvailable $(awk '/MemAvailable/{printf "%.0f", $2/1048576}' /proc/meminfo) GiB)"

ST_BENCH=NOT_RUN
# The arm list: "<name>:<mixer>:<dump>:<solo2>:<bench>:<cpu_trellis>[:<cpu_dynamic>]". I5 = the mixer A/B (unchanged).
# I6 = the S=8 bug hunt, five arms, all SIZES=8 (the bug is S=8-only):
#   r1  current build, mixer=1, teacher gate + the teacher-fed solo2 floor      (gate log #1)
#   r2  the SAME again - compare r1/r2 gate CSVs: same row/step/tokens = DETERMINISTIC, moved = RACE
#   dmp current build, TRUSS_XSLOT_DUMP=all -> layer bisect at the first margin>0.5 step (row 5 step 4)
#   i4  the 6ea23c8 bench, same prompts/steps/env -> present there or not (old bench: no --solo2 flag)
#   cp0 CPU_TRELLIS=0 - the I4-audit suspect (CPU-tier expert serving): bug gone => localized to the CPU tier
# I7 = the CPU-tier handshake fix gate, three arms, SIZES=8, all with the teacher gate + teacher-fed solo2:
#   d0   CPU_DYNAMIC=0 - the suspect-(c) control: with the fix it should read like fix; without, like r1 (MOVED bug)
#   fix  the fixed build (spin_add_mapped join, docs/lanes/i7-notes.md)
#   fix2 the fix again - the pair must AGREE and both must have solo2 max_logit_diff < 0.1 (the gate)
ARM_TMAX=${ARM_TMAX:-}           # I10c FIX: the bench's own timeout ceiling. EMPTY here = "the MODE decides" (a mode
                                 # branch below does ${ARM_TMAX:-330}); with 100000 set here first those defaults were
                                 # inert and I10b's bench ran uncapped (timeout=1651s in /tmp/lanes/i10b.out)
AMODE_EXTRA=()                   # I10: extra env for EVERY arm of this mode (the per-arm AEXTRA sits on top)
if [ "$MODE" = I6 ]; then
    ARMS=${ARMS:-"r1:1:none:1:cur:1 r2:1:none:0:cur:1 dmp:1:all:0:cur:1 i4:1:all:0:i4:1 cp0:1:none:0:cur:0"}
    ARM_MIN_FIRST=480; ARM_MIN_LATER=300; ARM_TOFF=40
elif [ "$MODE" = I7 ]; then
    ARMS=${ARMS:-"d0:1:none:1:cur:1:0 fix:1:none:1:cur:1:1 fix2:1:none:1:cur:1:1"}
    ARM_MIN_FIRST=480; ARM_MIN_LATER=300; ARM_TOFF=40
elif [ "$MODE" = I7b ]; then
    # I7b = the DYNAMIC-split fix gate. Spec fields 8/9: TRUSS_META_ORDER / TRUSS_MOE_AUDIT.
    #   a1   audit on + the OLD meta ordering (TRUSS_META_ORDER=0): MOE_AUDIT must print the first violation
    #   fix  the meta_up fix (fetch reports an unordered meta upload as a copy), DYNAMIC=1
    #   fix2 the fix again - both solo2 max_logit_diff < 0.1 (the gate), ms/pass reported
    ARMS=${ARMS:-"a1:1:none:1:cur:1:1:0:1 fix:1:none:1:cur:1:1:1:0 fix2:1:none:1:cur:1:1:1:0"}
    ARM_MIN_FIRST=480; ARM_MIN_LATER=300; ARM_TOFF=40
elif [ "$MODE" = I7c ]; then
    # I7c = the A/B that localizes the DATA bug (the plan is provably right - audit 0 violations - yet solo2 is 20):
    # spec fields 10/11 = TRUSS_HINT_K / TRUSS_PCIE_FRAC (empty: the served 3 / 0.2).
    #   h0   HINT_K=0, DYNAMIC=1 - kills hint/prefetch allocations and their evictions: gone => the hints did it
    #   p0   PCIE_FRAC=0, DYNAMIC=1 - no PCIe copies at all (demand copies die too, the store runs copy-free)
    #   d0p  DYNAMIC=0 - re-confirm EXACT on this exact binary (the control)
    #   a0   ADMIT_IDLE=0 - the claim/admit path OFF (planner hint: it is the only dynamic-only code)
    #   ck   TRUSS_MOE_AUDIT=2 - before the plan: first+last 4 KiB of every routed slot vs the host copy (sampled
    #        one layer per stage per pass); a mismatch prints slot/expert/seq/how the slot was filled
    ARMS=${ARMS:-"h0:1:none:1:cur:1:1:1:0:0: p0:1:none:1:cur:1:1:1:0::0 d0p:1:none:1:cur:1:0:1:0:: a0:1:none:1:cur:1:1:1:0:::0 ck:1:none:1:cur:1:1:1:2::"}
    ARM_MIN_FIRST=420; ARM_MIN_LATER=270; ARM_TOFF=30
elif [ "$MODE" = I7g ]; then
    # I7g = the SPLIT A/B: does the per-call CPU/GPU split itself differ between the two teacher-fed solo runs?
    # ONE arm, the hpa env (HINT_K=0 PCIE_FRAC=0 ADMIT_IDLE=0, DYNAMIC=1 - the copy/claim paths off) +
    # TRUSS_MOE_AUDIT=3: every MoE call prints "SPLIT seq l n_cpu mask0 mask1 hash(to_cpu,gpu_ids)" after the split
    # (at most TRUSS_MOE_AUDIT_LINES=4096 per run); the bench writes run 1's lines to $AD/solo-a.stderr and run 2's
    # to $AD/solo-b.stderr; the report diffs them per layer and finds the first step whose logits moved.
    ARMS=${ARMS:-"hpa:1:none:1:cur:1:1:3:0:0:0"}
    ARM_MIN_FIRST=420; ARM_MIN_LATER=270; ARM_TOFF=30
elif [ "$MODE" = I7h ]; then
    # I7h = the ORDERING A/B: I7g measured SPLIT_IDENTICAL with the logits still moving from step 0 (row 0, 0.955) -
    # an ordering race the static mode's slack hides? ONE arm, the hpa env + TRUSS_DOORBELL_SERIAL=1: every layer's
    # wait_plan also waits for go (need_copy = seq always, go signaled even with no copies) AND the copies wait
    # behind a compute-stream event recorded by run_doorbell before that pass's wait_plan. Bisect values for field
    # 13 if needed: 2 = go wait only, 4 = compute gate only (same binary, two arms).
    ARMS=${ARMS:-"ser:1:none:1:cur:1:1:1:0:0:0:0:1"}
    ARM_MIN_FIRST=420; ARM_MIN_LATER=270; ARM_TOFF=30
elif [ "$MODE" = I8 ]; then
    # I8 = MTP drafts on the cross-slot pass (BRIEF-I8). ONE arm, ONE load: SIZES=8,4,2 with DRAFTS=0,1,3 (rows total
    # 8 each). MIXER=0: a tentative cross-slot pass runs the per-row state path. The d=0 config is the xrows baseline
    # in the same run; the d>0 configs print arm=mtp pass_ms/tok_s_agg/accept_rate + the mtp gate (emitted tokens vs
    # the solo reference, teacher-resynced). Served env: dynamic on, hints on, no solo2, no golden.
    ARMS=${ARMS:-"dr:0:none:0:cur:1:1"}
    ARM_MIN_FIRST=420; ARM_MIN_LATER=270; ARM_TOFF=30
elif [ "$MODE" = I10 ]; then
    # I10 = the two-group ping-pong (BRIEF-I10). ONE arm, ONE load, SIZES=8, served env, MIXER=1: the bench measures
    # arm=xrows (one 8-row pass) AND arm=pp2 (group A = slots 0-3, group B = slots 4-7, one thread each, so stage 0
    # of B runs while stage 1 of A runs) in the same process, each group feeding its own token, both teacher-gated.
    # Spec: name pp, mixer 1, no dump, no solo2, current bench, CPU_TRELLIS=1, CPU_DYNAMIC=1. No golden (the engine
    # change is behind Options::xslot_pp2, default off, and the bench is the only caller of xrows(pp2)).
    ARMS=${ARMS:-"pp:1:none:0:cur:1:1"}
    ARM_MIN_FIRST=360; ARM_MIN_LATER=300; ARM_TOFF=30
    ARM_TMAX=${ARM_TMAX:-330}       # the bench itself never runs longer than 5.5 min (the brief's window is <= 6)
    GOLDEN=0
    AMODE_EXTRA=("TRUSS_XSLOT_PP2=1")   # the engine switch the --pp2 arm needs (Options::xslot_pp2)
elif [ "$MODE" = I10b ]; then
    # I10b = the pp2 ping-pong AGAIN, one arm and one load, after the correctness fix (docs/lanes/i10-notes.md (d)):
    # pp2 now forces the I7h ring copy gate (MoeOptions::copy_gate from Options::xslot_pp2), because with two driver
    # threads on one stage the copies for the later pass used to overwrite a ring slot the earlier pass's queued
    # kernels had not read. The bench also checks per group that the token it fed is that group's own previous argmax
    # (host-side, "pp2 feed check"). One load at NCTX=65536 with TRUSS_EXPERT_GB=${ARM_EXPERT_GB:-18} - the budget
    # that fits BOTH 24 GB cards with 600 MB spare (i10-notes.md (e)); the KV the shorter context saves pays for it.
    ARMS=${ARMS:-"pp:1:none:0:cur:1:1"}
    ARM_MIN_FIRST=360; ARM_MIN_LATER=300; ARM_TOFF=30
    ARM_TMAX=${ARM_TMAX:-330}       # one arm, one load: the bench itself stays under 6 min
    GOLDEN=0
    AMODE_EXTRA=("TRUSS_XSLOT_PP2=1")
    ARM_EXPERT_GB=${ARM_EXPERT_GB:-18}
    NCTX_I10B=1   # the default came from the NCTX line above (65536 for this mode only)
elif [ "$MODE" = I10c ]; then
    # I10c = the A/B that LOCALIZES pp2's error (BRIEF-I10c): pp2 was 49/512 teacher mismatches (max logit diff 21.8)
    # WITH the I10b ring copy gate, so the ring slot was not the (only) cause. TWO arms, one load each, no golden:
    #   x0  pp2 in the hst config (docs/lanes/i7ij-results.md: HINT_K=0 PCIE_FRAC=0 ADMIT_IDLE=0 TRUSS_SPLIT_T=0) -
    #       no PCIe copies at all, no hint prefetch, no claim/admit, and the prefill split off, so the store is
    #       copy-free and the CPU/GPU placement is timing-independent. EXACT => the bug is in the copies, the hints
    #       or the dynamic split (docs/lanes/i10-notes.md (f): prefetch_hint / claim / admit_step / pin_step write the
    #       ring on the copy stream with NO gate, and fetch()'s eviction protects only ONE layer). Still ~49 => it is
    #       in the CPU-tier staging or in something per-stage that is not the ring.
    #   x1  x0 + TRUSS_DOORBELL_SERIAL=1 (I7h: every layer also waits for `go`, and the copies wait behind
    #       run_doorbell's own compute event) - the fully ordered doorbell path. x0 bad, x1 exact => ordering inside
    #       the per-layer Bell (one ids/x/y/mids buffer + one plan/go/cpu_done word per layer, shared by both groups).
    # Both arms are the SAME bench, prompts, steps and env; the only difference is TRUSS_DOORBELL_SERIAL.
    # STEPS=32 (256 teacher rows: 0 vs ~25 separates the answers) because hst is ~2.4x slower than the served env.
    ARMS=${ARMS:-"x0:1:none:0:cur:1:1:::0:0:0: x1:1:none:0:cur:1:1:::0:0:0:1"}   # 13 fields: ...:AIDLE:ASERIAL
    ARM_MIN_FIRST=230; ARM_MIN_LATER=180; ARM_TOFF=30
    ARM_TMAX=${ARM_TMAX:-150}       # the brief: <= 150 s per arm, <= 6 min of bench for the whole window
    GOLDEN=0
    AMODE_EXTRA=("TRUSS_XSLOT_PP2=1" "TRUSS_SPLIT_T=0")   # the pp2 switch + the deterministic prefill split
    ARM_EXPERT_GB=${ARM_EXPERT_GB:-18}                    # same residency as I10b, so the numbers compare
else
    _CT=${CPU_TRELLIS:-1}
    ARMS=""
    for MIXER in $MIXERS; do ARMS="$ARMS${ARMS:+ }m$MIXER:$MIXER:$DUMP:$SOLO2:cur:$_CT"; done
    ARM_MIN_FIRST=600; ARM_MIN_LATER=420; ARM_TOFF=60
fi
NARM=$(echo $ARMS | wc -w)

# I6: the 6ea23c8 build for the i4 arm. Reuse the executor's prebuilt binary if present; else build it NOW in the
# background (CPU only - no CUDA call), overlapping the first arms. Own process group so finish() can kill it.
if [ "$MODE" = I6 ] && [ ! -x "$BENCH_I4" ]; then
    say "i4 arm: $BENCH_I4 not prebuilt - building 6ea23c8 in the background (CPU only, log $LOGD/i4build.log)"
    setsid bash -c "git -C '$REPO' worktree add '$LOGD/wt-i4' 6ea23c8 &&
        cmake -S '$LOGD/wt-i4' -B '$LOGD/build-i4' -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 \
            -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.6/bin/nvcc -DTRUSS_LLAMA_REF=OFF &&
        cmake --build '$LOGD/build-i4' --target tk-bench-xslot -j 8" > "$LOGD/i4build.log" 2>&1 &
    BUILD_I4_PID=$!
fi

# ---- I7b/I7c: golden FIRST, while pm2 is stopped and the GPUs are ours: GPU 1 ONLY, twice, byte-compare --------
# (I7 ran it last, on GPUs 1,2, and it read 20.78 GiB already in use -> invalid. Same build-i7g binary.)
# I7b ran it with GT floored at 120s: one run.sh pass over all 10 configs needs ~6-8 min, so only the first four
# (base q8 cold cold_q8) finished before the timeout killed the pass - cpu kv8_slots split and the three mtp
# configs never ran. Budget fixed here: floor 240, cap 540.
GOLDEN_LINE="n/a"
if { [ "$MODE" = I7b ] || [ "$MODE" = I7c ]; } && [ "$GOLDEN" = 1 ]; then
    if [ -x "$BENCH_GOLDEN" ]; then
        GT=$(( ($(remain) - 1500) / 2 )); if [ "$GT" -gt 540 ]; then GT=540; elif [ "$GT" -lt 240 ]; then GT=240; fi
        say "I7b golden FIRST: run.sh on $REPO/build-i7g twice + byte-compare (GPU 1 only, <=${GT}s each, MTP=${MTP_SLICE#$REPO/})"
        env CUDA_VISIBLE_DEVICES=1 CUDA_DEVICE_ORDER=PCI_BUS_ID MTP="$MTP_SLICE" timeout "$GT" \
            bash "$REPO/tests/golden/run.sh" "$REPO/build-i7g" "$LOGD/golden-a" > "$LOGD/golden-a.log" 2>&1 || true
        env CUDA_VISIBLE_DEVICES=1 CUDA_DEVICE_ORDER=PCI_BUS_ID MTP="$MTP_SLICE" timeout "$GT" \
            bash "$REPO/tests/golden/run.sh" "$REPO/build-i7g" "$LOGD/golden-b" > "$LOGD/golden-b.log" 2>&1 || true
        bash "$REPO/tests/golden/run.sh" compare "$LOGD/golden-a" "$LOGD/golden-b" > "$LOGD/golden-compare.log" 2>&1 || true
        G_OKA=$(grep -c "^ok " "$LOGD/golden-a.log" 2>/dev/null || true)
        G_OKB=$(grep -c "^ok " "$LOGD/golden-b.log" 2>/dev/null || true)
        G_ID=$(grep -c "^IDENTICAL " "$LOGD/golden-compare.log" 2>/dev/null || true)
        G_DF=$(grep -c "^DIFFER " "$LOGD/golden-compare.log" 2>/dev/null || true)
        GOLDEN_LINE="${G_ID} identical, ${G_DF} differ, ok ${G_OKA}/${G_OKB} (configs: $(awk '$1 == "ok" || $1 == "FAIL" {printf "%s ", $2}' "$LOGD/golden-a.log" 2>/dev/null))"
    else
        GOLDEN_LINE="n/a (no $BENCH_GOLDEN - build it on CPU: cmake --build $REPO/build-i7g --target engine_golden)"
    fi
    say "I7b golden: $GOLDEN_LINE"
fi

: > "$LOGD/arms.txt"           # "<arm> <status> <logdir>" per arm, read by the report step
for SPEC in $ARMS; do
    IFS=: read -r NAME MIXER ADUMP ASOLO2 ABENCH ACT ADYN AORDER AAUDIT AHINTK AFRAC AIDLE ASERIAL <<< "$SPEC"
    ADYN=${ADYN:-${CPU_DYNAMIC:-1}}   # I7: per-arm CPU_DYNAMIC (the 7th spec field); other modes keep the global default
    AEXTRA=(${AMODE_EXTRA[@]+"${AMODE_EXTRA[@]}"})   # I7b/I7c per-arm switches: 8 META_ORDER, 9 MOE_AUDIT, 10 HINT_K, 11 PCIE_FRAC, 12 ADMIT_IDLE; I7h: 13 DOORBELL_SERIAL; I10: the mode's own extras
    [ -n "${AORDER:-}" ] && AEXTRA+=("TRUSS_META_ORDER=$AORDER")
    [ -n "${AAUDIT:-}" ] && AEXTRA+=("TRUSS_MOE_AUDIT=$AAUDIT")
    [ -n "${AHINTK:-}" ] && AEXTRA+=("TRUSS_HINT_K=$AHINTK")
    [ -n "${AFRAC:-}" ] && AEXTRA+=("TRUSS_PCIE_FRAC=$AFRAC")
    [ -n "${AIDLE:-}" ] && AEXTRA+=("TRUSS_ADMIT_IDLE=$AIDLE")
    [ -n "${ASERIAL:-}" ] && AEXTRA+=("TRUSS_DOORBELL_SERIAL=$ASERIAL")
    [ "$ABENCH" = i4 ] && ABENCH="$BENCH_I4" || ABENCH="$BENCH"
    if [ "$NAME" = i4 ] && [ ! -x "$ABENCH" ]; then         # join the background build before this arm
        [ -n "$BUILD_I4_PID" ] && { say "i4 arm: waiting for the background build (pid $BUILD_I4_PID)";
                                    wait "$BUILD_I4_PID" || true; BUILD_I4_PID=""; }
    fi
    if [ "$NAME" = i4 ] && [ ! -x "$ABENCH" ]; then
        ST_BENCH="$ST_BENCH NOBUILD_i4"
        echo "i4 NOBUILD $LOGD/i4" >> "$LOGD/arms.txt"
        say "i4 arm SKIP: the 6ea23c8 build is not there (see $LOGD/i4build.log)"
        continue
    fi
    if [ "$(remain)" -lt "$ARM_MIN_FIRST" ]; then
        ST_BENCH="$ST_BENCH SKIPPED_$NAME"
        echo "$NAME SKIPPED $LOGD/$NAME" >> "$LOGD/arms.txt"
        say "arm $NAME SKIPPED (only $(remain)s left of the window budget, needs ${ARM_MIN_FIRST}s)"
        continue
    fi
    AD="$LOGD/$NAME"                       # one log + sect directory per arm: the bench's marks count from 0
    mkdir -p "$AD"
    rm -f "$AD/sect.csv.d0" "$AD/sect.csv.d1" "$AD/sect.csv"
    CAP_GB=$(cap_gib)
    say "arm $NAME: ceiling ${CAP_GB}G (MemAvailable $(awk '/MemAvailable/{printf "%.0f", $2/1048576}' /proc/meminfo) GiB)"
    if [ "$CAP_GB" -lt 56 ]; then
        ST_BENCH="$ST_BENCH SKIP_RAM_$NAME"
        echo "$NAME SKIP_RAM $AD" >> "$LOGD/arms.txt"
        say "arm $NAME SKIP_RAM (cap ${CAP_GB}G < 56G)"
        continue
    fi
    # the served env (selfopt_brain_2gpu.sh) + the stage's own switches. GPUs 1,2 ONLY.
    BARGS=("$MODEL" "$PROMPTS" "$STEPS" "$NCTX" "$CHUNK" "$USAGE" "$SIZES" "$PLEN" "$WARM")
    [ "$TEACHER" = 1 ] && BARGS+=(--teacher)
    [ "$ASOLO2" = 1 ] && [ "$TEACHER" = 1 ] && BARGS+=(--solo2)   # the noise floor (I6: teacher-fed), gate's columns
    if [ "$MODE" = I8 ]; then BARGS+=(--drafts="$DRAFTS" --mtp="$MTP_FULL"); fi   # I8: the MTP drafter (full-model x3k3) + draft counts
    if [ "$MODE" = I10 ] || [ "$MODE" = I10b ] || [ "$MODE" = I10c ]; then BARGS+=(--pp2); fi   # I10: the extra arm - two groups of S/2 rows on two threads
    BT=$(( $(remain) / NARM - ARM_TOFF )); [ "$BT" -gt "${ARM_TMAX:-100000}" ] && BT=${ARM_TMAX:-100000}   # I10: the mode may cap the bench (empty = no cap)
    env CUDA_VISIBLE_DEVICES=1,2 CUDA_DEVICE_ORDER=PCI_BUS_ID \
        TRUSS_SLOTS=8 TRUSS_XSLOT=1 TRUSS_LAYER_SPLIT=24 TRUSS_LAYER_SPLIT_DEVICE=1 \
        TRUSS_XSLOT_MIXER=$MIXER \
        TRUSS_CPU_TRELLIS="$ACT" TRUSS_CPU_DYNAMIC="$ADYN" TRUSS_PCIE_FRAC=0.2 \
        TRUSS_HINT_K=3 TRUSS_CPU_THREADS=22 TRUSS_CPU_PIN=1 \
        TRUSS_KV_LEND=1 TRUSS_ADMIT_IDLE=64 TRUSS_ACT=fp16 TRUSS_KV_INT8=1 TRUSS_FETCH_PROMPT=96 \
        TRUSS_SPLIT_ROWS=2048 TRUSS_LOAD_TIMES=1 TRUSS_EXPERT_GB=${ARM_EXPERT_GB:-13} \
        ${AEXTRA[@]+"${AEXTRA[@]}"} \
        TRUSS_PROFILE_SECTIONS=1 "TRUSS_SECT_CSV=$AD/sect.csv" \
        "TRUSS_XSLOT_DUMP=$ADUMP" "TRUSS_XSLOT_DUMP_DIR=$AD/dump" \
        ~/bin/job-capped ${CAP_GB}G timeout "$BT" "$ABENCH" \
        "${BARGS[@]}" \
        > "$AD/xslot.log" 2> "$AD/xslot.err" &
    BENCH_PID=$!
    say "arm $NAME: bench running as pid $BENCH_PID (cap ${CAP_GB}G, steps=$STEPS n_ctx=$NCTX plen=$PLEN \
sizes=$SIZES teacher=$TEACHER solo2=$ASOLO2 dump=$ADUMP mixer=$MIXER cpu_trellis=$ACT cpu_dynamic=$ADYN bench=${ABENCH#$REPO/} timeout=${BT}s)"
    BENCH_RC=0
    wait "$BENCH_PID" || BENCH_RC=$?
    BENCH_PID=""
    say "arm $NAME: bench rc=$BENCH_RC (log $AD/xslot.log)"
    grep -c "^xslot: " "$AD/xslot.log" > "$AD/xslot_lines.txt" 2>/dev/null || true
    if [ "$BENCH_RC" = 0 ]; then
        ST_BENCH=OK
        echo "$NAME OK $AD" >> "$LOGD/arms.txt"
    else
        ST_BENCH="$ST_BENCH FAIL_RC${BENCH_RC}_$NAME"
        echo "$NAME FAIL_RC$BENCH_RC $AD" >> "$LOGD/arms.txt"
    fi
    # the arm budget divides as arms finish; keep the first-arm minimum only for a never-started window
    NARM=$(( NARM - 1 )); [ "$NARM" -lt 1 ] && NARM=1
    ARM_MIN_FIRST=$ARM_MIN_LATER
done

# ---- restore NOW (finish() also does it on any exit path) -----------------------------------------------
pm2 start truss-x31-2gpu >>"$LOGD/pm2.log" 2>&1 || true
STOPPED=0
for _ in $(seq 1 90); do
    curl -s -m 2 http://127.0.0.1:8113/health 2>/dev/null | grep -q '"status": *"ok"' && break
    sleep 2
done
curl -s -m 3 http://127.0.0.1:8113/health | grep -q '"status": *"ok"' && say "live server healthy again" \
    || say "WARNING: :8113 still not healthy after pm2 start"
sudo -n nvidia-smi -i 1 -pl 275 >/dev/null 2>&1 || true
sudo -n nvidia-smi -i 2 -pl 275 >/dev/null 2>&1 || true

# ---- OFFLINE (CPU only): parse the bench output + the per-stage CSV ranges ------------------------------
# ---- OFFLINE (CPU only): one report per mixer ARM into $LOGD/part-m<MIXER>.md, then the merged table --------
PARTS=""
for ARM in $(awk '$2 == "OK" { print $1 }' "$LOGD/arms.txt" 2>/dev/null); do
    AD=$(awk -v a="$ARM" '$1 == a { print $3 }' "$LOGD/arms.txt")
    case "$ARM" in
        m*) ALABEL="I5 arm mixer=${ARM#m} (TRUSS_XSLOT_MIXER=${ARM#m}: $([ "${ARM#m}" = 1 ] && echo batched || echo per-row))" ;;
        r1) ALABEL="I6 arm r1 (current build, mixer=1, S=8 teacher gate + teacher-fed solo2 floor)" ;;
        r2) ALABEL="I6 arm r2 (identical rerun of r1 - the determinism pair)" ;;
        dmp) ALABEL="I6 arm dmp (current build, TRUSS_XSLOT_DUMP=all: layer bisect at the first margin>0.5 step)" ;;
        i4) ALABEL="I6 arm i4 (the 6ea23c8 build, same S=8 teacher gate - present there or not)" ;;
        cp0) ALABEL="I6 arm cp0 (current build, CPU_TRELLIS=0: the CPU-tier expert-serving A/B)" ;;
        d0) ALABEL="I7 arm d0 (fixed build, CPU_DYNAMIC=0: the suspect-(c) control - static split, same join)" ;;
        a1) ALABEL="I7b arm a1 (TRUSS_MOE_AUDIT=1 + TRUSS_META_ORDER=0: the unfixed meta ordering with the exactly-once audit - find the violation)" ;;
        h0) ALABEL="I7c arm h0 (HINT_K=0, DYNAMIC=1: no hint/prefetch allocations or their evictions - gone => the hint path corrupts the data)" ;;
        p0) ALABEL="I7c arm p0 (PCIE_FRAC=0, DYNAMIC=1: no PCIe copies at all - what the GPU reads is only ever what a copy-free store holds)" ;;
        d0p) ALABEL="I7c arm d0p (DYNAMIC=0: re-confirm EXACT on this exact binary - the control)" ;;
        a0) ALABEL="I7c arm a0 (DYNAMIC=1, ADMIT_IDLE=0: the claim/admit path OFF - planner hint: it is the only dynamic-only code; exact => the bug is in claim/admit_step)" ;;
        ck) ALABEL="I7c arm ck (TRUSS_MOE_AUDIT=2, DYNAMIC=1: first+last 4 KiB of every routed slot vs the host copy before the plan - prints the first bad slot with how it was filled)" ;;
        hpa) ALABEL="I7g arm hpa (hpa env + TRUSS_MOE_AUDIT=3: every MoE call prints its SPLIT line; the two solo runs' lines are diffed per layer)" ;;
        ser) ALABEL="I7h arm ser (hpa env + TRUSS_DOORBELL_SERIAL=1: every layer waits for go, and the copies wait behind run_doorbell's compute event)" ;;
        fix) if [ "$MODE" = I7b ]; then ALABEL="I7b arm fix (meta_up fix: fetch() reports an unordered meta-table upload as a copy, CPU_DYNAMIC=1)"; else ALABEL="I7 arm fix (fixed build: spin_add_mapped join per docs/lanes/i7-notes.md, CPU_DYNAMIC=1)"; fi ;;
        fix2) if [ "$MODE" = I7b ]; then ALABEL="I7b arm fix2 (identical rerun of fix - the pair must agree, both solo2 max_logit_diff < 0.1)"; else ALABEL="I7 arm fix2 (identical rerun of fix - the pair must agree, both solo2 max_logit_diff < 0.1)"; fi ;;
        pp) ALABEL="I10 arm pp (ONE load, S=8: arm=xrows = one 8-row pass, arm=pp2 = groups of 4 rows on two threads so stage 0 of B overlaps stage 1 of A; MIXER=1, both teacher-gated)" ;;
        x0) ALABEL="I10c arm x0 (pp2 in the hst config - HINT_K=0, PCIE_FRAC=0, ADMIT_IDLE=0, TRUSS_SPLIT_T=0: no PCIe/hint/claim copies at all and a timing-independent split; pp2 + teacher gate)" ;;
        x1) ALABEL="I10c arm x1 (arm x0 + TRUSS_DOORBELL_SERIAL=1: the fully ordered doorbell path - every layer waits for go and the copies wait behind run_doorbell's own compute event)" ;;
        *) ALABEL="$TAG arm $ARM" ;;
    esac
    PART="$LOGD/part-$ARM.md"
    TRACK=0 python3 - "$REPO" "$AD" "$ST_BENCH" "$STEPS" "$NCTX" "$CHUNK" "$PLEN" \
        "$ALABEL" \
        "$PART" "$TEACHER" <<'PY'
import datetime, re, sys
REPO, LOGD, ST, STEPS, NCTX, CHUNK, PLEN, TAG, RESULTS, TEACHER = sys.argv[1:11]
DOOR = ["route_publish", "wait_plan", "wait_copies", "window", "cpu_join", "helper_join", "tail"]
LAYER = ["ple_attn_mix", "mixer", "hc_mix", "moe_total", "shared", "combine"]
DEV = [("d0", "GPU 1 (stage 0, x16, layers 0-23)"), ("d1", "GPU 2 (stage 1, x8, rest + head)")]
fmt = lambda v, n=3: "-" if v is None else f"{v:.{n}f}"

# ---- the bench's own lines
arms, gate, sect, marks, hdr, noise = {}, {}, {}, [], [], {}
try:
    txt = open(f"{LOGD}/xslot.log", errors="replace").read()
except OSError:
    txt = ""
for ln in txt.splitlines():
    if ln.startswith("xslot: ") and " experts resident" in ln:
        hdr.append(ln)
    m = re.match(r"xslot: S=(\d+) arm=(\w+) pass_ms mean=([\d.]+) median=([\d.]+) min=([\d.]+) max=([\d.]+) "
                 r"tok_s_agg=([\d.]+) tok_s_per_slot=([\d.]+)", ln)
    if m:
        S, arm = int(m.group(1)), m.group(2)
        arms[(S, arm)] = dict(mean=float(m.group(3)), med=float(m.group(4)), lo=float(m.group(5)), hi=float(m.group(6)),
                              agg=float(m.group(7)), per=float(m.group(8)))
    m = re.match(r"xslot: S=(\d+) arm=solo group_ms mean=([\d.]+) median=([\d.]+) min=([\d.]+) max=([\d.]+) "
                 r"pass_ms=([\d.]+) tok_s_agg=([\d.]+) tok_s_per_slot=([\d.]+)", ln)
    if m:
        S = int(m.group(1))
        arms[(S, "solo")] = dict(mean=float(m.group(2)), med=float(m.group(3)), lo=float(m.group(4)), hi=float(m.group(5)),
                                 agg=float(m.group(7)), per=float(m.group(8)))
    m = re.match(r"xslot: S=(\d+) gate rows=(\d+) mismatches=(\d+) (\w+)", ln)
    if m:
        gate[int(m.group(1))] = (int(m.group(2)), int(m.group(3)), m.group(4))
    m = re.match(r"xslot: S=(\d+) gate first mismatch row=(\d+) step=(\d+) batched=(-?\d+) alone=(-?\d+)", ln)
    if m:
        gate[int(m.group(1))] = gate.get(int(m.group(1)), (0, 0, "?")) + (m.group(2), m.group(3), m.group(4), m.group(5))
    m = re.match(r"xslot: S=(\d+) (\w+) sect/pass ms ple_attn_mix=([\d.]+) mixer=([\d.]+) hc_mix=([\d.]+) "
                 r"moe_total=([\d.]+) shared=([\d.]+) combine=([\d.]+) \| moe router=([\d.]+) wait_plan=([\d.]+) "
                 r"wait_copies=([\d.]+) expert=([\d.]+)", ln)
    if m:
        sect[(int(m.group(1)), m.group(2))] = [float(g) for g in m.groups()[2:]]
    m = re.match(r"xslot: phase (\S+) S=(\d+) csv_lines d0=(-?\d+) d1=(-?\d+)", ln)
    if m:
        marks.append((m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))))
    # I5 step 2: the noise floor - the solo arm a second time, compared with itself
    m = re.match(r"xslot: S=(\d+) arm=solo2 \(noise floor[^)]*\) rows=(\d+) mismatches=(\d+) max_logit_diff=([\d.eE+-]+) "
                 r"max_logit_diff_of_mismatch=([\d.eE+-]+)", ln)
    if m:
        noise[int(m.group(1))] = (int(m.group(2)), int(m.group(3)), float(m.group(4)), float(m.group(5)))

# ---- I4: the teacher gate + the layer dump
teacher, tfm, dump, dump_hdr = {}, {}, {}, []
for ln in txt.splitlines():
    m = re.match(r"xslot: S=(\d+) teacher rows=(\d+) mismatches=(\d+) margin_lt_0\.05=(\d+) margin_gt_0\.5=(\d+) "
                 r"host_argmax_agree=(\d+) max_solo_margin_of_mismatch=([\d.eE+-]+) max_logit_diff_all=([\d.eE+-]+) "
                 r"max_logit_diff_of_mismatch=([\d.eE+-]+)", ln)
    if m:
        teacher[int(m.group(1))] = [int(g) for g in m.groups()[:6]] + [float(g) for g in m.groups()[6:]]
    m = re.match(r"xslot: S=(\d+) teacher verdict (.*)$", ln)
    if m:
        teacher.setdefault(int(m.group(1)), [0] * 9).append(m.group(2))
    m = re.match(r"xslot: S=(\d+) teacher first mismatch row=(\d+) step=(\d+) batched=(-?\d+) alone=(-?\d+) "
                 r"solo_margin=([\d.]+) max_logit_diff=([\d.eE+-]+)", ln)
    if m:
        tfm[int(m.group(1))] = (m.group(2), m.group(3), m.group(4), m.group(5), float(m.group(6)), float(m.group(7)))
    m = re.match(r"xslot: S=(\d+) dump steps (\d+)\.\.(\d+) \(first mismatch step=(-?\d+)(?:, first margin>0\.5 step=(-?\d+))?\), (\d+) layers", ln)
    if m:
        dump_hdr.append(ln)
    m = re.match(r"xslot: S=(\d+) dump step=(\d+) layer=(\d+) max_abs_diff=([\d.eE+-]+) worst_row=(\d+)", ln)
    if m:
        dump.setdefault((int(m.group(1)), int(m.group(2))), []).append(
            (int(m.group(3)), float(m.group(4)), int(m.group(5))))
    m = re.match(r"xslot: S=(\d+) dump step=(\d+) FIRST LAYER OVER 1e-2: layer=(\d+) row=(\d+) diff=([\d.eE+-]+)", ln)
    if m:
        dump.setdefault((int(m.group(1)), int(m.group(2))), []).append(
            ("OVER", int(m.group(3)), int(m.group(4)), float(m.group(5))))

# ---- per-stage, per-phase section means from the CSV line ranges the bench marked
def parse(dev, lo, hi):
    """sum each named column over rows [lo, hi) of sect.csv.<dev>; returns (ms per pass per section, passes)"""
    try:
        f = open(f"{LOGD}/sect.csv.{dev}", errors="replace")
    except OSError:
        return None, 0
    head, tot, passes = None, dict.fromkeys(DOOR + LAYER, 0.0), set()
    i = 0
    for ln in f:
        if ln.startswith("#"):
            head = ln[1:].split()
            continue
        if head is None or i < lo:
            i += 1
            continue
        if i >= hi:
            break
        p = ln.split(",") if "," in ln else ln.split()
        if len(p) < len(head):
            i += 1
            continue
        try:
            passes.add(p[head.index("pass")])
            for k in DOOR + LAYER:
                tot[k] += float(p[head.index(k)])
        except (ValueError, IndexError):
            pass
        i += 1
    n = max(1, len(passes))
    return {k: v / n for k, v in tot.items()}, n

sec = {}
for k in range(1, len(marks)):
    (ph, S, a0, a1), (ph2, _, b0, b1) = marks[k - 1], marks[k]
    if not ph.startswith(("xrows-timed", "solo-timed", "pp2-timed")):
        continue
    arm = "pp2" if ph.startswith("pp2") else ("xrows" if ph.startswith("xrows") else "solo")
    for dev, (lo, hi) in (("d0", (a0, b0)), ("d1", (a1, b1))):
        if lo < 0 or hi <= lo:
            continue
        s, n = parse(dev, lo, hi)
        if s:
            sec[(dev, S, arm)] = (s, n)

# ---- the report
md = [f"# {TAG} - cross-slot batched decode passes (measured)", "",
      f"Run {datetime.datetime.now():%Y-%m-%d %H:%M}, bench status **{ST}**. Stage {TAG}, docs/LANES-EXECUTOR.md."
      + (" The gate here is the TEACHER gate: every step feeds both arms the solo arm's token." if teacher == "1"
         else ""),
      "One decode pass carries one row of each of S sequence slots (Pipeline::xrows, Options::xslot / TRUSS_XSLOT,",
      "default off, golden unchanged). Greedy argmax, no drafts, no MTP, 8 DIFFERENT real prompts (E2/W1 stage-1 ids,",
      f"{PLEN} ids each, {STEPS} steps, n_ctx {NCTX}, chunk {CHUNK}, served split 24 on GPU 2, TRUSS_SLOTS=8).",
      f"Every number below is with TRUSS_PROFILE_SECTIONS=1 (same caveat as I2).", ""]
if hdr:
    md += [hdr[0], ""]
ARM_ORDER = ("xrows", "pp2", "solo") if any(k[1] == "pp2" for k in arms) else ("xrows", "solo")
md += ["## Pass cost and throughput", "",
       "| S | arm | ms/pass mean | median | min | max | tok/s aggregate | tok/s per slot |",
       "|---|---|---|---|---|---|---|---|"]
for S in sorted({k[0] for k in arms}):
    for arm in ARM_ORDER:
        a = arms.get((S, arm))
        if not a:
            md.append(f"| {S} | {arm} | - | - | - | - | - | - |"); continue
        md.append(f"| {S} | {arm} | {fmt(a['mean'])} | {fmt(a['med'])} | {fmt(a['lo'])} | {fmt(a['hi'])} | "
                  f"{a['agg']:.1f} | {a['per']:.1f} |")
md += ["", "`arm=solo` is the baseline: S separate one-row passes (what the server does today); its ms/pass column is",
       "the whole S-pass group, `tok/s per slot` = aggregate / S. `arm=xrows` is ONE pass carrying the S rows.", ""]
if "pp2" in ARM_ORDER:
    md += ["`arm=pp2` (I10) is the SAME S tokens as TWO groups of S/2 rows driven by two threads: group B's stage-0",
           "pass runs while group A's stage-1 pass runs, so its ms/pass is the wall time of one STEP (all S tokens,",
           "both groups), directly comparable with `arm=xrows`.", ""]
for S in sorted({k[0] for k in arms}):
    x, s = arms.get((S, "xrows")), arms.get((S, "solo"))
    if x and s:
        md.append(f"- S={S}: one cross-slot pass {fmt(x['mean'])} ms vs {S} solo passes {fmt(s['mean'])} ms "
                  f"-> **{s['mean'] / x['mean']:.2f}x** wall, aggregate {x['agg']:.1f} vs {s['agg']:.1f} tok/s "
                  f"(per slot {x['per']:.1f} vs {s['per']:.1f}).")
    p = arms.get((S, "pp2"))
    if p and x:
        md.append(f"- S={S}: pp2 (2 threads x {S // 2} rows) {fmt(p['mean'])} ms/step vs xrows {fmt(x['mean'])} ms/pass "
                  f"-> **{x['mean'] / p['mean']:.2f}x** wall, aggregate {p['agg']:.1f} vs {x['agg']:.1f} tok/s "
                  f"(per slot {p['per']:.1f} vs {x['per']:.1f}); vs solo {s['mean'] / p['mean']:.2f}x." if s else
                  f"- S={S}: pp2 (2 threads x {S // 2} rows) {fmt(p['mean'])} ms/step vs xrows {fmt(x['mean'])} ms/pass "
                  f"-> **{x['mean'] / p['mean']:.2f}x** wall, aggregate {p['agg']:.1f} vs {x['agg']:.1f} tok/s.")
md += ["", "## Correctness gate (row r's token == that slot decoding alone)", "",
       "| S | rows checked | mismatches | verdict |", "|---|---|---|---|"]
for S in sorted(gate):
    g = gate[S]
    md.append(f"| {S} | {g[0]} | {g[1]} | {g[2]} |")
    if len(g) > 3:
        md.append(f"| | | | first mismatch row={g[3]} step={g[4]} batched={g[5]} alone={g[6]} |")
if teacher:
    md += ["", "## I4 teacher gate - BOTH arms fed the solo arm's token every step, so a mismatch cannot cascade", "",
           "| S | rows | mismatches | solo margin < 0.05 | solo margin > 0.5 (BUG) | host argmax agrees | max solo "
           "margin of a mismatch | max logit diff, all rows | max logit diff, mismatches | verdict |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for S in sorted(teacher):
        t = teacher[S]                      # t[0] is the S the line repeated, so the values start at t[1]
        v = t[9] if len(t) > 9 else "-"
        md.append(f"| {S} | {t[1]} | {t[2]} | {t[3]} | {t[4]} | {t[5]} | {t[6]:.4f} | {t[7]:.3g} | {t[8]:.3g} | {v} |")
    md += ["", "Per row and step (both argmax ids, the solo top1-top2 margin and the max |logit diff|): "
           "`xslot-gate.csv` next to sect.csv in the raw directory.", ""]
    for S in sorted(tfm):
        f6 = tfm[S]
        md.append(f"- S={S}: first mismatch row={f6[0]} step={f6[1]} batched={f6[2]} alone={f6[3]} "
                  f"solo margin={f6[4]:.4f}, max |logit diff|={f6[5]:.3g}.")
    md.append("")
if dump:
    md += ["## I4 layer bisect - max |solo - batched| of each row's residual after each layer", ""]
    if dump_hdr:
        md += [dump_hdr[0], ""]
    for (S, step) in sorted(dump):
        rows = dump[(S, step)]
        over = [r for r in rows if r[0] == "OVER"]
        md += [f"S={S}, step {step} (the teacher-fed replay; the step before the first mismatch is the control):", ""]
        if over:
            o = over[0]
            md.append(f"**first layer over 1e-2: layer {o[1]}, row {o[2]}, max |diff| {o[3]:.3g}**.")
        else:
            md.append("no layer reaches 1e-2 - the residual stays within the fp16-activation floor, so the token flip "
                      "is reduction order, not a block reading the wrong row.")
        md += ["", "| layer | max abs diff | worst row |", "|---|---|---|"]
        for r in [x for x in rows if x[0] != "OVER"]:
            md.append(f"| {r[0]} | {r[1]:.3g} | {r[2]} |")
        md.append("")
if noise:
    md += ["", "## I5 noise floor - the SOLO arm twice (run 1 vs run 2, no batched pass anywhere)", "",
           "Same columns as the teacher gate (`xslot-solo2.csv` next to `xslot-gate.csv`): this is the bench's own",
           "run-to-run difference, so it is the floor every max |logit diff| in the gate tables above is read against.",
           "", "| S | rows | token mismatches | max logit diff | max logit diff of a mismatch |", "|---|---|---|---|---|"]
    for S in sorted(noise):
        z = noise[S]
        md.append(f"| {S} | {z[0]} | {z[1]} | {z[2]:.3g} | {z[3]:.3g} |")
    md.append("")
# ---- I10: the pp2 arm's own gate lines (only present with --pp2)
pp2g, pp2t, pp2fm, pp2sp = {}, {}, {}, {}
for ln in txt.splitlines():
    m = re.match(r"xslot: S=(\d+) pp2 gate rows=(\d+) mismatches=(\d+) (\w+)", ln)
    if m:
        pp2g[int(m.group(1))] = (int(m.group(2)), int(m.group(3)), m.group(4))
    m = re.match(r"xslot: S=(\d+) pp2 gate first mismatch row=(\d+) step=(\d+) batched=(-?\d+) alone=(-?\d+)", ln)
    if m:
        pp2fm[int(m.group(1))] = ("free", m.group(2), m.group(3), m.group(4), m.group(5))
    m = re.match(r"xslot: S=(\d+) pp2 teacher rows=(\d+) mismatches=(\d+) margin_lt_0\.05=(\d+) margin_gt_0\.5=(\d+) "
                 r"host_argmax_agree=(\d+) max_solo_margin_of_mismatch=([\d.eE+-]+) max_logit_diff_all=([\d.eE+-]+) "
                 r"max_logit_diff_of_mismatch=([\d.eE+-]+)", ln)
    if m:
        pp2t[int(m.group(1))] = [int(g) for g in m.groups()[1:6]] + [float(g) for g in m.groups()[6:]]
    m = re.match(r"xslot: S=(\d+) pp2 teacher verdict (.*)$", ln)
    if m:
        pp2t.setdefault(int(m.group(1)), [0] * 5).append(m.group(2))
    m = re.match(r"xslot: S=(\d+) pp2 teacher first mismatch row=(\d+) step=(\d+) batched=(-?\d+) alone=(-?\d+) "
                 r"solo_margin=([\d.]+) max_logit_diff=([\d.eE+-]+)", ln)
    if m:
        pp2fm[int(m.group(1))] = ("teacher", m.group(2), m.group(3), m.group(4), m.group(5), float(m.group(6)),
                                  float(m.group(7)))
    m = re.match(r"xslot: S=(\d+) pp2 vs xrows pass_ms ([\d.]+) -> ([\d.]+) speedup=([\d.]+)", ln)
    if m:
        pp2sp[int(m.group(1))] = (float(m.group(2)), float(m.group(3)), float(m.group(4)))
if pp2g or pp2t:
    md += ["", "## I10 pp2 - two groups of S/2 rows on two threads (stage 0 of B runs while stage 1 of A runs)", "",
           "Each group feeds its own next token; the engine keeps head() inside the last stage's hold (xrows pp2,",
           "Options::xslot_pp2) so the other group's pass cannot rewrite the residual its head reads. Gate: every row",
           "vs that slot decoding alone - the same gate the xrows arm prints, free-running and teacher-fed.", "",
           "| gate | S | rows | mismatches | solo margin < 0.05 | solo margin > 0.5 (BUG) | max logit diff | verdict |",
           "|---|---|---|---|---|---|---|---|"]
    for S in sorted(pp2g):
        md.append(f"| free-running | {S} | {pp2g[S][0]} | {pp2g[S][1]} | - | - | - | {pp2g[S][2]} |")
    for S in sorted(pp2t):
        t = pp2t[S]
        v = t[8] if len(t) > 8 else "-"
        md.append(f"| teacher-fed | {S} | {t[0]} | {t[1]} | {t[2]} | {t[3]} | {t[6]:.3g} | {v} |")
    md.append("")
    for S in sorted(pp2sp):
        md.append(f"- S={S}: pass_ms xrows {pp2sp[S][0]:.3f} -> pp2 {pp2sp[S][1]:.3f} = **{pp2sp[S][2]:.3f}x**.")
    for S in sorted(pp2fm):
        f7 = pp2fm[S]
        if f7[0] == "teacher":
            md.append(f"- S={S} teacher: first mismatch row={f7[1]} step={f7[2]} pp2={f7[3]} solo={f7[4]} "
                      f"solo margin={f7[5]:.4f}, max |logit diff|={f7[6]:.3g}.")
        else:
            md.append(f"- S={S} free-running: first mismatch row={f7[1]} step={f7[2]} pp2={f7[3]} solo={f7[4]}.")
    if pp2t:
        md += ["", "Per row and step: `xslot-pp2-gate.csv` next to `xslot-gate.csv` in the raw directory.", ""]
md += ["", "## Section split the bench printed (ms per pass, summed over both stages)", "",
       "| S | arm | " + " | ".join(["ple_attn_mix", "mixer", "hc_mix", "moe_total", "shared", "combine",
                                    "router", "wait_plan", "wait_copies", "expert"]) + " |",
       "|" + "---|" * 12]
for (S, arm) in sorted(sect):
    md.append(f"| {S} | {arm} | " + " | ".join(fmt(v) for v in sect[(S, arm)]) + " |")
for dev, label in DEV:
    md += ["", f"## {label} - per pass, from the phase ranges of sect.csv.{dev}", "",
           "| S | arm | passes | " + " | ".join(LAYER) + " | " + " | ".join(DOOR) + " |",
           "|" + "---|" * (3 + len(LAYER) + len(DOOR))]
    for S in sorted({k[0] for k in arms}):
        for arm in ARM_ORDER:
            r = sec.get((dev, S, arm))
            if not r:
                md.append(f"| {S} | {arm} | - | " + " | ".join(["-"] * (len(LAYER) + len(DOOR))) + " |"); continue
            s, n = r
            md.append(f"| {S} | {arm} | {n} | " + " | ".join(fmt(s[k]) for k in LAYER + DOOR) + " |")
md += ["", "## Phase marks (lines of sect.csv.d0 / .d1 when the bench marked each phase)", "",
       "| phase | S | d0 | d1 |", "|---|---|---|---|"]
for ph, S, a0, a1 in marks:
    md.append(f"| {ph} | {S} | {a0} | {a1} |")
md += ["", "## How to read the mixer section", "",
       "A cross-slot pass batches everything state-free (the q8 quant, the dense projections through `lin_multi`, the",
       "MoE, the HC mix/combine, the GDN output norm, the PLE gate, embed and the head) and runs EVERY state-touching",
       "kernel once per row - DSA rope/prepare_qkv/prepare_index/select/attention, GDN conv + delta-rule, PLE gather +",
       "hist - against that row's own slot and position (the existing kernels at T=1, so each row is bit-identical to",
       "the solo pass on its slot). The mixer section at S=8 therefore carries 8x the LAUNCHES of a solo pass: read it",
       "as a pessimistic bound on the mixer, not as the batched mixer's cost. Batching those kernels per row (grid.z=T",
       "with a per-row state offset, plus coalesced per-slot state allocs) is the follow-up this measurement prices.",
       ""]
open(RESULTS, "w").write("\n".join(md) + "\n")
# I5: with TRACK=0 this run is one mixer ARM's part of the report - the TRACKER row, the LOG line and the ring line
# belong to the merged table, which the shell writes after the parts, so stop here.
if __import__("os").environ.get("TRACK", "1") == "0":
    sys.exit(0)

# ---- TRACKER row (next free number) + docs/lanes/LOG.md line - append only
txt = open(f"{REPO}/TRACKER.md", errors="replace").read()
nums = [int(m) for m in re.findall(r"^\| (\d+) \|", txt, re.M)]
n = (max(nums) + 1) if nums else 1
one = arms.get((1, "solo")) or arms.get((1, "xrows"))
best = max([S for S in {k[0] for k in arms} if (S, "xrows") in arms and (S, "solo") in arms], default=None)
X = arms.get((best, "xrows")) if best else None      # the largest S with both arms
A = arms.get((best, "solo")) if best else None
sp = f"{A['mean'] / X['mean']:.2f}x" if X and A else "-"
gsum = ", ".join(f"S{S}:{gate[S][2]}({gate[S][1]})" for S in sorted(gate)) or "none"
agg = f"{X['agg']:.1f} vs {A['agg']:.1f} tok/s" if X and A else "n/a"
per = f"{X['per']:.1f} vs {A['per']:.1f} tok/s" if X and A else "n/a"
tsum = ", ".join(f"S{S}:{teacher[S][2]}bad/{teacher[S][3]}lt.05/{teacher[S][4]}gt.5" for S in sorted(teacher)) or "none"
over = [f"S{S}step{st}:layer{r[1]}" for (S, st), rows in sorted(dump.items()) for r in rows if r[0] == "OVER"]
tline = f"; teacher {tsum}" + (f"; first layer over 1e-2 {', '.join(over)}" if over
                              else "; NO layer over 1e-2" if dump else "")
row = (f"| {n} | 11-12 | Lanes {TAG}: one decode pass carrying a row per sequence slot (teacher gate + layer bisect) | "
       f"{ST} at n_ctx {NCTX} split24 S=1,2,4,8 real prompts x{STEPS} steps, TEACHER gate (both arms fed the solo "
       f"token) + TRUSS_XSLOT_DUMP layer dump; "
       f"S=1 solo {fmt(one['mean']) if one else '-'} ms/pass; S={best} xrows {fmt(X['mean']) if X else '-'} "
       f"vs solo {fmt(A['mean']) if A else '-'} ms = {sp}, agg {agg}; free gate {gsum}{tline}; "
       f"table {RESULTS.replace(REPO + '/', '')}; raw {LOGD} |")
open(f"{REPO}/TRACKER.md", "a").write(row + "\n")
now = datetime.datetime.now().strftime("%H:%M")
open(f"{REPO}/docs/lanes/LOG.md", "a").write(
    f"- {now} {TAG} window run (planner launched): bench={ST}; one cross-slot pass vs S solo passes at S=1,2,4,8, "
    f"S={best} speedup {sp} (agg {agg}, per slot {per}); free gate {gsum}{tline}; "
    f"sections per stage in {RESULTS.replace(REPO + '/', '')}; raw {LOGD}.\n")
with open(f"{LOGD}/done_line.txt", "w") as f:
    f.write(f"{TAG} DONE bench={ST} S1={fmt(one['mean']) if one else '-'}ms S{best}x={fmt(X['mean']) if X else '-'} "
            f"vs solo={fmt(A['mean']) if A else '-'} speedup={sp} agg={agg} gate={gsum}{tline}; "
            f"table {RESULTS.replace(REPO + '/', '')}\n")
print(f"{RESULTS} + TRACKER row {n} written")
PY
    PARTS="$PARTS $PART"
    say "arm $ARM: report part $PART"
done

# ---- determinism pair (offline, CPU only): I6 r1 vs r2, I7 fix vs fix2 - same build, same env, two processes -----
DET_LINE="n/a"
if [ "$MODE" = I6 ]; then DET_A=r1; DET_B=r2; elif [ "$MODE" = I7 ] || [ "$MODE" = I7b ]; then DET_A=fix; DET_B=fix2; fi
if [ "$MODE" = I6 ] || [ "$MODE" = I7 ] || [ "$MODE" = I7b ]; then
    python3 - "$LOGD" "$DET_A" "$DET_B" <<'PY' || true
import sys, os
LOGD, A, B = sys.argv[1], sys.argv[2], sys.argv[3]
def load(p):
    try:
        out = {}
        for r in (ln.strip().split(",") for ln in open(p)):
            if len(r) < 11 or r[10] != "0":
                continue
            out[(int(r[0]), int(r[1]), int(r[2]))] = (int(r[3]), int(r[4]), float(r[6]), float(r[9]))
        return out
    except OSError:
        return None
a, b = load(f"{LOGD}/{A}/xslot-gate.csv"), load(f"{LOGD}/{B}/xslot-gate.csv")
md = [f"## Determinism pair - the SAME build, same env, same prompts, run twice in this window ({A} vs {B})", ""]
token = "NOT_COMPARABLE"
if a is None or b is None:
    md.append("NOT COMPARABLE: one of the two gate logs is missing (%s %s, %s %s)."
              % (A, "ok" if a is not None else "MISSING", B, "ok" if b is not None else "MISSING"))
else:
    ka, kb = set(a), set(b)
    big_a = sorted(k for k in ka if a[k][2] > 0.5)
    big_b = sorted(k for k in kb if b[k][2] > 0.5)
    # the verdict is the BUG's, not the near-ties': only margin>0.5 mismatches decide (near-ties are the fp floor
    # and legitimately move between processes)
    same_big = big_a == big_b and all(a[k][:2] == b[k][:2] for k in big_a)
    if big_a and big_b and same_big:
        token = "DETERMINISTIC"
        verdict = ("DETERMINISTIC - the margin>0.5 mismatches are the SAME rows/steps and SAME tokens in both "
                   "processes: a RACE is ruled out, this is a reproducible data-dependent divergence")
    elif not big_a and not big_b:
        token = "NO_BUG_CLASS"
        verdict = ("NO BUG CLASS in either run - every mismatch in both runs is a near-tie (solo margin < 0.5): "
                   "no margin>0.5 divergence at all")
    elif big_a and big_b:
        token = "MOVED"
        verdict = ("MOVED - the two runs disagree on the margin>0.5 mismatches (%s %s, %s %s): timing-sensitive, "
                   "points at a RACE" % (A, big_a, B, big_b))
    else:
        token = "ONE_SIDED"
        verdict = ("ONE-SIDED - a margin>0.5 mismatch appeared in only one run (%s %s, %s %s): timing-sensitive, "
                   "points at a RACE" % (A, big_a or "none", B, big_b or "none"))
    md += [f"**Verdict: {verdict}.**", ""]
    md += [f"| S | row | step | {A}: want/got solo_margin maxdiff | {B}: want/got solo_margin maxdiff |",
           "|---|---|---|---|---|"]
    for k in sorted(ka | kb):
        va = f"{a[k][0]}/{a[k][1]} {a[k][2]:.4f} {a[k][3]:.3g}" if k in a else "-"
        vb = f"{b[k][0]}/{b[k][1]} {b[k][2]:.4f} {b[k][3]:.3g}" if k in b else "-"
        md.append(f"| {k[0]} | {k[1]} | {k[2]} | {va} | {vb} |")
    md += ["", f"- margin>0.5 (BUG-class) mismatches: {A} {big_a or 'none'}, {B} {big_b or 'none'}; "
           f"all mismatches {A} {len(ka)}, {B} {len(kb)}."]
if os.path.exists(f"{LOGD}/i4/xslot-gate.csv"):   # I6 only: the 6ea23c8 verdict line
    n = sum(1 for r in (ln.strip().split(",") for ln in open(f"{LOGD}/i4/xslot-gate.csv"))
            if len(r) >= 11 and r[10] == "0" and float(r[6]) > 0.5)
    md += ["", f"- 6ea23c8 (the i4 arm): {n} mismatches with solo margin > 0.5 -> the bug is "
           + ("PRESENT there too (not a regression since I4)." if n else "ABSENT there (regression since I4).")]
md += ["", f"VERDICT_TOKEN: {token}"]
open(f"{LOGD}/determinism.md", "w").write("\n".join(md) + "\n")
PY
    DET_LINE=$(grep -o "VERDICT_TOKEN: [A-Z_]*" "$LOGD/determinism.md" 2>/dev/null | head -1 | cut -d" " -f2)
    DET_LINE=${DET_LINE:-NOT_COMPARABLE}
fi

# ---- I7: golden on the fixed build (GPU, in-window; build-i7g has its OWN libtruss.so, build-dsv41's live one
# is never touched) - run the 7 configs twice and byte-compare, plus the gate numbers from the arm logs ----------
GOLDEN_LINE=${GOLDEN_LINE:-n/a}   # I7b set it already (golden ran FIRST); I7 sets it here
solo2_max() { { grep -h "arm=solo2" "$LOGD/$1/xslot.log" 2>/dev/null | grep -o "max_logit_diff=[0-9.eE+-]*" | tail -1 | cut -d= -f2; } || true; }
pass_ms_x() { { grep -h "arm=xrows pass_ms" "$LOGD/$1/xslot.log" 2>/dev/null | grep -o "pass_ms mean=[0-9.]*" | tail -1 | cut -d= -f2; } || true; }
GATE_LINE="n/a"
if [ "$MODE" = I7 ]; then
    if [ "$GOLDEN" = 1 ] && [ -x "$BENCH_GOLDEN" ]; then
        GT=$(( ($(remain) - 90) / 2 )); if [ "$GT" -gt 600 ]; then GT=600; elif [ "$GT" -lt 90 ]; then GT=90; fi
        say "golden: run.sh on $REPO/build-i7g twice + byte-compare (<=${GT}s each, GPUs 1,2)"
        env CUDA_VISIBLE_DEVICES=1,2 CUDA_DEVICE_ORDER=PCI_BUS_ID timeout "$GT" \
            bash "$REPO/tests/golden/run.sh" "$REPO/build-i7g" "$LOGD/golden-a" > "$LOGD/golden-a.log" 2>&1 || true
        env CUDA_VISIBLE_DEVICES=1,2 CUDA_DEVICE_ORDER=PCI_BUS_ID timeout "$GT" \
            bash "$REPO/tests/golden/run.sh" "$REPO/build-i7g" "$LOGD/golden-b" > "$LOGD/golden-b.log" 2>&1 || true
        bash "$REPO/tests/golden/run.sh" compare "$LOGD/golden-a" "$LOGD/golden-b" > "$LOGD/golden-compare.log" 2>&1 || true
        G_OKA=$(grep -c "^ok " "$LOGD/golden-a.log" 2>/dev/null || true)
        G_OKB=$(grep -c "^ok " "$LOGD/golden-b.log" 2>/dev/null || true)
        G_ID=$(grep -c "^IDENTICAL " "$LOGD/golden-compare.log" 2>/dev/null || true)
        G_DF=$(grep -c "^DIFFER " "$LOGD/golden-compare.log" 2>/dev/null || true)
        GOLDEN_LINE="${G_ID} identical, ${G_DF} differ, ok ${G_OKA}/${G_OKB} (configs: $(awk '$1 == "ok" || $1 == "FAIL" {printf "%s ", $2}' "$LOGD/golden-a.log" 2>/dev/null))"
        say "golden: $GOLDEN_LINE"
    elif [ "$GOLDEN" = 1 ]; then
        GOLDEN_LINE="n/a (no $BENCH_GOLDEN - build it on CPU: cmake --build $REPO/build-i7g --target engine_golden)"
        say "golden SKIP: $BENCH_GOLDEN missing"
    fi
    S2_D0=$(solo2_max d0); S2_FIX=$(solo2_max fix); S2_FIX2=$(solo2_max fix2)
    PM_D0=$(pass_ms_x d0); PM_FIX=$(pass_ms_x fix); PM_FIX2=$(pass_ms_x fix2)
    if [ -n "$S2_FIX" ] && [ -n "$S2_FIX2" ] && awk -v a="$S2_FIX" -v b="$S2_FIX2" 'BEGIN{exit !(a+0 < 0.1 && b+0 < 0.1)}'; then
        GATE_LINE=PASS
    elif [ -n "$S2_FIX" ] || [ -n "$S2_FIX2" ]; then
        GATE_LINE=FAIL
    fi
fi

# ---- I7b: the gate numbers + the audit tally from the a1 arm --------------------------------------------------
AUD_A1=0; AUD_FIRST=""
if [ "$MODE" = I7b ]; then
    S2_A1=$(solo2_max a1); S2_FIX=$(solo2_max fix); S2_FIX2=$(solo2_max fix2)
    PM_A1=$(pass_ms_x a1); PM_FIX=$(pass_ms_x fix); PM_FIX2=$(pass_ms_x fix2)
    AUD_A1=$( { grep -c "^MOE_AUDIT:" "$LOGD/a1/xslot.err" 2>/dev/null; } || true); AUD_A1=${AUD_A1:-0}
    AUD_FIRST=$( { grep "^MOE_AUDIT:" "$LOGD/a1/xslot.err" 2>/dev/null | head -3 | tr '\n' ';'; } || true)
    if [ -n "$S2_FIX" ] && [ -n "$S2_FIX2" ] && awk -v a="$S2_FIX" -v b="$S2_FIX2" 'BEGIN{exit !(a+0 < 0.1 && b+0 < 0.1)}'; then
        GATE_LINE=PASS
    elif [ -n "$S2_FIX" ] || [ -n "$S2_FIX2" ]; then
        GATE_LINE=FAIL
    fi
fi

# ---- I7c: the A/B numbers + the ck checksum tally -------------------------------------------------------------
CK_BAD=0; CK_FIRST=""
if [ "$MODE" = I7c ]; then
    S2_H0=$(solo2_max h0); S2_P0=$(solo2_max p0); S2_D0P=$(solo2_max d0p); S2_A0=$(solo2_max a0); S2_CK=$(solo2_max ck)
    PM_H0=$(pass_ms_x h0); PM_P0=$(pass_ms_x p0); PM_D0P=$(pass_ms_x d0p); PM_A0=$(pass_ms_x a0); PM_CK=$(pass_ms_x ck)
    CK_BAD=$( { grep -c "^MOE_AUDIT2: layer" "$LOGD/ck/xslot.err" 2>/dev/null; } || true); CK_BAD=${CK_BAD:-0}
    CK_FIRST=$( { grep "^MOE_AUDIT2: layer" "$LOGD/ck/xslot.err" 2>/dev/null | head -3 | tr '\n' ';'; } || true)
    if [ -n "$S2_D0P" ] && awk -v a="$S2_D0P" 'BEGIN{exit !(a+0 == 0)}'; then GATE_LINE="d0p EXACT (A/B window - no fix arm yet)"; else GATE_LINE="d0p NOT exact ($S2_D0P) - control broken, re-check the binary"; fi
fi

# ---- I7g: diff the two solo runs' SPLIT lines + the first step whose logits moved -----------------------------
SPLIT_LINE="n/a"; SPLIT_FIRST=""; LOGIT_STEP="n/a"; S2_HPA=""
if [ "$MODE" = I7g ]; then
    S2_HPA=$(solo2_max hpa)
    python3 - "$LOGD/hpa" <<'PY' || true
import sys
ad = sys.argv[1]
def load(p):
    # seq is a per-layer call counter shifted by the phases between the two runs, so align the runs by the
    # PER-LAYER ORDINAL: lines arrive per call; the k-th line of layer l is that layer's k-th call in the run.
    per, out = {}, {}
    try:
        for ln in open(p):
            f = ln.split()
            if len(f) != 7 or f[0] != "SPLIT":
                continue
            l = int(f[2])
            k = per[l] = per.get(l, 0) + 1
            out[(l, k)] = (int(f[1]), int(f[3]), f[4], f[5], f[6])   # seq, n_cpu, mask0, mask1, hash
    except OSError:
        return None
    return out
a, b = load(ad + "/solo-a.stderr"), load(ad + "/solo-b.stderr")
md = ["## I7g - the SPLIT lines of the two teacher-fed solo runs (hpa env + TRUSS_MOE_AUDIT=3)", ""]
if a is None or b is None:
    md.append("NOT COMPARABLE: solo-a.stderr %s, solo-b.stderr %s (did the arm run --solo2 with TRUSS_MOE_AUDIT=3?)"
              % ("ok" if a is not None else "MISSING", "ok" if b is not None else "MISSING"))
    md += ["", "VERDICT_TOKEN: NOT_COMPARABLE"]
else:
    ka, kb = set(a), set(b)
    diffs = sorted(k for k in ka | kb if a.get(k, (0,))[1:] != b.get(k, (0,))[1:])   # seq (field 0) is display only -
    # it legitimately differs between the runs; only n_cpu / mask / hash decide
    if not diffs:
        tok = "SPLIT_IDENTICAL"
        md.append("**The SPLIT is IDENTICAL in both runs** (%d calls aligned per layer by call order): same n_cpu, "
                  "same to_cpu mask, same hash for every call. The split does not move - the logit noise is GPU-side, "
                  "downstream of the split (fetch()/wait_compute ordering is the prime suspect)." % len(ka))
    else:
        tok = "SPLIT_MOVED"
        l0, k0 = diffs[0]
        va = ("seq %d n_cpu %d mask %s %s hash %s" % a[(l0, k0)]) if (l0, k0) in a else "MISSING"
        vb = ("seq %d n_cpu %d mask %s %s hash %s" % b[(l0, k0)]) if (l0, k0) in b else "MISSING"
        md.append("**The SPLIT DIFFERS in %d of %d calls. FIRST differing call: layer %d, its %d-th call** - "
                  "run A [%s] vs run B [%s]." % (len(diffs), max(len(ka), len(kb)), l0, k0, va, vb))
        md.append("FIRST_DIFF: layer %d call#%d" % (l0, k0))
        md += ["", "| layer | call# | A: seq n_cpu mask0 mask1 hash | B: seq n_cpu mask0 mask1 hash |",
               "|---|---|---|---|"]
        for k in diffs[:12]:
            fa = " ".join(map(str, a[k])) if k in a else "-"
            fb = " ".join(map(str, b[k])) if k in b else "-"
            md.append(f"| {k[0]} | {k[1]} | {fa} | {fb} |")
    md += ["", f"VERDICT_TOKEN: {tok}"]
open(ad + "/split-diff.md", "w").write("\n".join(md) + "\n")
PY
    SPLIT_LINE=$(awk -F': ' '/^VERDICT_TOKEN:/ {print $2}' "$LOGD/hpa/split-diff.md" 2>/dev/null | tail -1)
    SPLIT_LINE=${SPLIT_LINE:-NOT_COMPARABLE}
    SPLIT_FIRST=$(awk -F': ' '/^FIRST_DIFF:/ {print $2}' "$LOGD/hpa/split-diff.md" 2>/dev/null | tail -1)
    LOGIT_STEP=$(awk -F, 'NR > 1 && $10+0 != 0 {print "S" $1 " row " $2 " step " $3 " maxdiff " $10; exit}' "$LOGD/hpa/xslot-solo2.csv" 2>/dev/null)
    LOGIT_STEP=${LOGIT_STEP:-none}
    say "I7g: SPLIT verdict $SPLIT_LINE ${SPLIT_FIRST:+(first: $SPLIT_FIRST)}; first logit-moving step: $LOGIT_STEP; solo2 max=${S2_HPA:-n/a}"
fi

# ---- I7h: does full ordering (TRUSS_DOORBELL_SERIAL=1) make the dynamic split exact? -------------------------
SER_LINE="n/a"; LOGIT_STEP_H="n/a"; S2_SER=""
if [ "$MODE" = I7h ]; then
    S2_SER=$(solo2_max ser)
    if [ -z "$S2_SER" ]; then SER_LINE=n/a
    elif awk -v a="$S2_SER" 'BEGIN { exit !(a + 0 == 0) }'; then SER_LINE=SERIAL_EXACT   # every solo2 line bit-exact
    else SER_LINE=SERIAL_STILL_BAD; fi
    LOGIT_STEP_H=$(awk -F, 'NR > 1 && $10+0 != 0 {print "S" $1 " row " $2 " step " $3 " maxdiff " $10; exit}' "$LOGD/ser/xslot-solo2.csv" 2>/dev/null)
    LOGIT_STEP_H=${LOGIT_STEP_H:-none}
    say "I7h: solo2 max=${S2_SER:-n/a} -> $SER_LINE; first logit-moving step: $LOGIT_STEP_H"
fi

# ---- the merged report: one section per arm, both measured in this one window ------------------------------
{
    if [ "$MODE" = I7c ]; then
        echo "# I7c - the DATA A/B: the plan is provably right (audit 0 violations), the bytes fed to the gemm are not"
        echo ""
        echo "Run $(date +'%Y-%m-%d %H:%M'); bench status \`$ST_BENCH\`. I7b measured: exactly-once + right weight + right"
        echo "plan everywhere (20480 checks, 0 violations) yet solo2 max logit diff ~20 with CPU_DYNAMIC=1, and EXACT"
        echo "with DYNAMIC=0. So a correctly-planned expert is applied over wrong BYTES (or the gemm reads the wrong"
        echo "slot): a slot refilled under the reader, a claim whose copy this pass's \`go\` does not cover, or a CPU"
        echo "worker reading x before publish. A/B first, theory after:"
        echo ""
        echo "| arm | HINT_K | PCIE_FRAC | DYNAMIC | ADMIT_IDLE | AUDIT | solo2 max_logit_diff | pass_ms mean xrows | margin>0.5 mismatches | status |"
        echo "|---|---|---|---|---|---|---|---|---|---|"
        for A in h0 p0 d0p a0 ck; do
            AST=$(awk -v a="$A" '$1 == a { print $2 }' "$LOGD/arms.txt" 2>/dev/null)
            ABIG=$( { awk -F, '$11=="0" && $7+0>0.5' "$LOGD/$A/xslot-gate.csv" 2>/dev/null | wc -l; } || true)
            case "$A" in
                h0) HK=0; PF=0.2; DY=1; AI=64; AU=0 ;;
                p0) HK=3; PF=0; DY=1; AI=64; AU=0 ;;
                d0p) HK=3; PF=0.2; DY=0; AI=64; AU=0 ;;
                a0) HK=3; PF=0.2; DY=1; AI=0; AU=0 ;;
                ck) HK=3; PF=0.2; DY=1; AI=64; AU=2 ;;
            esac
            case "$A" in
                h0) V=$(solo2_max h0); M=$(pass_ms_x h0) ;;
                p0) V=$(solo2_max p0); M=$(pass_ms_x p0) ;;
                d0p) V=$(solo2_max d0p); M=$(pass_ms_x d0p) ;;
                a0) V=$(solo2_max a0); M=$(pass_ms_x a0) ;;
                ck) V=$(solo2_max ck); M=$(pass_ms_x ck) ;;
            esac
            echo "| $A | $HK | $PF | $DY | $AI | $AU | ${V:--} | ${M:--} | ${ABIG:-0} | ${AST:-no-arm} |"
        done
        echo ""
        echo "**Reading: $GATE_LINE.** h0 clean + ck clean => the hint/prefetch allocations evict a slot a later gemm"
        echo "still reads; a0 clean => the claim/admit_step path (the only dynamic-only code); p0 clean => the copy"
        echo "path itself; ck bad => WHICH slot and how it was filled:"
        echo ""
        echo "ck checksum audit (\`TRUSS_MOE_AUDIT=2\`): $CK_BAD bad-slot lines; first: \`${CK_FIRST:-none}\`"
        echo ""
        echo "golden FIRST on GPU 1 (twice + byte compare, mtp slice regenerated): $GOLDEN_LINE"
    elif [ "$MODE" = I7h ]; then
        echo "# I7h - does forcing full ordering (\`TRUSS_DOORBELL_SERIAL=1\`) make the dynamic split exact? (hpa env)"
        echo ""
        echo "Run $(date +'%Y-%m-%d %H:%M'); bench status \`$ST_BENCH\`. I7g: the SPLIT is identical between the two"
        echo "teacher-fed solo runs, yet the logits move from step 0 (hpa env: hint, PCIe-copy and claim paths off),"
        echo "and static mode is exact but ~2x slower - its slack hides an ordering race. \`TRUSS_DOORBELL_SERIAL=1\`"
        echo "forces full ordering every layer: the GPU always waits for go (signaled even with no copies), and the"
        echo "copies wait behind a compute-stream event recorded by run_doorbell before that pass's wait_plan, so"
        echo "wait_compute happens on the doorbell path too. Bisect inside the binary: 2 = go wait only, 4 = gate only."
        echo ""
        echo "solo2 max_logit_diff ser=${S2_SER:--}; **verdict: $SER_LINE**; first step whose logits moved: ${LOGIT_STEP_H:-n/a}."
    elif [ "$MODE" = I7g ]; then
        echo "# I7g - does the CPU/GPU SPLIT itself differ between the two teacher-fed solo runs? (hpa env + TRUSS_MOE_AUDIT=3)"
        echo ""
        echo "Run $(date +'%Y-%m-%d %H:%M'); bench status \`$ST_BENCH\`. I7f measured the CPU tier HEALTHY (worst rel 5.2e-5)"
        echo "and the hpa window still showed solo2 max 8.46 with HINT_K=0 PCIE_FRAC=0 ADMIT_IDLE=0 - every CPU->GPU copy"
        echo "path off. One question before the GPU-side race theory: does the per-call SPLIT itself move? With"
        echo "\`TRUSS_MOE_AUDIT=3\` every MoE call prints \`SPLIT seq l n_cpu mask0 mask1 hash(to_cpu,gpu_ids)\`; the bench"
        echo "writes solo run 1 to \`solo-a.stderr\` and run 2 to \`solo-b.stderr\` (seq is a per-layer counter shifted by"
        echo "the phases in between, so the diff aligns the runs by the per-layer ordinal). One arm: hpa (DYNAMIC=1)."
        echo ""
        echo "solo2 max_logit_diff hpa=${S2_HPA:--}; **SPLIT verdict: $SPLIT_LINE** ${SPLIT_FIRST:+(first: $SPLIT_FIRST)};"
        echo "first step whose logits moved: ${LOGIT_STEP:-n/a}."
        echo ""
        if [ -f "$LOGD/hpa/split-diff.md" ]; then cat "$LOGD/hpa/split-diff.md"; echo ""; fi
    elif [ "$MODE" = I7b ]; then
        echo "# I7b - the DYNAMIC-split fix: an unordered meta-table upload now counts as a copy the GPU waits for"
        echo ""
        echo "Run $(date +'%Y-%m-%d %H:%M'); bench status \`$ST_BENCH\`. The bug (docs/lanes/i7b-notes.md): \`claim()/\`admit_step()\`"
        echo "land a claimed expert into the ring and its meta-table upload sits on the copy stream, but \`fetch()\` returned"
        echo "*no copies* when every routed GPU expert was already resident - so the doorbell path never ordered the gemm behind"
        echo "that upload and the kernel read a stale table entry: the expert term is zero/garbage (a 7-20 logit jump, timing-"
        echo "sensitive). The static split never applies a claimed expert on the GPU, which is why \`CPU_DYNAMIC=0\` was exact."
        echo "The fix: \`ExpertStore::fetch()\` also reports a copy when a meta upload is queued (\`Layer::meta_up\`); the I7"
        echo "join fix stays. Arms: \`a1\` = audit (TRUSS_MOE_AUDIT=1) on the OLD ordering (TRUSS_META_ORDER=0) - it must print"
        echo "the violation; \`fix\`/\`fix2\` = the fix, CPU_DYNAMIC=1, the gate pair."
        echo ""
        echo "**Gate: $GATE_LINE** (fix and fix2 both solo2 max_logit_diff < 0.1); fix vs fix2 pair: \`$DET_LINE\`."
        echo ""
        echo "golden FIRST in the window (pm2 stopped, GPU 1 only, mtp slice regenerated): $GOLDEN_LINE"
        echo ""
        echo "| arm | META_ORDER | AUDIT | solo2 max_logit_diff (gate < 0.1) | pass_ms mean xrows | margin>0.5 mismatches | status |"
        echo "|---|---|---|---|---|---|---|"
        for A in a1 fix fix2; do
            AST=$(awk -v a="$A" '$1 == a { print $2 }' "$LOGD/arms.txt" 2>/dev/null)
            ABIG=$( { awk -F, '$11=="0" && $7+0>0.5' "$LOGD/$A/xslot-gate.csv" 2>/dev/null | wc -l; } || true)
            AO=$([ "$A" = a1 ] && echo 0 || echo 1); AA=$([ "$A" = a1 ] && echo 1 || echo 0)
            echo "| $A | $AO | $AA | $(v=$(solo2_max "$A"); echo "${v:--}") | $(v=$(pass_ms_x "$A"); echo "${v:--}") | ${ABIG:-0} | ${AST:-no-arm} |"
        done
        echo ""
        echo "a1 audit (\`TRUSS_MOE_AUDIT=1 TRUSS_META_ORDER=0\`): $AUD_A1 MOE_AUDIT lines; first: \`${AUD_FIRST:-none}\`"
        echo ""
        [ -f "$LOGD/determinism.md" ] && cat "$LOGD/determinism.md" && echo ""
    elif [ "$MODE" = I7 ]; then
        echo "# I7 - the CPU-tier doorbell join fixed: gate = fix AND fix2 solo2 max_logit_diff < 0.1"
        echo ""
        echo "Run $(date +'%Y-%m-%d %H:%M'); bench status \`$ST_BENCH\`. The fix (docs/lanes/i7-notes.md): the CPU rows"
        echo "join is ONE kernel (\`spin_add_mapped\`) whose every block takes a system-scope acquire on \`cpu_done\`"
        echo "before reading the reused mapped \`b.y\` - before, the spin and the reads were separate kernels, so the"
        echo "reads could hit L2 lines of the PREVIOUS pass's rows while the flag already read \`seq\`."
        echo "All arms: S=8, teacher gate, teacher-fed solo2, CPU_TRELLIS=1; \`d0\` = CPU_DYNAMIC=0 (suspect-(c) control)."
        echo ""
        echo "**Gate: $GATE_LINE** (fix and fix2 both solo2 max_logit_diff < 0.1); fix vs fix2 pair: \`$DET_LINE\`."
        echo ""
        echo "| arm | CPU_DYNAMIC | solo2 max_logit_diff (gate < 0.1) | pass_ms mean xrows | margin>0.5 mismatches | status |"
        echo "|---|---|---|---|---|---|"
        for A in d0 fix fix2; do
            AST=$(awk -v a="$A" '$1 == a { print $2 }' "$LOGD/arms.txt" 2>/dev/null)
            ABIG=$( { awk -F, '$11=="0" && $7+0>0.5' "$LOGD/$A/xslot-gate.csv" 2>/dev/null | wc -l; } || true)
            echo "| $A | $([ "$A" = d0 ] && echo 0 || echo 1) | $(v=$(solo2_max "$A"); echo "${v:--}") | $(v=$(pass_ms_x "$A"); echo "${v:--}") | ${ABIG:-0} | ${AST:-no-arm} |"
        done
        echo ""
        echo "golden (the fixed build, 7 configs run twice and byte-compared): $GOLDEN_LINE"
        echo ""
        [ -f "$LOGD/determinism.md" ] && cat "$LOGD/determinism.md" && echo ""
    elif [ "$MODE" = I6 ]; then
        echo "# I6 - the S=8 teacher-gate bug: determinism, layer bisect, and the 6ea23c8 A/B"
        echo ""
        echo "Run $(date +'%Y-%m-%d %H:%M'); bench status \`$ST_BENCH\`. All arms: S=8 only (the bug is S=8-only),"
        echo "same prompts/steps/env; the arms differ only as listed. \`r1\`/\`r2\` are the SAME build twice - the"
        echo "determinism pair; \`dmp\` layer-bisects the first margin>0.5 step; \`i4\` reruns the gate on the"
        echo "6ea23c8 (I4) build; \`cp0\` reruns it with CPU_TRELLIS=0 (the I4-audit suspect: CPU-tier expert serving)."
        echo "solo2 in r1 is now TEACHER-FED (run 2 fed run 1's token every step) - the true noise floor."
        echo ""
        [ -f "$LOGD/determinism.md" ] && cat "$LOGD/determinism.md" && echo ""
        if [ ! -x "$BENCH_I4" ] && ! grep -q "^i4 OK" "$LOGD/arms.txt" 2>/dev/null; then
            echo "_The i4 arm needs \`$BENCH_I4\` (or the in-window build, \`$LOGD/i4build.log\`)._"
            echo ""
        fi
    else
        echo "# I5 - the batched cross-slot mixer (TRUSS_XSLOT_MIXER): one window, both arms"
        echo ""
        echo "Run $(date +'%Y-%m-%d %H:%M'); bench status \`$ST_BENCH\`. One bench process per arm - same model, prompts,"
        echo "steps, sizes and served env; the ONLY difference between the arms is \`TRUSS_XSLOT_MIXER\`:"
        for ARM in $(awk '$2 == "OK" { print $1 }' "$LOGD/arms.txt" 2>/dev/null); do
            echo "- mixer=${ARM#m} = $([ "${ARM#m}" = 1 ] && echo 'the BATCHED mixer: rope/prepare/select/attention, the GDN conv + delta-rule and the PLE conv + hist run ONCE per chunk, each row indexing its own slot state on the device' || echo 'the I3 PER-ROW mixer: the same kernels called once per row at T=1') - raw \`$LOGD/$ARM/xslot.log\`"
        done
        echo ""
        echo "Each arm's own report follows, unchanged (\`arm=xrows\` is the cross-slot pass under that arm's mixer,"
        echo "\`arm=solo\` the S-separate-passes baseline, \`arm=solo2\` the noise floor: the solo arm run twice)."
    fi
    for p in $PARTS; do echo; cat "$p"; done
    if [ -z "$PARTS" ]; then echo ""; echo "_No arm produced a report (status $ST_BENCH); raw data in $LOGD._"; fi
} > "$RESULTS"
say "merged report $RESULTS (arms: $PARTS)"

# ---- I6: TRACKER row (next free number) + docs/lanes/LOG.md line - append only, measured values ------------
if [ "$MODE" = I6 ] && [ -n "$PARTS" ]; then
    NROW=$(( $(grep -cE "^\| [0-9]+ \|" "$REPO/TRACKER.md" 2>/dev/null || echo 0) + 1 ))
    while grep -qE "^\| $NROW \|" "$REPO/TRACKER.md" 2>/dev/null; do NROW=$(( NROW + 1 )); done
    T1=$(grep -h "teacher rows" "$LOGD/r1/xslot.log" 2>/dev/null | tail -1 | sed 's/^xslot: //')
    OVER=$(grep -h "FIRST LAYER OVER" "$LOGD"/*/xslot.log 2>/dev/null | sed 's/^xslot: //' | tr '\n' ';' | sed 's/;$//')
    I4V=$(awk '$1 == "i4" { print $2 }' "$LOGD/arms.txt")
    {
        echo -n "| $NROW | 11-13 | Lanes I6: the S=8 gate bug - determinism pair, layer bisect, 6ea23c8 A/B (measured) | "
        echo -n "$ST_BENCH at S=8 x$STEPS steps teacher gate, r1 vs r2 same build twice = **$DET_LINE**; "
        echo -n "r1 ${T1:-no log}; dmp first layer over 1e-2: ${OVER:-none}; i4 arm (6ea23c8) status $I4V; "
        echo -n "cp0 (CPU_TRELLIS=0) arm $(awk '$1 == "cp0" { print $2 }' "$LOGD/arms.txt"); "
        echo "table docs/lanes/i6-results.md; raw $LOGD |"
    } >> "$REPO/TRACKER.md"
    # (the LOG line is one line - assembled then appended)
    {
        echo "- $(date +%H:%M) I6 window run (planner launched): bench=$ST_BENCH at S=8 x$STEPS teacher gate; "
        echo -n "r1 vs r2 (same build twice) = **$DET_LINE**; r1: ${T1:-no log}; dmp: ${OVER:-no layer over 1e-2}; "
        echo -n "i4 (6ea23c8) $I4V; cp0 (CPU_TRELLIS=0) $(awk '$1 == "cp0" { print $2 }' "$LOGD/arms.txt"); "
        echo "table docs/lanes/i6-results.md; raw $LOGD."
    } | tr -d '\n' | sed 's/  */ /g' >> "$REPO/docs/lanes/LOG.md"
    echo "" >> "$REPO/docs/lanes/LOG.md"
    say "TRACKER row $NROW + LOG line written"
fi

# ---- I7: TRACKER row + LOG line - append only, measured values ----------------------------------------------
if [ "$MODE" = I7 ] && [ -n "$PARTS" ]; then
    NROW=$(( $(grep -cE "^\| [0-9]+ \|" "$REPO/TRACKER.md" 2>/dev/null || echo 0) + 1 ))
    while grep -qE "^\| $NROW \|" "$REPO/TRACKER.md" 2>/dev/null; do NROW=$(( NROW + 1 )); done
    {
        echo -n "| $NROW | 11-13 | Lanes I7: CPU-tier join fixed (spin_add_mapped) - gate $GATE_LINE (measured) | "
        echo -n "$ST_BENCH at S=8 x$STEPS teacher gate + teacher-fed solo2; solo2 max_logit_diff d0=${S2_D0:-n/a} "
        echo -n "fix=${S2_FIX:-n/a} fix2=${S2_FIX2:-n/a} (gate fix&fix2 < 0.1 = $GATE_LINE); fix vs fix2 = $DET_LINE; "
        echo -n "pass_ms mean xrows d0=${PM_D0:-n/a} fix=${PM_FIX:-n/a} fix2=${PM_FIX2:-n/a}; golden: $GOLDEN_LINE; "
        echo "table docs/lanes/i7-results.md; raw $LOGD |"
    } >> "$REPO/TRACKER.md"
    {
        echo "- $(date +%H:%M) I7 window run (planner launched): bench=$ST_BENCH at S=8 x$STEPS teacher gate; "
        echo -n "solo2 max_logit_diff d0=${S2_D0:-n/a} fix=${S2_FIX:-n/a} fix2=${S2_FIX2:-n/a} -> gate $GATE_LINE; "
        echo -n "fix vs fix2 pair $DET_LINE; pass_ms xrows d0=${PM_D0:-n/a} fix=${PM_FIX:-n/a} fix2=${PM_FIX2:-n/a}; "
        echo -n "golden $GOLDEN_LINE; table docs/lanes/i7-results.md; raw $LOGD."
    } | tr -d '\n' | sed 's/  */ /g' >> "$REPO/docs/lanes/LOG.md"
    echo "" >> "$REPO/docs/lanes/LOG.md"
    say "TRACKER row $NROW + LOG line written"
fi

if [ "$MODE" = I7b ] && [ -n "$PARTS" ]; then
    NROW=$(( $(grep -cE "^\| [0-9]+ \|" "$REPO/TRACKER.md" 2>/dev/null || echo 0) + 1 ))
    while grep -qE "^\| $NROW \|" "$REPO/TRACKER.md" 2>/dev/null; do NROW=$(( NROW + 1 )); done
    {
        echo -n "| $NROW | 11-13 | Lanes I7b: DYNAMIC split fixed (meta_up: an unordered meta-table upload counts as a copy) - gate $GATE_LINE (measured) | "
        echo -n "$ST_BENCH at S=8 x$STEPS teacher gate + teacher-fed solo2, CPU_DYNAMIC=1; solo2 max_logit_diff "
        echo -n "a1=${S2_A1:-n/a} fix=${S2_FIX:-n/a} fix2=${S2_FIX2:-n/a} (gate fix&fix2 < 0.1 = $GATE_LINE); "
        echo -n "fix vs fix2 = $DET_LINE; pass_ms mean xrows a1=${PM_A1:-n/a} fix=${PM_FIX:-n/a} fix2=${PM_FIX2:-n/a}; "
        echo -n "a1 audit (META_ORDER=0): $AUD_A1 MOE_AUDIT lines ${AUD_FIRST:+[first: $AUD_FIRST]}; "
        echo -n "golden FIRST on GPU 1 (mtp slice regenerated): $GOLDEN_LINE; "
        echo "table docs/lanes/i7b-results.md; raw $LOGD |"
    } >> "$REPO/TRACKER.md"
    {
        echo "- $(date +%H:%M) I7b window run (planner launched): bench=$ST_BENCH at S=8 x$STEPS teacher gate, DYNAMIC=1; "
        echo -n "solo2 max_logit_diff a1=${S2_A1:-n/a} fix=${S2_FIX:-n/a} fix2=${S2_FIX2:-n/a} -> gate $GATE_LINE; "
        echo -n "fix vs fix2 pair $DET_LINE; pass_ms xrows a1=${PM_A1:-n/a} fix=${PM_FIX:-n/a} fix2=${PM_FIX2:-n/a}; "
        echo -n "a1 audit $AUD_A1 violations ${AUD_FIRST:+(first: $AUD_FIRST)}; golden $GOLDEN_LINE; "
        echo "table docs/lanes/i7b-results.md; raw $LOGD."
    } | tr -d '\n' | sed 's/  */ /g' >> "$REPO/docs/lanes/LOG.md"
    echo "" >> "$REPO/docs/lanes/LOG.md"
    say "TRACKER row $NROW + LOG line written"
fi

if [ "$MODE" = I7c ] && [ -n "$PARTS" ]; then
    NROW=$(( $(grep -cE "^\| [0-9]+ \|" "$REPO/TRACKER.md" 2>/dev/null || echo 0) + 1 ))
    while grep -qE "^\| $NROW \|" "$REPO/TRACKER.md" 2>/dev/null; do NROW=$(( NROW + 1 )); done
    {
        echo -n "| $NROW | 11-13 | Lanes I7c: the DATA A/B - HINT_K=0 / PCIE_FRAC=0 / DYNAMIC=0 control / slot-checksum audit (measured) | "
        echo -n "$ST_BENCH at S=8 x$STEPS teacher gate + teacher-fed solo2; solo2 max_logit_diff h0=${S2_H0:-n/a} "
        echo -n "p0=${S2_P0:-n/a} d0p=${S2_D0P:-n/a} a0=${S2_A0:-n/a} ck=${S2_CK:-n/a}; pass_ms xrows h0=${PM_H0:-n/a} p0=${PM_P0:-n/a} "
        echo -n "d0p=${PM_D0P:-n/a} ck=${PM_CK:-n/a}; ck audit bad slots: $CK_BAD ${CK_FIRST:+[first: $CK_FIRST]}; "
        echo -n "control: $GATE_LINE; golden FIRST on GPU 1: $GOLDEN_LINE; "
        echo "table docs/lanes/i7c-results.md; raw $LOGD |"
    } >> "$REPO/TRACKER.md"
    {
        echo "- $(date +%H:%M) I7c window run (planner launched): bench=$ST_BENCH at S=8 x$STEPS teacher gate; "
        echo -n "solo2 max_logit_diff h0=${S2_H0:-n/a} p0=${S2_P0:-n/a} d0p=${S2_D0P:-n/a} a0=${S2_A0:-n/a} ck=${S2_CK:-n/a}; "
        echo -n "pass_ms xrows h0=${PM_H0:-n/a} p0=${PM_P0:-n/a} d0p=${PM_D0P:-n/a} a0=${PM_A0:-n/a} ck=${PM_CK:-n/a}; "
        echo -n "ck bad slots $CK_BAD ${CK_FIRST:+(first: $CK_FIRST)}; $GATE_LINE; golden $GOLDEN_LINE; "
        echo "table docs/lanes/i7c-results.md; raw $LOGD."
    } | tr -d '\n' | sed 's/  */ /g' >> "$REPO/docs/lanes/LOG.md"
    echo "" >> "$REPO/docs/lanes/LOG.md"
    say "TRACKER row $NROW + LOG line written"
fi

# ---- I7g: TRACKER row + LOG line - append only, measured values ----------------------------------------------
if [ "$MODE" = I7g ] && [ -n "$PARTS" ]; then
    NROW=$(( $(grep -cE "^\| [0-9]+ \|" "$REPO/TRACKER.md" 2>/dev/null || echo 0) + 1 ))
    while grep -qE "^\| $NROW \|" "$REPO/TRACKER.md" 2>/dev/null; do NROW=$(( NROW + 1 )); done
    {
        echo -n "| $NROW | 11-13 | Lanes I7g: does the per-call CPU/GPU SPLIT differ between the two solo runs? (hpa env + MOE_AUDIT=3, measured) | "
        echo -n "$ST_BENCH at S=8 x$STEPS teacher gate + teacher-fed solo2; solo2 max_logit_diff hpa=${S2_HPA:-n/a}; "
        echo -n "SPLIT diff verdict: $SPLIT_LINE ${SPLIT_FIRST:+[first: $SPLIT_FIRST]}; "
        echo -n "first step whose logits moved: ${LOGIT_STEP:-n/a}; golden: n/a (GOLDEN=0); "
        echo "table docs/lanes/i7g-results.md; raw $LOGD |"
    } >> "$REPO/TRACKER.md"
    {
        echo "- $(date +%H:%M) I7g window run (planner launched): bench=$ST_BENCH at S=8 x$STEPS teacher gate; "
        echo -n "solo2 max_logit_diff hpa=${S2_HPA:-n/a}; SPLIT verdict $SPLIT_LINE ${SPLIT_FIRST:+(first: $SPLIT_FIRST)}; "
        echo -n "first logit-moving step ${LOGIT_STEP:-n/a}; raw $LOGD/hpa/split-diff.md; table docs/lanes/i7g-results.md."
    } | tr -d '\n' | sed 's/  */ /g' >> "$REPO/docs/lanes/LOG.md"
    echo "" >> "$REPO/docs/lanes/LOG.md"
    say "TRACKER row $NROW + LOG line written"
fi

# ---- I8: parse the draft configs, write the table + TRACKER row + LOG line ------------------------------------
if [ "$MODE" = I8 ]; then
    L8=$LOGD/dr/xslot.log
    f8() { awk -v pat="$1" -v key="$2" '$0 ~ pat { for (i = 1; i <= NF; i++) if (index($i, key "=") == 1) {
                sub(key "=", "", $i); print $i; exit } }' "$L8" 2>/dev/null; }
    P8D0=$(f8 'arm=xrows' mean);            T8D0=$(f8 'arm=xrows' tok_s_agg);  G8D0=$(f8 'S=8 gate rows' mismatches)
    P41=$(f8 'S=4 d=1 arm=mtp' mean);       T41=$(f8 'S=4 d=1 arm=mtp' tok_s_agg); A41=$(f8 'S=4 d=1 arm=mtp' accept_rate)
    K41=$(f8 'S=4 d=1 arm=mtp' tok/pass);   G41=$(f8 'S=4 d=1 mtp gate' mismatches)
    P23=$(f8 'S=2 d=3 arm=mtp' mean);       T23=$(f8 'S=2 d=3 arm=mtp' tok_s_agg); A23=$(f8 'S=2 d=3 arm=mtp' accept_rate)
    K23=$(f8 'S=2 d=3 arm=mtp' tok/pass);   G23=$(f8 'S=2 d=3 mtp gate' mismatches)
    VERDICT=$(awk -v a="${T41:-0}" -v b="${T23:-0}" -v d0="${T8D0:-0}" 'BEGIN {
        best = (a + 0 > b + 0 ? a + 0 : b + 0)
        if (best <= 0) print "NO_DATA"; else if (best > 142 && best > d0 + 0) print "BEATS_142"; else print "NO_BEAT" }')
    {
        echo ""
        echo "## I8: MTP drafts on the cross-slot pass (one load, served env, MIXER=0, steps=$STEPS, plen=$PLEN)"
        echo ""
        echo "| config | rows/pass | pass_ms mean | tok/pass | tok/s agg | accept rate | gate mismatches |"
        echo "|---|---|---|---|---|---|---|"
        echo "| S=8 d=0 (xrows baseline) | 8 | ${P8D0:-n/a} | 8.00 | ${T8D0:-n/a} | n/a | ${G8D0:-n/a} |"
        echo "| S=4 d=1 | 8 | ${P41:-n/a} | ${K41:-n/a} | ${T41:-n/a} | ${A41:-n/a} | ${G41:-n/a} |"
        echo "| S=2 d=3 | 8 | ${P23:-n/a} | ${K23:-n/a} | ${T23:-n/a} | ${A23:-n/a} | ${G23:-n/a} |"
        echo ""
        echo "**Verdict: $VERDICT** (this run's S=8 d=0 baseline: ${T8D0:-n/a} tok/s; the question's 142 tok/s)."
    } >> "$RESULTS"
    NROW=$(( $(grep -cE "^\| [0-9]+ \|" "$REPO/TRACKER.md" 2>/dev/null || echo 0) + 1 ))
    while grep -qE "^\| $NROW \|" "$REPO/TRACKER.md" 2>/dev/null; do NROW=$(( NROW + 1 )); done
    {
        echo -n "| $NROW | 11-13 | Lanes I8: MTP drafts on the cross-slot pass - per slot rows = 1 + d, one verify pass, greedy prefix accept (measured) | "
        echo -n "$ST_BENCH one load served env MIXER=0 x$STEPS; pass_ms S8d0=${P8D0:-n/a} S4d1=${P41:-n/a} S2d3=${P23:-n/a}; "
        echo -n "tok/s S8d0=${T8D0:-n/a} S4d1=${T41:-n/a} S2d3=${T23:-n/a}; accept d1=${A41:-n/a} d3=${A23:-n/a}; "
        echo -n "gate mismatches d0=${G8D0:-n/a} d1=${G41:-n/a} d3=${G23:-n/a}; verdict $VERDICT; "
        echo "table docs/lanes/i8-results.md; raw $LOGD |"
    } >> "$REPO/TRACKER.md"
    {
        echo "- $(date +%H:%M) I8 window run (planner launched): bench=$ST_BENCH one load, S=8 d=0 / S=4 d=1 / S=2 d=3, "
        echo -n "pass_ms ${P8D0:-n/a}/${P41:-n/a}/${P23:-n/a}, tok/s ${T8D0:-n/a}/${T41:-n/a}/${T23:-n/a}, "
        echo -n "accept d1=${A41:-n/a} d3=${A23:-n/a}, gate ${G8D0:-n/a}/${G41:-n/a}/${G23:-n/a} mismatches; verdict $VERDICT; "
        echo "table docs/lanes/i8-results.md; raw $LOGD."
    } | tr -d '\n' | sed 's/  */ /g' >> "$REPO/docs/lanes/LOG.md"
    echo "" >> "$REPO/docs/lanes/LOG.md"
    say "I8: verdict $VERDICT; TRACKER row $NROW + LOG line written"
fi

# ---- I10/I10b: the pp2 ping-pong numbers, the table + TRACKER row + LOG line ---------------------------------
if [ "$MODE" = I10 ] || [ "$MODE" = I10b ]; then
    L10=$LOGD/pp/xslot.log
    f10() { awk -v pat="$1" -v key="$2" '$0 ~ pat { for (i = 1; i <= NF; i++) if (index($i, key "=") == 1) {
                sub(key "=", "", $i); print $i; exit } }' "$L10" 2>/dev/null || true; }
    P_X=$(f10 'arm=xrows' mean || true);   T_X=$(f10 'arm=xrows' tok_s_agg || true)
    G_X=$(f10 'S=8 gate rows' mismatches || true)
    P_P=$(f10 'arm=pp2' mean || true);     T_P=$(f10 'arm=pp2' tok_s_agg || true)
    G_P=$(f10 'S=8 pp2 gate' mismatches || true)
    P_S=$(f10 'arm=solo group_ms' mean || true); T_S=$(f10 'arm=solo group_ms' tok_s_agg || true)
    GT_X=$(f10 'S=8 teacher rows' mismatches || true); GT_P=$(f10 'S=8 pp2 teacher rows' mismatches || true)
    SP=$(f10 'pp2 vs xrows' speedup || true)
    GATE_ON=$(grep -c "the copy gate is on" "$LOGD/pp/xslot.err" 2>/dev/null || true)   # I10b: 2 = both stages
    VT=$(grep -m1 "pp2 teacher verdict" "$L10" 2>/dev/null | awk '{ print $6 }' || true)   # EXACT|REDUCTION|BUG|MIXED
    PF=$(f10 'pp2 feed check' bad || true)   # I10b: tokens fed that are not that group's own previous argmax
    VP=$(awk -v a="${P_X:-0}" -v b="${P_P:-0}" -v g="${G_P:-1}" -v t="${GT_P:-1}" -v f="${PF:-0}" -v vt="${VT:-none}" 'BEGIN {
        if (b + 0 <= 0) { print "NO_DATA"; exit }
        if (f + 0 > 0) { print "FEED_BROKEN"; exit }
        if (g + 0 > 0 || t + 0 > 0 || vt != "EXACT") { print "GATE_NOT_EXACT_" vt; exit }
        if (b + 0 < a + 0) print "BEATS_XROWS"; else print "NO_BEAT" }')
    {
        echo ""
        echo "## $MODE: the two-group ping-pong (one load, served env, MIXER=1, S=8, steps=$STEPS, plen=$PLEN, n_ctx=$NCTX, TRUSS_EXPERT_GB=${ARM_EXPERT_GB:-13})"
        echo ""
        echo "Group A = slots 0-3, group B = slots 4-7, one thread each: stage 0 of B runs while stage 1 of A runs"
        echo "(A0 | (B0 || A1) | (A0' || B1) ...). Engine side: Pipeline::xrows(..., pp2) keeps head() inside the last"
        echo "stage's hold (Options::xslot_pp2 / TRUSS_XSLOT_PP2=1, default off). pass_ms = the wall time of one STEP"
        echo "(all 8 tokens, both groups), so it is directly comparable with the xrows pass."
        echo ""
        echo "| arm | rows per pass | pass_ms mean | tok/s agg | free gate mismatches | teacher gate mismatches |"
        echo "|---|---|---|---|---|---|"
        echo "| xrows (one pass, 8 rows) | 8 | ${P_X:-n/a} | ${T_X:-n/a} | ${G_X:-n/a} | ${GT_X:-n/a} |"
        echo "| pp2 (2 threads x 4 rows) | 4 + 4 | ${P_P:-n/a} | ${T_P:-n/a} | ${G_P:-n/a} | ${GT_P:-n/a} |"
        echo "| solo baseline (8 one-row passes) | 1 | ${P_S:-n/a} | ${T_S:-n/a} | n/a | n/a |"
        echo ""
        echo ""
        echo "pp2 feed check (each group fed its own previous argmax): bad=${PF:-n/a}; ring copy gate on in the log: ${GATE_ON:-0} of 2 stages."
        echo ""
        echo "**pp2 vs xrows: ${SP:-n/a}x** - **Verdict: $VP** (gate = every row vs that slot decoding alone)."
    } >> "$RESULTS"
    NROW=$(( $(grep -cE "^\| [0-9]+ \|" "$REPO/TRACKER.md" 2>/dev/null || echo 0) + 1 ))
    while grep -qE "^\| $NROW \|" "$REPO/TRACKER.md" 2>/dev/null; do NROW=$(( NROW + 1 )); done
    {
        echo -n "| $NROW | 11-13 | Lanes $MODE: two cross-slot groups ping-pong across the two stages (2 threads x 4 rows) - does stage 0 of B overlap stage 1 of A and pay? (measured) | "
        echo -n "$ST_BENCH one load served env MIXER=1 S=8 x$STEPS; pass_ms xrows=${P_X:-n/a} pp2=${P_P:-n/a} solo=${P_S:-n/a}; "
        echo -n "pp2/xrows=${SP:-n/a}x; tok/s xrows=${T_X:-n/a} pp2=${T_P:-n/a} solo=${T_S:-n/a}; "
        echo -n "gate mismatches pp2 free=${G_P:-n/a} pp2 teacher=${GT_P:-n/a} (xrows ${G_X:-n/a}/${GT_X:-n/a}); "
        echo -n "feed_bad=${PF:-n/a} copy_gate_stages=${GATE_ON:-0} n_ctx=$NCTX expert_gb=${ARM_EXPERT_GB:-13}; "
        echo -n "verdict $VP; docs/lanes/i10-notes.md; "
        echo "table docs/lanes/i10-results.md; raw $LOGD |"
    } >> "$REPO/TRACKER.md"
    {
        echo "- $(date +%H:%M) $MODE window run (planner launched): bench=$ST_BENCH one load, S=8, served env, MIXER=1, n_ctx=$NCTX expert_gb=${ARM_EXPERT_GB:-13}, "
        echo -n "xrows AND pp2 in the same process; pass_ms xrows=${P_X:-n/a} pp2=${P_P:-n/a} (=${SP:-n/a}x) solo=${P_S:-n/a}, "
        echo -n "tok/s pp2=${T_P:-n/a} vs xrows=${T_X:-n/a}; gate pp2 free=${G_P:-n/a} teacher=${GT_P:-n/a} mismatches; feed_bad=${PF:-n/a} copy_gate_stages=${GATE_ON:-0}; "
        echo -n "verdict $VP; notes docs/lanes/i10-notes.md; table docs/lanes/i10-results.md; raw $LOGD."
    } | tr -d '\n' | sed 's/  */ /g' >> "$REPO/docs/lanes/LOG.md"
    echo "" >> "$REPO/docs/lanes/LOG.md"
    say "$MODE: verdict $VP; TRACKER row $NROW + LOG line written"
fi

# ---- I10c: the pp2 A/B (hst vs hst+serial) - the table + TRACKER row + LOG line ---------------------------
if [ "$MODE" = I10c ]; then
    f10c() { awk -v pat="$1" -v key="$2" '$0 ~ pat { for (i = 1; i <= NF; i++) if (index($i, key "=") == 1) {
                sub(key "=", "", $i); print $i; exit } }' "$3" 2>/dev/null || true; }
    for A in x0 x1; do
        LA="$LOGD/$A/xslot.log"; EA="$LOGD/$A/xslot.err"
        P=$(f10c 'arm=pp2' mean "$LA");            T=$(f10c 'arm=pp2' tok_s_agg "$LA")
        GT=$(f10c 'S=8 pp2 teacher rows' mismatches "$LA")
        MG=$(f10c 'S=8 pp2 teacher rows' margin_gt_0.5 "$LA")
        MD=$(f10c 'S=8 pp2 teacher rows' max_logit_diff_all "$LA")
        PF=$(f10c 'pp2 feed check' bad "$LA")
        GX=$(f10c 'S=8 teacher rows' mismatches "$LA")        # the xrows arm in the SAME run: the control
        PX=$(f10c 'arm=xrows' mean "$LA")
        VT=$(grep -m1 'pp2 teacher verdict' "$LA" 2>/dev/null | awk '{ print $6 }')
        GO=$(grep -c 'the copy gate is on' "$EA" 2>/dev/null)
        V=NO_DATA
        if [ -f "$LA" ] && [ -n "$GT" ]; then
            if [ "${PF:-0}" != 0 ]; then V=FEED_BROKEN
            elif [ "$GT" = 0 ]; then V=EXACT
            elif [ "$VT" = BUG ]; then V=BUG
            else V=MIXED; fi
        fi
        printf -v "P_$A"  '%s' "$P";  printf -v "T_$A"  '%s' "$T"
        printf -v "GT_$A" '%s' "$GT"; printf -v "MG_$A" '%s' "$MG"; printf -v "MD_$A" '%s' "$MD"
        printf -v "PF_$A" '%s' "$PF"; printf -v "GX_$A" '%s' "$GX"; printf -v "PX_$A" '%s' "$PX"
        printf -v "VT_$A" '%s' "$VT"; printf -v "GO_$A" '%s' "$GO"; printf -v "V_$A"  '%s' "$V"
        say "I10c arm $A: verdict $V (pp2 teacher=${GT:-n/a} margin>0.5=${MG:-n/a} maxdiff=${MD:-n/a} pass_ms=${P:-n/a} feed_bad=${PF:-n/a} copy_gate_stages=${GO:-0})"
    done
    VP=$(awk -v a="${V_x0:-NO_DATA}" -v b="${V_x1:-NO_DATA}" 'BEGIN {
        if (a == "NO_DATA" || b == "NO_DATA") { print "PARTIAL_" a "_" b; exit }
        if (a == "EXACT" && b == "EXACT") print "LOCALIZED_TO_COPIES_OR_HINTS"
        else if (a == "EXACT") print "SERIAL_ARM_ADDS_A_BUG"
        else if (b == "EXACT") print "ORDERING_INSIDE_THE_BELL"
        else print "NOT_THE_RING_NOT_THE_ORDERING" }')
    {
        echo ""
        echo "## I10c: where pp2's error lives - the deterministic-config A/B (one load per arm, MIXER=1, S=8, steps=$STEPS, n_ctx=$NCTX, TRUSS_EXPERT_GB=${ARM_EXPERT_GB:-18})"
        echo ""
        echo "Both arms are pp2 (2 threads x 4 rows, head inside the last stage's hold) in the hst config"
        echo "(HINT_K=0 PCIE_FRAC=0 ADMIT_IDLE=0 TRUSS_SPLIT_T=0, docs/lanes/i7ij-results.md): no PCIe, hint or"
        echo "claim copies at all, so the ring is never written during decode. x1 adds TRUSS_DOORBELL_SERIAL=1"
        echo "(every layer also waits for \`go\`; the copies wait behind run_doorbell's own compute event)."
        echo "The gate is the I4 teacher gate: every row vs that slot decoding alone, both fed the solo tokens."
        echo ""
        echo "| arm | env | pp2 pass_ms | tok/s agg | pp2 teacher mismatches | with solo margin > 0.5 | max logit diff | arm verdict |"
        echo "|---|---|---|---|---|---|---|---|"
        echo "| x0 | hst | ${P_x0:-n/a} | ${T_x0:-n/a} | ${GT_x0:-n/a} | ${MG_x0:-n/a} | ${MD_x0:-n/a} | ${V_x0:-NO_DATA} |"
        echo "| x1 | hst + DOORBELL_SERIAL=1 | ${P_x1:-n/a} | ${T_x1:-n/a} | ${GT_x1:-n/a} | ${MG_x1:-n/a} | ${MD_x1:-n/a} | ${V_x1:-NO_DATA} |"
        echo ""
        echo "In-run control (the same process, the same load): xrows (one 8-row pass) teacher mismatches"
        echo "x0=${GX_x0:-n/a} x1=${GX_x1:-n/a}, pass_ms x0=${PX_x0:-n/a} x1=${PX_x1:-n/a}. pp2 feed check (each group"
        echo "fed its own previous argmax): bad x0=${PF_x0:-n/a} x1=${PF_x1:-n/a}; ring copy gate on: x0=${GO_x0:-0},"
        echo "x1=${GO_x1:-0} of 2 stages."
        echo ""
        echo "**Reading: ${VP}** - x0 EXACT => the copies/hints/split (the ungated ring writers, i10-notes.md (f));"
        echo "x0 bad + x1 EXACT => the ordering inside the per-layer Bell; both bad => the CPU-tier staging or"
        echo "something per-stage that is not the ring."
    } >> "$RESULTS"
    NROW=$(( $(grep -cE "^\| [0-9]+ \|" "$REPO/TRACKER.md" 2>/dev/null || echo 0) + 1 ))
    while grep -qE "^\| $NROW \|" "$REPO/TRACKER.md" 2>/dev/null; do NROW=$(( NROW + 1 )); done
    {
        echo -n "| $NROW | 11-13 | Lanes I10c: localize pp2's error - pp2 in the deterministic hst config, and again with the serial doorbell path (2 arms, one load each) | "
        echo -n "$ST_BENCH S=8 x$STEPS teacher gate, MIXER=1, n_ctx=$NCTX expert_gb=${ARM_EXPERT_GB:-18}; "
        echo -n "x0(hst) pp2 teacher=${GT_x0:-n/a} margin>0.5=${MG_x0:-n/a} maxdiff=${MD_x0:-n/a} pass_ms=${P_x0:-n/a} -> ${V_x0:-NO_DATA}; "
        echo -n "x1(hst+serial) pp2 teacher=${GT_x1:-n/a} margin>0.5=${MG_x1:-n/a} maxdiff=${MD_x1:-n/a} pass_ms=${P_x1:-n/a} -> ${V_x1:-NO_DATA}; "
        echo -n "xrows control teacher=${GX_x0:-n/a}/${GX_x1:-n/a}; feed_bad=${PF_x0:-n/a}/${PF_x1:-n/a}; verdict $VP; "
        echo "docs/lanes/i10-notes.md (f); table docs/lanes/i10c-results.md; raw $LOGD |"
    } >> "$REPO/TRACKER.md"
    {
        echo "- $(date +%H:%M) I10c window run (planner launched): bench=$ST_BENCH two arms one load each, pp2 + teacher gate, hst config (steps=$STEPS, n_ctx=$NCTX, expert_gb=${ARM_EXPERT_GB:-18}); "
        echo -n "x0 pp2 teacher=${GT_x0:-n/a} mismatches (margin>0.5=${MG_x0:-n/a}, maxdiff=${MD_x0:-n/a}, ${P_x0:-n/a} ms) -> ${V_x0:-NO_DATA}; "
        echo -n "x1 (+DOORBELL_SERIAL=1) ${GT_x1:-n/a} (maxdiff=${MD_x1:-n/a}, ${P_x1:-n/a} ms) -> ${V_x1:-NO_DATA}; "
        echo -n "xrows control ${GX_x0:-n/a}/${GX_x1:-n/a}; reading: $VP; notes docs/lanes/i10-notes.md (f); table docs/lanes/i10c-results.md; raw $LOGD."
    } | tr -d '\n' | sed 's/  */ /g' >> "$REPO/docs/lanes/LOG.md"
    echo "" >> "$REPO/docs/lanes/LOG.md"
    say "I10c: verdict $VP; TRACKER row $NROW + LOG line written"
fi

# ---- I7h: TRACKER row + LOG line - append only, measured values ----------------------------------------------
if [ "$MODE" = I7h ] && [ -n "$PARTS" ]; then
    NROW=$(( $(grep -cE "^\| [0-9]+ \|" "$REPO/TRACKER.md" 2>/dev/null || echo 0) + 1 ))
    while grep -qE "^\| $NROW \|" "$REPO/TRACKER.md" 2>/dev/null; do NROW=$(( NROW + 1 )); done
    {
        echo -n "| $NROW | 11-13 | Lanes I7h: does TRUSS_DOORBELL_SERIAL=1 (forced full ordering) make the dynamic split exact? (hpa env, measured) | "
        echo -n "$ST_BENCH at S=8 x$STEPS teacher gate + teacher-fed solo2; solo2 max_logit_diff ser=${S2_SER:-n/a}; "
        echo -n "verdict: $SER_LINE; first step whose logits moved: ${LOGIT_STEP_H:-n/a}; golden: n/a (GOLDEN=0); "
        echo "table docs/lanes/i7h-results.md; raw $LOGD |"
    } >> "$REPO/TRACKER.md"
    {
        echo "- $(date +%H:%M) I7h window run (planner launched): bench=$ST_BENCH at S=8 x$STEPS teacher gate; "
        echo -n "solo2 max_logit_diff ser=${S2_SER:-n/a}; verdict $SER_LINE; "
        echo -n "first logit-moving step ${LOGIT_STEP_H:-n/a}; raw $LOGD/ser; table docs/lanes/i7h-results.md."
    } | tr -d '\n' | sed 's/  */ /g' >> "$REPO/docs/lanes/LOG.md"
    echo "" >> "$REPO/docs/lanes/LOG.md"
    say "TRACKER row $NROW + LOG line written"
fi

if [ "$MODE" = I10c ]; then
    echo "$MODE DONE bench=$ST_BENCH steps=$STEPS expert_gb=${ARM_EXPERT_GB:-18} x0(hst)=[teacher=${GT_x0:-n/a} margin_gt05=${MG_x0:-n/a} maxdiff=${MD_x0:-n/a} pass_ms=${P_x0:-n/a} tok_s=${T_x0:-n/a} -> ${V_x0:-NO_DATA}] x1(hst+serial)=[teacher=${GT_x1:-n/a} margin_gt05=${MG_x1:-n/a} maxdiff=${MD_x1:-n/a} pass_ms=${P_x1:-n/a} tok_s=${T_x1:-n/a} -> ${V_x1:-NO_DATA}] xrows_control_teacher=[${GX_x0:-n/a}/${GX_x1:-n/a}] feed_bad=[${PF_x0:-n/a}/${PF_x1:-n/a}] reading=$VP arms=[$(tr '\n' ' ' < "$LOGD/arms.txt")] table ${RESULTS#$REPO/}; raw $LOGD" \
        > "$LOGD/done_line.txt"
elif [ "$MODE" = I10 ] || [ "$MODE" = I10b ]; then
    echo "$MODE DONE bench=$ST_BENCH pass_ms=[xrows=${P_X:-n/a} pp2=${P_P:-n/a} solo=${P_S:-n/a}] pp2/xrows=${SP:-n/a}x tok_s=[xrows=${T_X:-n/a} pp2=${T_P:-n/a}] gate=[pp2_free=${G_P:-n/a} pp2_teacher=${GT_P:-n/a} xrows=${G_X:-n/a}/${GT_X:-n/a}] feed_bad=${PF:-n/a} copy_gate=${GATE_ON:-0} expert_gb=${ARM_EXPERT_GB:-13} verdict=$VP arms=[$(tr '\n' ' ' < "$LOGD/arms.txt")] table ${RESULTS#$REPO/}; raw $LOGD" \
        > "$LOGD/done_line.txt"
elif [ "$MODE" = I8 ]; then
    echo "I8 DONE bench=$ST_BENCH pass_ms=[S8d0=${P8D0:-n/a} S4d1=${P41:-n/a} S2d3=${P23:-n/a}] tok_s=[S8d0=${T8D0:-n/a} S4d1=${T41:-n/a} S2d3=${T23:-n/a}] accept=[d1=${A41:-n/a} d3=${A23:-n/a}] gate=[d0=${G8D0:-n/a} d1=${G41:-n/a} d3=${G23:-n/a}] verdict=$VERDICT arms=[$(tr '\n' ' ' < "$LOGD/arms.txt")] table ${RESULTS#$REPO/}; raw $LOGD" \
        > "$LOGD/done_line.txt"
elif [ "$MODE" = I7h ]; then
    echo "I7h DONE bench=$ST_BENCH solo2max=[ser=${S2_SER:-n/a}] verdict=$SER_LINE first_logit_step=[${LOGIT_STEP_H:-n/a}] arms=[$(tr '\n' ' ' < "$LOGD/arms.txt")] table ${RESULTS#$REPO/}; raw $LOGD" \
        > "$LOGD/done_line.txt"
elif [ "$MODE" = I7g ]; then
    echo "I7g DONE bench=$ST_BENCH solo2max=[hpa=${S2_HPA:-n/a}] split=$SPLIT_LINE split_first=[${SPLIT_FIRST:-none}] first_logit_step=[${LOGIT_STEP:-n/a}] arms=[$(tr '\n' ' ' < "$LOGD/arms.txt")] table ${RESULTS#$REPO/}; raw $LOGD" \
        > "$LOGD/done_line.txt"
elif [ "$MODE" = I7c ]; then
    echo "I7c DONE bench=$ST_BENCH control=[$GATE_LINE] solo2max=[h0=${S2_H0:-n/a} p0=${S2_P0:-n/a} d0p=${S2_D0P:-n/a} a0=${S2_A0:-n/a} ck=${S2_CK:-n/a}] pass_ms=[h0=${PM_H0:-n/a} p0=${PM_P0:-n/a} d0p=${PM_D0P:-n/a} a0=${PM_A0:-n/a} ck=${PM_CK:-n/a}] ck_bad=${CK_BAD} ck_first=[${CK_FIRST:-none}] golden=[$GOLDEN_LINE] arms=[$(tr '\n' ' ' < "$LOGD/arms.txt")] table ${RESULTS#$REPO/}; raw $LOGD" \
        > "$LOGD/done_line.txt"
elif [ "$MODE" = I7b ]; then
    echo "I7b DONE bench=$ST_BENCH gate=$GATE_LINE solo2max=[a1=${S2_A1:-n/a} fix=${S2_FIX:-n/a} fix2=${S2_FIX2:-n/a}] pass_ms=[a1=${PM_A1:-n/a} fix=${PM_FIX:-n/a} fix2=${PM_FIX2:-n/a}] det_fix_pair=$DET_LINE audit_a1=${AUD_A1:-0} golden=[$GOLDEN_LINE] arms=[$(tr '\n' ' ' < "$LOGD/arms.txt")] table ${RESULTS#$REPO/}; raw $LOGD" \
        > "$LOGD/done_line.txt"
elif [ "$MODE" = I7 ]; then
    echo "I7 DONE bench=$ST_BENCH gate=$GATE_LINE solo2max=[d0=${S2_D0:-n/a} fix=${S2_FIX:-n/a} fix2=${S2_FIX2:-n/a}] pass_ms=[d0=${PM_D0:-n/a} fix=${PM_FIX:-n/a} fix2=${PM_FIX2:-n/a}] det_fix_pair=$DET_LINE golden=[$GOLDEN_LINE] arms=[$(tr '\n' ' ' < "$LOGD/arms.txt")] table ${RESULTS#$REPO/}; raw $LOGD" \
        > "$LOGD/done_line.txt"
elif [ "$MODE" = I6 ]; then
    I4ST=$(awk '$1 == "i4" { print $2 }' "$LOGD/arms.txt")
    I4N=$(awk -F, '$11=="0" && $7+0>0.5' "$LOGD/i4/xslot-gate.csv" 2>/dev/null | wc -l)
    I4V="n/a"; [ "$I4ST" = OK ] && { [ "$I4N" -gt 0 ] && I4V=present || I4V=absent; }
    OVER=$(grep -h "FIRST LAYER OVER" "$LOGD"/*/xslot.log 2>/dev/null | grep -o "layer=[0-9]* row=[0-9]*" | tr '\n' ',' | sed 's/,$//')
    echo "I6 DONE bench=$ST_BENCH det=$DET_LINE i4_6ea23c8=$I4V first_over=${OVER:-none} arms=[$(tr '\n' ' ' < "$LOGD/arms.txt")] table ${RESULTS#$REPO/}; raw $LOGD" \
        > "$LOGD/done_line.txt"
else
    echo "I5 DONE bench=$ST_BENCH arms=[$(tr '\n' ' ' < "$LOGD/arms.txt")] table ${RESULTS#$REPO/}; raw $LOGD" \
        > "$LOGD/done_line.txt"
fi
DONE_LINE=$(cat "$LOGD/done_line.txt" 2>/dev/null || echo "$TAG DONE bench=$ST_BENCH; parse failed, raw data in $LOGD")
ring "$DONE_LINE"
trap - EXIT

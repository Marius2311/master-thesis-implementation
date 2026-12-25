#!/usr/bin/env bash
# =============================================================================
# ops/night_run.sh — one command from the frozen setup to the finished training data (docs/training-data.md §7)
#
#   1. builds the small and the full ticket pool (CPU) and checks the full one
#   2. trial: the real generation on 120 training tasks of the small pool
#   3. automatic checks (evaluation/generation_checks.py). STOP ends the run here, WARN only stands in the summary
#   4. freezes the full pool: write-protected, with its hash
#   5. the full generation: every task of sft_train
#   6. afterwards, never in the way of 1-5: the 27B and the 4B on dev without selection, judge and label page
# Prompt, rule and sampling: config/agent_setup.json.
#
# Usage on the H100, in tmux:
#   tmux new -d -s night "bash ops/night_start.sh > /data/msc/night.log 2>&1"
#   cat /data/msc/night/status.txt          what it does right now
#   cat /data/msc/night/summary.txt         checks, pool, numbers: this is what to send back
#   bash ops/night_run.sh stop              ends everything incl. the model server; nothing finished is lost
# The same start command continues after a stop or a crash. After a STOP of the checks it stops there again; to go on anyway:
#   touch /data/msc/night/go_on
# Exit code 0 = the training data are complete.
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")/.."
B=${B:-/data/msc}
N=${NIGHT:-$B/night}
mkdir -p "$N"
case "${1:-}" in
  stop)
    # only while the lock is held: an old number could belong to another program by now
    [ -f "$N/pid" ] && ! flock -n "$N/.lock" true && kill -TERM -- "-$(cat "$N/pid")" 2>/dev/null || { echo "nothing is running in $N"; exit 1; }
    for _ in $(seq 90); do
      for l in "$N/.lock" "$N/trial/.lock" "$N/sft_full/.lock"; do [ ! -f "$l" ] || flock -n "$l" true || { sleep 1; continue 2; }; done
      { echo "stopped"; exit 0; }
    done
    echo "still running after 90 seconds, see $N/status.txt"; exit 1 ;;
  "") ;;
  *) echo "unknown: $1 (only: stop)"; exit 1 ;;
esac

exec 8>"$N/.lock"
flock -n 8 || { echo "the night run is already active, see $N/status.txt"; exit 1; }
ps -o pgid= -p $$ | tr -d ' ' >"$N/pid"
export B TAU2PY=${TAU2PY:-$B/pool2_boosted/venv-tau2/bin/python} PYTHONPATH="$PWD" LOGURU_LEVEL=ERROR
POLL=${POLL:-60}
SETUP=$PWD/config/agent_setup.json
TRIAL_DIR=$N/trial POOL=$N/pool_full FULL=$N/sft_full
status() { echo "$(date '+%d %b %H:%M') $*" >"$N/status.txt"; }
say() { echo "== $(date '+%d %b %H:%M') $*"; status "$*"; }
note() { echo "$*" | tee -a "$N/summary.txt"; }
stop_here() { say "STOPPED: $*"; note "STOPPED: $*"; note "(continue: the same start command; after a stop of the checks first: touch $N/go_on)"; exit 1; }
trap 'say "stopped from outside; the same start command continues"; exit 143' TERM HUP INT
[ -x "$TAU2PY" ] || stop_here "no python in $TAU2PY"
[ -z "$(git status --porcelain --untracked-files=no)" ] || stop_here "this clone holds uncommitted changes, so its version could not be named"
COMMIT=$(git rev-parse HEAD)
[ ! -f "$N/commit" ] || [ "$(cat "$N/commit")" = "$COMMIT" ] || stop_here "$N was started with commit $(cat "$N/commit"), now $COMMIT; use another folder (NIGHT=...)"
echo "$COMMIT" >"$N/commit"
{ echo "Night run, commit $COMMIT"; echo "started $(date '+%d %b %H:%M')"; } >"$N/summary.txt"

# checks NAME POOL ARGS: 0 = go on. The result stands in the summary
checks() {
  local name=$1 pool=$2; shift 2
  DB_BAHN_DATA="$pool" "$TAU2PY" evaluation/generation_checks.py "$@" --data "$pool" --out "$N/checks_$name.json" >"$N/checks_$name.txt" 2>>"$N/errors.log"
  local rc=$?
  note "--- checks: $name ---"; cat "$N/checks_$name.txt"; cat "$N/checks_$name.txt" >>"$N/summary.txt"
  return $rc
}
go_on() { [ -f "$N/go_on" ] && note "went on because of $N/go_on"; }

# --- 1. ticket pools (CPU) ------------------------------------------------------------------------
build_pool() {   # build_pool PROFILE FOLDER: appears under its name only when it is complete
  [ -f "$2/split_tasks.json" ] && return 0
  say "building the $1 ticket pool (CPU, a few minutes)"
  chmod -R u+w "$2.part" 2>/dev/null; rm -rf "$2.part"; mkdir -p "$2.part"
  "$TAU2PY" sdg_pipeline/db_bahn/seed_worldstate.py --gtfs-dir data/raw/db_sandbox/gtfs_de_fv --out "$2.part/db.json" --seed 42 >"$N/pool_$1.log" 2>&1 \
    && DB_BAHN_DATA="$2.part" "$TAU2PY" sdg_pipeline/db_bahn/gen_tasks.py --seed 42 --profile "$1" --out-dir "$2.part" >>"$N/pool_$1.log" 2>&1 \
    || { tail -5 "$N/pool_$1.log"; stop_here "the $1 pool could not be built (see $N/pool_$1.log)"; }
  mv "$2.part" "$2"
}
build_pool small "$N/pool_small"
build_pool full "$POOL"
checks pool "$POOL" pool || go_on || stop_here "a check of the full ticket pool failed"

# --- 2. trial, 3. checks --------------------------------------------------------------------------
gpu_free() {     # another program on the GPU would only show as a server that does not start
  command -v nvidia-smi >/dev/null || return 0
  local used
  for _ in $(seq "${GPU_WAIT_LOOKS:-30}"); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
    [ "${used:-0}" -lt 8000 ] && return 0
    status "WAITING for the GPU, another program uses $used MiB"; sleep "$POLL"
  done
  return 1
}
progress() {     # progress NAME LOG: writes the state of a running generation into status.txt
  local line n total share t0=0 n0=0 now
  while sleep "$POLL"; do
    line=$(tail -c 20000 "$2" 2>/dev/null | grep -aoE '^ +[0-9]+/[0-9]+ +verified-yield=[0-9]+%' | tail -1)
    [ -n "$line" ] || continue
    IFS='/ =' read -r n total _ share <<<"$(echo $line)"
    now=$(date +%s)
    # the first look, or the server was restarted and the count began again
    if [ "$t0" = 0 ] || [ "$n" -lt "$n0" ]; then t0=$now; n0=$n; status "$1: $n of $total open tasks done"; continue; fi
    [ "$n" -gt "$n0" ] || continue
    status "$1: $n of $total open tasks done, $share of them solved, about $(awk "BEGIN{printf \"%.1f\", ($total-$n)*($now-$t0)/($n-$n0)/3600}") h left"
  done
}
generate() {     # generate NAME FOLDER [VAR=VALUE ...]: ops/generate_sft.sh with the paths of the machine
  local name=$1 dir=$2 watch rc; shift 2
  gpu_free || stop_here "the GPU was not free, another program uses it"
  say "$name (details: $dir/generate.log)"
  progress "$name" "$dir/generate.log" 8>&- & watch=$!
  env SETUP="$SETUP" WORK="$dir" "$@" bash ops/smoke/wp5_h100.sh 8>&-; rc=$?
  kill "$watch" 2>/dev/null; wait "$watch" 2>/dev/null
  return $rc
}
if [ ! -f "$N/trial_ok" ]; then
  generate "trial" "$TRIAL_DIR" TRIAL=1 RAW_RUNS=0 TASKS_DIR="$N/pool_small" || stop_here "the trial did not finish: $(tail -1 "$TRIAL_DIR/generate.log" 2>/dev/null)"
  TOTAL=$("$TAU2PY" -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["sft_train"]))' "$POOL/split_tasks.json")
  say "checking the trial"
  checks trial "$N/pool_small" trial --work "$TRIAL_DIR" --setup "$SETUP" --full-tasks "$TOTAL" || go_on \
    || stop_here "the checks of the trial found something alarming: $(grep '^STOP' "$N/checks_trial.txt" | head -3 | tr '\n' ' ')"
  touch "$N/trial_ok"
else
  note "--- checks: trial (from before) ---"; cat "$N/checks_trial.txt" >>"$N/summary.txt"
fi

# --- 4. freeze ------------------------------------------------------------------------------------
if [ ! -f "$POOL/FROZEN" ]; then
  { echo "commit $COMMIT"; echo "frozen $(date -u '+%Y-%m-%d %H:%M') UTC"; (cd "$POOL" && sha256sum db.json tasks.json answer_keys.json split_tasks.json); } >"$POOL/FROZEN"
  chmod -R a-w "$POOL"
fi
(cd "$POOL" && grep json FROZEN | sha256sum -c --quiet) || stop_here "the frozen pool was changed"
note "full pool frozen in $POOL"

# --- 5. the full generation -----------------------------------------------------------------------
note "full generation started or continued $(date '+%d %b %H:%M')"
generate "FULL GENERATION" "$FULL" TRIAL=0 RAW_RUNS=0 TASKS_DIR="$POOL" || stop_here "the full generation did not finish: $(tail -1 "$FULL/generate.log" 2>/dev/null)"
note "full generation finished $(date '+%d %b %H:%M')"
checks full "$POOL" trial --work "$FULL" --setup "$SETUP" --full-tasks 0 || note "LOOK AT THE CHECKS OF THE FULL DATA before any training"
say "FULL GENERATION DONE: $FULL/sft"

# --- 6. measurements ------------------------------------------------------------------------------
if [ "${MEASURE:-1}" = 1 ]; then
  generate "measuring the 27B and the 4B on dev" "$TRIAL_DIR" TRIAL=1 RAW_RUNS=1 TASKS_DIR="$N/pool_small" \
    && note "label page and judge: $TRIAL_DIR/wp4" || note "the measurements on dev are not complete ($TRIAL_DIR/generate.log); the training data are not affected"
fi
say "ALL DONE. Training data: $FULL/sft; send back $N/summary.txt"

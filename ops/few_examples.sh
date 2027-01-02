#!/usr/bin/env bash
# =============================================================================
# ops/few_examples.sh — does the format with plans and checks need fewer demonstrations than plain ReAct? (docs/few-examples.md)
#   bash ops/few_examples.sh prep     CPU, a few minutes, as soon as the teacher runs of react_twins are finished, also while the GPU works: builds and checks the small sets
#   bash ops/few_examples.sh run      in tmux: waits until ops/rl_queue.sh has ended, then 12 short trainings (2 formats x 2 sizes x 3 seeds), each with its
#                                     runs on dev, then the table. The same command continues after a stop or a reboot; finished runs are skipped
#   bash ops/few_examples.sh status   what is finished, running, failed; may be called at any time
#   cat /data/msc/few/result.txt      the table, written again after every pair of runs
# Settings fixed before the first result: 256 updates of 16 examples for every run, dev runs after update 128 and 256, the rule for the checkpoint as everywhere.
# Every run is ops/sft_run.sh train, so the lock of the GPU, the restart and the repair of lost attempts are the ones of the main runs.
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
MODE=${1:-}
case "$MODE" in prep|run|status) ;; *) sed -n '3,12p' "$0"; exit 2 ;; esac
export B=${B:-/data/msc}
SFT=${SFT:-$B/sft} RL=${RL:-$B/rl} COMPARE=${COMPARE:-$B/compare} FEW=${FEW:-$B/few} WAIT=${WAIT:-60}
export POOL=${POOL:-$B/fill/pool_0} PYTHONPATH=$PWD
MAIN=${MAIN:-$SFT/full_s42/data} REACT=$COMPARE/react_twins
TAU2PY=${TAU2PY:-$B/pool2_boosted/venv-tau2/bin/python} PY=${SFT_PY:-$SFT/venv/bin/python}
STEPS=256 CHECKS="128 256" SEEDS="42 43 44" SIZES="256 1024"
if [ "$MODE" = status ]; then
  cat "$FEW/queue.txt" 2>/dev/null; echo "--- now"; cat "$FEW/status.txt" "$SFT/status.txt" 2>/dev/null; echo "--- result so far"; cat "$FEW/result.txt" 2>/dev/null; exit 0
fi
mkdir -p "$FEW"
log() { echo "$(date '+%d %b %H:%M') $*" | tee -a "$FEW/queue.txt"; }
status() { echo "$(date '+%d %b %H:%M') $*" >"$FEW/status.txt"; }
stop_here() { log "STOPPED: $*"; status "STOPPED: $*"; exit 1; }
exec 7>"$FEW/.lock"; flock -n 7 || { echo "already active, see $FEW/queue.txt"; exit 1; }
[ -z "$(git status --porcelain --untracked-files=no)" ] || stop_here "this clone holds uncommitted changes, so its version could not be named"

if [ "$MODE" = prep ]; then
  grep -q '^finished' "$REACT/summary.txt" 2>/dev/null || stop_here "the ReAct demonstrations are not finished yet ($REACT/summary.txt)"
  [ ! -e "$FEW/started" ] || stop_here "the trainings have started, so the sets must not change any more"
  student=$("$TAU2PY" -c "import json, sys; print(json.load(open(sys.argv[1]))['model'])" "$SFT/full_s42/run/run.json") && [ -r "$student/config.json" ] || stop_here "the model of the main training was not found"
  rm -rf "$FEW/sets.part"
  nice "$TAU2PY" data_pipeline/build_few_sft.py --full "$MAIN" --react "$REACT/sft" --keys "$REACT/pool/answer_keys.json" --out "$FEW/sets.part" >"$FEW/prep.txt" 2>"$FEW/prep.log" || stop_here "$(tail -1 "$FEW/prep.log")"
  for d in "$FEW"/sets.part/n*; do
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 nice "$PY" training_pipeline/check_sft_data.py --data "$d" --model "$student" --out "$d/tokens.json" >>"$FEW/prep.log" 2>&1 || stop_here "the token check failed: $(tail -1 "$FEW/prep.log")"
  done
  "$TAU2PY" ops/lib/few_stats.py tokens "$FEW/sets.part" >>"$FEW/prep.txt" 2>>"$FEW/prep.log" || stop_here "$(tail -1 "$FEW/prep.log")"
  rm -rf "$FEW/sets"; mv "$FEW/sets.part" "$FEW/sets"
  (cd "$FEW/sets" && sha256sum n*/*.jsonl) >"$FEW/sets.sha256"
  cat "$FEW/prep.txt"; log "PREP DONE at $(git rev-parse --short HEAD), send back $FEW/prep.txt"; status "prep done"; exit 0
fi

# --- run ---------------------------------------------------------------------------------------------
[ -s "$FEW/sets.sha256" ] && (cd "$FEW/sets" && sha256sum --quiet -c "$FEW/sets.sha256") || stop_here "the sets are missing or changed: bash ops/few_examples.sh prep"
free=$(($(df --output=avail "$FEW" | tail -1) / 1048576)); [ "$free" -ge "${NEED_GB:-35}" ] || stop_here "only $free GB free, ${NEED_GB:-35} needed"
# the queue holds its lock from its first to its last part; between two parts the GPU is free, and nothing may slip in there. After a reboot no lock is
# held although the queue is not finished, so its last line must say that it has ended
queue_over() {
  local f
  tail -n 1 "$RL/queue.txt" 2>/dev/null | grep -qE 'QUEUE (DONE|ENDED)' || return 1
  for f in "$RL/.lock_queue" "$RL/.lock_takeover"; do [ ! -e "$f" ] || flock -n "$f" true || return 1; done
}
if [ -z "${NO_WAIT:-}" ]; then
  until queue_over && sleep "$WAIT" && queue_over; do status "waiting for the end of ops/rl_queue.sh"; sleep "$WAIT"; done
fi
log "start at $(git rev-parse --short HEAD), $free GB free"; touch "$FEW/started"
name_of() { echo "${1}_n${2}_s$3"; }
finished() { grep -q '^finished' "$SFT/summary_$(name_of "$@").txt" 2>/dev/null; }
table() { "$TAU2PY" ops/lib/few_stats.py result --pool "$POOL" --sft "$SFT" --sets "$FEW/sets" >"$FEW/result.part" 2>"$FEW/result.log" && mv "$FEW/result.part" "$FEW/result.txt" || log "no table: $(tail -1 "$FEW/result.log")"; }
# after a hard kill, parts of the last run can live on: a program that still holds the lock of the trainings, and the model server, which would block the GPU
# for ever. Only servers of the runs of this script are ended; nobody else starts any, and this script holds its own lock
ready() {
  local p g
  until flock -n "$SFT/.lock_train" true; do status "waiting for another training that is still active ($(cat "$SFT/status.txt" 2>/dev/null))"; sleep "$WAIT"; done
  for p in $(pgrep -u "$(id -u)" -f "vllm[^ ]* serve $SFT/(full|react_twins)_n[0-9]+_s[0-9]+/merged_ep"); do
    g=$(ps -o pgid= -p "$p" | tr -d ' '); [ -n "$g" ] || continue
    log "ending a server that was left behind (process $p)"; kill -TERM -- "-$g" 2>/dev/null; sleep 5; kill -KILL -- "-$g" 2>/dev/null
  done
}
one() {       # one VARIANT SIZE SEED
  local name try epochs c evals=""
  name=$(name_of "$@"); epochs=$((STEPS * 16 / $2)); for c in $CHECKS; do evals="$evals $((c * 16 / $2))"; done
  finished "$@" && { log "$name: already finished"; return 0; }
  for try in 1 2; do
    [ $try = 1 ] || sleep "${RETRY:-90}"
    ready
    log "$name: started$([ $try = 1 ] || echo ' again')"; status "$name"
    env OUT="$SFT" SFT_DATA="$FEW/sets/n$2_s$3" VARIANT="$1" TAG="_n$2" SEED="$3" EPOCHS="$epochs" EVAL_EPOCHS="${evals# }" timeout --foreground -k 300 "${LIMIT:-12h}" bash ops/sft_run.sh train 7>&-
    finished "$@" && { log "$name: finished"; return 0; }
    log "$name: stopped ($(grep '^STOPPED' "$SFT/summary_$name.txt" 2>/dev/null | tail -1 | cut -c1-250))"
  done
  return 1
}
# whole comparisons first: after every two runs one size of one seed is complete
for round in 1 2; do
  failed=""
  for s in $SEEDS; do for n in $SIZES; do
    for v in full react_twins; do [ $round = 2 ] && finished $v $n $s || one $v $n $s || failed="$failed $(name_of $v $n $s)"; done
    table
  done; done
  [ -n "$failed" ] || break
  [ $round = 2 ] || log "not finished, tried once more:$failed"
done
[ -z "$failed" ] && { log "ALL DONE, send back $FEW/result.txt"; status "ALL DONE"; } || { log "ENDED, not finished:$failed"; status "ENDED, not finished:$failed"; exit 1; }

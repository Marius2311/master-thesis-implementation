#!/usr/bin/env bash
# Everything that is left to train on the H100, one after the other, after the queued SFT runs (docs/rl-training.md, section 1). Start it in tmux:
#   STEPS=64 bash ops/rl_queue.sh        STEPS: number of updates, the same for every RL run; a later start with another number is refused
#   bash ops/rl_queue.sh status          what is finished, running, failed; may be called at any time
# - waits until the tmux sessions of the SFT (SFT_SESSIONS) have ended; until then it only looks every minute and touches nothing
# - RUNS, in this order:
#     speed                     how many attempts at a time are fastest
#     base                      the untrained model on dev
#     repair                    attempts of finished dev runs that were lost through a failed request (ops/rl_run.sh repair)
#     trial                     the parts for the later models once in small (ops/chain_trial.sh); a fault there stops nothing
#     condition:seed            RL and its runs on dev (ops/rl_run.sh)
#     teacher:KIND              runs of the 27B and the training set made from them (ops/teacher_runs.sh)
#     sft:VARIANT:seed          SFT and its runs on dev (ops/sft_run.sh)
# - a part that stops is continued once, then the next one follows. What is not finished is tried once more at the end. A part whose data or model is missing is skipped
# - RL only: before its second and third seed the rule of ops/lib/rl_stats.py (rl_only) decides on dev whether the seed is needed
# - the same command continues after a stop or a reboot; finished parts are skipped, also with a later commit
#   touch /data/msc/rl/skip_rl_only      leaves out all RL-only runs that have not started (also skip_rl_only_s43, skip_react_twins, skip_outcome_only, ...)
#   TAKEOVER=1 STEPS=64 bash ops/rl_queue.sh     while an older queue is active: it finishes the part it is working on and leaves out all others
#                             (through skip files, named in handover.txt), then this one takes them back and goes on. Nothing is interrupted
#   touch /data/msc/rl/force_rl_only     RL only runs with every seed, whatever the rule says
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
export B=${B:-/data/msc}; export OUT=${OUT:-$B/rl} SFT=${SFT:-$B/sft} COMPARE=${COMPARE:-$B/compare} POOL=${POOL:-$B/fill/pool_0}
TAU2PY=${TAU2PY:-$B/pool2_boosted/venv-tau2/bin/python}
if [ "${1:-}" = status ]; then
  cat "$OUT/queue.txt"; echo "--- now"
  ls -t "$OUT/status.txt" "$SFT/status.txt" "$COMPARE"/*/status.txt "$COMPARE"/trial/*/status.txt 2>/dev/null | head -1 | xargs -r cat
  [ ! -s "$OUT/compare.txt" ] || { echo "--- comparisons on dev"; cat "$OUT/compare.txt"; }
  exit 0
fi
export STEPS=${STEPS:?number of updates, for example STEPS=64}
RUNS=${RUNS:-speed base trial sft_rl:42 rl_only:42 repair sft_rl:43 rl_only:43 sft_rl:44 rl_only:44 teacher:react_twins sft:react_twins:42 react_twins:42 no_self_caused:42 teacher:outcome_only sft:outcome_only:42 outcome_only:42 teacher:react_clean sft:react_clean:42 react_clean:42}
SFT_SESSIONS=${SFT_SESSIONS:-sfttrain sftnext sftthird} WAIT=${WAIT:-60} LIMIT=${LIMIT:-40h}
mkdir -p "$OUT"
log() { echo "$(date '+%d %b %H:%M') $*" | tee -a "$OUT/queue.txt"; }
[ -z "$(git status --porcelain --untracked-files=no)" ] || { log "STOPPED: this clone holds uncommitted changes"; exit 1; }
[ -s "$OUT/test_passed" ] || { log "STOPPED: the GPU test has not passed yet"; exit 1; }
[ -f "$OUT/steps" ] || echo "$STEPS" >"$OUT/steps"
[ "$(cat "$OUT/steps")" = "$STEPS" ] || { log "STOPPED: the runs so far use $(cat "$OUT/steps") steps, not $STEPS"; exit 1; }
name_of() { case "$1" in teacher:*|sft:*:*) echo "$1" | tr : _ | sed 's/_\([0-9]*\)$/_s\1/' ;; *:*) echo "${1%%:*}_s${1##*:}" ;; *) echo "$1" ;; esac; }
summary() {   # summary RUN -> the file whose line "finished" tells that the part is done
  case "$1" in teacher:*) echo "$COMPARE/${1#*:}/summary.txt" ;; sft:*) local v=${1#sft:}; echo "$SFT/summary_${v%%:*}_s${v##*:}.txt" ;; *) echo "$OUT/summary_$(name_of "$1").txt" ;; esac
}
finished() { grep -q '^finished' "$(summary "$1")" 2>/dev/null; }
exec 7>"$OUT/.lock_queue"
if ! flock -n 7; then
  [ -n "${TAKEOVER:-}" ] || { echo "the queue is already active, see $OUT/queue.txt (TAKEOVER=1 replaces what it has not started yet)"; exit 1; }
  exec 6>"$OUT/.lock_takeover"; flock -n 6 || { echo "another queue is already waiting to take over"; exit 1; }
  for r in $RUNS; do      # a part that is being worked on does not look at these files any more
    f=skip_$(name_of "$r"); finished "$r" || [ -e "$OUT/$f" ] || { echo "$f" >>"$OUT/handover.txt"; touch "$OUT/$f"; }
  done
  log "the queue at $(git rev-parse --short HEAD) takes over as soon as the active one has finished its part"
  until flock -n 7; do sleep "${POLL:-5}" 6>&- 7>&-; done; exec 6>&-
fi
if [ -s "$OUT/handover.txt" ]; then      # also after a reboot during the wait. Skip files of somebody else are not in the list and stay
  while read -r f; do case "$f" in skip_*/*) ;; skip_*) rm -f "$OUT/$f" ;; esac; done <"$OUT/handover.txt"
  mv "$OUT/handover.txt" "$OUT/handover_done.txt"; log "took over from the earlier queue"
fi
running() { local s; for s in $SFT_SESSIONS; do tmux has-session -t "=$s" 2>/dev/null && return 0; done; return 1; }
log "queue at $(git rev-parse --short HEAD), $STEPS steps, $(($(df --output=avail "$OUT" | tail -1) / 1048576)) GB free: $RUNS"
if running; then log "waiting for the end of the SFT runs"; while running; do sleep "$WAIT"; done; log "the SFT sessions have ended"; fi

# a part that was killed hard leaves its server behind, which would block the card for ever; whoever holds the lock may remove it
reap() (
  flock -n 8 || exit 0
  for p in $(pgrep -f "^[^ ]*python[^ ]* [^ ]*vllm[^ ]* serve ([^ ]*models--Qwen--Qwen3(-4B|[.]8-27B)/|${TEACHER:-$B}/|$B/)[^ ]* --dtype bfloat16"); do
    [ "$(ps -o uid= -p "$p" | tr -d ' ')" = "$(id -u)" ] || continue
    log "ending a server that was left behind (process $p)"; g=$(ps -o pgid= -p "$p" | tr -d ' ')
    kill -TERM -- "-$g" 2>/dev/null; sleep 5; kill -KILL -- "-$g" 2>/dev/null
  done
) 7>&- 8>"$B/gpu.lock"
within() { case "$1" in react_*|outcome_only*) echo 0 ;; *) echo 0.01 ;; esac; }
versus() {    # versus FULL OTHER: a finished model next to the one of the full method, once
  local t="$(basename "$2") ($(basename "$(dirname "$2")"))"
  grep -qF "$t against $(basename "$1")," "$OUT/compare.txt" 2>/dev/null && return
  { echo "$t against $(basename "$1"), $(date '+%d %b %H:%M')"; "$TAU2PY" ops/lib/rl_stats.py versus "$POOL" "$1" "$2" --within-a "$(within "$(basename "$1")")" --within-b "$(within "$(basename "$2")")"; } >"$OUT/compare.part" 2>&1 \
    && cat "$OUT/compare.part" >>"$OUT/compare.txt" || log "no comparison for $t: $(tail -1 "$OUT/compare.part")"
}

one() {       # one RUN -> 2: something it needs is missing
  local r=$1 name c s from why try
  name=$(name_of "$r"); c=${r#teacher:}; c=${c#sft:}; s=${c##*:}; c=${c%%:*}
  finished "$r" && { log "$name: already finished"; return 0; }
  [ ! -e "$OUT/skip_$name" ] && [ ! -e "$OUT/skip_$c" ] || { log "$name: left out on request"; return 0; }
  case "$r" in
    teacher:react_clean) finished teacher:react_twins || { log "$name: skipped, the runs for react_twins are not finished"; return 2; } ;;
    trial) [ "$(cat "$OUT/trial_failed" 2>/dev/null)" != "$(git rev-parse HEAD)" ] || { log "trial: failed before with this commit, not repeated"; return 0; } ;;
    speed|base|repair|teacher:*) ;;
    sft:*) [ -s "$COMPARE/$c/sft/${c}_train.jsonl" ] && finished "teacher:$c" || { log "$name: skipped, the training set of $c is missing"; return 2; } ;;
    *) from=$(sed -n "s/^  $c: *{start: *\([a-z_]*\),.*/\1/p" config/rl.yaml)
       [ -n "$from" ] || { log "$name: unknown condition"; return 1; }
       [ "$from" = base ] || [ -e "$SFT/${from}_s$s/run/selected/adapter_config.json" ] || { log "$name: skipped, $SFT/${from}_s$s/run/selected is missing"; return 2; }
       if [ "$c" = rl_only ]; then
         why=$(PYTHONPATH=$PWD "$TAU2PY" ops/lib/rl_stats.py rl_only "$POOL" "$OUT" "$s" 2>>"$OUT/queue_errors.log"); rc=$?
         [ -z "$why" ] || log "$name, rule for RL only: $why"
         if [ $rc = 10 ]; then
           [ -e "$OUT/force_rl_only" ] || { log "$name: left out by the rule (touch $OUT/force_rl_only and the start command again run it)"; return 0; }
           log "$name: runs all the same on request"
         elif [ $rc != 0 ]; then log "$name: the rule failed (see $OUT/queue_errors.log), so the seed runs"; fi
       fi ;;
  esac
  for try in 1 2; do
    [ "$r/$try" != trial/2 ] || { git rev-parse HEAD >"$OUT/trial_failed"; return 1; }        # the core runs do not wait for a second one
    [ $try = 1 ] || sleep "${RETRY:-90}"        # what is left of the first try has time to end
    log "$name: started$([ $try = 1 ] || echo ' again')"; reap
    case "$r" in
      speed|base|repair) timeout --foreground -k 300 "$LIMIT" bash ops/rl_run.sh "$r" 7>&- ;;
      trial) timeout --foreground -k 300 "${TRIAL_LIMIT:-4h}" bash ops/chain_trial.sh 7>&- ;;
      teacher:*) env -u OUT -u POOL timeout --foreground -k 300 "$LIMIT" bash ops/teacher_runs.sh "$c" 7>&- ;;
      sft:*) env OUT="$SFT" SFT_DATA="$COMPARE/$c/sft" VARIANT="$c" SEED="$s" timeout --foreground -k 300 "$LIMIT" bash ops/sft_run.sh train 7>&- ;;
      *) CONDITION=$c SEED=$s timeout --foreground -k 300 "$LIMIT" bash ops/rl_run.sh train 7>&- ;;
    esac
    if finished "$r"; then
      # the start models: 8 GB each, made again from the SFT adapter in a minute (ops/rl_run.sh); keeping all of them would fill the disk before the end
      case "$r" in teacher:*|sft:*|speed|base|repair|trial) ;; *) rm -rf "${OUT:?}"/start_*_s[0-9]* ;; esac
      log "$name: finished, $(($(df --output=avail "$OUT" | tail -1) / 1048576)) GB free"
      case "$r" in sft:*) versus "$SFT/full_s$s" "$SFT/${c}_s$s" ;; rl_only:*|react_*:*|outcome_only:*|no_self_caused:*) [ ! -e "$OUT/sft_rl_s$s/run/selected" ] || versus "$OUT/sft_rl_s$s" "$OUT/$name" ;; esac
      if [ "$r" = repair ]; then      # the comparisons so far were made with the numbers before the repair
        [ ! -s "$OUT/compare.txt" ] || mv "$OUT/compare.txt" "$OUT/compare_before_repair.txt"
        for s in 42 43 44; do [ ! -e "$OUT/sft_rl_s$s/run/selected" ] || [ ! -e "$OUT/rl_only_s$s/run/selected" ] || versus "$OUT/sft_rl_s$s" "$OUT/rl_only_s$s"; done
      fi
      # with and without tickets that carry a deviation: what the deviations alone add
      case "$r" in sft:react_clean:*) versus "$SFT/react_twins_s$s" "$SFT/react_clean_s$s" ;; react_clean:*) [ ! -e "$OUT/react_twins_s$s/run/selected" ] || versus "$OUT/react_twins_s$s" "$OUT/react_clean_s$s" ;; esac
      return 0
    fi
    log "$name: stopped ($(grep '^STOPPED' "$(summary "$r")" 2>/dev/null | tail -1 | cut -c1-250))"
  done
  return 1
}
export PYTHONPATH=$PWD
again="" failed=""
for r in $RUNS; do one "$r" || case "$r" in speed) ;; trial) log "THE TRIAL FAILED: the core runs go on; send $OUT/summary_trial.txt" ;; *) again="$again $r" ;; esac; done
[ -z "$again" ] || log "not finished, tried once more:$again"
for r in $again; do one "$r" || failed="$failed $r"; done
[ -z "$failed" ] && log "QUEUE DONE" || { log "QUEUE ENDED, not finished:$failed"; exit 1; }

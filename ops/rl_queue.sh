#!/usr/bin/env bash
# All RL runs one after the other on the H100, after the queued SFT runs (docs/rl-training.md, section 1). Start it in tmux:
#   STEPS=64 bash ops/rl_queue.sh        STEPS: number of updates, the same for every run; a later start with another number is refused
# - waits until the tmux sessions of the SFT (SFT_SESSIONS) have ended; until then it only looks every minute and touches nothing
# - RUNS: "speed" = how many attempts at a time are fastest; "base" = the untrained model on dev; else condition:seed. A run that stops is continued once, then the next one follows
# - a run whose SFT model is missing is skipped, and tried once more at the end
# - the same command continues the queue after a stop; finished runs are skipped
#   touch /data/msc/rl/skip_rl_only      leaves out all RL-only runs that have not started (also skip_rl_only_s43 for a single run)
#   cat /data/msc/rl/queue.txt           what is finished, running, failed
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
export B=${B:-/data/msc}; export OUT=${OUT:-$B/rl} SFT=${SFT:-$B/sft} STEPS=${STEPS:?number of updates, for example STEPS=64}
RUNS=${RUNS:-speed base sft_rl:42 rl_only:42 sft_rl:43 rl_only:43 sft_rl:44 rl_only:44 no_self_caused:42}
SFT_SESSIONS=${SFT_SESSIONS:-sfttrain sftnext sftthird} WAIT=${WAIT:-60}
mkdir -p "$OUT"
exec 7>"$OUT/.lock_queue"; flock -n 7 || { echo "the queue is already active, see $OUT/queue.txt"; exit 1; }
log() { echo "$(date '+%d %b %H:%M') $*" | tee -a "$OUT/queue.txt"; }
[ -z "$(git status --porcelain --untracked-files=no)" ] || { log "STOPPED: this clone holds uncommitted changes"; exit 1; }
[ -s "$OUT/test_passed" ] || { log "STOPPED: the GPU test has not passed yet"; exit 1; }
[ -f "$OUT/steps" ] || echo "$STEPS" >"$OUT/steps"
[ "$(cat "$OUT/steps")" = "$STEPS" ] || { log "STOPPED: the runs so far use $(cat "$OUT/steps") steps, not $STEPS"; exit 1; }
finished() { grep -q '^finished' "$OUT/summary_$1.txt" 2>/dev/null; }
running() { local s; for s in $SFT_SESSIONS; do tmux has-session -t "=$s" 2>/dev/null && return 0; done; return 1; }
log "queue at $(git rev-parse --short HEAD), $STEPS steps: $RUNS"
if running; then log "waiting for the end of the SFT runs"; while running; do sleep "$WAIT"; done; log "the SFT sessions have ended"; fi

one() {       # one RUN -> 2: its SFT model is missing
  local c=${1%%:*} s=${1##*:} name from
  if [ "$1" = base ] || [ "$1" = speed ]; then name=$1; else name=${c}_s$s; fi
  finished "$name" && { log "$name: already finished"; return 0; }
  [ ! -e "$OUT/skip_$name" ] && [ ! -e "$OUT/skip_$c" ] || { log "$name: left out on request"; return 0; }
  if [ "$name" != base ] && [ "$name" != speed ]; then
    from=$(sed -n "s/^  $c: *{start: *\([a-z_]*\),.*/\1/p" config/rl.yaml)
    [ -n "$from" ] || { log "$name: unknown condition"; return 1; }
    [ "$from" = base ] || [ -e "$SFT/${from}_s$s/run/selected/adapter_config.json" ] || { log "$name: skipped, $SFT/${from}_s$s/run/selected is missing"; return 2; }
  fi
  local try
  for try in 1 2; do
    log "$name: started$([ $try = 1 ] || echo ' again')"
    if [ "$1" = base ] || [ "$1" = speed ]; then bash ops/rl_run.sh "$1" 7>&-; else CONDITION=$c SEED=$s bash ops/rl_run.sh train 7>&-; fi && finished "$name" && { log "$name: finished"; return 0; }
    log "$name: stopped ($(grep '^STOPPED' "$OUT/summary_$name.txt" 2>/dev/null | tail -1 | cut -c1-250))"
  done
  return 1
}
later="" failed=""
for r in $RUNS; do one "$r"; case $? in 0) ;; 2) later="$later $r" ;; *) failed="$failed $r" ;; esac; done
for r in $later; do one "$r" || failed="$failed $r"; done
[ -z "$failed" ] && log "QUEUE DONE" || { log "QUEUE ENDED, not finished:$failed"; exit 1; }

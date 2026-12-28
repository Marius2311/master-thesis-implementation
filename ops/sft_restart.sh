#!/usr/bin/env bash
# Start the SFT training without NEFTune (docs/sft-training.md, section 2), whether or not the version with NEFTune is already running, and queue
# the same training with another seed behind it.   Run it in a clone of its own:   bash ops/sft_restart.sh
#   - stops the tmux sessions "sftnext" and "sfttrain", waits until the training is gone
#   - moves results of the old version aside (full_s42_neftune5_<time>), deletes nothing
#   - carries the GPU test over from commit 1a791a3: this version differs only in the missing noise (one random tensor less per example),
#     so memory, speed, restart, merge and vLLM are the same; the full test is not repeated
#   - "sfttrain": waits until the training sets are built and checked, then trains seed 42; "sftnext": then seed 43 on the same data
# Refuses if the old training has already saved an epoch, or if another training or test holds the lock.
set -u
cd "$(dirname "$0")/.." || exit 1
B=${B:-/data/msc} OUT=${OUT:-/data/msc/sft} OLD=1a791a303b02c3d4fa38bb51b4b4da8066299269
FILL=${FILL:-$B/fill}; READY=${READY:-$FILL/final/sft_check.json} ENDED=${ENDED:-$FILL/spare_dir_1/ended_early} POLL=${POLL:-30}
stop_here() { echo "STOPPED, $*"; exit 1; }
finished() { grep -q '^finished' "$OUT/summary_full_s$1.txt" 2>/dev/null; }
now() { date '+%d %b %H:%M'; }

case ${1:-start} in
start)
  NEW=$(git rev-parse HEAD) || exit 1
  [ -z "$(git status --porcelain --untracked-files=no)" ] || stop_here "nothing changed: this clone holds uncommitted changes"
  passed=$(cat "$OUT/test_passed" 2>/dev/null)
  [ "$passed" = "$OLD" ] || [ "$passed" = "$NEW" ] || stop_here "nothing changed: the GPU test has not passed with commit $OLD"
  [ "$passed" = "$NEW" ] && [ -d "$OUT/full_s42" ] && stop_here "nothing changed: the training of this version already exists, see $OUT/status.txt"
  [ ! -e "$OUT/full_s42/run/ep1" ] || stop_here "nothing changed: the old training has already finished an epoch, ask first"
  for s in sftnext sfttrain; do tmux kill-session -t "=$s" 2>/dev/null && echo "stopped the session $s"; done
  # ending the session does not end the Python process: the shell of ops/sft_run.sh waits for it before it reacts
  T="train_traj.py.*--out $OUT/full_s42/run"
  pkill -TERM -f "$T" && echo "stopping the old training"
  for _ in $(seq 30); do pgrep -f "$T" >/dev/null || break; sleep 2; done
  pkill -KILL -f "$T" && sleep 5
  exec 9>"$OUT/.lock_train"
  flock -w 60 9 || stop_here "another training still holds $OUT/.lock_train"
  exec 9>&-
  if [ -e "$OUT/full_s42" ] || [ -e "$OUT/full_s42.log" ]; then
    aside=$OUT/full_s42_neftune5_$(date +%m%d_%H%M%S); mkdir "$aside" || exit 1
    for f in full_s42 full_s42.log summary_full_s42.txt; do [ ! -e "$OUT/$f" ] || mv "$OUT/$f" "$aside/" || stop_here "$OUT/$f could not be moved"; done
    echo "the old training was stopped and moved to $aside"
  else echo "the old training had not started"; fi
  [ "$passed" = "$NEW" ] || { cp "$OUT/test_passed" "$OUT/test_passed_$OLD" && echo "$NEW" >"$OUT/test_passed"; } || exit 1
  tmux new -d -s sfttrain "bash ops/sft_restart.sh first > '$B/sft_train.log' 2>&1" || stop_here "tmux could not start sfttrain"
  tmux new -d -s sftnext "bash ops/sft_restart.sh second > '$B/sft_next.log' 2>&1" || stop_here "tmux could not start sftnext"
  sleep "${LOOK:-20}"; echo "--- sfttrain"; tail -4 "$B/sft_train.log"; echo "--- sftnext"; tail -2 "$B/sft_next.log"; tmux ls ;;
first)
  echo "$(now) waiting for the checked training sets"
  until [ -s "$READY" ] && [ "$READY" -nt "$ENDED" ] && [ "$READY" -nt "$FILL/final/sft/manifest.json" ]; do sleep "$POLL"; done
  SEED=42 bash ops/sft_run.sh train ;;
second)
  echo "$(now) waiting for the end of the first run"
  while tmux has-session -t '=sfttrain' 2>/dev/null; do sleep "$POLL"; done
  [ -f "$OUT/full_s42/data/manifest.json" ] || stop_here "the first run ended before its training began, so nothing is started"
  flock "$OUT/.lock_train" true
  if finished 42; then echo "$(now) first run finished"; else echo "$(now) first run stopped early, continuing it once"; SEED=42 bash ops/sft_run.sh train; fi
  echo "$(now) starting seed 43"
  SFT_DATA=$OUT/full_s42/data SEED=43 bash ops/sft_run.sh train
  finished 42 && finished 43 && echo "$(now) BOTH RUNS DONE" || echo "$(now) ENDED, but not every run finished: see $OUT/summary_full_s42.txt and summary_full_s43.txt" ;;
*) stop_here "unknown: $1" ;;
esac

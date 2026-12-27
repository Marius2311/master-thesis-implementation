#!/usr/bin/env bash
# =============================================================================
# ops/fill_gaps.sh — second try for the training pairs that the main generation lost (docs/training-data.md §9)
#
#   1. builds the corrected pool and checks all paths at once, then waits until ops/night_run.sh has ended and the GPU is free; never changes anything in its folder
#   2. grades the stored attempts again with the corrected checks (CPU) and shows which pairs are missing, per template,
#      kind of deviation and combination
#   3. RETRY: the teacher tries every side without a demonstration again, with the same rules but more samples per turn. The good side
#      of a pair is kept. Pairs whose ticket got a corrected wording run again on both sides
#      THIRD TRY: the same for what is still missing, the template with the fewest complete pairs first. Every plan is written with the
#      format examples in view, and a later turn is sampled 4 times instead of 12 (tries 5 to 12 worked in 2% of the cases)
#   4. builds the training sets, grades each example again, writes the report
#   Before 4., REPLACE: new tickets of the same template with the same kind of deviation for pairs still missing, at most SPARE_CAP=5
#   pairs per template (Marius, 27 Dec) and never beyond the plan. They come last, so an early end leaves them out. SPARE_ROUNDS=0: none;
#   SPARE_ROUNDS=3 SPARE_CAP=0 in a second start: all that are missing, with training sets in a folder of their own (final_replaced)
#
# Usage on the H100, in a NEW clone, in tmux:
#   tmux new -d -s fill "bash ops/fill_gaps.sh > /data/msc/fill.log 2>&1"
#   cat /data/msc/fill/status.txt           what it does right now
#   cat /data/msc/fill/summary.txt          this is what to send back
#   touch /data/msc/fill/enough             ends the running teacher part early and goes on with what it has so far
#                                           (after the second try comes the third). To continue the third try later:
#                                           rm /data/msc/fill/third/ended_early, then the same command with FINAL=final_2 in front
#   FINISH_BY="2026-12-28 09:00"            the same by itself at this local time
#   TAKE_OVER=COMMIT                        goes on in a folder that COMMIT has started: its second or third try ends, all its finished
#                                           tickets count, the rest goes to a new third try. The ticket pool must be the same
#   STOP_DEV_RUNS=1                         ends the measurements on dev of the night run once its training data are complete, instead of
#                                           waiting for them. The start command of the night run continues them later
# The same command continues after a stop or a crash. Stop: tmux kill-session -t fill
#   PREVIEW=1 bash ops/fill_gaps.sh         only step 2, in its own folder, without the GPU and also during the night run: how large are the
#                                           gaps so far, how long would the retry take, what went wrong per template
#                                           (SHOW=template,template prints lost tickets of these in detail)
# Exit code 0 = the training data in $OUT/final/sft are complete.
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")/.."
B=${B:-/data/msc}
NIGHT=${NIGHT:-$B/night}
if [ "${PREVIEW:-0}" = 1 ]; then OUT=${OUT:-$B/fill_preview}; else OUT=${OUT:-$B/fill}; fi
MAIN=$NIGHT/sft_full OLD=$NIGHT/pool_full
SPARE_ROUNDS=${SPARE_ROUNDS:-1} SPARE_CAP=${SPARE_CAP:-5}
# a second start for more tickets gets a folder of its own: a training may be reading the first one
if [ "$SPARE_ROUNDS" -le 1 ]; then F=$OUT/${FINAL:-final}; else F=$OUT/${FINAL:-final_replaced}; fi
# Most lost attempts end because no sample of one turn keeps the format. Try such a turn 12 times instead of 4, from the 5th time on with
# more examples of the same format rules (generation.FORMAT_HELP; not part of the training data). What counts as right stays the same
FILL_FLAGS=${FILL_FLAGS---turn-resamples 11 --format-help-from 4}
# 127 tickets of the second try (27 Dec): with the examples 60% instead of 11% valid plans for t_goal_fault_and_driver, 100% instead of
# 14% for t_goal_ready (few samples); in later turns 2% of 2,492 samples of the tries 5 to 12 passed, at 44% of all samples. Going back
# a turn, as the search does next, is the better use of the GPU, so it may do this 10 times instead of 8. --order task keeps the order of the list
THIRD_FLAGS=${THIRD_FLAGS---order task --free-runs 1 --gen-segments 10 --plan-help --plan-resamples 11}
# new tickets: as in the third try, twins next to each other
SPARE_FLAGS=${SPARE_FLAGS---free-runs 1 --plan-help --plan-resamples 11}
FINISH_AT=
[ -z "${FINISH_BY:-}" ] || FINISH_AT=$(date -d "$FINISH_BY" +%s) || { echo "FINISH_BY is not a time: $FINISH_BY"; exit 1; }
POLL=${POLL:-60}
SETUP=$PWD/config/agent_setup.json
# as in ops/night_start.sh: the model cache of this shell may not be readable, its other settings belong to other runs, and a GPU in
# use is waited for
export HF_HOME=${FILL_HF_HOME:-$B/cache/hf} GPU_WAIT_LOOKS=${GPU_WAIT_LOOKS:-720} CONCURRENCY=${FILL_CONCURRENCY:-48}
unset HF_HUB_CACHE HUGGINGFACE_HUB_CACHE TRANSFORMERS_CACHE DB_BAHN_DATA AGENT_SETUP WORK TASKS_DIR N_TASKS TRIAL RAW_RUNS TASK_IDS_FILE GENERATE_ONLY GEN_FLAGS
free_port() { for PORT in 8000 8017 8034 8051; do (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null || break; done; export PORT; }
export B TAU2PY=${TAU2PY:-$B/pool2_boosted/venv-tau2/bin/python} PYTHONPATH="$PWD" LOGURU_LEVEL=ERROR
mkdir -p "$OUT"
exec 8>"$OUT/.lock"
flock -n 8 || { echo "already active, see $OUT/status.txt"; exit 1; }
status() { echo "$(date '+%d %b %H:%M') $*" >"$OUT/status.txt"; }
say() { echo "== $(date '+%d %b %H:%M') $*"; status "$*"; }
note() { echo "$*" | tee -a "$OUT/summary.txt"; }
stop_here() { say "STOPPED: $*"; note "STOPPED: $*"; exit 1; }
RUN= WATCH=
trap '[ -z "$WATCH" ] || kill "$WATCH" 2>/dev/null; say "stopped from outside; the same command continues"; [ -z "$RUN" ] || { kill -TERM -- "-$RUN" 2>/dev/null; wait "$RUN" 2>/dev/null; }; exit 143' TERM HUP INT
pause() { sleep "$POLL" 7>&- 8>&- & wait $!; }        # unlike a plain sleep, a stop ends it at once
py() { nice "$TAU2PY" "$@" 8>&-; }
[ -x "$TAU2PY" ] || stop_here "no python in $TAU2PY"
[ -z "$(git status --porcelain --untracked-files=no)" ] || stop_here "this clone holds uncommitted changes, so its version could not be named"
COMMIT=$(git rev-parse HEAD)
if [ -n "${TAKE_OVER:-}" ] && [ "$(cat "$OUT/commit" 2>/dev/null)" = "$TAKE_OVER" ] && [ "$TAKE_OVER" != "$COMMIT" ]; then
  [ -s "$OUT/retry/traces_sft.jsonl" ] && [ -s "$OUT/retry_ids.txt" ] && [ -s "$OUT/main.jsonl" ] && [ -d "$OUT/pool_0" ] && [ ! -d "$OUT/pool_1" ] || stop_here "$OUT is not in the middle of its second or third try, nothing to take over"
  py - "$OUT/pool_0" <<'PY' || stop_here "the pool in $OUT is not the one of this commit"
import json, os, sys
from pathlib import Path
from evaluation.generation_checks import FROZEN_POOL, pool_sha
sys.exit(os.environ.get("POOL_PROFILE", "full") == "full" and pool_sha(Path(sys.argv[1])) != json.loads(FROZEN_POOL.read_text())["sha256"])
PY
  [ -f "$OUT/retry/traces_sft.jsonl.done" ] || touch "$OUT/retry/ended_early"
  if [ -d "$OUT/third" ]; then      # its finished tickets stay in a folder of their own
    n=1; while [ -e "$OUT/third_before_$n" ]; do n=$((n + 1)); done
    touch "$OUT/third/traces_sft.jsonl"; mv "$OUT/third" "$OUT/third_before_$n"
  fi
  rm -f "$OUT/third_ids.txt" "$OUT/third.txt"
  echo "$TAKE_OVER" >>"$OUT/commit_before"; echo "$COMMIT" >"$OUT/commit"
fi
[ ! -f "$OUT/commit" ] || [ "$(cat "$OUT/commit")" = "$COMMIT" ] || stop_here "$OUT was started with commit $(cat "$OUT/commit"), now $COMMIT; use another folder (OUT=...)"
echo "$COMMIT" >"$OUT/commit"
{ echo "Filling the gaps, commit $COMMIT$([ ! -f "$OUT/commit_before" ] || echo ", before: $(tr '\n' ' ' <"$OUT/commit_before")")"; echo "started or continued $(date '+%d %b %H:%M')"; } >"$OUT/summary.txt"

# --- 1. everything that can fail without the GPU, before the wait: whoever starts this is still there to see it -----
POOL=$OUT/pool_0
if [ ! -d "$POOL" ]; then
  say "building the corrected ticket pool (CPU, a few minutes)"
  rm -rf "$POOL.part"; mkdir -p "$POOL.part"
  py sdg_pipeline/db_bahn/seed_worldstate.py --gtfs-dir data/raw/db_sandbox/gtfs_de_fv --out "$POOL.part/db.json" --seed 42 >"$OUT/pool.log" 2>&1 \
    && DB_BAHN_DATA="$POOL.part" py sdg_pipeline/db_bahn/gen_tasks.py --seed 42 --profile "${POOL_PROFILE:-full}" --out-dir "$POOL.part" >>"$OUT/pool.log" 2>&1 \
    || { tail -5 "$OUT/pool.log"; stop_here "the pool could not be built (see $OUT/pool.log)"; }
  [ "${POOL_PROFILE:-full}" != full ] || py evaluation/generation_checks.py pool --data "$POOL.part" --out "$OUT/checks_pool.json" >"$OUT/checks_pool.txt" 2>&1 \
    && ! grep -q "^WARN pool_hash" "$OUT/checks_pool.txt" || stop_here "the new pool is not the tested one (see $OUT/checks_pool.txt)"
  mv "$POOL.part" "$POOL"
fi
if [ "${PREVIEW:-0}" != 1 ]; then
  CHECK_ONLY=1 SETUP="$SETUP" WORK="$OUT/retry" TRIAL=0 bash ops/smoke/wp5_h100.sh >"$OUT/paths.txt" 2>&1 || stop_here "$(tail -1 "$OUT/paths.txt")"
  "$(dirname "${VLLM_BIN:-$B/wp0_smoke/venv-vllm/bin/vllm}")/python" -c "import torch, transformers" 2>/dev/null || python3 -c "import torch, transformers" 2>/dev/null || stop_here "torch or transformers is missing for the token check"
  mkdir -p "$HF_HOME" && [ -w "$HF_HOME" ] || stop_here "the model cache $HF_HOME is not writable"
fi

# --- 2. the main run must be over -----------------------------------------------------------------
if [ "${PREVIEW:-0}" != 1 ]; then
  until [ -f "$MAIN/traces_sft.jsonl.done" ] && flock -n "$NIGHT/.lock" true; do
    if [ "${STOP_DEV_RUNS:-0}" = 1 ] && [ -f "$MAIN/traces_sft.jsonl.done" ] && grep -q "measuring the 27B" "$NIGHT/status.txt" 2>/dev/null; then
      say "ending the measurements on dev, the training data of the night run are complete"
      NIGHT="$NIGHT" bash ops/night_run.sh stop 8>&- || true
      flock -n "$NIGHT/.lock" true && continue
    fi
    if flock -n "$NIGHT/.lock" true; then status "WAITING, but the night run is not active and its generation is not complete: start it again, this script then goes on by itself"
    else status "waiting for the end of the night run"; fi
    pause
  done
fi
[ -s "$MAIN/traces_sft.jsonl" ] && [ -f "$OLD/split_tasks.json" ] || stop_here "no traces in $MAIN or no pool in $OLD"

# --- stored attempts graded again, gaps
regrade() {      # regrade OUTPUT
  local need free
  need=$(( $(stat -c %s "$MAIN/traces_sft.jsonl") * 4 / 1024 )); free=$(df --output=avail "$OUT" | tail -1)
  [ "$free" -gt "$need" ] || stop_here "too little disk space in $OUT: $((free / 1048576)) GB free, $((need / 1048576)) GB needed"
  DB_BAHN_DATA="$OLD" py evaluation/regrade.py --data "$OLD" --new "$POOL" --input "$MAIN/traces_sft.jsonl" --workers "${WORKERS:-8}" --out "$1.part" >"$OUT/regrade.txt" 2>&1 \
    || { tail -5 "$OUT/regrade.txt"; stop_here "grading again failed (see $OUT/regrade.txt)"; }
  mv "$1.part" "$1"
}
coverage() {     # coverage TITLE TRACES POOL: writes gaps.json
  note ""; note "--- $1 ---"
  py evaluation/coverage.py --traces "$2" --data "$3" --gaps "$OUT/gaps.json" >"$OUT/coverage.txt" 2>>"$OUT/errors.log" || stop_here "counting the pairs failed (see $OUT/errors.log)"
  tee -a "$OUT/summary.txt" <"$OUT/coverage.txt"
}
GRADED=$OUT/main.jsonl
[ "${PREVIEW:-0}" = 1 ] && GRADED=$OUT/preview.jsonl && rm -f "$GRADED"
if [ ! -f "$GRADED" ]; then say "grading the stored attempts again (CPU)"; regrade "$GRADED"; fi
note "graded again with the corrected checks:"; tee -a "$OUT/summary.txt" <"$OUT/regrade.txt"
coverage "after the main run" "$GRADED" "$POOL"
fill() { py data_pipeline/fill_gaps.py "$@" --main "$GRADED" --old "$OLD" --new "$POOL" 2>>"$OUT/errors.log" || stop_here "fill_gaps.py $1 failed (see $OUT/errors.log)"; }
if [ "${PREVIEW:-0}" = 1 ]; then
  fill retry --out "$OUT/preview_ids.txt" | tee -a "$OUT/summary.txt"
  note ""; note "--- what was wrong ---"
  lost() { py evaluation/lost_tickets.py --traces "$GRADED" --data "$OLD" "$@" 2>>"$OUT/errors.log" | tee -a "$OUT/summary.txt"; }
  lost --per-template 0
  [ -z "${SHOW:-}" ] || lost --templates "$SHOW" --per-template "${SHOW_N:-3}"
  rm -f "$GRADED"
  say "PREVIEW DONE, nothing was generated"; exit 0
fi

# --- 3. and 4. the teacher ------------------------------------------------------------------------
generate() {     # generate NAME FOLDER POOL IDS FLAGS
  local name=$1 dir=$2 pool=$3 ids=$4 flags=$5 used rc
  [ -f "$dir/traces_sft.jsonl.done" ] || [ -f "$dir/ended_early" ] && return 0
  mkdir -p "$dir"
  if [ -n "$FINISH_AT" ] && [ "$(date +%s)" -ge "$FINISH_AT" ]; then note "$name: not started, it is later than $FINISH_BY"; touch "$dir/ended_early" "$dir/traces_sft.jsonl"; return 0; fi
  # $B/gpu.lock is held from the first to the last GPU step of a script: the short training test frees the memory in between
  exec 7>"$B/gpu.lock"
  until flock -n 7; do status "WAITING for the GPU, another script holds $B/gpu.lock"; pause; done
  free_port
  if command -v nvidia-smi >/dev/null; then
    while used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1); [ "${used:-0}" -ge 8000 ]; do
      status "WAITING for the GPU, another program uses $used MiB"; pause
    done
  fi
  say "$name: $(wc -l <"$ids") tickets (details: $dir/generate.log)"
  ( while sleep "$POLL"; do status "$name: $(cat "$dir/traces_sft.jsonl" 2>/dev/null | wc -l) of $(wc -l <"$ids") tickets done"; done ) 7>&- 8>&- & WATCH=$!
  # STOP_BELOW=0: these are the tickets the teacher failed before, a low share is expected and no sign of a fault
  env SETUP="$SETUP" WORK="$dir" TASKS_DIR="$pool" TASK_IDS_FILE="$ids" TRIAL=0 RAW_RUNS=0 GENERATE_ONLY=1 STOP_BELOW=0 GEN_FLAGS="$flags" setsid bash ops/smoke/wp5_h100.sh 7>&- 8>&- & RUN=$!
  while kill -0 "$RUN" 2>/dev/null; do
    [ -z "$FINISH_AT" ] || [ "$(date +%s)" -lt "$FINISH_AT" ] || touch "$OUT/enough"
    if [ -f "$OUT/enough" ]; then
      say "$name: ended early, going on with what is there"
      touch "$dir/ended_early"; kill -TERM -- "-$RUN" 2>/dev/null; break
    fi
    pause
  done
  wait "$RUN"; rc=$?; RUN=
  exec 7>&-
  kill "$WATCH" 2>/dev/null; wait "$WATCH" 2>/dev/null; WATCH=
  if [ -f "$dir/ended_early" ]; then
    rm -f "$OUT/enough"
    note "$name was ended early: $(cat "$dir/traces_sft.jsonl" 2>/dev/null | wc -l) of $(wc -l <"$ids") tickets done"; touch "$dir/traces_sft.jsonl"; return 0
  fi
  [ "$rc" = 0 ] || stop_here "$name did not finish: $(tail -1 "$dir/generate.log" 2>/dev/null)"
}
ALL=$F/traces_sft.jsonl SPARES=()
mkdir -p "$F"
if [ ! -f "$OUT/retry_ids.txt" ]; then fill retry --out "$OUT/retry_ids.part" >"$OUT/retry.txt"; mv "$OUT/retry_ids.part" "$OUT/retry_ids.txt"; fi
note ""; tee -a "$OUT/summary.txt" <"$OUT/retry.txt"
DIRS=()
if [ -s "$OUT/retry_ids.txt" ]; then generate "RETRY" "$OUT/retry" "$POOL" "$OUT/retry_ids.txt" "$FILL_FLAGS"; DIRS+=("$OUT/retry"); else mkdir -p "$OUT/retry"; : >"$OUT/retry/traces_sft.jsonl"; fi
py evaluation/rejected_turns.py --short --traces "$OUT/retry/traces_sft.jsonl" >"$OUT/retry_turns.txt" 2>>"$OUT/errors.log" && note "" && head -3 "$OUT/retry_turns.txt" | tee -a "$OUT/summary.txt"
RETRIES=("$OUT/retry/traces_sft.jsonl")
for d in "$OUT"/third_before_*/; do [ ! -d "$d" ] || { RETRIES+=("${d}traces_sft.jsonl"); DIRS+=("${d%/}"); }; done
if [ ! -f "$OUT/third_ids.txt" ]; then
  say "looking for the tickets still missing (CPU)"
  fill rest --retry "${RETRIES[@]}" --ids "$OUT/retry_ids.txt" --out "$OUT/third_ids.part" >"$OUT/third.txt"; mv "$OUT/third_ids.part" "$OUT/third_ids.txt"
fi
note ""; tee -a "$OUT/summary.txt" <"$OUT/third.txt"
if [ -s "$OUT/third_ids.txt" ]; then
  generate "THIRD TRY" "$OUT/third" "$POOL" "$OUT/third_ids.txt" "$THIRD_FLAGS"; DIRS+=("$OUT/third"); RETRIES+=("$OUT/third/traces_sft.jsonl")
  py evaluation/rejected_turns.py --short --traces "$OUT/third/traces_sft.jsonl" >"$OUT/third_turns.txt" 2>>"$OUT/errors.log" && head -3 "$OUT/third_turns.txt" | tee -a "$OUT/summary.txt"
fi
fill merge --retry "${RETRIES[@]}" --out "$ALL" | tee -a "$OUT/summary.txt"
coverage "after the second and third try" "$ALL" "$POOL"
LAST=$POOL
for r in $(seq "$SPARE_ROUNDS"); do
  [ ! -f "$OUT/third/ended_early" ] || { note "no new tickets, because the third try was ended early"; break; }
  next=$OUT/pool_$r ids=$OUT/spare_$r.txt
  if [ ! -d "$next" ]; then
    say "round $r: new tickets for the pairs still missing (CPU)"
    rm -rf "$next.part"
    DB_BAHN_DATA="$LAST" py sdg_pipeline/db_bahn/gen_spare.py --pool "$LAST" --gaps "$OUT/gaps.json" --per-template "$SPARE_CAP" --out "$next.part" --ids "$ids" >"$OUT/spare_$r.log" 2>>"$OUT/errors.log" \
      || { note "NOTE: making new tickets failed (see $OUT/errors.log), going on without them"; break; }
    if [ -s "$ids" ]; then      # the reference agent must solve every new ticket before the GPU spends anything
      DB_BAHN_DATA="$next.part" py sdg_pipeline/db_bahn/rollout.py --generation --split sft_train --task-ids-file "$ids" --dry-run --max-regen 0 \
        $(py ops/lib/setup_flags.py "$SETUP") --output "$OUT/oracle_$r.jsonl" >"$OUT/oracle_$r.log" 2>&1 \
        && py - "$OUT/oracle_$r.jsonl" "$ids" <<'PY' || { note "NOTE: the reference agent did not solve every new ticket (see $OUT/oracle_$r.log), going on without them"; break; }
import json, sys
ok = {r["task_id"] for r in map(json.loads, open(sys.argv[1], encoding="utf-8")) if r["generation"]["usable"]}
sys.exit(bool(set(open(sys.argv[2]).read().split()) - ok))
PY
    fi
    mv "$next.part" "$next"
  fi
  note ""; tee -a "$OUT/summary.txt" <"$OUT/spare_$r.log"
  [ -s "$ids" ] || { note "no further new tickets"; break; }
  generate "REPLACEMENTS, round $r" "$OUT/spare_dir_$r" "$next" "$ids" "$SPARE_FLAGS"
  LAST=$next; SPARES+=("$OUT/spare_dir_$r/traces_sft.jsonl"); DIRS+=("$OUT/spare_dir_$r")
  fill merge --retry "${RETRIES[@]}" --spare "${SPARES[@]}" --out "$ALL" | tee -a "$OUT/summary.txt"
  coverage "after round $r of the replacements" "$ALL" "$LAST"
done

# --- 5. training sets -----------------------------------------------------------------------------
say "building the training sets from all parts"
echo "$COMMIT, parts: $MAIN ${DIRS[*]:-}" >"$F/version.txt"
cat "$MAIN/generation_times.txt" "${DIRS[@]/%//generation_times.txt}" 2>/dev/null >"$F/generation_times.txt"
rm -rf "$F/sft"
DB_BAHN_DATA="$LAST" py data_pipeline/build_sft_variants.py --input "$ALL" --data "$LAST" --out "$F/sft" >"$F/build.log" 2>&1 || stop_here "building the training sets failed (see $F/build.log)"
VLLM_BIN=${VLLM_BIN:-$B/wp0_smoke/venv-vllm/bin/vllm}
CHECK_PY=$(dirname "$VLLM_BIN")/python; [ -x "$CHECK_PY" ] || CHECK_PY=python3
STUDENT=${STUDENT:-$(for c in "${HF_HOME:-}" /data/slm/cache/hf "$B/cache/hf"; do for d in "$c"/hub/models--Qwen--Qwen3-4B/snapshots/*/; do [ -e "$d/config.json" ] && { echo "$d"; break 2; }; done; done)}
"$CHECK_PY" training_pipeline/check_sft_data.py --data "$F/sft" --model "$STUDENT" --out "$F/sft_check.json" >>"$F/build.log" 2>&1 8>&- || stop_here "the token check failed (see $F/build.log)"
TRIAL=0 DB_BAHN_DATA="$LAST" py evaluation/generation_report.py --work "$F" --data "$LAST" >"$F/report.txt" 2>&1 || stop_here "the report failed (see $F/report.txt)"
note ""; note "--- training sets ---"; tee -a "$OUT/summary.txt" <"$F/report.txt"
note "ticket pool: $LAST"
DB_BAHN_DATA="$LAST" py evaluation/generation_checks.py trial --data "$LAST" --work "$F" --setup "$SETUP" --full-tasks 0 --out "$F/checks.json" >"$F/checks.txt" 2>>"$OUT/errors.log"; rc=$?
tee -a "$OUT/summary.txt" <"$F/checks.txt"
[ "$rc" = 0 ] || stop_here "LOOK AT THE CHECKS before any training"
note "finished $(date '+%d %b %H:%M')"
[ "$SPARE_ROUNDS" -gt 1 ] || note "New tickets for all pairs still missing: the same command with SPARE_ROUNDS=3 SPARE_CAP=0 in front of bash"
cp "$OUT/summary.txt" "$F/summary.txt"
say "ALL DONE. Training data: $F/sft; send back $OUT/summary.txt"

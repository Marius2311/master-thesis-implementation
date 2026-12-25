#!/usr/bin/env bash
# =============================================================================
# ops/fill_gaps.sh — second try for the training pairs that the main generation lost (docs/training-data.md §9)
#
#   1. waits until ops/night_run.sh has ended and the GPU is free; never changes anything in its folder
#   2. grades the stored attempts again with the corrected checks (CPU) and shows which pairs are missing, per template,
#      kind of deviation and combination
#   3. RETRY: the teacher tries every side without a demonstration again, with the same rules and the same limits. The good side
#      of a pair is kept. Pairs whose ticket got a corrected wording run again on both sides
#   4. REPLACE: for pairs still missing, new tickets of the same template with the same kind of deviation, up to the plan
#      and not beyond it; at most SPARE_ROUNDS rounds (default 3; 0 = no new tickets)
#   5. builds the training sets from everything, grades each example again and writes the report
#
# Usage on the H100, in a NEW clone, in tmux:
#   tmux new -d -s fill "bash ops/fill_gaps.sh > /data/msc/fill.log 2>&1"
#   cat /data/msc/fill/status.txt           what it does right now
#   cat /data/msc/fill/summary.txt          this is what to send back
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
SPARE_ROUNDS=${SPARE_ROUNDS:-3}
POLL=${POLL:-60}
SETUP=$PWD/config/agent_setup.json
export B TAU2PY=${TAU2PY:-$B/pool2_boosted/venv-tau2/bin/python} PYTHONPATH="$PWD" LOGURU_LEVEL=ERROR
mkdir -p "$OUT"
exec 8>"$OUT/.lock"
flock -n 8 || { echo "already active, see $OUT/status.txt"; exit 1; }
status() { echo "$(date '+%d %b %H:%M') $*" >"$OUT/status.txt"; }
say() { echo "== $(date '+%d %b %H:%M') $*"; status "$*"; }
note() { echo "$*" | tee -a "$OUT/summary.txt"; }
stop_here() { say "STOPPED: $*"; note "STOPPED: $*"; exit 1; }
trap 'say "stopped from outside; the same command continues"; exit 143' TERM HUP INT
py() { nice "$TAU2PY" "$@" 8>&-; }
[ -x "$TAU2PY" ] || stop_here "no python in $TAU2PY"
[ -z "$(git status --porcelain --untracked-files=no)" ] || stop_here "this clone holds uncommitted changes, so its version could not be named"
COMMIT=$(git rev-parse HEAD)
[ ! -f "$OUT/commit" ] || [ "$(cat "$OUT/commit")" = "$COMMIT" ] || stop_here "$OUT was started with commit $(cat "$OUT/commit"), now $COMMIT; use another folder (OUT=...)"
echo "$COMMIT" >"$OUT/commit"
{ echo "Filling the gaps, commit $COMMIT"; echo "started or continued $(date '+%d %b %H:%M')"; } >"$OUT/summary.txt"

# --- 1. the main run must be over -----------------------------------------------------------------
if [ "${PREVIEW:-0}" != 1 ]; then
  until [ -f "$MAIN/traces_sft.jsonl.done" ] && flock -n "$NIGHT/.lock" true; do status "waiting for the end of the night run"; sleep "$POLL"; done
fi
[ -s "$MAIN/traces_sft.jsonl" ] && [ -f "$OLD/split_tasks.json" ] || stop_here "no traces in $MAIN or no pool in $OLD"

# --- 2. new pool, stored attempts graded again, gaps ----------------------------------------------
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
generate() {     # generate NAME FOLDER POOL IDS
  local name=$1 dir=$2 pool=$3 ids=$4 used watch rc
  [ -f "$dir/traces_sft.jsonl.done" ] && return 0
  mkdir -p "$dir"
  if command -v nvidia-smi >/dev/null; then
    while used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1); [ "${used:-0}" -ge 8000 ]; do
      status "WAITING for the GPU, another program uses $used MiB"; sleep "$POLL"
    done
  fi
  say "$name: $(wc -l <"$ids") tickets (details: $dir/generate.log)"
  ( while sleep "$POLL"; do status "$name: $(cat "$dir/traces_sft.jsonl" 2>/dev/null | wc -l) of $(wc -l <"$ids") tickets done"; done ) 8>&- & watch=$!
  # STOP_BELOW=0: these are the tickets the teacher failed before, a low share is expected and no sign of a fault
  env SETUP="$SETUP" WORK="$dir" TASKS_DIR="$pool" TASK_IDS_FILE="$ids" TRIAL=0 RAW_RUNS=0 GENERATE_ONLY=1 STOP_BELOW=0 bash ops/smoke/wp5_h100.sh 8>&-; rc=$?
  kill "$watch" 2>/dev/null; wait "$watch" 2>/dev/null
  [ "$rc" = 0 ] || stop_here "$name did not finish: $(tail -1 "$dir/generate.log" 2>/dev/null)"
}
ALL=$OUT/final/traces_sft.jsonl SPARES=()
mkdir -p "$OUT/final"
if [ ! -f "$OUT/retry_ids.txt" ]; then fill retry --out "$OUT/retry_ids.part" >"$OUT/retry.txt"; mv "$OUT/retry_ids.part" "$OUT/retry_ids.txt"; fi
note ""; tee -a "$OUT/summary.txt" <"$OUT/retry.txt"
DIRS=()
if [ -s "$OUT/retry_ids.txt" ]; then generate "RETRY" "$OUT/retry" "$POOL" "$OUT/retry_ids.txt"; DIRS+=("$OUT/retry"); else mkdir -p "$OUT/retry"; : >"$OUT/retry/traces_sft.jsonl"; fi
fill merge --retry "$OUT/retry/traces_sft.jsonl" --out "$ALL" | tee -a "$OUT/summary.txt"
coverage "after the second try" "$ALL" "$POOL"
LAST=$POOL
for r in $(seq "$SPARE_ROUNDS"); do
  next=$OUT/pool_$r ids=$OUT/spare_$r.txt
  if [ ! -d "$next" ]; then
    say "round $r: new tickets for the pairs still missing (CPU)"
    rm -rf "$next.part"
    DB_BAHN_DATA="$LAST" py sdg_pipeline/db_bahn/gen_spare.py --pool "$LAST" --gaps "$OUT/gaps.json" --out "$next.part" --ids "$ids" >"$OUT/spare_$r.log" 2>>"$OUT/errors.log" \
      || stop_here "making new tickets failed (see $OUT/errors.log)"
    if [ -s "$ids" ]; then      # the reference agent must solve every new ticket before the GPU spends anything
      DB_BAHN_DATA="$next.part" py sdg_pipeline/db_bahn/rollout.py --generation --split sft_train --task-ids-file "$ids" --dry-run --max-regen 0 \
        $(py ops/lib/setup_flags.py "$SETUP") --output "$OUT/oracle_$r.jsonl" >"$OUT/oracle_$r.log" 2>&1 \
        && py - "$OUT/oracle_$r.jsonl" "$ids" <<'PY' || stop_here "the reference agent did not solve every new ticket (see $OUT/oracle_$r.log)"
import json, sys
ok = {r["task_id"] for r in map(json.loads, open(sys.argv[1], encoding="utf-8")) if r["generation"]["usable"]}
sys.exit(bool(set(open(sys.argv[2]).read().split()) - ok))
PY
    fi
    mv "$next.part" "$next"
  fi
  note ""; tee -a "$OUT/summary.txt" <"$OUT/spare_$r.log"
  [ -s "$ids" ] || { note "no further new tickets"; break; }
  generate "REPLACEMENTS, round $r" "$OUT/spare_dir_$r" "$next" "$ids"
  LAST=$next; SPARES+=("$OUT/spare_dir_$r/traces_sft.jsonl"); DIRS+=("$OUT/spare_dir_$r")
  fill merge --retry "$OUT/retry/traces_sft.jsonl" --spare "${SPARES[@]}" --out "$ALL" | tee -a "$OUT/summary.txt"
  coverage "after round $r of the replacements" "$ALL" "$LAST"
done

# --- 5. training sets -----------------------------------------------------------------------------
say "building the training sets from all parts"
F=$OUT/final
echo "$COMMIT, parts: $MAIN ${DIRS[*]:-}" >"$F/version.txt"
cat "$MAIN/generation_times.txt" "${DIRS[@]/%//generation_times.txt}" 2>/dev/null >"$F/generation_times.txt"
rm -rf "$F/sft"
DB_BAHN_DATA="$LAST" py data_pipeline/build_sft_variants.py --input "$ALL" --data "$LAST" --out "$F/sft" >"$F/build.log" 2>&1 || stop_here "building the training sets failed (see $F/build.log)"
VLLM_BIN=${VLLM_BIN:-$B/wp0_smoke/venv-vllm/bin/vllm}
CHECK_PY=$(dirname "$VLLM_BIN")/python; [ -x "$CHECK_PY" ] || CHECK_PY=python3
STUDENT=${STUDENT:-$(for c in "${HF_HOME:-}" /data/slm/cache/hf "$B/cache/hf"; do for d in "$c"/hub/models--Qwen--Qwen3-4B/snapshots/*/; do [ -e "$d/config.json" ] && { echo "$d"; break 2; }; done; done)}
"$CHECK_PY" training_pipeline/check_sft_data.py --data "$F/sft" --model "$STUDENT" --out "$F/sft_check.json" >>"$F/build.log" 2>&1 8>&- || stop_here "the token check failed (see $F/build.log)"
TRIAL=0 CONCURRENCY=${CONCURRENCY:-48} DB_BAHN_DATA="$LAST" py evaluation/generation_report.py --work "$F" --data "$LAST" >"$F/report.txt" 2>&1 || stop_here "the report failed (see $F/report.txt)"
note ""; note "--- training sets ---"; tee -a "$OUT/summary.txt" <"$F/report.txt"
note "ticket pool: $LAST"
DB_BAHN_DATA="$LAST" py evaluation/generation_checks.py trial --data "$LAST" --work "$F" --setup "$SETUP" --full-tasks 0 --out "$F/checks.json" >"$F/checks.txt" 2>>"$OUT/errors.log"; rc=$?
tee -a "$OUT/summary.txt" <"$F/checks.txt"
[ "$rc" = 0 ] || stop_here "LOOK AT THE CHECKS before any training"
note "finished $(date '+%d %b %H:%M')"
say "ALL DONE. Training data: $F/sft; send back $OUT/summary.txt"

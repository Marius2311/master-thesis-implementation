#!/usr/bin/env bash
# =============================================================================
# ops/teacher_runs.sh — further runs of the 27B on the tickets of the main training set, and the training sets made from them
#                       (docs/training-data.md, sections 3 and 6). Started by ops/rl_queue.sh.
#   bash ops/teacher_runs.sh react_twins      every ticket the main model was trained on, solved again without plans and checks (ReAct)
#   bash ops/teacher_runs.sh react_clean      the further clean tickets, also with ReAct; the other half of this set are the runs of react_twins, which come first
#   bash ops/teacher_runs.sh outcome_only     free runs with the prompt of the main set, for the tickets that have no solved one yet (ablation A1)
#   ... check                                 only the check whether the tickets and the code still fit the runs that are there: CPU, a minute, changes nothing in $WORK
#   ... trial                                 only the first TRIAL_N tickets, sets in $WORK/trial. The full run keeps these tickets and goes on
# Only the outcome selects: a ticket is tried up to FREE_RUNS times until one run solves it.
# The same command continues after a stop. Needs the GPU lock $B/gpu.lock only while the 27B works.
# Env: MAIN (data of the main model; the copy that the SFT of seed 42 made), OLD_POOL (tickets of the main generation), FILL (folder of ops/fill_gaps.sh: pools and records), WORK ($B/compare/<kind>)
# Output: $WORK/sft/<kind>_{train,val}.jsonl + manifest.json, $WORK/summary.txt
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
KIND=${1:-} TRIAL=${2:-}
case "$KIND/$TRIAL" in react_twins/|react_twins/trial|react_clean/|outcome_only/|outcome_only/trial|react_twins/check|react_clean/check|outcome_only/check) ;; *) sed -n '3,15p' "$0"; exit 2 ;; esac
export B=${B:-/data/msc}
SFT=${SFT:-$B/sft} FILL=${FILL:-$B/fill} WORK=${WORK:-$B/compare/$KIND} POLL=${POLL:-30} CONCURRENCY=48 FREE_RUNS=${FREE_RUNS:-8}
MAIN=${MAIN:-$SFT/full_s42/data} TRACES=${TRACES:-$FILL/final/traces_sft.jsonl} OLD_POOL=${OLD_POOL:-$B/night/pool_full}
if [ "$KIND" != outcome_only ]; then TRIAL_N=${TRIAL_N:-120} STOP_BELOW=${STOP_BELOW:-0.5}; else TRIAL_N=${TRIAL_N:-16} STOP_BELOW=0; fi      # the second kind holds the tickets that failed before
TAU2PY=${TAU2PY:-$B/pool2_boosted/venv-tau2/bin/python} VLLM_BIN=${VLLM_BIN:-$B/wp0_smoke/venv-vllm/bin/vllm} PY=${SFT_PY:-$SFT/venv/bin/python}
export PYTHONPATH=$PWD LOGURU_LEVEL=ERROR PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export no_proxy="localhost,127.0.0.1${no_proxy:+,$no_proxy}"; export NO_PROXY=$no_proxy
OUT=$WORK${TRIAL:+/$TRIAL}; CHECK=""; [ "$TRIAL" != check ] || { CHECK=1; OUT=$WORK/tmp/check; }
mkdir -p "$OUT" "$WORK/tmp" || exit 1
export TMPDIR=$WORK/tmp XDG_CACHE_HOME=$WORK/cache
SUM=$OUT/summary.txt LOG=$WORK/teacher.log GEN=$WORK/traces.jsonl IDS=$WORK/ids.txt POOL=$WORK/pool
[ -z "$CHECK" ] || { LOG=$OUT/check.log IDS=$OUT/ids.txt POOL=$OUT/pool; status() { :; }; }
exec 9>"$WORK/.lock"; flock -n 9 || { echo "already active, see $WORK/status.txt"; exit 1; }
[ -n "$CHECK" ] || status() { echo "$(date '+%d %b %H:%M') teacher $KIND: $*" >"$WORK/status.txt"; }
say() { echo "== $(date '+%d %b %H:%M') $*" | tee -a "$LOG"; status "$*"; }
note() { echo "$*" | tee -a "$SUM"; }
stop_here() { say "STOPPED: $*"; note "STOPPED: $* (details: $LOG)"; exit 1; }
last() { grep -v '^ *$' "$LOG" | tail -1 | cut -c1-300; }
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "this clone holds uncommitted changes, so its version could not be named"; exit 1; }
{ echo "teacher runs $KIND ${TRIAL:-}, commit $(git rev-parse HEAD)"; echo "started or continued $(date '+%d %b %H:%M')"; } >"$SUM"
snapshot() { local c d; for c in "${HF_HOME:-}" /data/slm/cache/hf "$B/cache/hf"; do for d in "$c/hub/models--Qwen--$1"/snapshots/*/; do [ -r "$d/config.json" ] && { echo "$d"; return; }; done; done; }
TEACHER=${TEACHER:-$(snapshot Qwen3.8-27B)} STUDENT=${STUDENT:-$(snapshot Qwen3-4B)}
export HF_HOME=$WORK/cache/hf
unset HF_HUB_CACHE HUGGINGFACE_HUB_CACHE TRANSFORMERS_CACHE AGENT_SETUP

# --- CPU: which tickets, which pool ------------------------------------------------------------------
for f in "$TEACHER/config.json" "$STUDENT/config.json" "$MAIN/full_train.jsonl" "$MAIN/full_val.jsonl" "$MAIN/manifest.json"; do [ -s "$f" ] || stop_here "missing: $f"; done
for f in "$TAU2PY" "$VLLM_BIN" "$PY"; do [ -x "$f" ] || stop_here "missing: $f"; done
[ "$KIND" != outcome_only ] || [ -s "$TRACES" ] || stop_here "missing: $TRACES"
TWINS=$(dirname "$WORK")/react_twins/traces.jsonl      # for react_clean
[ "$KIND" != react_clean ] || [ -n "$CHECK" ] || [ -f "$TWINS.done" ] || stop_here "first: bash ops/teacher_runs.sh react_twins"
free=$(($(df --output=avail "$WORK" | tail -1) / 1048576)); [ "$free" -ge 15 ] || stop_here "only $free GB free in $WORK, 15 needed"
# the tickets exactly as the main model saw them; no single pool of the generation holds all of them
ORIGIN=$(nice "$TAU2PY" data_pipeline/follow_up_runs.py ids --kind "$KIND" --main "$MAIN" --fill "$FILL" --old "$OLD_POOL" --pool "$POOL" --out "$IDS.new" 2>>"$LOG") || stop_here "$(last)"
FLAGS=$("$TAU2PY" ops/lib/setup_flags.py config/agent_setup.json $([ "$KIND" = outcome_only ] || echo --react) 2>>"$LOG") || stop_here "the frozen setup cannot be used: $(last)"
read -ra FLAGS <<<"$FLAGS"
# one set = the same tickets, pool, teacher and code of the runs, also after a restart from a later commit
source ops/lib/code_version.sh; CODE=$(code_of_runs) || stop_here "the version of the code could not be named"
STAMP="$(cat "$IDS.new" "$POOL"/{db,tasks,answer_keys}.json | sha256sum | cut -c1-16) $CODE $TEACHER ${FLAGS[*]} $FREE_RUNS"
[ ! -s "$GEN" ] || [ "$(cat "$WORK/version.txt" 2>/dev/null)" = "$STAMP" ] || stop_here "$GEN belongs to other tickets or another version of the code; move $WORK away. There: $(cat "$WORK/version.txt"), now: $STAMP"
[ -z "$CHECK" ] || { note "CHECK PASSED: $KIND, $(wc -l <"$IDS.new") tickets, $(cat "$GEN" 2>/dev/null | wc -l) of them already done and kept; version $STAMP"; rm -rf "$OUT/pool"; exit 0; }
echo "$STAMP" >"$WORK/version.txt"; mv "$IDS.new" "$IDS"
export DB_BAHN_DATA=$POOL
WANT=$(wc -l <"$IDS"); [ -z "$TRIAL" ] || WANT=$((WANT < TRIAL_N ? WANT : TRIAL_N))
note "$ORIGIN"; note "tickets to run: $WANT of $(wc -l <"$IDS")"

# --- GPU: the 27B, served as in ops/generate_sft.sh --------------------------------------------------
VLLM_PID="" WATCH="" ROLL=""
stop_vllm() {
  [ -n "$VLLM_PID" ] || return 0
  kill -TERM -- "-$VLLM_PID" 2>/dev/null
  for _ in $(seq 30); do kill -0 "$VLLM_PID" 2>/dev/null || break; sleep 2; done
  kill -KILL -- "-$VLLM_PID" 2>/dev/null; VLLM_PID=""
}
trap '[ -z "$ROLL" ] || kill "$ROLL" 2>/dev/null; [ -z "$WATCH" ] || kill "$WATCH" 2>/dev/null; stop_vllm' EXIT
trap 'exit 143' TERM HUP INT
serve() {
  VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_FLASHINFER_SAMPLER="$HW_VLLM_USE_FLASHINFER_SAMPLER" setsid "$VLLM_BIN" serve "$TEACHER" --dtype bfloat16 \
    --served-model-name "$TEACHER" --max-model-len 32768 --gpu-memory-utilization 0.85 --max-num-seqs "$CONCURRENCY" $HW_GDN_ARGS --host 127.0.0.1 --port "$PORT" \
    >>"$WORK/vllm.log" 2>&1 </dev/null 8>&- 9>&- &
  VLLM_PID=$!
  for _ in $(seq 360); do
    curl -sf -m 10 "localhost:$PORT/health" >/dev/null 2>&1 && return 0
    kill -0 "$VLLM_PID" 2>/dev/null || break; sleep "${SERVE_POLL:-5}"
  done
  tail -5 "$WORK/vllm.log"; return 1
}
have() { cat "$GEN" 2>/dev/null | wc -l; }
[ ! -s "$GEN" ] || [ -f "$GEN.done" ] || [ -e "$WORK/traces_before.jsonl" ] || cp "$GEN" "$WORK/traces_before.jsonl" || stop_here "no copy of the runs so far"      # new ones are only added behind them, this is for comparison
if [ ! -f "$GEN.done" ] && { [ -z "$TRIAL" ] || [ "$(have)" -lt "$WANT" ]; } && [ "$WANT" -gt 0 ]; then
  exec 8>"$B/gpu.lock"
  until flock -n 8; do status "waiting for the lock $B/gpu.lock"; sleep "$POLL"; done
  if command -v nvidia-smi >/dev/null; then
    while used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1); [ "${used:-0}" -ge 2000 ]; do status "WAITING for the GPU, another program uses $used MiB"; sleep "$POLL"; done
  fi
  HW_PYTHON="$TAU2PY" HW_PROFILE=h100 source ops/lib/hw_profile.sh || exit 1
  export HW_PROFILE=h100 CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
  export PATH="$(dirname "$VLLM_BIN"):$CUDA_HOME/bin:$PATH"
  for p in ${PORT:-8000 8017 8034 8051}; do (exec 3<>"/dev/tcp/127.0.0.1/$p") 2>/dev/null || { PORT=$p; break; }; done
  ( while sleep "$POLL"; do status "$(have) of $WANT tickets done"; done ) 8>&- 9>&- & WATCH=$!
  starts=0 before=-50
  while :; do
    n=$(have); [ $((n - before)) -lt 50 ] || { starts=0; before=$n; }       # a long run may lose its server now and then
    starts=$((starts + 1)); [ "$starts" -le "${MAX_STARTS:-4}" ] || stop_here "the server failed again and again: $(last)"
    say "the 27B starts ($n of $WANT tickets done)"
    serve || stop_here "vLLM cannot serve $TEACHER (see $WORK/vllm.log)"
    t0=$(date +%s)
    "$TAU2PY" sdg_pipeline/db_bahn/rollout.py --config config/pipeline_config.yaml --model "$TEACHER" --teacher-name "${TEACHER_NAME:-Qwen3.8-27B}" --native-tools --tool-parser client \
      --api-base "http://localhost:$PORT/v1" --k 1 --max-regen 0 --max-turns 20 "${FLAGS[@]}" --max-tokens-per-turn 3072 --concurrency "$CONCURRENCY" --rollout-timeout-s 1800 \
      --request-timeout-s 1800 --output "$GEN" --generation --solve-only --free-runs "$FREE_RUNS" --split sft_train --task-ids-file "$IDS" --order mixed --stop-below "$STOP_BELOW" \
      ${TRIAL:+--n-tasks "$TRIAL_N"} >>"$LOG" 2>&1 8>&- 9>&- & ROLL=$!
    wait "$ROLL"; rc=$?; ROLL=""
    echo "$t0 $(date +%s) $n $(have) $rc" >>"$WORK/times.txt"
    stop_vllm
    case $rc in
      0) break ;;
      3) say "the server failed; restarting it" ;;
      4) stop_here "$(grep 'STOP: only' "$LOG" | tail -1 | sed 's/.*STOP: //')" ;;
      *) stop_here "rollout.py ended with code $rc: $(last)" ;;
    esac
  done
  kill "$WATCH" 2>/dev/null; WATCH=""
  [ -n "$TRIAL" ] || touch "$GEN.done"
  exec 8>&-
fi
[ -f "$GEN" ] || : >"$GEN"
[ ! -s "$WORK/times.txt" ] || note "$(awk '{s += $2 - $1; n += $4 - $3} END {printf "the 27B worked %.1f h for %d tickets", s / 3600, n}' "$WORK/times.txt")"

# --- CPU: the training sets ----------------------------------------------------------------------------
say "building the training sets"
rm -rf "$OUT/sft.part"
if [ "$KIND" != outcome_only ]; then
  INPUT=("$GEN"); [ "$KIND" != react_clean ] || INPUT=("$TWINS" "$GEN" --may-miss 0.05)      # few missing ones are better than no model; they are counted
  nice "$TAU2PY" data_pipeline/build_react_sft.py --main "$MAIN" --data "$POOL" --out "$OUT/sft.part" --variants "$KIND" --input "${INPUT[@]}" ${TRIAL:+--partial --val-share 0.1} >"$OUT/build.txt" 2>>"$LOG" || stop_here "$(last)"
  "$TAU2PY" - "$OUT/sft.part/manifest.json" <<'PY' | tee -a "$SUM"
import json, sys
m = json.load(open(sys.argv[1]))
print(f"the 27B solved {m['solved_without_plans']} of {m['tasks_of_the_full_method']} tickets of the main set without plans; {m['traces_per_variant']} demonstrations in whole pairs, "
      f"{m['manipulated']} with a deviation, {m['lost_with_deviation']} tickets with a deviation lost")
if m["extra_run"]:
    print(f"instead of the {m['manipulated']} tickets with a deviation: other clean ones, solved {m['extra_solved']} of {m['extra_run']}, "
          f"{m['replaced_by_the_same_template']} of the same template, {m['not_replaced']} not replaced")
PY
else
  nice "$TAU2PY" data_pipeline/follow_up_runs.py outcome_only --traces "$TRACES" --extra "$GEN" --main "$MAIN" --data "$POOL" --out "$OUT/sft.part" >"$OUT/build.txt" 2>>"$LOG" || stop_here "$(last)"
  tee -a "$SUM" <"$OUT/build.txt"
fi
# a short trial may have no validation example, but the training wants one
if [ -n "$TRIAL" ] && [ ! -s "$OUT/sft.part/${KIND}_val.jsonl" ]; then head -n 1 "$OUT/sft.part/${KIND}_train.jsonl" >"$OUT/sft.part/${KIND}_val.jsonl"; fi
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 nice "$PY" training_pipeline/check_sft_data.py --data "$OUT/sft.part" --model "$STUDENT" --out "$OUT/sft_check.json" >>"$LOG" 2>&1 || stop_here "the token check failed: $(last)"
"$TAU2PY" - "$OUT/sft_check.json" <<'PY' | tee -a "$SUM" || stop_here "an example is too long for the training"
import json, sys
bad = False
for n, r in json.load(open(sys.argv[1])).items():
    print(f"{n}: {r['traces']} examples, median {r['length_median']}, longest {r['length_max']} tokens, {r['trained_tokens'] / max(1, r['tokens']):.0%} trained")
    bad |= r["length_max"] > 32768
sys.exit(bad)
PY
rm -rf "$OUT/sft"; mv "$OUT/sft.part" "$OUT/sft"
note "finished $(date '+%d %b %H:%M')"; say "DONE: $OUT/sft"

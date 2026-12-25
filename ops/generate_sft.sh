#!/usr/bin/env bash
# =============================================================================
# ops/generate_sft.sh — WP5: generates the SFT data with the teacher (docs/training-data.md)
#
#   SETUP=FILE         the frozen setup: sampling, aids of the harness and the fingerprint of the system prompt
#                      (default: config/agent_setup.json, the one of every evaluation and of RL)
#   TRIAL=1 (default)  small pool, N_TASKS training tasks: does the output become training data for both variants, how
#                      often does the teacher make a mistake, how long will the big run take? Debugging only.
#   TRIAL=0            the real run: full pool (POOL_PROFILE=full), every task of sft_train.
#   RAW_RUNS=1         also one run WITHOUT any selection of the teacher and of STUDENT on all dev tasks, and then the
#                      WP4 metrics with the judge on them (ops/smoke/wp4_metrics.sh). They measure the models; the
#                      generated data does not.
#   TASK_IDS_FILE=FILE only the training tickets named there, one id per line (ops/fill_gaps.sh)
#   GEN_FLAGS="..."    further flags of rollout.py for the search, e.g. "--turn-resamples 11" (ops/fill_gaps.sh)
#   GENERATE_ONLY=1    stops after the rollouts: no training sets, no report (ops/fill_gaps.sh builds them from all parts)
#
# Continues after any interruption: start it again with the same WORK. Finished tasks are kept; a crashed server is
# restarted; after MAX_STARTS failures in a row without 50 new tasks the script gives up. It also stops when less than STOP_BELOW of
# the last 200 tasks became a demonstration. A changed commit, pool or setup in the same WORK is refused, because one data set
# must come from one version. The test split is never touched.
#
# Usage (from the repo root, on a GPU node, in tmux):
#   WORK=/data/x bash ops/generate_sft.sh
#   WORK=/data/y TRIAL=0 bash ops/generate_sft.sh
# Inputs (env, all optional):
#   WORK          work dir for pool, logs, data and results              (default: ./sft_generation)
#   TASKS_DIR     existing pool; without it the pool is built here (CPU; small a few minutes, full longer)
#   TEACHER / STUDENT   model names or local folders                     (default: Qwen/Qwen3.8-27B, Qwen/Qwen3-4B)
#   N_TASKS       training tasks of the trial, taken as whole twin pairs from every template   (default: 120)
#   CONCURRENCY   parallel tasks and server slots                        (default: 48)
#   STOP_BELOW    see above                                              (default: 0.5; 0 = never)
#   RAW_CONCURRENCY   the same for the runs on dev                       (default: 24, as in the runs of 22 Dec 2026)
#   TAU2PY / VLLM_BIN   existing executables; else venvs are built in WORK
#   HW_PROFILE / VLLM_SPEC / CUDA_HOME / VLLM_GPU_UTIL / VLLM_MAX_MODEL_LEN / PORT   as in ops/smoke/wp1_format_validity.sh
# Output: $WORK/sft/<variant>_{train,val}.jsonl + manifest.json, $WORK/result.json, and $WORK/sft_results.tgz to send
#   back (trial: with all traces; real run: only the reports)
# Exit code 0 = everything ran (whatever the numbers); non-zero = a part is missing, see $WORK/generate.log
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")/.."
REPO=$(pwd)
SETUP=${SETUP:-$REPO/config/agent_setup.json}
[ -f "$SETUP" ] || { echo "no setup in $SETUP"; exit 1; }
SETUP=$(realpath "$SETUP"); export AGENT_SETUP=$SETUP     # for the planning test, which gets no flags
WORK=$(mkdir -p "${WORK:-$REPO/sft_generation}" && cd "${WORK:-$REPO/sft_generation}" && pwd)
TRIAL=${TRIAL:-1}
TEACHER=${TEACHER:-Qwen/Qwen3.8-27B}
STUDENT=${STUDENT:-Qwen/Qwen3-4B}
if [ "$TRIAL" = 1 ]; then POOL_PROFILE=${POOL_PROFILE:-small}; N_TASKS=${N_TASKS:-120}; else POOL_PROFILE=${POOL_PROFILE:-full}; N_TASKS=""; fi
RAW_RUNS=${RAW_RUNS:-0}
CONCURRENCY=${CONCURRENCY:-48}
RAW_CONCURRENCY=${RAW_CONCURRENCY:-24}
MAX_STARTS=${MAX_STARTS:-5}
PORT=${PORT:-8000}
VLLM_SPEC=${VLLM_SPEC:-vllm==0.33.0}
export HW_PROFILE=${HW_PROFILE:-generic}
export no_proxy="localhost,127.0.0.1${no_proxy:+,$no_proxy}"; export NO_PROXY=$no_proxy
export PYTHONPATH="$REPO" LOGURU_LEVEL=ERROR PYTHONUNBUFFERED=1   # unbuffered: the log shows the progress at once
LOG="$WORK/generate.log"
FAILED=""
say() { echo "== $(date '+%d %b %H:%M') $*" | tee -a "$LOG"; }
# the model's name, also for a folder of the Hugging Face cache (.../models--Qwen--Qwen3-4B/snapshots/<hash>/)
label() { local s; s=$(echo "$1" | sed -n 's/.*models--\([^/]*\).*/\1/p'); s=${s:-$1}; s=${s%/}; s=${s##*/}; echo "${s##*--}"; }
exec 9>"$WORK/.lock"
flock -n 9 || { echo "another run is active in $WORK — not started"; exit 1; }

# --- 1. environments ------------------------------------------------------------------------------
if [ -z "${TAU2PY:-}" ]; then
  if [ ! -x "$WORK/venv-tau2/bin/python" ]; then
    say "[1/6] tau2 venv from requirements/tau2.lock.txt"
    python3.12 -m venv "$WORK/venv-tau2" && "$WORK/venv-tau2/bin/pip" install -q --no-deps \
      -r requirements/tau2.lock.txt >>"$LOG" 2>&1 || { say "tau2 venv failed (see $LOG)"; exit 1; }
  fi
  TAU2PY="$WORK/venv-tau2/bin/python"
fi
HW_PYTHON="$TAU2PY" source ops/lib/hw_profile.sh || exit 1
if [ -z "${VLLM_BIN:-}" ]; then
  if [ ! -x "$WORK/venv-vllm/bin/vllm" ]; then
    say "[1/6] vLLM venv (pip install $VLLM_SPEC)"
    python3.12 -m venv "$WORK/venv-vllm" && "$WORK/venv-vllm/bin/pip" install -q "$VLLM_SPEC" \
      >>"$LOG" 2>&1 || { say "vLLM venv failed (see $LOG)"; exit 1; }
  fi
  VLLM_BIN="$WORK/venv-vllm/bin/vllm"
fi
# vLLM calls ninja and nvcc by name; ninja lives next to the vllm executable
VLLM_DIR=$(cd "$(dirname "$(command -v "$VLLM_BIN")")" && pwd) || { say "vllm not found: $VLLM_BIN"; exit 1; }
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH="$VLLM_DIR:$CUDA_HOME/bin:$PATH"

# --- 2. task pool ---------------------------------------------------------------------------------
export DB_BAHN_DATA="${TASKS_DIR:-$WORK/data}"
if [ ! -f "$DB_BAHN_DATA/split_tasks.json" ] || [ ! -f "$DB_BAHN_DATA/answer_keys.json" ]; then
  say "[2/6] building the $POOL_PROFILE task pool in $DB_BAHN_DATA (CPU)"
  mkdir -p "$DB_BAHN_DATA"
  "$TAU2PY" sdg_pipeline/db_bahn/seed_worldstate.py --gtfs-dir data/raw/db_sandbox/gtfs_de_fv \
    --out "$DB_BAHN_DATA/db.json" --seed 42 >>"$LOG" 2>&1 \
  && "$TAU2PY" sdg_pipeline/db_bahn/gen_tasks.py --seed 42 --profile "$POOL_PROFILE" --out-dir "$DB_BAHN_DATA" \
    >"$WORK/pool.log" 2>&1 || { say "building the pool failed (see $WORK/pool.log)"; exit 1; }
fi
# the same sampling, prompt and aids for the teacher, the runs that measure the models and the dry run
SETUP_FLAGS=$("$TAU2PY" ops/lib/setup_flags.py "$SETUP" 2>>"$LOG") || { say "the setup $SETUP cannot be used: $(tail -1 "$LOG")"; exit 1; }
read -ra SETUP_FLAGS <<<"$SETUP_FLAGS"
# one data set = one code version, one pool, one teacher, one setup
STAMP="$(git rev-parse HEAD) $(cat "$DB_BAHN_DATA"/{db,tasks,answer_keys,split_tasks}.json | sha256sum | cut -c1-16) $TEACHER ${SETUP_FLAGS[*]}${GEN_FLAGS:+ $GEN_FLAGS}"
if [ -f "$WORK/version.txt" ] && [ "$(cat "$WORK/version.txt")" != "$STAMP" ]; then
  say "WORK belongs to another version, use a new folder. There: $(cat "$WORK/version.txt") — now: $STAMP"; exit 1
fi
echo "$STAMP" >"$WORK/version.txt"
cmp -s "$SETUP" "$WORK/setup.json" || cp "$SETUP" "$WORK/setup.json"
say "[2/6] version, pool, teacher, setup: $STAMP"
# the reference agent through the whole path, before the GPU spends anything
rm -rf "$WORK/oracle.jsonl" "$WORK/oracle_sft"
"$TAU2PY" sdg_pipeline/db_bahn/rollout.py --generation --split sft_train --order mixed --n-tasks 40 --dry-run \
    --max-regen 0 "${SETUP_FLAGS[@]}" --output "$WORK/oracle.jsonl" >"$WORK/oracle.log" 2>&1 \
  && "$TAU2PY" data_pipeline/build_sft_variants.py --input "$WORK/oracle.jsonl" --data "$DB_BAHN_DATA" \
    --out "$WORK/oracle_sft" >>"$WORK/oracle.log" 2>&1 || { say "the check with the reference agent failed (see $WORK/oracle.log)"; exit 1; }

# --- 3. server ------------------------------------------------------------------------------------
VLLM_PID=""
stop_vllm() {
  if [ -n "$VLLM_PID" ] && kill -0 "$VLLM_PID" 2>/dev/null; then
    kill -TERM -- "-$VLLM_PID" 2>/dev/null || kill -TERM "$VLLM_PID"
    for _ in $(seq 30); do kill -0 "$VLLM_PID" 2>/dev/null || break; sleep 2; done
    kill -KILL -- "-$VLLM_PID" 2>/dev/null || true
  fi
  VLLM_PID=""
}
trap stop_vllm EXIT
trap 'exit 143' TERM HUP INT     # a stop from outside also ends the server, which has a process group of its own
healthy() { curl -sf -m 10 "localhost:$PORT/health" >/dev/null 2>&1; }
serve() {   # serve MODEL SLOTS LOGFILE
  healthy && { say "port $PORT is already in use — stop that server first"; return 1; }
  say "[3/6] serving $1 ($2 slots, profile $HW_PROFILE)"
  # shellcheck disable=SC2086  # HW_GDN_ARGS is deliberately word-split
  VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_FLASHINFER_SAMPLER="$HW_VLLM_USE_FLASHINFER_SAMPLER" \
    setsid "$VLLM_BIN" serve "$1" --dtype bfloat16 --served-model-name "$1" \
    --max-model-len "${VLLM_MAX_MODEL_LEN:-32768}" --gpu-memory-utilization "${VLLM_GPU_UTIL:-0.85}" \
    --max-num-seqs "$2" $HW_GDN_ARGS --host 127.0.0.1 --port "$PORT" >>"$3" 2>&1 < /dev/null 9>&- &
  VLLM_PID=$!
  for _ in $(seq 360); do   # up to 60 min: a first start downloads the weights
    healthy && return 0
    kill -0 "$VLLM_PID" 2>/dev/null || break
    sleep 10
  done
  say "$1 could not be served (see $3)"; tail -20 "$3"; stop_vllm; return 1
}
roll() {   # roll MODEL NAME SLOTS OUTPUT [flags]; the settings are the same for every model and every run
  local model=$1 name=$2 slots=$3 out=$4; shift 4
  "$TAU2PY" sdg_pipeline/db_bahn/rollout.py --config config/pipeline_config.yaml --model "$model" --teacher-name "$name" \
    --native-tools --tool-parser client --api-base "http://localhost:$PORT/v1" --k 1 --max-regen 0 --max-turns 20 "${SETUP_FLAGS[@]}" \
    --max-tokens-per-turn 3072 --concurrency "$slots" --rollout-timeout-s 1800 --request-timeout-s 1800 \
    --output "$out" "$@" >>"$LOG" 2>&1
}
raw() {    # raw MODEL NAME OUTPUT: one run on every dev task, nothing selected; done once, never continued half-way
  [ -f "$3.done" ] && return 0
  say "[4/6] $2 on the dev tasks, without any selection"
  rm -f "$3"
  roll "$1" "$2" "$RAW_CONCURRENCY" "$3" --split dev || return 1
  # a record with a server error would count as a failure of the model
  grep -q '"finish_reason": "\(teacher_\)\?error:[^"]*\(Connect\|Timeout\|HTTP 5\|Disconnected\)' "$3" && return 1
  touch "$3.done"
}

# --- 4. generation, and the runs that measure the models ------------------------------------------
GEN="$WORK/traces_sft.jsonl"
GEN_LIMIT=(); [ -n "$N_TASKS" ] && GEN_LIMIT=(--n-tasks "$N_TASKS")
[ -n "${TASK_IDS_FILE:-}" ] && GEN_LIMIT+=(--task-ids-file "$TASK_IDS_FILE")
read -ra MORE <<<"${GEN_FLAGS:-}"; GEN_LIMIT+=("${MORE[@]}")
starts=0 before=-50
until [ -f "$GEN.done" ]; do
  have=$(cat "$GEN" 2>/dev/null | wc -l)
  [ $((have - before)) -ge 50 ] && { starts=0; before=$have; }     # a long run may lose its server now and then
  starts=$((starts + 1))
  [ "$starts" -gt "$MAX_STARTS" ] && { say "the server failed $MAX_STARTS times — start the script again to continue"; exit 1; }
  serve "$TEACHER" "$CONCURRENCY" "$WORK/vllm_teacher.log" || exit 1
  say "[4/6] generating with the teacher ($have tasks done before; progress: tail -f $LOG)"
  T1=$(date +%s)
  roll "$TEACHER" "$(label "$TEACHER")" "$CONCURRENCY" "$GEN" --generation --split sft_train --order mixed --stop-below "${STOP_BELOW:-0.5}" \
    "${GEN_LIMIT[@]}"
  rc=$?
  echo "$T1 $(date +%s) $rc" >>"$WORK/generation_times.txt"
  case $rc in
    0) touch "$GEN.done" ;;
    3) say "the server failed; restarting it"; stop_vllm; sleep 20 ;;
    4) say "STOPPED: $(grep -a "STOP: only" "$LOG" | tail -1 | sed 's/.*STOP: //')"; exit 4 ;;
    *) say "rollout.py stopped with exit code $rc (see $LOG)"; exit 1 ;;
  esac
done
if [ "$RAW_RUNS" = 1 ]; then
  if [ ! -f "$WORK/traces_raw_teacher.jsonl.done" ]; then
    healthy || serve "$TEACHER" "$CONCURRENCY" "$WORK/vllm_teacher.log" || FAILED="$FAILED serve_teacher"
    raw "$TEACHER" "$(label "$TEACHER")" "$WORK/traces_raw_teacher.jsonl" || FAILED="$FAILED raw_teacher"
  fi
  stop_vllm
  if [ ! -f "$WORK/traces_raw_student.jsonl.done" ]; then
    serve "$STUDENT" "$RAW_CONCURRENCY" "$WORK/vllm_student.log" || FAILED="$FAILED serve_student"
    raw "$STUDENT" "$(label "$STUDENT")" "$WORK/traces_raw_student.jsonl" || FAILED="$FAILED raw_student"
  fi
fi
stop_vllm
[ "${GENERATE_ONLY:-0}" = 1 ] && { say "ALL DONE (rollouts only)"; exit 0; }

# --- 5. training sets -----------------------------------------------------------------------------
say "[5/6] building the training sets"
"$TAU2PY" data_pipeline/build_sft_variants.py --input "$GEN" --data "$DB_BAHN_DATA" --out "$WORK/sft" >>"$LOG" 2>&1 \
  || { say "building the training sets failed (see $LOG)"; FAILED="$FAILED build"; }
# with the student's own tokenizer; the vLLM environment has torch and transformers
VLLM_PY="$VLLM_DIR/python"; [ -x "$VLLM_PY" ] || VLLM_PY=python3
"$VLLM_PY" training_pipeline/check_sft_data.py --data "$WORK/sft" --model "$STUDENT" --out "$WORK/sft_check.json" \
  >>"$LOG" 2>&1 || { say "the token check failed (see $LOG)"; FAILED="$FAILED token_check"; }
HW_GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1) TRIAL="$TRIAL" CONCURRENCY="$CONCURRENCY" \
  "$TAU2PY" evaluation/generation_report.py --work "$WORK" --data "$DB_BAHN_DATA" | tee -a "$LOG" \
  || FAILED="$FAILED report"
pack() {
  local files=(result.json version.txt setup.json generate.log generation_times.txt)
  [ -f "$WORK/sft_check.json" ] && files+=(sft_check.json)
  [ -f "$WORK/sft/manifest.json" ] && files+=(sft/manifest.json)
  [ -f "$WORK/pool.log" ] && files+=(pool.log)
  if [ "$TRIAL" = 1 ]; then
    files+=(traces_sft.jsonl)
    for f in traces_raw_teacher.jsonl traces_raw_student.jsonl; do [ -f "$WORK/$f" ] && files+=("$f"); done
  fi
  [ -f "$WORK/wp4/wp4_results.tgz" ] && files+=(wp4/wp4_results.tgz)
  tar -C "$WORK" -czf "$WORK/sft_results.tgz" "${files[@]}" || FAILED="$FAILED pack"
}
pack

# --- 6. metrics and judge on the runs without selection -------------------------------------------
if [ "$RAW_RUNS" = 1 ] && [ -f "$WORK/traces_raw_teacher.jsonl.done" ] && [ -f "$WORK/traces_raw_student.jsonl.done" ]; then
  say "[6/6] metrics and judge (ops/smoke/wp4_metrics.sh)"
  RAW="$(label "$STUDENT")=$WORK/traces_raw_student.jsonl $(label "$TEACHER")=$WORK/traces_raw_teacher.jsonl"   # before WORK changes
  MODELS="" TRACES="$RAW" WORK="$WORK/wp4" TASKS_DIR="$DB_BAHN_DATA" CONCURRENCY=8 VLLM_BIN="$VLLM_BIN" TAU2PY="$TAU2PY" \
    PORT="$PORT" bash ops/smoke/wp4_metrics.sh 9>&- || FAILED="$FAILED metrics"
  pack
fi
[ -n "$FAILED" ] && { say "NOT COMPLETE, missing:$FAILED — send back $WORK/sft_results.tgz"; exit 1; }
say "ALL DONE — send back $WORK/sft_results.tgz"

#!/usr/bin/env bash
# =============================================================================
# ops/smoke/wp4_metrics.sh — WP4 GPU smoke test (implementation brief §6, WP4)
#
# Question: do the metrics, the isolated planning test and the LM judge work on real models?
#   A. planning test: every model in MODELS writes only a plan for each ticket (evaluation/metrics/plan_test.py)
#   B. runs: rollouts that already exist (TRACES), or N_TASKS new ones per model if TRACES is empty
#   C. judge: JUDGE_MODEL answers the cases the rules leave undecided, and 50 decided ones for the validation (judge.py)
#   D. report over A to C (evaluation/metrics/report.py), and the page for the 100 manual labels (labels.py)
# Only dev is used. Numbers are for debugging, never thesis results.
#
# Self-contained: builds missing environments, starts one vLLM server at a time and stops it again. A second start
# in the same WORK continues: finished plans, rollouts and judge answers are kept.
#
# Usage (from the repo root, on a GPU node):
#   bash ops/smoke/wp4_metrics.sh                                                  # Qwen3-4B, 50 dev tasks, judge
#   TASKS_DIR=/path/pool TRACES="27B=/path/a.jsonl 4B=/path/b.jsonl" MODELS="" bash ops/smoke/wp4_metrics.sh
#                                                                                  # only judge and report existing runs
# Inputs (env, all optional):
#   WORK          work dir for venvs, data, logs and results           (default: ./wp4_smoke)
#   TASKS_DIR     the pool; must be the one TRACES were made with. Without it the small pool is generated (CPU)
#   MODELS        models for A (and B without TRACES); "" = none       (default: "Qwen/Qwen3-4B")
#   TRACES        NAME=rollouts.jsonl, space-separated; runs of rollout.py without --generation
#   N_TASKS       dev tasks per model for A and B                      (default: 50)
#   JUDGE_MODEL   "" = no judge. Must be neither the teacher nor a compared model   (default: openai/gpt-oss-120b)
#   JUDGE_ARGS    its vllm flags     (default for gpt-oss: --reasoning-parser openai_gptoss, no dtype)
#   JUDGE_EFFORT  reasoning effort, for models that know it            (default: medium for gpt-oss)
#   CONCURRENCY   parallel requests                                    (default: 8)
#   TAU2PY / VLLM_BIN   existing executables; else venvs are built in WORK
#   HW_PROFILE / VLLM_SPEC / CUDA_HOME / VLLM_GPU_UTIL / VLLM_MAX_MODEL_LEN / PORT   as in wp1_format_validity.sh
# Output: $WORK/wp4_results.tgz (send this back): report, judge answers, label page with its key, planning test, log
# Exit code 0 = all parts ran (whatever the numbers); non-zero = a part is missing, see the log
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")/../.."
REPO=$(pwd)
WORK=$(mkdir -p "${WORK:-$REPO/wp4_smoke}" && cd "${WORK:-$REPO/wp4_smoke}" && pwd)
MODELS=${MODELS-"Qwen/Qwen3-4B"}
TRACES=${TRACES:-}
N_TASKS=${N_TASKS:-50}
JUDGE_MODEL=${JUDGE_MODEL-"openai/gpt-oss-120b"}
case "$JUDGE_MODEL" in
  *gpt-oss*) JUDGE_ARGS=${JUDGE_ARGS-"--reasoning-parser openai_gptoss"}; JUDGE_EFFORT=${JUDGE_EFFORT-medium} ;;
  *) JUDGE_ARGS=${JUDGE_ARGS-"--dtype bfloat16"}; JUDGE_EFFORT=${JUDGE_EFFORT-} ;;
esac
CONCURRENCY=${CONCURRENCY:-8}
PORT=${PORT:-8000}
VLLM_SPEC=${VLLM_SPEC:-vllm==0.33.0}
export HW_PROFILE=${HW_PROFILE:-generic}
export no_proxy="localhost,127.0.0.1${no_proxy:+,$no_proxy}"; export NO_PROXY=$no_proxy
LOG="$WORK/smoke.log"
FAILED=""
say() { echo "== $(date '+%H:%M') $*" | tee -a "$LOG"; }
slug() { echo "$1" | tr '/:' '__'; }
label() { local s; s=$(echo "$1" | sed -n 's/.*models--\([^/]*\).*/\1/p'); s=${s:-$1}; s=${s%/}; s=${s##*/}; echo "${s##*--}"; }
exec 9>"$WORK/.lock"
flock -n 9 || { echo "another run is active in $WORK — not started"; exit 1; }
for M in $MODELS; do [ "$M" = "$JUDGE_MODEL" ] && { say "the judge must not be one of the compared models"; exit 1; }; done

# --- 1. environments ------------------------------------------------------------------------------
if [ -z "${TAU2PY:-}" ]; then
  if [ ! -x "$WORK/venv-tau2/bin/python" ]; then
    say "[1/5] tau2 venv from requirements/tau2.lock.txt"
    python3.12 -m venv "$WORK/venv-tau2" && "$WORK/venv-tau2/bin/pip" install -q --no-deps \
      -r requirements/tau2.lock.txt >>"$LOG" 2>&1 || { say "tau2 venv failed (see $LOG)"; exit 1; }
  fi
  TAU2PY="$WORK/venv-tau2/bin/python"
fi
HW_PYTHON="$TAU2PY" source ops/lib/hw_profile.sh || exit 1
if [ -n "$MODELS$JUDGE_MODEL" ]; then
  if [ -z "${VLLM_BIN:-}" ]; then
    if [ ! -x "$WORK/venv-vllm/bin/vllm" ]; then
      say "[1/5] vLLM venv (pip install $VLLM_SPEC)"
      python3.12 -m venv "$WORK/venv-vllm" && "$WORK/venv-vllm/bin/pip" install -q "$VLLM_SPEC" \
        >>"$LOG" 2>&1 || { say "vLLM venv failed (see $LOG)"; exit 1; }
    fi
    VLLM_BIN="$WORK/venv-vllm/bin/vllm"
  fi
  VLLM_DIR=$(cd "$(dirname "$(command -v "$VLLM_BIN")")" && pwd) || { say "vllm not found: $VLLM_BIN"; exit 1; }
  export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
  export PATH="$VLLM_DIR:$CUDA_HOME/bin:$PATH"      # vLLM calls ninja and nvcc by name
fi
py() { PYTHONPATH="$REPO" LOGURU_LEVEL=ERROR "$TAU2PY" "$@"; }

# --- 2. task pool + CPU checks --------------------------------------------------------------------
if [ -n "$TRACES" ] && [ -z "${TASKS_DIR:-}" ]; then say "TRACES needs TASKS_DIR, the pool of these runs"; exit 1; fi
export DB_BAHN_DATA="${TASKS_DIR:-$WORK/data}"
if [ ! -f "$DB_BAHN_DATA/tasks.json" ]; then
  [ -n "${TASKS_DIR:-}" ] && { say "no tasks.json in TASKS_DIR=$TASKS_DIR"; exit 1; }
  say "[2/5] generating the small task pool into $DB_BAHN_DATA (CPU)"
  mkdir -p "$DB_BAHN_DATA"
  py sdg_pipeline/db_bahn/seed_worldstate.py --gtfs-dir data/raw/db_sandbox/gtfs_de_fv \
    --out "$DB_BAHN_DATA/db.json" --seed 42 >>"$LOG" 2>&1 \
  && py sdg_pipeline/db_bahn/gen_tasks.py --seed 42 --profile small --out-dir "$DB_BAHN_DATA" >>"$LOG" 2>&1 \
  || { say "pool generation failed (see $LOG)"; exit 1; }
fi
py -m pytest -q tests/test_metrics.py tests/test_metrics_judge.py tests/test_check_scoring.py >"$WORK/cpu_checks.txt" 2>&1 \
  || { say "CPU checks failed (cpu_checks.txt)"; FAILED="$FAILED cpu_checks"; }

# --- 3. serving -----------------------------------------------------------------------------------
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
serve() {   # <model> [flags] -> 0 once the server answers
  local model=$1; shift
  local log; log="$WORK/vllm_$(slug "$model").log"
  if curl -sf "localhost:$PORT/health" >/dev/null 2>&1; then say "port $PORT is in use, stop that server first"; exit 1; fi
  say "serving $model"
  # shellcheck disable=SC2086  # HW_GDN_ARGS holds flags
  VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_FLASHINFER_SAMPLER="$HW_VLLM_USE_FLASHINFER_SAMPLER" \
    setsid "$VLLM_BIN" serve "$model" --served-model-name "$model" --max-model-len "${VLLM_MAX_MODEL_LEN:-32768}" \
    --gpu-memory-utilization "${VLLM_GPU_UTIL:-0.85}" --max-num-seqs "$CONCURRENCY" $HW_GDN_ARGS "$@" \
    --host 127.0.0.1 --port "$PORT" >"$log" 2>&1 </dev/null 9>&- &
  VLLM_PID=$!
  for _ in $(seq 540); do   # up to 90 min: the first start downloads the weights
    curl -sf "localhost:$PORT/health" >/dev/null 2>&1 && return 0
    kill -0 "$VLLM_PID" 2>/dev/null || break
    sleep 10
  done
  say "$model could not be served:"; tail -30 "$log" | tee -a "$LOG"; stop_vllm; return 1
}

# --- 4. planning test, and runs if none are given -------------------------------------------------
RUNS=$TRACES
PLANS=""
for MODEL in $MODELS; do
  S=$(slug "$MODEL"); L=$(label "$MODEL")
  serve "$MODEL" --dtype bfloat16 || { FAILED="$FAILED serve:$L"; continue; }
  say "[3/5] planning test: $L"
  py evaluation/metrics/plan_test.py --data "$DB_BAHN_DATA" --split dev --n-tasks "$N_TASKS" --model "$MODEL" \
    --api-base "http://localhost:$PORT/v1" --concurrency "$CONCURRENCY" --out "$WORK/plans_$S.jsonl" 2>&1 | tee -a "$LOG" \
    || FAILED="$FAILED plans:$L"
  [ -s "$WORK/plans_$S.jsonl" ] && PLANS="$PLANS $L=$WORK/plans_$S.jsonl"
  if [ -z "$TRACES" ]; then
    say "[3/5] $N_TASKS runs: $L"
    py sdg_pipeline/db_bahn/rollout.py --config config/pipeline_config.yaml --split dev --n-tasks "$N_TASKS" --stratify --k 1 \
      --model "$MODEL" --teacher-name "wp4-smoke-$S" --native-tools --tool-parser client \
      --api-base "http://localhost:$PORT/v1" --max-regen 0 --max-turns 20 --max-tokens-per-turn 3072 \
      --concurrency "$CONCURRENCY" --rollout-timeout-s 1800 --output "$WORK/traces_$S.jsonl" >>"$LOG" 2>&1 \
      || FAILED="$FAILED runs:$L"
    [ -s "$WORK/traces_$S.jsonl" ] && RUNS="$RUNS $L=$WORK/traces_$S.jsonl"
  fi
  stop_vllm
done

# --- 5. undecided cases, judge, report -----------------------------------------------------------------
report() {   # shellcheck disable=SC2086  # RUNS and PLANS are lists
  py evaluation/metrics/report.py --data "$DB_BAHN_DATA" --runs $RUNS --plan-test $PLANS "$@"
}
say "[4/5] rules"
report --items-out "$WORK/items.jsonl" --decided-out "$WORK/decided.jsonl" --out "$WORK/report_rules.json" >>"$LOG" 2>&1 || { say "the report failed (see $LOG)"; exit 1; }
py evaluation/metrics/labels.py decided --items "$WORK/decided.jsonl" --out "$WORK/set_a.jsonl" 2>&1 | tee -a "$LOG" \
  || { say "no sample of the decided cases"; exit 1; }
if [ -n "$JUDGE_MODEL" ]; then
  # shellcheck disable=SC2086  # JUDGE_ARGS holds flags
  if serve "$JUDGE_MODEL" $JUDGE_ARGS; then
    say "[4/5] judge: $(wc -l <"$WORK/items.jsonl") undecided cases, $(wc -l <"$WORK/set_a.jsonl") decided ones for the validation"
    # shellcheck disable=SC2086
    py evaluation/metrics/judge.py --items "$WORK/items.jsonl" "$WORK/set_a.jsonl" --model "$JUDGE_MODEL" --api-base "http://localhost:$PORT/v1" \
      --concurrency "$CONCURRENCY" ${JUDGE_EFFORT:+--reasoning-effort $JUDGE_EFFORT} --out "$WORK/decisions.jsonl" 2>&1 \
      | tee -a "$LOG" || FAILED="$FAILED judge"
    stop_vllm
    report --judge "$WORK/decisions.jsonl" --out "$WORK/report.json" >>"$LOG" 2>&1 || FAILED="$FAILED report"
    py evaluation/metrics/labels.py page --decided "$WORK/set_a.jsonl" --open "$WORK/items.jsonl" --judge "$WORK/decisions.jsonl" \
      --out "$WORK/label_page.html" --key "$WORK/label_key.jsonl" 2>&1 | tee -a "$LOG" || FAILED="$FAILED label_page"
  else
    FAILED="$FAILED serve:judge"
  fi
fi
say "[5/5] $(git rev-parse --short HEAD), $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1), judge ${JUDGE_MODEL:-none}, failed parts:${FAILED:- none}"
(cd "$WORK" && tar czf wp4_results.tgz $(ls report*.json report*.md items.jsonl set_a.jsonl decisions.jsonl label_page.html label_key.jsonl plans_*.jsonl cpu_checks.txt smoke.log 2>/dev/null))
sed -n '1,45p' "$WORK/$([ -f "$WORK/report.md" ] && echo report.md || echo report_rules.md)"
say "send back $WORK/wp4_results.tgz"
[ -z "$FAILED" ]

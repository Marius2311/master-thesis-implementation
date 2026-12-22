#!/usr/bin/env bash
# =============================================================================
# ops/smoke/wp2_calibration.sh — WP2 GPU run: is the difficulty of the custom domain right?
# (implementation brief §6, WP2; docs/deviations.md §7)
#
# Target environment: any GPU that holds the large model (>= 80 GB for the 35B-A3B in bf16); on the H100 use
# HW_PROFILE=h100.
#
# Question: how many tasks do the untrained base model and one large open model solve? Reports success and
# format validity per template, level and deviation kind, clean against manipulated tasks.
# Targets: base model 20-50% overall, lower but not 0% on hard tasks; the large model solves most hard tasks.
# If a target is missed, change `mix` in config/task_pool.yaml, rebuild and run again. FREEZE the mix before
# any training. Only the DEV split is used: evaluation/calibration.py refuses every other task.
#
# Both models get the same prompt, tools, limits and decoding (D3). Numbers are for calibrating, never
# thesis results.
#
# Single self-contained script: it builds its own environments, generates the small task pool if none is
# given, starts each vLLM server itself and always stops it again. Traces of an earlier run in the same
# WORK are renamed, never overwritten.
#
# Usage (from the repo root, on a GPU node):
#   HW_PROFILE=h100 bash ops/smoke/wp2_calibration.sh
#   LARGE_MODEL=/data/models/other-model bash ops/smoke/wp2_calibration.sh    # another large model
#   PER_TEMPLATE=2 bash ops/smoke/wp2_calibration.sh                          # half the tasks, less precise
#   DRY_RUN=1 bash ops/smoke/wp2_calibration.sh                               # no GPU: scripted agent only
#
# Inputs (env, all optional):
#   WORK          work dir for venvs, data, logs and results          (default: ./wp2_calibration)
#   TASKS_DIR     an existing pool (db.json, tasks.json, split_tasks.json, answer_keys.json) built from THIS
#                 commit; without it the small pool is generated on this node (CPU, a few minutes)
#   BASE_MODEL    the student before training                         (default: Qwen/Qwen3-4B)
#   LARGE_MODEL   the large open model                                (default: Qwen/Qwen3.6-35B-A3B)
#   PER_TEMPLATE  task groups per template, a pair is one group       (default: all of dev, about 290 tasks)
#   K             runs per task                                       (default: 1)
#   CONCURRENCY   parallel rollouts                                   (default: 8)
#   TAU2PY        an existing python with requirements/tau2.lock.txt; else a venv is built
#   HW_PROFILE    hardware profile, config/hardware/*.yaml            (default: generic)
#   VLLM_BIN      an existing vllm executable; else a venv is built with pip install "$VLLM_SPEC"
#   VLLM_SPEC     pip spec for that venv                              (default: vllm==0.33.0, checked on the H100)
#   CUDA_HOME     CUDA toolkit; its bin/ is put on PATH               (default: /usr/local/cuda)
#   VLLM_GPU_UTIL / VLLM_MAX_MODEL_LEN / PORT                         (defaults: 0.85 / 32768 / 8000)
# Needs: python3.12 (for the tau2 venv), an NVIDIA GPU, network access to PyPI, GitHub and Hugging Face.
#
# Output: $WORK/result.json (send this back) + $WORK/traces_<model>.jsonl + $WORK/vllm_<model>.log
# Exit code 0 = the calibration ran (whatever the numbers); non-zero = it could not run.
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")/../.."
REPO=$(pwd)
WORK=$(mkdir -p "${WORK:-$REPO/wp2_calibration}" && cd "${WORK:-$REPO/wp2_calibration}" && pwd)
BASE_MODEL=${BASE_MODEL:-Qwen/Qwen3-4B}
LARGE_MODEL=${LARGE_MODEL:-Qwen/Qwen3.6-35B-A3B}
MODELS="$LARGE_MODEL $BASE_MODEL"
K=${K:-1}
CONCURRENCY=${CONCURRENCY:-8}
DRY_RUN=${DRY_RUN:-0}
PORT=${PORT:-8000}
VLLM_SPEC=${VLLM_SPEC:-vllm==0.33.0}
export HW_PROFILE=${HW_PROFILE:-generic}
LOG="$WORK/calibration.log"
T0=$(date +%s)
say() { echo "== $*" | tee -a "$LOG"; }
slug() { echo "$1" | tr '/:' '__'; }

# --- 1. environments ------------------------------------------------------------------------------
if [ -z "${TAU2PY:-}" ] && [ ! -x "$WORK/venv-tau2/bin/python" ]; then
  say "[1/5] tau2 venv from requirements/tau2.lock.txt"
  python3.12 -m venv "$WORK/venv-tau2" && "$WORK/venv-tau2/bin/pip" install -q --no-deps \
    -r requirements/tau2.lock.txt >>"$LOG" 2>&1 || { say "tau2 venv failed (see $LOG)"; exit 1; }
fi
TAU2PY="${TAU2PY:-$WORK/venv-tau2/bin/python}"
HW_PYTHON="$TAU2PY" source ops/lib/hw_profile.sh || exit 1
if [ "$DRY_RUN" != 1 ]; then
if [ -z "${VLLM_BIN:-}" ]; then
  if [ ! -x "$WORK/venv-vllm/bin/vllm" ]; then
    say "[1/5] vLLM venv (pip install $VLLM_SPEC)"
    python3.12 -m venv "$WORK/venv-vllm" && "$WORK/venv-vllm/bin/pip" install -q "$VLLM_SPEC" \
      >>"$LOG" 2>&1 || { say "vLLM venv failed (see $LOG)"; exit 1; }
  fi
  VLLM_BIN="$WORK/venv-vllm/bin/vllm"
fi
# vLLM compiles GPU kernels at startup and calls ninja and nvcc by name: without them on PATH it dies with
# FileNotFoundError: 'ninja'. ninja lives next to the vllm executable; CUDA_HOME can be preset.
VLLM_DIR=$(cd "$(dirname "$(command -v "$VLLM_BIN")")" && pwd) || { say "vllm not found: $VLLM_BIN"; exit 1; }
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH="$VLLM_DIR:$CUDA_HOME/bin:$PATH"
command -v ninja >/dev/null || say "warning: ninja not found (looked in $VLLM_DIR) — vLLM may fail to start"
fi

# --- 2. task pool + CPU checks --------------------------------------------------------------------
export DB_BAHN_DATA="${TASKS_DIR:-$WORK/data}"
if [ ! -f "$DB_BAHN_DATA/tasks.json" ]; then
  say "[2/5] generating the small task pool into $DB_BAHN_DATA (CPU)"
  mkdir -p "$DB_BAHN_DATA"
  PYTHONPATH="$REPO" LOGURU_LEVEL=ERROR "$TAU2PY" sdg_pipeline/db_bahn/seed_worldstate.py \
    --gtfs-dir data/raw/db_sandbox/gtfs_de_fv --out "$DB_BAHN_DATA/db.json" --seed 42 >>"$LOG" 2>&1 \
  && PYTHONPATH="$REPO" LOGURU_LEVEL=ERROR "$TAU2PY" sdg_pipeline/db_bahn/gen_tasks.py --seed 42 --profile small \
    --out-dir "$DB_BAHN_DATA" >>"$LOG" 2>&1 || { say "pool generation failed (see $LOG)"; exit 1; }
else
  say "[2/5] using the pool in $DB_BAHN_DATA"
fi
# The scripted reference agent through the real harness: every task must be solved and format-valid,
# otherwise the pool does not fit this commit and the model numbers would mean nothing.
CAL() { PYTHONPATH="$REPO" LOGURU_LEVEL=ERROR "$TAU2PY" evaluation/calibration.py "$@"; }
CAL select --data "$DB_BAHN_DATA" ${PER_TEMPLATE:+--per-template "$PER_TEMPLATE"} --out "$WORK/dev_ids.txt" \
  2>&1 | tee -a "$LOG"
[ "${PIPESTATUS[0]}" = 0 ] || { say "could not select the dev tasks"; exit 1; }
rm -f "$WORK/oracle.jsonl"
PYTHONPATH="$REPO" LOGURU_LEVEL=ERROR "$TAU2PY" sdg_pipeline/db_bahn/rollout.py --split dev \
  --task-ids-file "$WORK/dev_ids.txt" --dry-run --max-regen 0 --max-turns 20 --output "$WORK/oracle.jsonl" >>"$LOG" 2>&1
CAL report --data "$DB_BAHN_DATA" --base oracle --large oracle --traces "oracle=$WORK/oracle.jsonl" \
  --out "$WORK/oracle_report.json" >>"$LOG" 2>&1
"$TAU2PY" - "$WORK/oracle_report.json" "$WORK/dev_ids.txt" <<'PY' || { say "the reference agent does not solve this pool (see $WORK/oracle_report.json) — abort"; exit 1; }
import json, sys
r = json.load(open(sys.argv[1]))["models"]["oracle"]["overall"]
print("reference agent:", r)
sys.exit(not (r["n"] == sum(1 for _ in open(sys.argv[2])) and r["success_and_valid"] == 1.0))
PY
if [ "$DRY_RUN" = 1 ]; then
  say "DRY_RUN=1: CPU part passed, no model was run"; exit 0
fi

# --- 3./4. serve each model, roll out, stop -------------------------------------------------------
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
STAMP=$(date +%Y%m%d_%H%M%S)
TRACES=()

for MODEL in $MODELS; do
  S=$(slug "$MODEL")
  if curl -sf "localhost:$PORT/health" >/dev/null 2>&1; then
    say "port $PORT is already in use — abort (stop that server first)"; exit 1
  fi
  say "[3/5] serving $MODEL (profile $HW_PROFILE: sampler=$HW_VLLM_USE_FLASHINFER_SAMPLER gdn='$HW_GDN_ARGS')"
  T_START=$(date +%s)
  # shellcheck disable=SC2086  # HW_GDN_ARGS is deliberately word-split
  VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_FLASHINFER_SAMPLER="$HW_VLLM_USE_FLASHINFER_SAMPLER" \
    setsid "$VLLM_BIN" serve "$MODEL" --dtype bfloat16 --served-model-name "$MODEL" \
    --max-model-len "${VLLM_MAX_MODEL_LEN:-32768}" --gpu-memory-utilization "${VLLM_GPU_UTIL:-0.85}" \
    --max-num-seqs "$CONCURRENCY" $HW_GDN_ARGS --host 127.0.0.1 --port "$PORT" >"$WORK/vllm_$S.log" 2>&1 < /dev/null &
  VLLM_PID=$!
  for _ in $(seq 360); do   # up to 60 min: first start downloads the weights
    curl -sf "localhost:$PORT/health" >/dev/null 2>&1 && break
    kill -0 "$VLLM_PID" 2>/dev/null || { say "vLLM died during start (tail of vllm_$S.log):"; tail -30 "$WORK/vllm_$S.log"; break; }
    sleep 10
  done
  if ! curl -sf "localhost:$PORT/health" >/dev/null 2>&1; then
    say "$MODEL could not be served — skipped"; stop_vllm; continue
  fi
  T_SERVED=$(date +%s)
  # identical settings for every model (D3); no re-sampling of failed rollouts
  say "[4/5] rolling out $(wc -l <"$WORK/dev_ids.txt") dev tasks with $MODEL"
  [ -f "$WORK/traces_$S.jsonl" ] && mv "$WORK/traces_$S.jsonl" "$WORK/traces_$S.before_$STAMP.jsonl"
  PYTHONPATH="$REPO" LOGURU_LEVEL=ERROR "$TAU2PY" sdg_pipeline/db_bahn/rollout.py \
    --config config/pipeline_config.yaml --split dev --task-ids-file "$WORK/dev_ids.txt" --k "$K" \
    --model "$MODEL" --teacher-name "wp2-calibration-$S" --native-tools --tool-parser client --api-base "http://localhost:$PORT/v1" \
    --max-regen 0 --max-turns 20 --max-tokens-per-turn 3072 --concurrency "$CONCURRENCY" \
    --rollout-timeout-s 1800 --output "$WORK/traces_$S.jsonl" >>"$LOG" 2>&1
  say "rollout exit code $?, $(( (T_SERVED - T_START) / 60 )) min to serve, $(( ($(date +%s) - T_SERVED) / 60 )) min of rollouts"
  TRACES+=("$MODEL=$WORK/traces_$S.jsonl")
  stop_vllm
done

# --- 5. result file -------------------------------------------------------------------------------
[ "${#TRACES[@]}" -gt 0 ] || { say "no model could be served"; exit 1; }
say "[5/5] writing $WORK/result.json"
META=$(GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1) \
  VLLM_VERSION=$("$VLLM_BIN" --version 2>/dev/null | tail -1) COMMIT=$(git rev-parse --short HEAD) K="$K" \
  "$TAU2PY" -c 'import json, os; e = os.environ; print(json.dumps({"smoke": "wp2_calibration", "git_commit": e["COMMIT"],
"hw_profile": e["HW_PROFILE"], "gpu": e["GPU"], "vllm_version": e["VLLM_VERSION"], "runs_per_task": int(e["K"])}))')
CAL report --data "$DB_BAHN_DATA" --base "$BASE_MODEL" --large "$LARGE_MODEL" --meta "$META" \
  --traces "${TRACES[@]}" --out "$WORK/result.json" | tee -a "$LOG"
[ "${PIPESTATUS[0]}" = 0 ] || { say "the report failed (see $LOG)"; exit 1; }
say "done after $(( ($(date +%s) - T0) / 60 )) min — send back $WORK/result.json"

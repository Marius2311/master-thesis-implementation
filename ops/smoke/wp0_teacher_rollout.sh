#!/usr/bin/env bash
# =============================================================================
# ops/smoke/wp0_teacher_rollout.sh — WP0 GPU smoke test (implementation brief §6, WP0)
#
# Question: does the teacher still solve the ENGLISH db_bahn tasks, and does it answer in English?
# Runs 20 tasks (stratified over templates, split bakeoff_dev) once each with the teacher and writes a
# short result file to report back. Single self-contained script for the cloud GPU cluster: it builds
# its own environments, generates the task pool if none is given, starts the vLLM server itself and
# always stops it again. Numbers from the cluster are for debugging only, never thesis results.
#
# Usage (from the repo root, on a GPU node):
#   bash ops/smoke/wp0_teacher_rollout.sh                      # everything with defaults
#   TASKS_DIR=/path/with/db.json+tasks.json bash ops/smoke/wp0_teacher_rollout.sh   # reuse a pool
#   VLLM_BIN=/path/to/venv/bin/vllm HW_PROFILE=h100 bash ops/smoke/wp0_teacher_rollout.sh
#
# Inputs (env, all optional):
#   WORK          work dir for venvs, data, logs and results    (default: ./wp0_smoke)
#   TASKS_DIR     existing English pool (db.json, tasks.json, split_tasks.json, answer_keys.json);
#                 without it the pool is generated on this node (CPU, roughly 40-90 min)
#   MODEL         teacher                                       (default: Qwen/Qwen3.6-35B-A3B, O6)
#   N_TASKS       tasks to roll out                             (default: 20)
#   HW_PROFILE    hardware profile, config/hardware/*.yaml      (default: generic)
#   VLLM_BIN      an existing vllm executable; else a venv is built with pip install "$VLLM_SPEC"
#   VLLM_SPEC     pip spec for that venv                        (default: vllm==0.33.0, checked on the H100)
#   CUDA_HOME     CUDA toolkit; its bin/ is put on PATH          (default: /usr/local/cuda)
#   VLLM_GPU_UTIL / VLLM_MAX_MODEL_LEN / PORT                   (defaults: 0.85 / 32768 / 8000)
# Needs: python3.12 (for the tau2 venv), an NVIDIA GPU, network access to PyPI, GitHub and Hugging Face.
#
# Tool calls: the model's own chat template renders the tools and rollout.py parses the raw text, so the
# server needs no parser flags. `unparsed_tool_calls` counts calls that nobody could read.
#
# Output: $WORK/result.json (send this back) + $WORK/traces.jsonl + $WORK/vllm.log
# Exit code 0 = the smoke ran (whatever the yield); non-zero = it could not run.
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")/../.."
REPO=$(pwd)
WORK=$(mkdir -p "${WORK:-$REPO/wp0_smoke}" && cd "${WORK:-$REPO/wp0_smoke}" && pwd)
MODEL=${MODEL:-Qwen/Qwen3.6-35B-A3B}
N_TASKS=${N_TASKS:-20}
PORT=${PORT:-8000}
VLLM_SPEC=${VLLM_SPEC:-vllm==0.33.0}
export HW_PROFILE=${HW_PROFILE:-generic}
LOG="$WORK/smoke.log"
T0=$(date +%s)
say() { echo "== $*" | tee -a "$LOG"; }

# --- 1. environments ------------------------------------------------------------------------------
if [ ! -x "$WORK/venv-tau2/bin/python" ]; then
  say "[1/5] tau2 venv from requirements/tau2.lock.txt"
  python3.12 -m venv "$WORK/venv-tau2" && "$WORK/venv-tau2/bin/pip" install -q --no-deps \
    -r requirements/tau2.lock.txt >>"$LOG" 2>&1 || { say "tau2 venv failed (see $LOG)"; exit 1; }
fi
TAU2PY="$WORK/venv-tau2/bin/python"
HW_PYTHON="$TAU2PY" source ops/lib/hw_profile.sh || exit 1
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

# --- 2. task pool ---------------------------------------------------------------------------------
export DB_BAHN_DATA="${TASKS_DIR:-$WORK/data}"
if [ ! -f "$DB_BAHN_DATA/tasks.json" ]; then
  say "[2/5] generating the English task pool into $DB_BAHN_DATA (CPU)"
  mkdir -p "$DB_BAHN_DATA"
  PYTHONPATH="$REPO" LOGURU_LEVEL=ERROR "$TAU2PY" sdg_pipeline/db_bahn/seed_worldstate.py \
    --gtfs-dir data/raw/db_sandbox/gtfs_de_fv --out "$DB_BAHN_DATA/db.json" --seed 42 >>"$LOG" 2>&1 \
  && PYTHONPATH="$REPO" LOGURU_LEVEL=ERROR "$TAU2PY" sdg_pipeline/db_bahn/gen_tasks.py --seed 42 \
    --out-dir "$DB_BAHN_DATA" >>"$LOG" 2>&1 || { say "pool generation failed (see $LOG)"; exit 1; }
else
  say "[2/5] using the pool in $DB_BAHN_DATA"
fi
# CPU acceptance checks on this exact pool (cheap): the domain is English, the pool equals the
# translated legacy pool. Their verdicts go into the result file; a failure does not stop the smoke.
PYTHONPATH="$REPO" LOGURU_LEVEL=ERROR "$TAU2PY" -m pytest -q tests/test_english_domain.py \
  tests/test_translation_equivalence.py >"$WORK/cpu_checks.txt" 2>&1
CPU_CHECKS_RC=$?

# --- 3. serve the teacher (stopped by the trap whatever happens) ----------------------------------
VLLM_PID=""
stop_vllm() {
  if [ -n "$VLLM_PID" ] && kill -0 "$VLLM_PID" 2>/dev/null; then
    kill -TERM -- "-$VLLM_PID" 2>/dev/null || kill -TERM "$VLLM_PID"
    for _ in $(seq 30); do kill -0 "$VLLM_PID" 2>/dev/null || break; sleep 2; done
    kill -KILL -- "-$VLLM_PID" 2>/dev/null || true
  fi
}
trap stop_vllm EXIT
if curl -sf "localhost:$PORT/health" >/dev/null 2>&1; then
  say "port $PORT is already in use — abort (stop that server first)"; exit 1
fi
say "[3/5] serving $MODEL (profile $HW_PROFILE: sampler=$HW_VLLM_USE_FLASHINFER_SAMPLER gdn='$HW_GDN_ARGS')"
# shellcheck disable=SC2086  # HW_GDN_ARGS is deliberately word-split
VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_FLASHINFER_SAMPLER="$HW_VLLM_USE_FLASHINFER_SAMPLER" \
  setsid "$VLLM_BIN" serve "$MODEL" --dtype bfloat16 --served-model-name "$MODEL" \
  --max-model-len "${VLLM_MAX_MODEL_LEN:-32768}" --gpu-memory-utilization "${VLLM_GPU_UTIL:-0.85}" \
  --max-num-seqs 8 $HW_GDN_ARGS --host 127.0.0.1 --port "$PORT" >"$WORK/vllm.log" 2>&1 < /dev/null &
VLLM_PID=$!
for _ in $(seq 360); do   # up to 60 min: first start downloads the weights
  curl -sf "localhost:$PORT/health" >/dev/null 2>&1 && break
  kill -0 "$VLLM_PID" 2>/dev/null || { say "vLLM died during start (tail of $WORK/vllm.log):"; tail -30 "$WORK/vllm.log"; exit 1; }
  sleep 10
done
curl -sf "localhost:$PORT/health" >/dev/null 2>&1 || { say "vLLM not healthy after 60 min"; exit 1; }
T_SERVED=$(date +%s)

# --- 4. roll out (single sample per task: this measures yield, no re-sampling) --------------------
say "[4/5] rolling out $N_TASKS stratified bakeoff_dev tasks"
rm -f "$WORK/traces.jsonl"
PYTHONPATH="$REPO" LOGURU_LEVEL=ERROR "$TAU2PY" sdg_pipeline/db_bahn/rollout.py \
  --config config/pipeline_config.yaml --split bakeoff_dev --n-tasks "$N_TASKS" --stratify --k 1 \
  --model "$MODEL" --teacher-name wp0-smoke --native-tools --tool-parser client --api-base "http://localhost:$PORT/v1" \
  --max-regen 0 --max-turns 14 --max-tokens-per-turn 3072 --concurrency 8 \
  --rollout-timeout-s 1800 --output "$WORK/traces.jsonl" >>"$LOG" 2>&1
ROLL_RC=$?
T_DONE=$(date +%s)
stop_vllm

# --- 5. result file -------------------------------------------------------------------------------
say "[5/5] writing $WORK/result.json"
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
VLLM_VERSION=$("$VLLM_BIN" --version 2>/dev/null | tail -1)
PYTHONPATH="$REPO" WORK="$WORK" GPU="$GPU" VLLM_VERSION="$VLLM_VERSION" MODEL="$MODEL" ROLL_RC="$ROLL_RC" \
CPU_CHECKS_RC="$CPU_CHECKS_RC" T0="$T0" T_SERVED="$T_SERVED" T_DONE="$T_DONE" N_TASKS="$N_TASKS" \
"$TAU2PY" - <<'PY'
import json, os, subprocess
from collections import Counter
from data_pipeline.common import final_answer
from sdg_pipeline.db_bahn.bakeoff_summary import german_leak
e = os.environ
recs = [json.loads(l) for l in open(f"{e['WORK']}/traces.jsonl")] if os.path.exists(f"{e['WORK']}/traces.jsonl") else []
n = len(recs)
ok = [r for r in recs if r["score"]["score"] == 1.0]
fails = Counter(k for r in recs if r["score"]["score"] != 1.0
                for k, v in (r["score"].get("components") or {}).items() if v is False)
res = {
    "smoke": "wp0_teacher_rollout", "git_commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                                                                 capture_output=True, text=True).stdout.strip(),
    "hw_profile": e["HW_PROFILE"], "gpu": e["GPU"], "vllm_version": e["VLLM_VERSION"], "model": e["MODEL"],
    "tasks_requested": int(e["N_TASKS"]), "rollouts": n, "rollout_exit_code": int(e["ROLL_RC"]),
    "verified_yield": round(len(ok) / n, 3) if n else None,
    "verified": len(ok),
    "failed_components": dict(fails),
    "unparsed_tool_calls": sum(r.get("n_unparsed_calls", 0) for r in recs),
    "finish_reasons": dict(Counter(r["finish_reason"] for r in recs)),
    "truncated": sum(bool(r.get("truncated")) for r in recs),
    "avg_turns": round(sum(r["score"].get("turns_used", 0) for r in recs) / n, 2) if n else None,
    "tool_calls_valid": round(sum(r["score"].get("tool_calls_valid", 0) for r in recs) / n, 3) if n else None,
    "german_leak_answers": sum(german_leak(final_answer(r["messages"])) for r in recs),
    "per_template_verified": dict(sorted(Counter(r.get("template", "?") for r in ok).items())),
    "failed_task_ids": sorted(r["task_id"] for r in recs if r["score"]["score"] != 1.0),
    "cpu_checks_passed": e["CPU_CHECKS_RC"] == "0",
    "minutes_to_serve": round((int(e["T_SERVED"]) - int(e["T0"])) / 60, 1),
    "minutes_rollout": round((int(e["T_DONE"]) - int(e["T_SERVED"])) / 60, 1),
}
json.dump(res, open(f"{e['WORK']}/result.json", "w"), indent=1)
print(json.dumps(res, indent=1))
PY
say "done — send back $WORK/result.json (and cpu_checks.txt if cpu_checks_passed is false)"

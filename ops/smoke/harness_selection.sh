#!/usr/bin/env bash
# ops/smoke/harness_selection.sh — chooses the harness aids and the sampling on the dev tickets (docs/harness-selection.md).
# One command with the paths of Marius's H100 machine; builds a new small pool, starts and stops the models itself.
#   tmux new -d -s harness "bash ops/smoke/harness_selection.sh > /data/msc/harness.log 2>&1"
#   cat /data/msc/harness_selection/progress.txt      what is running, how much is left
# Continues when started again. The log ends with ALL DONE; send back $WORK/harness_results.tgz
# Finds the models in the known caches; other machine: set STUDENT, TEACHER, VLLM_BIN, TAU2PY, WORK, HW_PROFILE. Further flags go to ops/harness_selection.py.
set -euo pipefail
cd "$(dirname "$0")/../.."
B=${B:-/data/msc}
WORK=${WORK:-$B/harness_selection}; mkdir -p "$WORK"
# the machine has two model caches, and HF_HOME of the shell may name the one without these models: look in all of them
CACHES="${HF_HOME:-} /data/slm/cache/hf $B/cache/hf"
snapshot() {
  local c d
  for c in $CACHES; do for d in "$c/hub/models--Qwen--$1"/snapshots/*/; do [ -e "$d/config.json" ] && { echo "$d"; return; }; done; done
  return 0
}
TEACHER=${TEACHER:-$(snapshot Qwen3.8-27B)}; STUDENT=${STUDENT:-$(snapshot Qwen3-4B)}
if [ -f /data/slm/cache/tiktoken/o200k_base.tiktoken ]; then export TIKTOKEN_ENCODINGS_BASE=/data/slm/cache/tiktoken; fi
VLLM_BIN=${VLLM_BIN:-$B/wp0_smoke/venv-vllm/bin/vllm}; TAU2PY=${TAU2PY:-$B/pool2_boosted/venv-tau2/bin/python}
for f in "$VLLM_BIN" "$TAU2PY" "${TEACHER:-teacher model}" "${STUDENT:-student model}"; do
  [ -e "$f" ] || { echo "missing: $f (model caches searched: $CACHES)"; exit 1; }; done
export HW_PROFILE=${HW_PROFILE:-h100}
HW_PYTHON="$TAU2PY" source ops/lib/hw_profile.sh
export HW_GDN_ARGS HW_VLLM_USE_FLASHINFER_SAMPLER
# vLLM calls ninja and nvcc by name; ninja lives next to the vllm executable
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}; PATH="$(cd "$(dirname "$VLLM_BIN")" && pwd):$CUDA_HOME/bin:$PATH"; export PATH
export no_proxy="localhost,127.0.0.1${no_proxy:+,$no_proxy}"; export NO_PROXY=$no_proxy PYTHONPATH=$PWD LOGURU_LEVEL=ERROR

DATA=${TASKS_DIR:-$WORK/data}
if [ ! -f "$DATA/.complete" ] && [ -z "${TASKS_DIR:-}" ]; then
  echo "== building the task pool in $DATA (CPU, some minutes)"
  mkdir -p "$DATA"
  export DB_BAHN_DATA="$DATA"
  "$TAU2PY" sdg_pipeline/db_bahn/seed_worldstate.py --gtfs-dir data/raw/db_sandbox/gtfs_de_fv --out "$DATA/db.json" --seed 42 >"$WORK/pool.log" 2>&1
  "$TAU2PY" sdg_pipeline/db_bahn/gen_tasks.py --seed 42 --profile small --out-dir "$DATA" >>"$WORK/pool.log" 2>&1 \
    || { echo "building the pool failed, see $WORK/pool.log"; exit 1; }
  touch "$DATA/.complete"
fi
exec "$TAU2PY" "${SCRIPT:-ops/harness_selection.py}" --work "$WORK" --data "$DATA" --student "$STUDENT" --teacher "$TEACHER" \
  --vllm "$VLLM_BIN" --port "${PORT:-8000}" "$@"

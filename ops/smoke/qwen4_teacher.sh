#!/usr/bin/env bash
# =============================================================================
# ops/smoke/qwen4_teacher.sh — GPU smoke test: is Qwen4-35B-A3B a better teacher than Qwen3.8-27B (O6)?
#
# Runs ops/smoke/wp1_format_validity.sh on the same 288 dev tasks and the same prompt as the comparison of
# 22 Dec 2026, WITHOUT retries, with two sampling settings:
#   card      the model card's setting for thinking mode (temperature 1.0, top_p 0.95, presence penalty 0)
#   low_temp  temperature 0.6, top_p 0.9: a third-party test saw words of other languages at 1.0 and far fewer here
# Debug numbers only, never thesis results.
#
# Why its own environment: Qwen4 needs vLLM 0.36.0, which is not released (vLLM recipe, 15 Dec 2026), so this
# installs a nightly build into VENV and never touches another environment. The nightly is built for CUDA 13.2.
# Why FP8: the official FP8 checkpoint puts 39.7 GB on the GPU and the vLLM recipe names it for the H100; BF16 needs
# 72.7 GB plus cache. The n-gram table (20.5 GB) stays in host memory.
# --trust-remote-code runs the tokenizer code of the Qwen repository; vLLM has no built-in one for this model.
#
# Usage (from the repo root, inside tmux):
#   VENV=/path/venv-vllm-qwen4 TASKS_DIR=/path/pool WORK=/path/qwen4 HW_PROFILE=h100 bash ops/smoke/qwen4_teacher.sh
# Inputs (env): VENV, WORK, TASKS_DIR (required); MODEL (default Qwen/Qwen4-35B-A3B-FP8), N_TASKS (288), SPLIT (dev),
#   CONCURRENCY (24), RUNS ("card low_temp"), MIN_FREE_GB (100), VLLM_INDEX (nightly wheel index)
# Output: $WORK/<run>/result.json and traces, $WORK/setup.log, $WORK/vllm_version.txt
# Exit code 0 = both runs finished; 2 = the setup failed, nothing was served.
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")/../.."
: "${VENV:?set VENV}" "${WORK:?set WORK}" "${TASKS_DIR:?set TASKS_DIR}"
MODEL=${MODEL:-Qwen/Qwen4-35B-A3B-FP8}
RUNS=${RUNS:-card low_temp}
MIN_FREE_GB=${MIN_FREE_GB:-100}
VLLM_INDEX=${VLLM_INDEX:-https://wheels.vllm.ai/nightly}
mkdir -p "$WORK" "$(dirname "$VENV")"
LOG="$WORK/setup.log"
say() { echo "== $*" | tee -a "$LOG"; }
stop() { say "$*"; exit 2; }

# --- 1. checks before anything is downloaded ------------------------------------------------------
CACHE="${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}"
mkdir -p "$CACHE"
if [ ! -d "$CACHE/models--${MODEL//\//--}/snapshots" ]; then
  FREE=$(df -BG --output=avail "$CACHE" | tail -1 | tr -dc 0-9)
  [ "$FREE" -ge "$MIN_FREE_GB" ] || stop "only $FREE GB free in $CACHE, $MIN_FREE_GB GB needed (model about 60 GB, environment about 15 GB)"
fi
[ -f "$TASKS_DIR/tasks.json" ] || stop "no task pool in $TASKS_DIR"

# --- 2. environment -------------------------------------------------------------------------------
works() { "$VENV/bin/python" - >>"$LOG" 2>&1 <<'PY'
import sys, torch, vllm
from vllm.model_executor.models.registry import ModelRegistry
print("vllm", vllm.__version__, "torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.is_available())
sys.exit(not (torch.cuda.is_available() and "Qwen4MoeForConditionalGeneration" in ModelRegistry.get_supported_archs()))
PY
}
if ! works; then
  say "[setup] installing the vLLM nightly into $VENV"
  curl -sSfL -m 30 -o /dev/null "$VLLM_INDEX/vllm/" 2>>"$LOG" || stop "$VLLM_INDEX is not reachable from this machine (see $LOG)"
  python3.12 -m venv "$VENV" && "$VENV/bin/pip" install -q uv >>"$LOG" 2>&1 || stop "could not create $VENV (see $LOG)"
  export UV_CACHE_DIR="${UV_CACHE_DIR:-${PIP_CACHE_DIR:-$WORK/cache}/uv}" UV_HTTP_TIMEOUT=300
  # torch built for the same CUDA first; its index can break behind a proxy, then the PyPI build (CUDA 13.0)
  for BACKEND in "--torch-backend=cu132" ""; do
    # shellcheck disable=SC2086  # empty or one flag
    "$VENV/bin/uv" pip install -q --python "$VENV/bin/python" $BACKEND --extra-index-url "$VLLM_INDEX" vllm ninja >>"$LOG" 2>&1 \
      && works && break
    say "[setup] ${BACKEND:-torch from PyPI} did not work (see $LOG)"
  done
  works || stop "no working vLLM with Qwen4 support (see $LOG)"
fi
"$VENV/bin/python" -c "import vllm; print(vllm.__version__)" 2>/dev/null | tail -1 | tee "$WORK/vllm_version.txt"

# --- 3. weights -----------------------------------------------------------------------------------
say "[setup] weights of $MODEL"
HF_HUB_OFFLINE=0 "$VENV/bin/hf" download "$MODEL" >>"$LOG" 2>&1 || stop "download failed (see $LOG); a new start resumes it"

# --- 4. the runs ----------------------------------------------------------------------------------
# NVFP4 cache: the model is trained for it. Python frontend: the raw text must come back unparsed (client parser).
export VLLM_USE_RUST_FRONTEND=0 VLLM_ENGINE_READY_TIMEOUT_S=3600 HF_HUB_OFFLINE=1
export VLLM_EXTRA_ARGS="--trust-remote-code --language-model-only --disable-flashinfer-autotune --kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8"
RC=0
for RUN in $RUNS; do
  case "$RUN" in
    card)     S="--temperature 1.0 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 0" ;;
    low_temp) S="--temperature 0.6 --top-p 0.9 --top-k 20 --min-p 0 --presence-penalty 0" ;;
    *) stop "unknown run '$RUN'" ;;
  esac
  say "[run] $RUN: $S"
  mkdir -p "$WORK/$RUN"
  # one tau2 environment for both runs
  [ "$RUN" = card ] || [ -e "$WORK/$RUN/venv-tau2" ] || [ ! -d "$WORK/card/venv-tau2" ] || ln -s "$WORK/card/venv-tau2" "$WORK/$RUN/venv-tau2"
  ROLLOUT_EXTRA_ARGS="--keep-special-tokens $S" GENERATE=0 CONCURRENCY="${CONCURRENCY:-24}" MODELS="$MODEL" \
    SPLIT="${SPLIT:-dev}" N_TASKS="${N_TASKS:-288}" WORK="$WORK/$RUN" VLLM_BIN="$VENV/bin/vllm" \
    bash ops/smoke/wp1_format_validity.sh || RC=1
  # not one tool call in the whole run is a setup error, not a result
  if ! grep -q '"tool_calls"' "$WORK/$RUN"/traces_*.jsonl 2>/dev/null; then
    say "[run] $RUN produced no tool call: stopping. Please send $WORK/$RUN"; exit 1
  fi
done
say "finished — pack $WORK without venv-tau2"
exit "$RC"

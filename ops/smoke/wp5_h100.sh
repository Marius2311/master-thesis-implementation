#!/usr/bin/env bash
# ops/smoke/wp5_h100.sh — ops/generate_sft.sh with the paths of Marius's H100 machine (existing environments, model cache).
#   bash ops/smoke/wp5_h100.sh             trial: new small pool, the 27B with retries (training data), the 27B and the 4B
#                                          without, then judge and label page; about two hours
# The whole chain with automatic checks in between: ops/night_run.sh
#   TRIAL=0 bash ops/smoke/wp5_h100.sh     the real data generation, only after the full pool is agreed on
# Sampling, prompt and aids are frozen in config/agent_setup.json.
# Continues when started again. Result: $WORK/sft_results.tgz
set -euo pipefail
cd "$(dirname "$0")/../.."
B=${B:-/data/msc}
export TRIAL=${TRIAL:-1}
# the machine has two model caches, and HF_HOME of the shell may name the one without these models: look in all of them
snapshot() {
  local c d
  for c in "${HF_HOME:-}" /data/slm/cache/hf "$B/cache/hf"; do
    for d in "$c/hub/models--Qwen--$1"/snapshots/*/; do [ -e "$d/config.json" ] && { echo "$d"; return; }; done; done
  echo "model-$1"   # reported as missing below
}
TEACHER=${TEACHER:-$(snapshot Qwen3.8-27B)}; STUDENT=${STUDENT:-$(snapshot Qwen3-4B)}
export TEACHER STUDENT
if [ -z "${JUDGE_MODEL:-}" ]; then      # only for the metrics after RAW_RUNS=1
  for d in {"${HF_HOME:-}",/data/slm/cache/hf,"$B/cache/hf",/data/hf_cache}/hub/models--openai--gpt-oss-120b/snapshots/*/; do
    if [ -r "$d/config.json" ]; then export JUDGE_MODEL=$d; break; fi
  done
fi
if [ -f /data/slm/cache/tiktoken/o200k_base.tiktoken ]; then export TIKTOKEN_ENCODINGS_BASE=/data/slm/cache/tiktoken; fi
export VLLM_BIN=${VLLM_BIN:-$B/wp0_smoke/venv-vllm/bin/vllm} TAU2PY=${TAU2PY:-$B/pool2_boosted/venv-tau2/bin/python}
export HW_PROFILE=${HW_PROFILE:-h100}
if [ "$TRIAL" = 1 ]; then export RAW_RUNS=${RAW_RUNS:-1} WORK=${WORK:-$B/wp5_trial}; else export WORK=${WORK:-$B/sft_full}; fi
export SETUP=${SETUP:-config/agent_setup.json}
for f in "$SETUP" "$VLLM_BIN" "$TAU2PY" "$TEACHER" "$STUDENT"; do [ -e "$f" ] || { echo "missing: $f"; exit 1; }; done
[ "${CHECK_ONLY:-0}" = 1 ] && { echo "all paths found: $TEACHER, $STUDENT"; exit 0; }
exec bash ops/generate_sft.sh

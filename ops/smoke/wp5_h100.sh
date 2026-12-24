#!/usr/bin/env bash
# ops/smoke/wp5_h100.sh — ops/generate_sft.sh with the paths of Marius's H100 machine (existing environments, model cache).
#   bash ops/smoke/wp5_h100.sh             trial: new small pool, the 27B with retries (training data), the 27B and the 4B
#                                          without, then judge and label page; about two hours
#   TRIAL=0 bash ops/smoke/wp5_h100.sh     the real data generation, only after the full pool is agreed on
# Sampling, prompt and aids come from the finished prompt round ($B/prompt_round/chosen.json, ops/smoke/prompt_round.sh).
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
if [ -f /data/slm/cache/tiktoken/o200k_base.tiktoken ]; then export TIKTOKEN_ENCODINGS_BASE=/data/slm/cache/tiktoken; fi
export VLLM_BIN=${VLLM_BIN:-$B/wp0_smoke/venv-vllm/bin/vllm} TAU2PY=${TAU2PY:-$B/pool2_boosted/venv-tau2/bin/python}
export HW_PROFILE=${HW_PROFILE:-h100}
if [ "$TRIAL" = 1 ]; then export RAW_RUNS=${RAW_RUNS:-1} WORK=${WORK:-$B/wp5_trial}; else export WORK=${WORK:-$B/sft_full}; fi
export SETUP=${SETUP:-$B/prompt_round/chosen.json}
for f in "$SETUP" "$VLLM_BIN" "$TAU2PY" "$TEACHER" "$STUDENT"; do [ -e "$f" ] || { echo "missing: $f"; exit 1; }; done
# the prompt round holds its lock until its last run is over; both need the whole GPU
if [ -f "$B/prompt_round/.lock" ] && ! flock -n "$B/prompt_round/.lock" true; then
  echo "the prompt round is still running (see $B/prompt_round/progress.txt); not started"; exit 1
fi
bash ops/generate_sft.sh

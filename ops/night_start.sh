#!/usr/bin/env bash
# ops/night_start.sh — starts ops/night_run.sh on Marius's H100 machine without arguments, for an unattended start.
# Its own model cache (the HF_HOME of the shell there names a folder that is not readable) and a free port. A GPU in use is waited
# for, up to 12 hours; nothing of another user is ever stopped.
#   bash ops/night_start.sh > /data/msc/night.log 2>&1
set -euo pipefail
cd "$(dirname "$0")/.."
export B=${B:-/data/msc}
export HF_HOME=$B/cache/hf GPU_WAIT_LOOKS=${GPU_WAIT_LOOKS:-720}
unset HF_HUB_CACHE HUGGINGFACE_HUB_CACHE TRANSFORMERS_CACHE DB_BAHN_DATA AGENT_SETUP WORK TASKS_DIR N_TASKS TRIAL RAW_RUNS CONCURRENCY PYTHONPATH
mkdir -p "$HF_HOME"
for PORT in 8000 8017 8034 8051; do (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null || break; done
export PORT
exec bash ops/night_run.sh

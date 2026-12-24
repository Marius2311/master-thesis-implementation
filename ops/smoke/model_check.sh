#!/usr/bin/env bash
# ops/smoke/model_check.sh — short check of SmolLM3-3B, Qwen3-1.7B and, if it is on the machine, Qwen3.5-122B (4 bit) with the
# prompt and the harness the prompt round chose (docs/harness-selection.md, §6). Start it when the prompt round is finished.
#   bash ops/smoke/model_check.sh --list          # only looks for the models and prints download commands for missing ones
#   tmux new -d -s models "bash ops/smoke/model_check.sh > /data/msc/models.log 2>&1"
#   cat /data/msc/model_check/progress.txt
# Continues when started again. The log ends with ALL DONE; the result is $WORK/report.md
set -euo pipefail
cd "$(dirname "$0")/../.."
export B=${B:-/data/msc}
MAIN=${MAIN:-$B/harness_selection} ROUND=${ROUND:-$B/prompt_round}
[ -f "$MAIN/data/split_tasks.json" ] || { echo "no main run in $MAIN"; exit 1; }
export WORK=${WORK:-$B/model_check} TASKS_DIR=$MAIN/data SCRIPT=ops/model_check.py
exec bash ops/smoke/harness_selection.sh --prompt-round "$ROUND" "$@"

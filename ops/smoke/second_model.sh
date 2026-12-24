#!/usr/bin/env bash
# ops/smoke/second_model.sh — SmolLM3-3B with the prompt that ops/smoke/plan_first.sh chooses (docs/harness-selection.md, §6).
# May be started while the prompt round and the download of the model are still running: it waits for both.
#   tmux new -d -s smol "bash ops/smoke/second_model.sh > /data/msc/second_model.log 2>&1"
#   cat /data/msc/second_model/progress.txt
# Continues when started again. The log ends with ALL DONE; the result is $WORK/report.md
set -euo pipefail
cd "$(dirname "$0")/../.."
export B=${B:-/data/msc}
MAIN=${MAIN:-$B/harness_selection} PLAN_FIRST=${PLAN_FIRST:-$B/plan_first}
[ -f "$MAIN/data/split_tasks.json" ] || { echo "no main run in $MAIN"; exit 1; }
export WORK=${WORK:-$B/second_model} TASKS_DIR=$MAIN/data SCRIPT=ops/second_model.py
exec bash ops/smoke/harness_selection.sh --plan-first "$PLAN_FIRST" "$@"

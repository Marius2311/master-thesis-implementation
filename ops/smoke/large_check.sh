#!/usr/bin/env bash
# ops/smoke/large_check.sh — the 27B with prompt_C and the plan rule (ops/large_check.py), compared with the stored runs of the last round.
#   tmux new -d -s largehalf "bash ops/smoke/large_check.sh > /data/msc/large_check_half.log 2>&1"
#   cat /data/msc/large_check_half/progress.txt
# Every ticket once; a second time only if that is unclear. Continues when started again. The log ends with ALL DONE; the result is $WORK/report.md
set -euo pipefail
cd "$(dirname "$0")/../.."
B=${B:-/data/msc}
MAIN=${MAIN:-$B/harness_selection} ROUND=${ROUND:-$B/prompt_round} DONE=${DONE:-$B/plan_first}
[ -f "$DONE/report.md" ] && [ -f "$MAIN/data/split_tasks.json" ] || { echo "no finished last round in $DONE or no main run in $MAIN"; exit 1; }
export WORK=${WORK:-$B/large_check_half} TASKS_DIR=$MAIN/data SCRIPT=ops/large_check.py
exec bash ops/smoke/harness_selection.sh --main "$MAIN" --round "$ROUND" --plan-first "$DONE" "$@"

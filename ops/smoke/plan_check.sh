#!/usr/bin/env bash
# ops/smoke/plan_check.sh — is prompt_B the better system prompt? (docs/harness-selection.md, §5a). About two hours; the first step
# only counts plans in the stored runs and stops there if prompt_B leaves them out as well.
#   tmux new -d -s plans "bash ops/smoke/plan_check.sh > /data/msc/plans.log 2>&1"
#   cat /data/msc/plan_check/progress.txt
# Continues when started again. The log ends with ALL DONE; the result is $WORK/report.md
set -euo pipefail
cd "$(dirname "$0")/../.."
B=${B:-/data/msc}
MAIN=${MAIN:-$B/harness_selection} ROUND=${ROUND:-$B/prompt_round}
[ -f "$ROUND/chosen.json" ] && [ -f "$MAIN/data/split_tasks.json" ] || { echo "no finished prompt round in $ROUND or no main run in $MAIN"; exit 1; }
export WORK=${WORK:-$B/plan_check} TASKS_DIR=$MAIN/data SCRIPT=ops/plan_check.py
exec bash ops/smoke/harness_selection.sh --main "$MAIN" --round "$ROUND" "$@"

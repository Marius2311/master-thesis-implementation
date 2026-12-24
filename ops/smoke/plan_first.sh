#!/usr/bin/env bash
# ops/smoke/plan_first.sh — the last round of the system prompt: one short rule that asks for a visible plan
# (docs/harness-selection.md, §5a). First messages of the 4B, then complete runs of the 4B, then the 27B; stops at the first failure.
#   tmux new -d -s planfirst "bash ops/smoke/plan_first.sh > /data/msc/plan_first.log 2>&1"
#   cat /data/msc/plan_first/progress.txt
# Continues when started again. The log ends with ALL DONE; the result is $WORK/report.md
set -euo pipefail
cd "$(dirname "$0")/../.."
B=${B:-/data/msc}
MAIN=${MAIN:-$B/harness_selection} ROUND=${ROUND:-$B/prompt_round}
[ -f "$ROUND/chosen.json" ] && [ -f "$MAIN/data/split_tasks.json" ] || { echo "no finished prompt round in $ROUND or no main run in $MAIN"; exit 1; }
export WORK=${WORK:-$B/plan_first} TASKS_DIR=$MAIN/data SCRIPT=ops/plan_first.py
exec bash ops/smoke/harness_selection.sh --main "$MAIN" --round "$ROUND" "$@"

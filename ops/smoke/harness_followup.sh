#!/usr/bin/env bash
# ops/smoke/harness_followup.sh — follow-up of the harness selection: plan_status and final_check together, with fresh seeds
# (docs/harness-selection.md, §5). Can be started while the main run is still going: it waits for its end, reads its choice
# and its pool, and writes only into its own folder. Start it from ANOTHER clone than the main run.
#   tmux new -d -s followup "bash ops/smoke/harness_followup.sh > /data/msc/followup.log 2>&1"
#   cat /data/msc/harness_followup/progress.txt
# Continues when started again. The log ends with ALL DONE; send back $WORK/harness_results.tgz
set -euo pipefail
cd "$(dirname "$0")/../.."
B=${B:-/data/msc}
MAIN=${MAIN:-$B/harness_selection}
[ -f "$MAIN/data/split_tasks.json" ] || { echo "no main run in $MAIN"; exit 1; }
export WORK=${WORK:-$B/harness_followup} TASKS_DIR=$MAIN/data SCRIPT=ops/harness_followup.py
exec bash ops/smoke/harness_selection.sh --main "$MAIN" "$@"

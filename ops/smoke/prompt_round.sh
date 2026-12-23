#!/usr/bin/env bash
# ops/smoke/prompt_round.sh — the round of new system prompts, crossed with plan_status + final_check (docs/harness-selection.md, §5).
# Can be started while the main run is still going: it waits for its end and writes only into its own folder.
# Start it from ANOTHER clone than the main run.
#   tmux new -d -s prompts "bash ops/smoke/prompt_round.sh > /data/msc/prompts.log 2>&1"
#   cat /data/msc/prompt_round/progress.txt
# Continues when started again. REACT=0 leaves out the reference run at the end. The log ends with ALL DONE; the result is $WORK/report.md
set -euo pipefail
cd "$(dirname "$0")/../.."
B=${B:-/data/msc}
MAIN=${MAIN:-$B/harness_selection}
[ -f "$MAIN/data/split_tasks.json" ] || { echo "no main run in $MAIN"; exit 1; }
[ "${REACT:-1}" = 1 ] || set -- --no-react "$@"
export WORK=${WORK:-$B/prompt_round} TASKS_DIR=$MAIN/data SCRIPT=ops/prompt_round.py
exec bash ops/smoke/harness_selection.sh --main "$MAIN" "$@"

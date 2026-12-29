#!/usr/bin/env bash
# ops/chain_trial.sh — the later, never used parts of ops/rl_queue.sh once in small on the GPU (one to two hours), so that a fault shows days before they are needed:
#   the 27B without plans (120 tickets) and for the outcome-only set (16), both training sets, a short SFT on the ReAct examples, its run on dev with the
#   ReAct prompt, one RL step, the comparison table. The runs of the 27B count for the real stage, everything else is thrown away. The numbers mean nothing.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
export B=${B:-/data/msc}; export SFT=${SFT:-$B/sft}
RL=${OUT:-$B/rl} C=${COMPARE:-$B/compare} POOL=${POOL:-$B/fill/pool_0}; T=$C/trial SUM=$RL/summary_trial.txt
TAU2PY=${TAU2PY:-$B/pool2_boosted/venv-tau2/bin/python}; export SFT_PY=${SFT_PY:-$SFT/venv/bin/python} POOL
mkdir -p "$T/sft" "$T/rl"; unset OUT STEPS
exec 6>"$T/.lock"; flock -n 6 || { echo "a trial is already active"; exit 1; }
echo "trial of the later parts, commit $(git rev-parse --short HEAD), started $(date '+%d %b %H:%M')" >"$SUM"
note() { echo "$*" | tee -a "$SUM"; }
stop_here() { note "STOPPED: $*"; exit 1; }
why() { grep -h '^STOPPED' "$1" 2>/dev/null | tail -1; }
for k in react_twins outcome_only; do
  bash ops/teacher_runs.sh $k trial; rc=$?
  sed 1,2d "$C/$k/trial/summary.txt" | sed 's/^/  /' >>"$SUM"
  [ $rc = 0 ] || { [ $k = outcome_only ] || stop_here "the runs of the 27B ($k)"; failed="the runs of the 27B ($k); "; }
done
cp "$SFT/test_passed" "$SFT/keep_layers" "$T/sft/" && cp "$RL/test_passed" "$T/rl/" || stop_here "the results of the GPU tests are missing"
small="--stratify --n-tasks ${TRIAL_DEV:-24}"
rm -rf "$T/sft/react_twins_s42" "$T/rl/react_twins_s42" "$T/rl/start_react_twins_s42"
OUT=$T/sft SFT_DATA=$C/react_twins/trial/sft VARIANT=react_twins SEED=42 EPOCHS=1 DEV_FLAGS=$small bash ops/sft_run.sh train || stop_here "the SFT: $(why "$T/sft/summary_react_twins_s42.txt")"
grep -h "steps\|solved" "$T/sft/summary_react_twins_s42.txt" >>"$SUM"
# the learning rate of the GPU test, so that one step changes the model visibly; 8 tickets, so that some of them have attempts with different rewards
SFT=$T/sft OUT=$T/rl CONDITION=react_twins SEED=42 DEV_FLAGS=$small LOOP_FLAGS="${LOOP_FLAGS:-} --steps 1 --save-every 1 --tickets-per-step ${TRIAL_TICKETS:-8} --learning-rate 2e-3 --warmup-steps 1" \
  bash ops/rl_run.sh train || stop_here "the RL: $(why "$T/rl/summary_react_twins_s42.txt")"
grep -h "solved" -A2 "$T/rl/summary_react_twins_s42.txt" >>"$SUM"
"$TAU2PY" ops/lib/rl_stats.py versus "$POOL" "$SFT/full_s42" "$T/sft/react_twins_s42" --within-b 0 2>&1 | tee -a "$SUM"; [ "${PIPESTATUS[0]}" = 0 ] || stop_here "the comparison table"
rm -rf "$T/rl/start_react_twins_s42"
[ -z "${failed:-}" ] || stop_here "$failed everything else of the trial passed"
note "finished $(date '+%d %b %H:%M')"

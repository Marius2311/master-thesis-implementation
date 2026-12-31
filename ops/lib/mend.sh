# Sourced by ops/rl_run.sh and ops/sft_run.sh after their dev_run(). Repeats the attempts of a dev run that were lost through a failed request, and only
# those, with the model that is being served (ops/lib/lost_attempts.py; docs/rl-training.md, section 9).
mend() {      # mend MODEL NAME FILE: the same three arguments as dev_run -> 1: some are still lost
  local keep n round
  keep=$(dirname "$3")/before_repair
  for round in 1 2 3 4; do
    mkdir -p "$keep"; n=$("$TAU2PY" ops/lib/lost_attempts.py ids "$3" "$keep/ids" 2>>"$LOG") || return 1
    [ "$n" != 0 ] || return 0
    [ "$round" != 4 ] || break
    say "$(basename "$3") of $2: repeating $n attempts that were lost through a failed request"
    dev_run "$1" "$2" "$keep/again.jsonl" --task-ids-file "$keep/ids" || [ -s "$keep/again.jsonl" ] || return 1
    "$TAU2PY" ops/lib/lost_attempts.py merge "$3" "$keep/again.jsonl" 2>>"$LOG" | tee -a "$SUM" || return 1
  done
  echo "$n attempts of $3 were lost three times in a row" >>"$LOG"; return 1
}

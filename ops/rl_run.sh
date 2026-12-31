#!/usr/bin/env bash
# =============================================================================
# ops/rl_run.sh — RL (GRPO) of the primary student on the H100: short GPU test, real training, evaluation on dev (docs/rl-training.md)
#
#   bash ops/rl_run.sh test      the GPU test: memory of the longest possible attempt, 3 small steps after SFT with a stop and restart, proof that
#                                the server really uses the updated model, 1 full step without SFT, merge, 48 dev tasks, estimate of the hours
#   CONDITION=sft_rl SEED=42 bash ops/rl_run.sh train
#                                the real training, then every saved model on the dev tasks. Refused until the test has passed, with this commit or
#                                with one that runs the same on the GPU (same_on_gpu below)
#                                CONDITION: rl_only | sft_rl | outcome_only | no_self_caused | react_twins | react_clean (config/rl.yaml)
#                                STEPS: number of updates, default in config/rl.yaml
#   bash ops/rl_run.sh base      the untrained model on all dev tasks, the reference of RL without SFT
#   bash ops/rl_run.sh repair    repeats the attempts of all finished dev runs (untrained, SFT, RL) that were lost through a failed request, and only those,
#                                then chooses again by the unchanged rule (docs/rl-training.md, section 9). Without lost attempts it needs no GPU time
#   bash ops/rl_run.sh speed     the same RL step with 48, 72, 96 and 128 attempts at a time; the later runs use the fastest (file $OUT/concurrency)
# Start both in tmux. They wait for the lock /data/msc/gpu.lock, which the SFT also uses, and until no other program uses the card.
# Needs the SFT environment (ops/sft_run.sh prep) and, except for rl_only, the finished SFT model of the same seed (test: seed 42).
# The same command continues after a stop.
#   cat /data/msc/rl/status.txt            what it does right now
#   cat /data/msc/rl/summary_test.txt      send this back (train: summary_<condition>_s<seed>.txt)
# Env: POOL (tickets and dev tasks; $B/fill/pool_0), OUT ($B/rl), SFT ($B/sft), PORT, POLL (seconds between two looks at the lock)
# The saved model is chosen on dev, never on test.
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")/.."
MODE=${1:-}
case "$MODE" in test|train|base|speed|repair) ;; *) sed -n '3,27p' "$0"; exit 2 ;; esac
export B=${B:-/data/msc}
OUT=${OUT:-$B/rl} SFT=${SFT:-$B/sft} POOL=${POOL:-$B/fill/pool_0}
SEED=${SEED:-42} POLL=${POLL:-2} CONCURRENCY=${CONCURRENCY:-$(cat "$OUT/concurrency" 2>/dev/null || echo 48)}
[ "$MODE" = speed ] && CONDITION=sft_rl SEED=42
[ "$MODE" = test ] && CONDITION=sft_rl SEED=42
[ "$MODE" = base ] || [ "$MODE" = repair ] && CONDITION=rl_only SEED=0
CONDITION=${CONDITION:?name the condition, for example CONDITION=sft_rl}
# rule for the checkpoint, see pick() in ops/lib/sft_stats.py: where the reward is the outcome alone, task success alone decides
case "$CONDITION" in react_*|outcome_only) WITHIN=0 ;; *) WITHIN=0.01 ;; esac
PY=${SFT_PY:-$SFT/venv/bin/python}
TAU2PY=${TAU2PY:-$B/pool2_boosted/venv-tau2/bin/python} VLLM_BIN=${VLLM_BIN:-$B/wp0_smoke/venv-vllm/bin/vllm}
export PYTHONPATH=$PWD LOGURU_LEVEL=ERROR PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export XDG_CACHE_HOME=$OUT/cache TMPDIR=$OUT/tmp
export no_proxy="localhost,127.0.0.1${no_proxy:+,$no_proxy}"; export NO_PROXY=$no_proxy
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" || exit 1
NAME=$MODE; [ "$MODE" = train ] && NAME=${CONDITION}_s$SEED
SUM=$OUT/summary_$NAME.txt LOG=$OUT/$NAME.log
exec 9>"$OUT/.lock_$NAME"
flock -n 9 || { echo "already active, see $OUT/status.txt"; exit 1; }
status() { echo "$(date '+%d %b %H:%M') $NAME: $*" >"$OUT/status.txt"; }
say() { echo "== $(date '+%d %b %H:%M') $*" | tee -a "$LOG"; status "$*"; }
note() { echo "$*" | tee -a "$SUM"; }
stop_here() { say "STOPPED: $*"; note "STOPPED: $* (details: $LOG)"; exit 1; }
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "this clone holds uncommitted changes, so its version could not be named"; exit 1; }
COMMIT=$(git rev-parse HEAD)
{ echo "RL $NAME, commit $COMMIT"; echo "started or continued $(date '+%d %b %H:%M')"; } >"$SUM"
snapshot() {
  local c d
  for c in "${HF_HOME:-}" /data/slm/cache/hf "$B/cache/hf"; do
    for d in "$c"/hub/models--Qwen--Qwen3-4B/snapshots/*/; do [ -r "$d/config.json" ] && { echo "$d"; return; }; done; done
}
STUDENT=${STUDENT:-$(snapshot)}

# --- checks before the GPU is waited for -------------------------------------------------------------
[ -r "$STUDENT/config.json" ] || stop_here "Qwen3-4B was not found in the model caches"
export HF_HOME=$OUT/cache/hf
unset HF_HUB_CACHE HUGGINGFACE_HUB_CACHE TRANSFORMERS_CACHE AGENT_SETUP
for f in "$TAU2PY" "$VLLM_BIN" "$PY"; do [ -x "$f" ] || stop_here "missing: $f"; done
[ -n "${SFT_PY:-}" ] || cmp -s requirements/sft.lock.txt "$SFT/venv/ok" || stop_here "the SFT environment is not the one of this version: bash ops/sft_run.sh prep"
for f in tasks.json answer_keys.json split_tasks.json db.json; do [ -s "$POOL/$f" ] || stop_here "missing: $POOL/$f"; done
free=$(($(df --output=avail "$OUT" | tail -1) / 1048576)); [ "$free" -ge 25 ] || stop_here "only $free GB free in $OUT, 25 needed"      # a starting model of 8 GB, about 3 GB of the run, and a reserve
# The test counts for a later commit too, as long as nothing changed that runs on the GPU or decides about its memory. Free to change: number of
# steps, tickets per step, order of the tickets, texts, evaluation of the numbers (all tested on the CPU).
same_on_gpu() {
  local old=$1
  git cat-file -e "$old^{commit}" 2>/dev/null || { echo "the tested commit $old is not in this clone"; return 1; }
  git diff --quiet "$old" HEAD -- training_pipeline/rl_update.py training_pipeline/rl_loop.py sdg_pipeline/db_bahn/tau2_domain agent_format \
    serving/merge_adapter.py requirements ops/lib/hw_profile.sh training_pipeline/hw_profile.py config/hardware config/pipeline_config.yaml config/agent_setup.json \
    || { echo "changed since the test: $(git diff --name-only "$old" HEAD | tr '\n' ' ')"; return 1; }
  # rollout.py is the same as well, except for one line: since 31 Dec 2026 every request has a connection of its own (section 9)
  one_line() { sed 's/^    client = httpx\.Client(timeout=timeout, limits=httpx\.Limits(max_keepalive_connections=0)) .*$/    client = httpx.Client(timeout=timeout)/'; }
  [ "$(git show "$old:sdg_pipeline/db_bahn/rollout.py" | one_line)" = "$(git show HEAD:sdg_pipeline/db_bahn/rollout.py | one_line)" ] || { echo "changed since the test: sdg_pipeline/db_bahn/rollout.py"; return 1; }
  # the functions that start the programs, and the environment they get
  part() { sed -n -e '/^rl() {/,/^dev_stats()/p' -e '/^HW_PYTHON=/,/^export PATH=/p' -e '/^export PYTHONPATH=/p'; }
  [ "$(git show "$old:ops/rl_run.sh" | part)" = "$(git show HEAD:ops/rl_run.sh | part)" ] || { echo "ops/rl_run.sh starts the programs differently since the test"; return 1; }
  "$TAU2PY" - <(git show "$old:config/rl.yaml") config/rl.yaml <<'PY' || { echo "config/rl.yaml: a setting changed that needs a new test"; return 1; }
import sys, yaml
a, b = (yaml.safe_load(open(f, encoding="utf-8"))["settings"] for f in sys.argv[1:])
free = {"steps", "save_every", "tickets_per_step", "learning_rate", "warmup_steps", "min_lr_ratio", "kl_coef"}
sys.exit(any(a.get(k) != b.get(k) for k in (a.keys() | b.keys()) - free))
PY
}
if [ "$MODE" = train ]; then
  tested=$(cat "$OUT/test_passed" 2>/dev/null) || stop_here "the GPU test has not passed yet: bash ops/rl_run.sh test"
  [ "$tested" = "$COMMIT" ] || why=$(same_on_gpu "$tested") || stop_here "the GPU test of $tested does not count for commit $COMMIT ($why): bash ops/rl_run.sh test"
fi
export DB_BAHN_DATA=$POOL
FROM=$("$TAU2PY" -c 'import sys; from training_pipeline.rl_core import load; print(load(sys.argv[1])[1]["start"])' "$CONDITION" 2>>"$LOG") || stop_here "unknown condition: $CONDITION"
setup() { local f; f=$("$TAU2PY" ops/lib/setup_flags.py config/agent_setup.json $([[ $CONDITION != react_* ]] || echo --react) 2>>"$LOG") || return 1; read -ra FLAGS <<<"$f"; }
setup || stop_here "the frozen setup cannot be used: $(tail -1 "$LOG")"
if [ "$MODE" = test ]; then
  say "testing the update on the CPU with a tiny model (about a minute, needs no GPU)"
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 nice "$PY" -m pytest -q -p no:cacheprovider tests/test_rl_update.py >>"$LOG" 2>&1 || { tail -20 "$LOG"; stop_here "the CPU tests failed"; }
  note "CPU tests passed: $(tail -1 "$LOG")"
fi
SELECTED=$SFT/${FROM}_s$SEED/run/selected
exec 8>"$B/gpu.lock"
while :; do      # without the SFT model the lock is not taken, because the SFT needs it to finish
  if [ "$FROM" != base ] && [ ! -e "$SELECTED/adapter_config.json" ]; then status "WAITING for the SFT model $SELECTED"
  elif flock -n 8; then break; else status "waiting for the lock $B/gpu.lock"; fi
  sleep "$POLL"
done
gpu_free() { local used; command -v nvidia-smi >/dev/null || return 0; while used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1); [ "${used:-0}" -ge 2000 ]; do status "WAITING for the GPU, another program uses $used MiB"; sleep 5; done; }
HW_PYTHON="$TAU2PY" HW_PROFILE=h100 source ops/lib/hw_profile.sh || exit 1
export HW_PROFILE=h100 CUDA_HOME=${CUDA_HOME:-/usr/local/cuda} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLLM_USE_FLASHINFER_SAMPLER="$HW_VLLM_USE_FLASHINFER_SAMPLER"
export PATH="$(dirname "$VLLM_BIN"):$CUDA_HOME/bin:$PATH"
for p in ${PORT:-8000 8017 8034 8051}; do (exec 3<>"/dev/tcp/127.0.0.1/$p") 2>/dev/null || { PORT=$p; break; }; done

# a run that was killed hard leaves its server behind, which would block the card for ever; whoever holds the lock may remove it
for p in $(pgrep -f "^[^ ]*python[^ ]* [^ ]*vllm[^ ]* serve ($STUDENT|$OUT/)[^ ]* --dtype bfloat16"); do
  [ "$(ps -o uid= -p "$p" | tr -d ' ')" = "$(id -u)" ] || continue
  say "ending a server that an earlier RL run left behind (process $p)"; g=$(ps -o pgid= -p "$p" | tr -d ' ')
  kill -TERM -- "-$g" 2>/dev/null; sleep 5; kill -KILL -- "-$g" 2>/dev/null
done
VLLM_PID="" LOOP_PID="" SMI_PID=""
if command -v nvidia-smi >/dev/null; then      # the load over the whole run, one line every 10 s
  nvidia-smi --query-gpu=timestamp,utilization.gpu,power.draw,memory.used --format=csv,noheader,nounits -l 10 >>"$OUT/gpu_$NAME.csv" 2>/dev/null 8>&- 9>&- &
  SMI_PID=$!
fi
stop_all() {
  if [ -n "$LOOP_PID" ]; then kill -TERM "$LOOP_PID" 2>/dev/null; wait "$LOOP_PID" 2>/dev/null; LOOP_PID=""; fi      # it stops its server itself
  [ -n "$VLLM_PID" ] || return 0
  kill -TERM -- "-$VLLM_PID" 2>/dev/null
  for _ in $(seq 30); do kill -0 "$VLLM_PID" 2>/dev/null || break; sleep 2; done
  kill -KILL -- "-$VLLM_PID" 2>/dev/null; VLLM_PID=""
}
trap 'stop_all; [ -z "$SMI_PID" ] || kill "$SMI_PID" 2>/dev/null' EXIT
gpu_note() { [ ! -s "$OUT/gpu_$NAME.csv" ] || "$TAU2PY" ops/lib/rl_stats.py load "$OUT/gpu_$NAME.csv" 2>>"$LOG" | tee -a "$SUM"; }
trap 'exit 143' TERM HUP INT
rl() {        # rl CONDITION MODEL FOLDER [flags]; the vLLM of the loop sleeps during the updates
  local rc; gpu_free
  "$TAU2PY" training_pipeline/rl_loop.py --condition "$1" --seed "$SEED" --model "$2" --out "$3" --vllm "$VLLM_BIN" --train-python "$PY" \
    --port "$PORT" --concurrency "$CONCURRENCY" ${LOOP_FLAGS:-} "${@:4}" >>"$LOG" 2>&1 8>&- 9>&- &
  LOOP_PID=$!; wait "$LOOP_PID"; rc=$?; LOOP_PID=""; return $rc
}
serve() {     # the same server flags as ops/sft_run.sh
  gpu_free
  VLLM_WORKER_MULTIPROC_METHOD=spawn setsid "$VLLM_BIN" serve "$1" --dtype bfloat16 --served-model-name "$1" --max-model-len 32768 \
    --gpu-memory-utilization 0.85 --max-num-seqs "$CONCURRENCY" --host 127.0.0.1 --port "$PORT" >>"$OUT/vllm_$NAME.log" 2>&1 </dev/null 8>&- 9>&- &
  VLLM_PID=$!
  for _ in $(seq 180); do
    curl -sf -m 10 "localhost:$PORT/health" >/dev/null 2>&1 && return 0
    kill -0 "$VLLM_PID" 2>/dev/null || break; sleep "${SERVE_POLL:-5}"
  done
  tail -5 "$OUT/vllm_$NAME.log"; return 1
}
merge() { [ -f "$2/merged_ok" ] || { gpu_free; rm -rf "$2"; "$PY" serving/merge_adapter.py --adapter-path "$1" --output-path "$2" --hw-profile h100 >>"$LOG" 2>&1 8>&- 9>&- && touch "$2/merged_ok"; }; }
dev_run() {   # dev_run MODEL NAME OUTPUT [flags]: one attempt per dev task, exactly as in ops/sft_run.sh
  rm -f "$3"
  "$TAU2PY" sdg_pipeline/db_bahn/rollout.py --config config/pipeline_config.yaml --model "$1" --teacher-name "$2" --native-tools --tool-parser client \
    --api-base "http://localhost:$PORT/v1" --k 1 --max-regen 0 --max-turns 20 "${FLAGS[@]}" --max-tokens-per-turn 3072 --concurrency "$CONCURRENCY" \
    --rollout-timeout-s 1800 --request-timeout-s 1800 --split dev --output "$3" "${@:4}" >>"$LOG" 2>&1 || return 1
  ! grep -q '"finish_reason": "\(teacher_\)\?error:[^"]*\(Connect\|Timeout\|HTTP 5\|Disconnected\)' "$3"
}
stats() { "$TAU2PY" ops/lib/rl_stats.py "$@" 2>>"$LOG" | tee -a "$SUM" || { tail -3 "$LOG"; stop_here "rl_stats.py $1: $(tail -1 "$LOG")"; }; }
dev_stats() { "$PY" ops/lib/sft_stats.py dev "$POOL" "$@" 2>>"$LOG" | tee -a "$SUM" || stop_here "the numbers on dev are not usable: $(tail -1 "$LOG")"; }
source ops/lib/mend.sh
fail() { tail -5 "$LOG"; stop_here "$1: $(grep -v '^ *$' "$LOG" | tail -1 | cut -c1-300)"; }
# An RL adapter is never merged for an evaluation: the weights of the starting model lie on the grid of bfloat16, and rounding to it again undoes most of
# a small update (docs/rl-training.md, section 4). It is loaded next to the starting model instead, with the calls of training_pipeline/rl_loop.py.
serve_start() {     # the server of serve(), which also takes adapters
  gpu_free
  VLLM_ALLOW_RUNTIME_LORA_UPDATING=True VLLM_WORKER_MULTIPROC_METHOD=spawn setsid "$VLLM_BIN" serve "$START" --dtype bfloat16 --served-model-name "$START" --max-model-len 32768 \
    --gpu-memory-utilization 0.85 --max-num-seqs "$CONCURRENCY" --host 127.0.0.1 --port "$PORT" --enable-lora --max-lora-rank "$RANK" >>"$OUT/vllm_$NAME.log" 2>&1 </dev/null 8>&- 9>&- &
  VLLM_PID=$!
  for _ in $(seq 180); do
    curl -sf -m 10 "localhost:$PORT/health" >/dev/null 2>&1 && return 0
    kill -0 "$VLLM_PID" 2>/dev/null || break; sleep "${SERVE_POLL:-5}"
  done
  tail -5 "$OUT/vllm_$NAME.log"; return 1
}
adapter() {   # adapter load NAME FOLDER | adapter unload NAME: every adapter has a name of its own, because vLLM keeps computed prompts per name
  local body="{\"lora_name\": \"$2\"${3:+, \"lora_path\": \"$(readlink -f "${3:-.}")\"}}"
  curl -sf -m 600 -H 'Content-Type: application/json' -d "$body" "localhost:$PORT/v1/$1_lora_adapter" >>"$LOG" 2>&1
}
RANK=$("$TAU2PY" -c 'from training_pipeline.rl_core import load; print(load("rl_only")[0]["lora"]["r"])' 2>>"$LOG") || stop_here "config/rl.yaml cannot be read"

# --- base ------------------------------------------------------------------------------------------
if [ "$MODE" = base ]; then
  mkdir -p "$OUT/base"
  if [ ! -f "$OUT/base/dev_ep0.jsonl.done" ]; then
    say "the untrained model on all dev tasks"
    serve "$STUDENT" || stop_here "vLLM cannot serve the untrained model"
    dev_run "$STUDENT" base "$OUT/base/dev_ep0.jsonl" ${DEV_FLAGS:-} || fail "the dev run failed; the same command repeats it"
    mend "$STUDENT" base "$OUT/base/dev_ep0.jsonl" || fail "attempts were lost for good; the same command repeats the dev run"
    stop_all; touch "$OUT/base/dev_ep0.jsonl.done"
  fi
  dev_stats "$OUT/base/dev_ep0.jsonl"; gpu_note
  note "finished $(date '+%d %b %H:%M')"; say "ALL DONE, send back $SUM"; exit 0
fi

# --- repair -----------------------------------------------------------------------------------------
# Every file is repaired with the model it came from, served as it was then: the SFT epochs merged, the RL steps as adapters on their starting model.
if [ "$MODE" = repair ]; then
  T=$OUT/repair; mkdir -p "$T"; files=() todo=0
  for f in "$OUT"/base/dev_ep0.jsonl "$SFT"/full_s[0-9]*/dev_ep*.jsonl "$OUT"/sft_rl_s[0-9]*/dev_ep*.jsonl "$OUT"/rl_only_s[0-9]*/dev_ep*.jsonl; do
    [ -f "$f.done" ] || continue
    n=$("$TAU2PY" ops/lib/lost_attempts.py ids "$f" "$T/ids" 2>>"$LOG") || fail "$f cannot be read"
    files+=("$f"); todo=$((todo + n)); note "  $(basename "$(dirname "$f")")/$(basename "$f" .jsonl): $n lost"
  done
  [ ${#files[@]} -gt 0 ] || stop_here "no finished dev run was found"
  note "$todo lost attempts in ${#files[@]} dev runs"
  has_lost() { [ "$("$TAU2PY" ops/lib/lost_attempts.py ids "$1" "$T/ids" 2>>"$LOG")" != 0 ]; }      # also when it cannot be counted; mend then stops
  broken() { fail "$1 could not be repaired; the same command continues"; }
  begins_with() {       # the SFT epoch an RL run started from, as its summary names it, checked with the adapter itself
    local line ep; line=$(grep '^starting model: SFT ep' "$OUT/summary_$(basename "$1").txt" 2>/dev/null | tail -1); ep=$(sed 's/^starting model: SFT \(ep[0-9]*\),.*/\1/' <<<"$line")
    [ -n "$ep" ] && [ "${line##* }" = "$(sha256sum "$SFT/full_s${1##*_s}/run/$ep/adapter_model.safetensors" | cut -c1-16)" ] && echo "$ep"
  }
  for f in "${files[@]}"; do
    d=$(dirname "$f") ep=$(basename "$f" .jsonl); ep=${ep#dev_}; run=$(basename "$d")
    case "$d" in "$OUT"/base|"$SFT"/*) ;; *) continue ;; esac
    has_lost "$f" || continue
    say "$run, $ep"; model=$STUDENT label=base
    if [ "$run" != base ]; then
      model=$T/merged label=$run-$ep
      rm -rf "$OUT/repair/merged"; merge "$d/run/$ep" "$model" || fail "$run $ep could not be merged"
    fi
    serve "$model" || stop_here "vLLM cannot serve $run $ep"
    mend "$model" "$label" "$f" || broken "$run $ep"
    stop_all; rm -rf "$OUT/repair/merged"
  done
  for d in "$OUT"/sft_rl_s[0-9]* "$OUT"/rl_only_s[0-9]*; do
    [ -d "$d" ] || continue
    run=$(basename "$d") START=$STUDENT
    for f in "${files[@]}"; do
      [ "$(dirname "$f")" = "$d" ] && has_lost "$f" || continue
      n=${f##*/dev_ep}; n=${n%.jsonl}
      if [ -z "$VLLM_PID" ]; then
        if [[ $run = sft_rl_* ]]; then
          ep=$(begins_with "$d") || stop_here "the SFT model that $run started from is not known or has changed"
          START=$T/merged; rm -rf "$OUT/repair/merged"; say "merging the starting model of $run (SFT $ep)"
          merge "$SFT/full_s${run##*_s}/run/$ep" "$START" || fail "the starting model of $run could not be merged"
        fi
        serve_start || stop_here "vLLM cannot serve the starting model of $run"
      fi
      say "$run, step $n"
      adapter load "$run-step$n" "$d/run/steps/$(printf %04d "$n")/adapter" || stop_here "vLLM cannot load the adapter of $run, step $n"
      mend "$run-step$n" "$run-step$n" "$f" || broken "$run step $n"
      adapter unload "$run-step$n" || stop_all
    done
    stop_all; rm -rf "$OUT/repair/merged"
  done
  say "numbers and choice again"
  for d in "$SFT"/full_s[0-9]* "$OUT"/sft_rl_s[0-9]* "$OUT"/rl_only_s[0-9]*; do
    [ -e "$d/run/selected" ] || continue        # not finished: it chooses by itself later
    run=$(basename "$d"); note "$run"; dev_stats "$d"/dev_ep*.jsonl
    best=$("$PY" ops/lib/sft_stats.py best --within "$WITHIN" "$d"/dev_ep*.jsonl 2>>"$LOG") || stop_here "no choice for $run"
    ep=${best#dev_} link=${best#dev_}; [[ $run = full_* ]] || link=steps/$(printf %04d "${ep#ep}")/adapter
    was=$(readlink "$d/run/selected")
    if [ "$was" = "$link" ]; then note "  chosen as before: $ep"; else
      ln -sfn "$link" "$d/run/selected"; note "  NOTE: the choice changed from $was to $link"; fi
    if [[ $run = full_* ]] && [ -d "$OUT/sft_rl_s${run##*_s}" ]; then      # no_self_caused has to start from the same epoch as sft_rl
      from=$(begins_with "$OUT/sft_rl_s${run##*_s}") || from="an unknown epoch"
      [ "$from" = "$ep" ] || note "  NOTE: sft_rl_s${run##*_s} started from $from, not from $ep; ask before no_self_caused starts"
    fi
    before=$OUT/base/dev_ep0.jsonl
    if [[ $run = sft_rl_* ]]; then ep=$(begins_with "$d") || stop_here "the SFT model that $run started from is not known or has changed"; before=$SFT/full_s${run##*_s}/dev_$ep.jsonl; fi
    [[ $run = full_* ]] || [ ! -s "$before" ] || stats compare "$POOL" "$before" "$d/$best.jsonl"
    old=$OUT/summary_$run.txt; [[ $run != full_* ]] || old=$SFT/summary_$run.txt
    [ ! -s "$old" ] || grep -q 'summary_repair' "$old" || echo "NOTE: the numbers on dev above are from before the repair; the valid ones are in $SUM" >>"$old"
  done
  gpu_note; note "finished $(date '+%d %b %H:%M')"; say "ALL DONE, send back $SUM"; exit 0
fi

# --- the model the RL starts from --------------------------------------------------------------------
if [ "$FROM" = base ]; then START=$STUDENT; else
  START=$OUT/start_${FROM}_s$SEED
  # the SFT scripts that are already queued choose by task success alone; here the rule of 29 Dec applies to the SFT too
  by_rule=$("$PY" ops/lib/sft_stats.py best --within "$WITHIN" "$SFT/${FROM}_s$SEED"/dev_ep*.jsonl 2>>"$LOG") || stop_here "no results of the SFT epochs on dev in $SFT/${FROM}_s$SEED"
  [ "$(readlink "$SELECTED")" = "${by_rule#dev_}" ] || note "NOTE: the SFT script chose $(readlink "$SELECTED"), the rule of 29 Dec 2026 chooses ${by_rule#dev_}, which is used"
  SELECTED=$SFT/${FROM}_s$SEED/run/${by_rule#dev_}; [ -s "$SELECTED/adapter_config.json" ] || stop_here "missing: $SELECTED"
  say "merging the SFT model $(basename "$SELECTED") of seed $SEED"
  merge "$SELECTED/" "$START" || fail "the SFT model could not be merged"
  # the SFT must not have been repeated since the merge
  sum=$(sha256sum "$SELECTED/adapter_model.safetensors" | cut -c1-16)
  [ -f "$START/adapter_sha" ] || echo "$sum" >"$START/adapter_sha"
  [ "$(cat "$START/adapter_sha")" = "$sum" ] || stop_here "$START was made from another SFT model; move it and the runs that used it away"
  note "starting model: SFT $(basename "$SELECTED"), adapter $sum"
fi

# --- test ------------------------------------------------------------------------------------------
if [ "$MODE" = test ]; then
  T=$OUT/test; rm -rf "$T" "$OUT/test_passed"; mkdir -p "$T"; t_all=$(date +%s)
  say "1/5 memory of an attempt with ${STRESS_LEN:-32768} tokens, the longest possible length"
  rl sft_rl "$START" "$T/memory" --stress "${STRESS_LEN:-32768}" || fail "1/5 the server does not start or cannot be used"
  stats memory "$T/memory"; note "1/5 passed"
  say "2/5 three small steps after SFT with a high learning rate, stopped after the second and continued"
  small=(--steps 3 --save-every 3 --tickets-per-step 8 --learning-rate "${TEST_LR:-2e-3}" --warmup-steps 1)
  rl sft_rl "$START" "$T/sft_rl" "${small[@]}" --stop-after 2 && [ ! -e "$T/sft_rl/done" ] || fail "2/5 the training failed"
  rl sft_rl "$START" "$T/sft_rl" "${small[@]}" && [ -e "$T/sft_rl/done" ] || fail "2/5 the restart failed"
  stats steps "$T/sft_rl"; stats served "$T/sft_rl"
  note "2/5 passed (after step 1 the numbers say nothing about learning, the rate is 100 times the real one)"
  say "3/5 one full step without SFT"
  rl rl_only "$STUDENT" "$T/rl_only" --steps 1 || fail "3/5 the training failed"
  stats steps "$T/rl_only"; note "3/5 passed"
  say "4/5 serving the trained model"
  serve_start && adapter load rl-test "$T/sft_rl/steps/0003/adapter" || stop_here "4/5 vLLM cannot serve the trained model"
  note "4/5 passed"
  say "5/5 48 dev tasks"
  t0=$(date +%s); dev_run rl-test rl-test "$T/dev_ep3.jsonl" --stratify --n-tasks 48 || fail "5/5 the run on dev failed"
  t1=$(date +%s); stop_all
  dev_stats "$T/dev_ep3.jsonl"; note "5/5 passed"
  stats estimate "$T/sft_rl" "$T/rl_only" --dev-seconds "$((t1 - t0))" --dev-runs 48 --pool "$POOL"
  note "messages about the server: $(grep -c 'server is restarted for every step' "$LOG") times without sleeping, $(grep -c 'are repeated after a failure' "$LOG") failures"
  echo "$COMMIT" >"$OUT/test_passed"
  note "TEST PASSED $(date '+%d %b %H:%M'), $((($(date +%s) - t_all) / 60)) minutes on the GPU"; say "TEST PASSED, send back $SUM"; exit 0
fi

# --- speed -----------------------------------------------------------------------------------------
if [ "$MODE" = speed ]; then
  T=$OUT/speed; rm -rf "$T" "$OUT/concurrency"; runs=()
  for n in ${SPEEDS:-48 72 96 128}; do
    say "one RL step with $n attempts at a time"
    CONCURRENCY=$n; rl sft_rl "$START" "$T/at_$n" --steps 1 || { [ ${#runs[@]} -gt 0 ] || fail "the step failed"; note "$n attempts at a time failed, not used"; continue; }
    runs+=("$T/at_$n")
  done
  out=$("$TAU2PY" ops/lib/rl_stats.py speed "${runs[@]}" 2>>"$LOG") || fail "the times are not usable"
  note "$(sed '$d' <<<"$out")"
  for n in "${runs[@]}"; do note "  ${n##*_}: $(grep -o 'Running: [0-9]* reqs.*KV cache usage: [0-9.]*%' "$n/vllm.log" | sort -t: -k4 -n | tail -1)"; done
  tail -1 <<<"$out" >"$OUT/concurrency"; note "used from now on: $(cat "$OUT/concurrency") attempts at a time"
  gpu_note; note "finished $(date '+%d %b %H:%M')"; say "ALL DONE, send back $SUM"; exit 0
fi

# --- train -----------------------------------------------------------------------------------------
[ -z "${STEPS:-}" ] || [ -n "${LOOP_FLAGS:-}" ] || [ $((STEPS % $("$TAU2PY" -c 'from training_pipeline.rl_core import load; print(load("rl_only")[0]["save_every"])'))) = 0 ] || stop_here "STEPS=$STEPS: the last step has to be a saved one"
R=$OUT/$NAME; mkdir -p "$R"; echo "$COMMIT" >>"$R/commits.txt"
if [ ! -f "$R/run/done" ]; then
  say "training: $CONDITION, seed $SEED (progress: tail -f $LOG)"
  rl "$CONDITION" "$START" "$R/run" ${STEPS:+--steps "$STEPS"} || fail "the training stopped; the same command continues"
fi
stats steps "$R/run"
every=$("$TAU2PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["settings"]["save_every"])' "$R/run/run.json") || stop_here "missing: $R/run/run.json"
for a in "$R"/run/steps/*/adapter; do
  n=$((10#$(basename "$(dirname "$a")"))); [ $((n % every)) = 0 ] || continue
  [ -f "$R/dev_ep$n.jsonl.done" ] && continue
  say "the model after step $n on all dev tasks"
  [ -n "$VLLM_PID" ] || serve_start || stop_here "vLLM cannot serve $START"
  adapter load "$NAME-step$n" "$a" || stop_here "vLLM cannot load the adapter of step $n"
  dev_run "$NAME-step$n" "$NAME-step$n" "$R/dev_ep$n.jsonl" ${DEV_FLAGS:-} || fail "the dev run of step $n failed; the same command repeats it"
  mend "$NAME-step$n" "$NAME-step$n" "$R/dev_ep$n.jsonl" || fail "attempts of step $n were lost for good; the same command repeats the dev run"
  touch "$R/dev_ep$n.jsonl.done"; adapter unload "$NAME-step$n" || stop_all      # a new server for the next one
done
stop_all
note "ep = after this many steps"; dev_stats "$R"/dev_ep*.jsonl
best=$("$PY" ops/lib/sft_stats.py best --within "$WITHIN" "$R"/dev_ep*.jsonl) || stop_here "no step could be chosen"
ln -sfn "steps/$(printf %04d "${best#dev_ep}")/adapter" "$R/run/selected"
[ "$FROM" = base ] && before=$OUT/base/dev_ep0.jsonl || before=$SFT/${FROM}_s$SEED/dev_$(basename "$SELECTED").jsonl
if [ -s "$before" ]; then stats compare "$POOL" "$before" "$R/$best.jsonl"; else note "no comparison with the starting model, missing: $before"; fi
[ "$WITHIN" = 0 ] && rule="the highest task success on dev" || rule="the highest reward among the steps at most 1 point below the best task success on dev"
note "chosen: step ${best#dev_ep}, $rule; adapter: $R/run/selected (on top of $START)"
gpu_note
note "finished $(date '+%d %b %H:%M')"; say "ALL DONE, send back $SUM"

#!/usr/bin/env bash
# =============================================================================
# ops/sft_run.sh — SFT of the primary student on the H100: environment, short GPU test, real training, evaluation on dev
#
#   bash ops/sft_run.sh all      EVERYTHING in this order: prep, test, wait until ops/fill_gaps.sh has finished the training data, train.
#                                It stops with a reason if something is alarming; to go on anyway: touch $OUT/go_on, same command
#   bash ops/sft_run.sh prep     only the installation, also while the GPU is busy: installs the SFT environment and tests it on the CPU with the
#                                real tokenizer; checks the data of the trial. Uses no GPU and changes nothing of other runs
#   bash ops/sft_run.sh test     the GPU test: memory of the longest possible example, the fastest setting with the same result, one short epoch with a forced stop and restart,
#                                merge, vLLM, the prompt compared token by token, some dev tasks; estimate for the real run
#   SEED=42 bash ops/sft_run.sh train
#                                the real training, then every epoch on the dev tasks. Refused until the test has passed with
#                                this commit
# Start all, test and train in tmux. They wait for the GPU: for the end of ops/night_run.sh, for the lock $B/gpu.lock, and until no other
# program uses the card. The same command continues after a stop.
#   cat /data/msc/sft/status.txt           what it does right now
#   cat /data/msc/sft/summary_all.txt      send this back (single parts: summary_test.txt, summary_<variant>_s<seed>.txt)
# Env: SFT_DATA (folder with <variant>_train.jsonl; train: $B/fill/final/sft, test: $B/night/sft_full/sft), VARIANT (full | outcome_only),
#   SEED (42), EPOCHS (3), POOL (dev tasks; train: $B/fill/pool_0, test: $B/night/pool_full), OUT ($B/sft), PORT
# The checkpoint is chosen on dev, never on test.
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")/.."
MODE=${1:-}
case "$MODE" in all|prep|test|train) ;; *) sed -n '3,25p' "$0"; exit 2 ;; esac
export B=${B:-/data/msc}
OUT=${OUT:-$B/sft} NIGHT=${NIGHT:-$B/night} FILL=${FILL:-$B/fill}
VARIANT=${VARIANT:-full} SEED=${SEED:-42} EPOCHS=${EPOCHS:-3} POLL=${POLL:-30} CONCURRENCY=${CONCURRENCY:-48}
VENV=$OUT/venv PY=${SFT_PY:-$OUT/venv/bin/python}
TAU2PY=${TAU2PY:-$B/pool2_boosted/venv-tau2/bin/python} VLLM_BIN=${VLLM_BIN:-$B/wp0_smoke/venv-vllm/bin/vllm}
export PYTHONPATH=$PWD LOGURU_LEVEL=ERROR PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export XDG_CACHE_HOME=$OUT/cache PIP_CACHE_DIR=$OUT/cache/pip HF_DATASETS_CACHE=$OUT/cache/datasets TMPDIR=$OUT/tmp
export no_proxy="localhost,127.0.0.1${no_proxy:+,$no_proxy}"; export NO_PROXY=$no_proxy
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
NAME=$MODE; [ "$MODE" = train ] && NAME=${VARIANT}_s$SEED
SUM=$OUT/summary_$NAME.txt LOG=$OUT/$NAME.log
exec 9>"$OUT/.lock_$MODE"
flock -n 9 || { echo "already active, see $OUT/status.txt"; exit 1; }
status() { echo "$(date '+%d %b %H:%M') $NAME: $*" >"$OUT/status.txt"; }
say() { echo "== $(date '+%d %b %H:%M') $*" | tee -a "$LOG"; status "$*"; }
note() { echo "$*" | tee -a "$SUM"; }
stop_here() { say "STOPPED: $*"; note "STOPPED: $* (details: $LOG)"; exit 1; }
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "this clone holds uncommitted changes, so its version could not be named"; exit 1; }
COMMIT=$(git rev-parse HEAD)
alarm() {     # something ran but looks wrong: only Marius decides whether to go on
  if [ -e "$OUT/go_on" ]; then rm -f "$OUT/go_on"; note "ignored because of $OUT/go_on: $*"; return 0; fi
  stop_here "ALARM: $*. To go on anyway: touch $OUT/go_on and start the same command again"
}
{ echo "SFT $NAME, commit $COMMIT"; echo "started or continued $(date '+%d %b %H:%M')"; } >"$SUM"
# --- all: the other modes one after the other ---------------------------------------------------------
if [ "$MODE" = all ]; then
  RUN_NAME=${VARIANT}_s$SEED
  collect() { local m; for m in prep test "$RUN_NAME"; do [ ! -f "$OUT/summary_$m.txt" ] || { echo; cat "$OUT/summary_$m.txt"; }; done >"$OUT/parts.txt"; }
  part() {    # part MODE: waits if the same part is still active from an earlier command
    until flock -n "$OUT/.lock_$1" true; do status "waiting: another $1 is still active"; sleep "$POLL"; done
    say "part: $1"; bash ops/sft_run.sh "$1" 9>&- || { collect; cat "$OUT/parts.txt" >>"$SUM"; stop_here "$1 did not finish: $(grep -h "^STOPPED" "$OUT/parts.txt" | tail -1)"; }
  }
  if [ "$(cat "$OUT/test_passed" 2>/dev/null)" != "$COMMIT" ]; then rm -f "$OUT/summary_test.txt"; part prep; part test; fi
  if [ -s "$OUT/test_alarm" ]; then alarm "GPU test: $(cat "$OUT/test_alarm")"; rm -f "$OUT/test_alarm"; fi
  if [ ! -d "$OUT/$RUN_NAME/data" ]; then
    # final/summary.txt is written last, after all checks of the data; older than the data = from an earlier start
    F=$FILL/final
    until [ "$F/summary.txt" -nt "$F/sft/manifest.json" ] && [ -s "$F/sft/manifest.json" ] && flock -n "$FILL/.lock" true; do
      if ! flock -n "$FILL/.lock" true 2>/dev/null; then status "GPU test passed; waiting for the training data: $(cat "$FILL/status.txt" 2>/dev/null)"
      else status "GPU test passed; WAITING, but ops/fill_gaps.sh is not active and its data are not complete: $(tail -1 "$FILL/status.txt" 2>/dev/null). Start it again, this script then goes on by itself"; fi
      sleep "$POLL"
    done
    say "checking the training data"
    why=$("$PY" ops/lib/sft_stats.py data "$F/sft" "$VARIANT" 2>>"$LOG") || stop_here "the check of the training data failed: $(tail -1 "$LOG")"
    [ -z "$why" ] || alarm "training data: $why"
  fi
  part train; collect; cat "$OUT/parts.txt" >>"$SUM"
  say "EVERYTHING DONE, send back $SUM"; exit 0
fi
snapshot() {
  local c d
  for c in "${HF_HOME:-}" /data/slm/cache/hf "$B/cache/hf"; do
    for d in "$c"/hub/models--Qwen--Qwen3-4B/snapshots/*/; do [ -r "$d/config.json" ] && { echo "$d"; return; }; done; done
}
STUDENT=${STUDENT:-$(snapshot)}
[ -r "$STUDENT/config.json" ] || stop_here "Qwen3-4B was not found in the model caches"
export HF_HOME=$OUT/cache/hf       # the one of the shell there cannot be written to
unset HF_HUB_CACHE HUGGINGFACE_HUB_CACHE TRANSFORMERS_CACHE AGENT_SETUP
for f in "$TAU2PY" "$VLLM_BIN"; do [ -x "$f" ] || stop_here "missing: $f"; done
free=$(($(df --output=avail "$OUT" | tail -1) / 1048576)); [ "$free" -ge 50 ] || stop_here "only $free GB free in $OUT, 50 needed"

# --- prep: CPU only --------------------------------------------------------------------------------
if [ "$MODE" = prep ]; then
  export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2
  if [ ! -f "$VENV/ok" ] || ! cmp -s requirements/sft.lock.txt "$VENV/ok"; then
    say "installing the SFT environment (about 6 GB)"
    rm -rf "$VENV"      # an interrupted installation can leave broken packages
    { python3.12 -m venv "$VENV" && nice "$VENV/bin/pip" install -q --no-deps -r requirements/sft.lock.txt; } >>"$LOG" 2>&1 || { tail -5 "$LOG"; stop_here "the installation failed"; }
    cp requirements/sft.lock.txt "$VENV/ok"
  fi
  say "testing the training on the CPU with a tiny model (a few minutes)"
  SFT_TEST_TOKENIZER=$STUDENT nice "$PY" -m pytest -q -p no:cacheprovider tests/test_train_traj.py >>"$LOG" 2>&1 || { tail -30 "$LOG"; stop_here "the CPU tests failed"; }
  note "CPU tests passed: $(tail -1 "$LOG")"
  D=${SFT_DATA:-$NIGHT/trial/sft}
  say "checking the data in $D"
  nice "$PY" training_pipeline/check_sft_data.py --data "$D" --model "$STUDENT" --out "$OUT/prep_check.json" >>"$LOG" 2>&1 || { tail -5 "$LOG"; stop_here "the data check failed"; }
  "$PY" - "$OUT/prep_check.json" <<'PY' | tee -a "$SUM"
import json, sys
for n, r in json.load(open(sys.argv[1])).items():
    print(f"{n}: {r['traces']} examples, median {r['length_median']}, longest {r['length_max']} tokens, {r['trained_tokens'] / max(1, r['tokens']):.0%} trained")
PY
  note "prep finished $(date '+%d %b %H:%M')"; say "PREP DONE, send back $SUM"; exit 0
fi

# --- test and train: checks before the GPU is taken --------------------------------------------------
[ -n "${SFT_PY:-}" ] || cmp -s requirements/sft.lock.txt "$VENV/ok" || stop_here "first: bash ops/sft_run.sh prep"
if [ "$MODE" = train ]; then
  DATA=${SFT_DATA:-$FILL/final/sft} POOL=${POOL:-$FILL/pool_0}
  [ "$(cat "$OUT/test_passed" 2>/dev/null)" = "$COMMIT" ] || stop_here "the GPU test has not passed with commit $COMMIT: bash ops/sft_run.sh test"
  if [ -s "$OUT/test_alarm" ]; then alarm "GPU test: $(cat "$OUT/test_alarm")"; rm -f "$OUT/test_alarm"; fi
else
  DATA=${SFT_DATA:-$NIGHT/sft_full/sft} POOL=${POOL:-$NIGHT/pool_full} VARIANT=full SEED=42
fi
SETUP=$PWD/config/agent_setup.json
exec 8>"$B/gpu.lock"
# the lock first: whoever waits with it in hand is next, before ops/fill_gaps.sh
until flock -n 8; do status "waiting for the lock $B/gpu.lock"; sleep "$POLL"; done
until [ ! -e "$NIGHT/.lock" ] || flock -n "$NIGHT/.lock" true 2>/dev/null; do status "waiting for the end of the night run"; sleep "$POLL"; done
# the test is started before the data exist: if the night run stops too early, wait until it has been continued
while [ "$MODE" = test ] && [ ! -s "$DATA/manifest.json" ]; do status "WAITING, but the night run is not active and its training data are not complete: start it again, this script then goes on by itself"; sleep "$POLL"; done
until [ ! -e "$NIGHT/.lock" ] || flock -n "$NIGHT/.lock" true 2>/dev/null; do status "waiting for the end of the night run"; sleep "$POLL"; done
gpu_free() { local used; command -v nvidia-smi >/dev/null || return 0; while used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1); [ "${used:-0}" -ge 2000 ]; do status "WAITING for the GPU, another program uses $used MiB"; sleep "$POLL"; done; }
for f in "$DATA/${VARIANT}_train.jsonl" "$DATA/${VARIANT}_val.jsonl" "$DATA/manifest.json" "$POOL/split_tasks.json" "$POOL/db.json"; do [ -s "$f" ] || stop_here "missing: $f"; done
export DB_BAHN_DATA=$POOL
FLAGS=$("$TAU2PY" ops/lib/setup_flags.py "$SETUP" 2>>"$LOG") || stop_here "the frozen setup cannot be used: $(tail -1 "$LOG")"
read -ra FLAGS <<<"$FLAGS"
HW_PYTHON="$TAU2PY" HW_PROFILE=h100 source ops/lib/hw_profile.sh || exit 1
export HW_PROFILE=h100 CUDA_HOME=${CUDA_HOME:-/usr/local/cuda} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PATH="$(dirname "$VLLM_BIN"):$CUDA_HOME/bin:$PATH"
for p in ${PORT:-8000 8017 8034 8051}; do (exec 3<>"/dev/tcp/127.0.0.1/$p") 2>/dev/null || { PORT=$p; break; }; done
note "data: $DATA ($(wc -l <"$DATA/${VARIANT}_train.jsonl") examples), dev tasks: $POOL"

VLLM_PID=""
stop_vllm() {
  [ -n "$VLLM_PID" ] || return 0
  kill -TERM -- "-$VLLM_PID" 2>/dev/null
  for _ in $(seq 30); do kill -0 "$VLLM_PID" 2>/dev/null || break; sleep 2; done
  kill -KILL -- "-$VLLM_PID" 2>/dev/null; VLLM_PID=""
}
trap stop_vllm EXIT
trap 'exit 143' TERM HUP INT
# the hyperparameters, the same for the test and for every condition; LoRA and learning rate: config/pipeline_config.yaml
KEEP=0        # layers that are not computed twice; changes the speed, not the result. The test measures the best value
train() {     # train FOLDER [flags]
  local dir=$1; shift; gpu_free
  "$PY" training_pipeline/train_traj.py --data "$DATA/${VARIANT}_train.jsonl" --model "$STUDENT" --out "$dir" --seed "$SEED" \
    --micro-batch 1 --grad-accum 16 --neftune 5 --hw-profile h100 --no-mlflow --keep-layers "$KEEP" "$@" >>"$LOG" 2>&1 8>&- 9>&-
}
serve() {     # serve FOLDER: the same server flags as ops/generate_sft.sh
  gpu_free
  VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_FLASHINFER_SAMPLER="$HW_VLLM_USE_FLASHINFER_SAMPLER" setsid "$VLLM_BIN" serve "$1" --dtype bfloat16 \
    --served-model-name "$1" --max-model-len 32768 --gpu-memory-utilization 0.85 --max-num-seqs "$CONCURRENCY" --host 127.0.0.1 --port "$PORT" \
    >>"$OUT/vllm_$NAME.log" 2>&1 </dev/null 8>&- 9>&- &
  VLLM_PID=$!
  for _ in $(seq 180); do
    curl -sf -m 10 "localhost:$PORT/health" >/dev/null 2>&1 && return 0
    kill -0 "$VLLM_PID" 2>/dev/null || break; sleep "${SERVE_POLL:-5}"
  done
  tail -5 "$OUT/vllm_$NAME.log"; return 1
}
merge() { [ -f "$2/merged_ok" ] || { gpu_free; rm -rf "$2"; "$PY" serving/merge_adapter.py --adapter-path "$1" --output-path "$2" --hw-profile h100 >>"$LOG" 2>&1 && touch "$2/merged_ok"; }; }
dev_run() {   # dev_run MODEL NAME OUTPUT [flags]: one attempt per dev task, as every model is measured (ops/generate_sft.sh, raw)
  rm -f "$3"
  "$TAU2PY" sdg_pipeline/db_bahn/rollout.py --config config/pipeline_config.yaml --model "$1" --teacher-name "$2" --native-tools --tool-parser client \
    --api-base "http://localhost:$PORT/v1" --k 1 --max-regen 0 --max-turns 20 "${FLAGS[@]}" --max-tokens-per-turn 3072 --concurrency "$CONCURRENCY" \
    --rollout-timeout-s 1800 --request-timeout-s 1800 --split dev --output "$3" "${@:4}" >>"$LOG" 2>&1 || return 1
  ! grep -q '"finish_reason": "\(teacher_\)\?error:[^"]*\(Connect\|Timeout\|HTTP 5\|Disconnected\)' "$3"
}
stats() { "$PY" ops/lib/sft_stats.py "$@" 2>>"$LOG" | tee -a "$SUM" || { tail -5 "$LOG"; stop_here "the numbers of $2 are not usable"; }; }

# --- test ------------------------------------------------------------------------------------------
if [ "$MODE" = test ]; then
  T=$OUT/test; rm -rf "$T" "$OUT/test_passed" "$OUT/test_alarm"; mkdir -p "$T"
  say "1/6 memory with examples of 32,768 tokens, the longest possible length"
  long=(--stress-len "${STRESS_LEN:-32768}" --max-steps 2)
  train "$T/memory0" "${long[@]}" || { tail -5 "$LOG"; stop_here "1/6 the longest possible example does not fit or the training fails"; }
  note "1/6 passed: ${STRESS_LEN:-32768} tokens, every layer recomputed"; stats step "$T/memory0"
  best=0
  KEEP=4; train "$T/memory4" "${long[@]}" --grad-accum 4 && best=$("$PY" ops/lib/sft_stats.py layers "$T/memory0" "$T/memory4" 2>>"$LOG") || best=0
  while [ "$best" -gt 0 ]; do      # the calculated value must prove itself
    say "1/6 the same length with $best kept layers"
    KEEP=$best; train "$T/memory_$best" "${long[@]}" && break
    note "  $best kept layers do not fit"; best=$((best > 2 ? best - 2 : 0))
  done
  [ "$best" = 0 ] || { note "  $best layers can keep their activations, more for shorter examples:"; stats step "$T/memory_$best"; }
  say "2/6 speed: the same 96 examples without and with kept layers"
  KEEP=0; same=(--max-samples 96 --epochs 1); train "$T/speed_0" "${same[@]}" || { tail -5 "$LOG"; stop_here "2/6 the training failed"; }
  if [ "$best" -gt 0 ]; then
    KEEP=$best; { train "$T/speed_$best" "${same[@]}" && "$PY" ops/lib/sft_stats.py faster "$T/speed_0" "$T/speed_$best" 2>&1 | tee -a "$SUM"; } || KEEP=0
  fi
  chosen=$KEEP; KEEP=0
  equal=(--stress-len "${BATCH_LEN:-12288}" --max-steps 3)
  train "$T/one" "${equal[@]}" && train "$T/two" "${equal[@]}" --micro-batch 2 --grad-accum 8 && "$PY" ops/lib/sft_stats.py batch "$T/one" "$T/two" 2>>"$LOG" | tee -a "$SUM" \
    || note "  two examples at a time: no result (only information)"
  KEEP=$chosen; note "2/6 passed: the training uses $KEEP kept layers"
  say "3/6 one epoch with 192 random examples, stopped at step 8 and continued"
  short=(--max-samples 192 --epochs 1 --save-steps 4 --eval-steps 6 --save-epoch-adapters --val-file "$DATA/${VARIANT}_val.jsonl")
  train "$T/short" "${short[@]}" --interrupt-at 8 && [ ! -f "$T/short/done" ] || { tail -5 "$LOG"; stop_here "3/6 the training failed"; }
  train "$T/short" "${short[@]}" && [ -f "$T/short/done" ] && grep -q "continuing from $T/short" "$LOG" || { tail -5 "$LOG"; stop_here "3/6 the restart failed"; }
  note "3/6 passed: training, stop, restart, adapter saved"; stats step "$T/short"
  say "4/6 merging the adapter and serving it with vLLM"
  merge "$T/short/ep1" "$T/merged" || { tail -5 "$LOG"; stop_here "4/6 the merge failed"; }
  serve "$T/merged" || stop_here "4/6 vLLM cannot serve the merged model"
  note "4/6 passed: merged and served"
  say "5/6 comparing the prompt of the server with the one of the training"
  "$PY" training_pipeline/check_served_prompt.py --data "$DATA/${VARIANT}_train.jsonl" --model "$T/merged" --api "http://localhost:$PORT" 2>>"$LOG" | tee -a "$SUM" \
    || { tail -5 "$LOG"; stop_here "5/6 the prompts differ"; }
  say "6/6 48 dev tasks with the briefly trained model"
  t0=$(date +%s); dev_run "$T/merged" sft-test "$T/dev.jsonl" --stratify --n-tasks 48 || { tail -5 "$LOG"; stop_here "6/6 the run on dev failed"; }
  t1=$(date +%s); stop_vllm
  note "6/6 passed"
  stats dev "$POOL" "$T/dev.jsonl"
  stats estimate --run "$T/speed_$KEEP" --data "$DATA" --variant "$VARIANT" --model "$STUDENT" --epochs "$EPOCHS" --dev-seconds "$((t1 - t0))" --dev-runs 48 --pool "$POOL" --hours "$T/hours"
  "$PY" ops/lib/sft_stats.py alarms "$T/short" "$T/dev.jsonl" "$T/hours" >"$OUT/test_alarm" 2>>"$LOG" || { tail -5 "$LOG"; stop_here "the numbers of the test are not usable"; }
  rm -rf "$T/merged"
  echo "$KEEP" >"$OUT/keep_layers"; echo "$COMMIT" >"$OUT/test_passed"      # before an alarm: going on does not repeat the test
  [ ! -s "$OUT/test_alarm" ] || alarm "GPU test: $(cat "$OUT/test_alarm")"; rm -f "$OUT/test_alarm"
  note "TEST PASSED $(date '+%d %b %H:%M')"; say "TEST PASSED, send back $SUM"; exit 0
fi

# --- train -----------------------------------------------------------------------------------------
R=$OUT/$NAME; mkdir -p "$R"
if [ ! -d "$R/data" ]; then      # a copy: ops/fill_gaps.sh may build the sets again with more pairs while this run is going on
  mkdir -p "$R/data.part" && cp "$DATA/${VARIANT}_train.jsonl" "$DATA/${VARIANT}_val.jsonl" "$DATA/manifest.json" "$R/data.part/" && mv "$R/data.part" "$R/data" || stop_here "the data could not be copied"
fi
DATA=$R/data
echo "$COMMIT" >>"$R/commits.txt"
note "data used: $(sha256sum "$DATA/${VARIANT}_train.jsonl" | cut -c1-16), $(wc -l <"$DATA/${VARIANT}_train.jsonl") examples"
if [ ! -f "$R/run/done" ]; then
  say "training: $VARIANT, seed $SEED, $EPOCHS epochs (progress: tail -f $LOG)"
  KEEP=$(cat "$OUT/keep_layers") || stop_here "missing: $OUT/keep_layers"
  real=(--epochs "$EPOCHS" --save-steps 50 --eval-steps 100 --save-epoch-adapters --val-file "$DATA/${VARIANT}_val.jsonl")
  lines=$(wc -l <"$LOG")
  if ! train "$R/run" "${real[@]}" && [ "$KEEP" -gt 0 ] && tail -n +"$lines" "$LOG" | grep -q OutOfMemoryError; then
    note "out of memory with $KEEP kept layers: continuing from the last saved state with none, slower but with the same result"
    KEEP=0
  fi
  [ -f "$R/run/done" ] || train "$R/run" "${real[@]}" || { tail -5 "$LOG"; stop_here "the training failed; the same command continues"; }
fi
stats step "$R/run"
for ep in $(seq "$EPOCHS"); do
  [ -f "$R/dev_ep$ep.jsonl.done" ] && continue
  say "epoch $ep on all dev tasks"
  merge "$R/run/ep$ep" "$R/merged_ep$ep" || { tail -5 "$LOG"; stop_here "merging epoch $ep failed"; }
  serve "$R/merged_ep$ep" || stop_here "vLLM cannot serve epoch $ep"
  dev_run "$R/merged_ep$ep" "$NAME-ep$ep" "$R/dev_ep$ep.jsonl" || dev_run "$R/merged_ep$ep" "$NAME-ep$ep" "$R/dev_ep$ep.jsonl" || { tail -5 "$LOG"; stop_here "the dev run of epoch $ep failed; the same command repeats it"; }
  stop_vllm; touch "$R/dev_ep$ep.jsonl.done"
  rm -rf "$R/merged_ep$ep"        # 8 GB; serving/merge_adapter.py makes it again from the adapter
done
stats dev "$POOL" "$R"/dev_ep*.jsonl
best=$("$PY" ops/lib/sft_stats.py best "$R"/dev_ep*.jsonl) && ln -sfn "${best#dev_}" "$R/run/selected" || stop_here "no epoch could be chosen"
note "chosen: ${best#dev_}, the highest task success on dev (docs/sft-training.md, section 3); adapter: $R/run/selected"
note "finished $(date '+%d %b %H:%M')"; say "ALL DONE, send back $SUM"

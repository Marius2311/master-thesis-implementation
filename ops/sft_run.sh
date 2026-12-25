#!/usr/bin/env bash
# =============================================================================
# ops/sft_run.sh — SFT of the primary student on the H100: environment, short GPU test, real training, evaluation on dev
#
#   bash ops/sft_run.sh prep     NOW, also while the GPU is busy: installs the SFT environment and tests it on the CPU with the
#                                real tokenizer; checks the data of the trial. Uses no GPU and changes nothing of other runs
#   bash ops/sft_run.sh test     the GPU test: memory of the longest possible example, one short epoch with a forced stop and restart,
#                                merge, vLLM, the prompt compared token by token, some dev tasks; estimate for the real run
#   SEED=42 bash ops/sft_run.sh train
#                                the real training, then every epoch on the dev tasks. Refused until the test has passed with
#                                this commit
# Start test and train in tmux. Both wait for the GPU: for the end of ops/night_run.sh, for the lock $B/gpu.lock, and until no other
# program uses the card. The same command continues after a stop.
#   cat /data/msc/sft/status.txt           what it does right now
#   cat /data/msc/sft/summary_test.txt     send this back (train: summary_<variant>_s<seed>.txt)
# Env: SFT_DATA (folder with <variant>_train.jsonl; train: $B/fill/final/sft, test: $B/night/sft_full/sft), VARIANT (full | outcome_only),
#   SEED (42), EPOCHS (3), POOL (dev tasks; train: $B/fill/pool_0, test: $B/night/pool_full), OUT ($B/sft), PORT
# The checkpoint is chosen on dev, never on test.
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")/.."
MODE=${1:-}
case "$MODE" in prep|test|train) ;; *) sed -n '3,22p' "$0"; exit 2 ;; esac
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
{ echo "SFT $NAME, commit $COMMIT"; echo "started or continued $(date '+%d %b %H:%M')"; } >"$SUM"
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
else
  DATA=${SFT_DATA:-$NIGHT/sft_full/sft} POOL=${POOL:-$NIGHT/pool_full} VARIANT=full SEED=42
fi
SETUP=$PWD/config/agent_setup.json
exec 8>"$B/gpu.lock"
# the lock first: whoever waits with it in hand is next, before ops/fill_gaps.sh
until flock -n 8; do status "waiting for the lock $B/gpu.lock"; sleep "$POLL"; done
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
train() {     # train FOLDER [flags]
  local dir=$1; shift; gpu_free
  "$PY" training_pipeline/train_traj.py --data "$DATA/${VARIANT}_train.jsonl" --model "$STUDENT" --out "$dir" --seed "$SEED" \
    --micro-batch 1 --grad-accum 16 --neftune 5 --hw-profile h100 --no-mlflow "$@" >>"$LOG" 2>&1 8>&- 9>&-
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
  T=$OUT/test; rm -rf "$T" "$OUT/test_passed"; mkdir -p "$T"
  say "1/5 memory: two steps with examples of 32,768 tokens, the longest possible length"
  train "$T/memory" --stress-len "${STRESS_LEN:-32768}" --max-steps 2 || { tail -5 "$LOG"; stop_here "1/5 the longest possible example does not fit or the training fails"; }
  note "1/5 passed: ${STRESS_LEN:-32768} tokens"; stats step "$T/memory"
  say "2/5 one epoch with 192 random examples, stopped at step 8 and continued"
  short=(--max-samples 192 --epochs 1 --save-steps 4 --eval-steps 6 --save-epoch-adapters --val-file "$DATA/${VARIANT}_val.jsonl")
  train "$T/short" "${short[@]}" --interrupt-at 8 && [ ! -f "$T/short/done" ] || { tail -5 "$LOG"; stop_here "2/5 the training failed"; }
  train "$T/short" "${short[@]}" && [ -f "$T/short/done" ] && grep -q "continuing from $T/short" "$LOG" || { tail -5 "$LOG"; stop_here "2/5 the restart failed"; }
  note "2/5 passed: training, stop, restart, adapter saved"; stats step "$T/short"
  say "3/5 merging the adapter and serving it with vLLM"
  merge "$T/short/ep1" "$T/merged" || { tail -5 "$LOG"; stop_here "3/5 the merge failed"; }
  serve "$T/merged" || stop_here "3/5 vLLM cannot serve the merged model"
  note "3/5 passed: merged and served"
  say "4/5 comparing the prompt of the server with the one of the training"
  "$PY" training_pipeline/check_served_prompt.py --data "$DATA/${VARIANT}_train.jsonl" --model "$T/merged" --api "http://localhost:$PORT" 2>>"$LOG" | tee -a "$SUM" \
    || { tail -5 "$LOG"; stop_here "4/5 the prompts differ"; }
  say "5/5 48 dev tasks with the briefly trained model"
  t0=$(date +%s); dev_run "$T/merged" sft-test "$T/dev.jsonl" --stratify --n-tasks 48 || { tail -5 "$LOG"; stop_here "5/5 the run on dev failed"; }
  t1=$(date +%s); stop_vllm
  note "5/5 passed"
  stats dev "$POOL" "$T/dev.jsonl"
  stats estimate --short "$T/short" --data "$DATA" --variant "$VARIANT" --model "$STUDENT" --epochs "$EPOCHS" --dev-seconds "$((t1 - t0))" --dev-runs 48 --pool "$POOL"
  rm -rf "$T/merged"
  echo "$COMMIT" >"$OUT/test_passed"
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
  train "$R/run" --epochs "$EPOCHS" --save-steps 50 --eval-steps 100 --save-epoch-adapters --val-file "$DATA/${VARIANT}_val.jsonl" || { tail -5 "$LOG"; stop_here "the training failed; the same command continues"; }
fi
stats step "$R/run"
for ep in $(seq "$EPOCHS"); do
  [ -f "$R/dev_ep$ep.jsonl.done" ] && continue
  say "epoch $ep on all dev tasks"
  merge "$R/run/ep$ep" "$R/merged_ep$ep" || { tail -5 "$LOG"; stop_here "merging epoch $ep failed"; }
  serve "$R/merged_ep$ep" || stop_here "vLLM cannot serve epoch $ep"
  dev_run "$R/merged_ep$ep" "$NAME-ep$ep" "$R/dev_ep$ep.jsonl" || { tail -5 "$LOG"; stop_here "the dev run of epoch $ep failed; the same command repeats it"; }
  stop_vllm; touch "$R/dev_ep$ep.jsonl.done"
  rm -rf "$R/merged_ep$ep"        # 8 GB; serving/merge_adapter.py makes it again from the adapter
done
stats dev "$POOL" "$R"/dev_ep*.jsonl
note "finished $(date '+%d %b %H:%M')"; say "ALL DONE, send back $SUM"

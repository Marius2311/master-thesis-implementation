#!/usr/bin/env bash
# =============================================================================
# ops/causal_test.sh — do SFT and SFT + RL (one seed) really use their plans and checks? (docs/causal-test.md, evaluation/causal_test.py)
#   bash ops/causal_test.sh trial      8 dev tickets per family: does everything work on the card, and how long will the real run take (about 20 min)
#   FINAL=1 RUNS_SFT=... RUNS_RL=... bash ops/causal_test.sh run
#                                      the real run on the test tickets. RUNS_*: the stored attempts of the final evaluation by exactly these two models
# - starts only when the queue of the trainings (ops/rl_queue.sh) is over and nobody holds the lock $B/gpu.lock; it never waits in line
# - the SFT model is merged once, the RL adapter is loaded next to it and never merged, as in the dev runs of ops/rl_run.sh
# - reads the adapters and the stored attempts, writes only to $WORK. The merged model (8 GB) is deleted at the end
# - the jobs are written before any result and stay; the same command continues after a stop
#   cat $WORK/status.txt      what it does right now
#   cat $WORK/summary.txt     send this back
# Env: SEED (42), TOKENS (16384), POOL ($B/fill/pool_0), WORK ($B/causal_trial or $B/causal_test), CONCURRENCY (48), PROCESSES (8), PORT, LIMIT (trial: 8)
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
export B=${B:-/data/msc}
case "${1:-}" in
  trial) SPLIT=dev LIMIT=${LIMIT:-8} FOLDER=causal_trial EXTRA=() ;;
  run) SPLIT=test LIMIT=${LIMIT:-} FOLDER=causal_test EXTRA=(--final-eval)
    [ "${FINAL:-}" = 1 ] && [ -s "${RUNS_SFT:-}" ] && [ -s "${RUNS_RL:-}" ] || { echo "the real run uses the test tickets: it needs FINAL=1, RUNS_SFT and RUNS_RL"; exit 2; } ;;
  *) sed -n '3,18p' "$0"; exit 2 ;;
esac
SEED=${SEED:-42} TOKENS=${TOKENS:-16384} SFT=${SFT:-$B/sft} POOL=${POOL:-$B/fill/pool_0} RL=${RL:-$B/rl} WORK=${WORK:-$B/$FOLDER} CONCURRENCY=${CONCURRENCY:-48} PROCESSES=${PROCESSES:-8}
PY=${SFT_PY:-$SFT/venv/bin/python}
TAU2PY=${TAU2PY:-$B/pool2_boosted/venv-tau2/bin/python} VLLM_BIN=${VLLM_BIN:-$B/wp0_smoke/venv-vllm/bin/vllm}
export PYTHONPATH=$PWD LOGURU_LEVEL=ERROR PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 DB_BAHN_DATA=$POOL
export no_proxy="localhost,127.0.0.1${no_proxy:+,$no_proxy}"; export NO_PROXY=$no_proxy
mkdir -p "$WORK/tmp" || exit 1
export TMPDIR=$WORK/tmp XDG_CACHE_HOME=$WORK/cache HF_HOME=$WORK/cache/hf
unset HF_HUB_CACHE HUGGINGFACE_HUB_CACHE TRANSFORMERS_CACHE AGENT_SETUP
SUM=$WORK/summary.txt LOG=$WORK/run.log MERGED=$WORK/merged
exec 9>"$WORK/.lock"; flock -n 9 || { echo "already active, see $WORK/status.txt"; exit 1; }
say() { echo "== $(date '+%d %b %H:%M') $*" | tee -a "$LOG"; echo "$(date '+%d %b %H:%M') $*" >"$WORK/status.txt"; }
stop_here() { say "STOPPED: $*"; echo "STOPPED: $* (details: $LOG)" >>"$SUM"; exit 1; }
last() { grep -v '^ *$' "$LOG" | tail -1 | cut -c1-300; }
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "this clone holds uncommitted changes, so its version could not be named"; exit 1; }
COMMIT=$(git rev-parse HEAD)
echo "causal test, ${1}, $SPLIT tickets, commit $COMMIT, seed $SEED, $TOKENS tokens, started or continued $(date '+%d %b %H:%M')" >"$SUM"

# --- CPU: everything that can fail without the card fails here -----------------------------------------
RUN=$RL/sft_rl_s$SEED DONE=$RL/summary_sft_rl_s$SEED.txt
grep -q '^finished' "$DONE" 2>/dev/null || stop_here "sft_rl_s$SEED is not finished"
RL_ADAPTER=$(readlink -f "$RUN/run/selected") STEP=$((10#$(basename "$(dirname "$(readlink -f "$RUN/run/selected")")")))
# the epoch the RL really started from, by its own summary and by the adapter itself
EPOCH=$(grep '^starting model: SFT ep' "$DONE" | tail -1 | sed 's/^starting model: SFT \(ep[0-9]*\),.*/\1/')
ADAPTER=$SFT/full_s$SEED/run/$EPOCH
for f in "$ADAPTER/adapter_config.json" "$ADAPTER/adapter_model.safetensors" "$RL_ADAPTER/adapter_model.safetensors" "$POOL/tasks.json" "$POOL/answer_keys.json" "$POOL/split_tasks.json" "$POOL/db.json"; do
  [ -s "$f" ] || stop_here "missing: $f"; done
for f in "$PY" "$TAU2PY" "$VLLM_BIN"; do [ -x "$f" ] || stop_here "missing: $f"; done
sha() { sha256sum "$1/adapter_model.safetensors" | cut -c1-16; }
grep -q "^starting model: SFT $EPOCH, adapter $(sha "$ADAPTER")" "$DONE" || stop_here "the SFT adapter $EPOCH is not the one the RL started from"
RUNS_SFT=${RUNS_SFT:-$SFT/full_s$SEED/dev_$EPOCH.jsonl} RUNS_RL=${RUNS_RL:-$RUN/dev_ep$STEP.jsonl}
free=$(($(df --output=avail "$WORK" | tail -1) / 1048576)); [ "$free" -ge "${NEED_GB:-20}" ] || stop_here "only $free GB free in $WORK, ${NEED_GB:-20} needed"
{ echo "SFT: $EPOCH, adapter $(sha "$ADAPTER"), attempts $RUNS_SFT"; echo "SFT + RL: step $STEP, adapter $(sha "$RL_ADAPTER"), attempts $RUNS_RL"; } | tee -a "$SUM"
RANK=$("$TAU2PY" -c 'from training_pipeline.rl_core import load; print(load("rl_only")[0]["lora"]["r"])' 2>>"$LOG") || stop_here "config/rl.yaml cannot be read: $(last)"
"$TAU2PY" ops/lib/setup_flags.py config/agent_setup.json >/dev/null 2>>"$LOG" || stop_here "the frozen setup cannot be used: $(last)"
jobs_of() {     # jobs_of NAME RUNS ADAPTER: cuts and changes, once; a later start has to belong to the same attempts and the same model
  local stamp; stamp="$(sha256sum "$2" | cut -c1-16) $(sha "$3") $TOKENS ${LIMIT:-all} $(sha256sum evaluation/causal_test.py | cut -c1-16)"
  if [ -s "$WORK/jobs_$1.jsonl" ]; then
    [ "$(cat "$WORK/jobs_$1.stamp" 2>/dev/null)" = "$stamp" ] || stop_here "$WORK holds jobs of another version, model or source; move the folder away"
  else
    [ -s "$2" ] || stop_here "missing: $2"
    say "$1: cutting and changing the stored attempts (CPU)"
    "$TAU2PY" evaluation/causal_test.py prepare --pool "$POOL" --runs "$2" --split "$SPLIT" "${EXTRA[@]}" ${LIMIT:+--limit "$LIMIT"} --processes "$PROCESSES" --out "$WORK/jobs_$1.part" \
      >"$WORK/prepared_$1.txt" 2>>"$LOG" || stop_here "$1: the attempts could not be prepared: $(last)"
    echo "$stamp" >"$WORK/jobs_$1.stamp"; mv "$WORK/jobs_$1.part" "$WORK/jobs_$1.jsonl"
  fi
  { echo; echo "$1"; cat "$WORK/prepared_$1.txt"; } >>"$SUM"
}
jobs_of sft "$RUNS_SFT" "$ADAPTER"; jobs_of sft_rl "$RUNS_RL" "$RL_ADAPTER"

# --- GPU -------------------------------------------------------------------------------------------------
VLLM_PID="" ROLL=""
used() { command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 || echo 0; }
stop_vllm() {
  [ -n "$VLLM_PID" ] || return 0
  kill -TERM -- "-$VLLM_PID" 2>/dev/null
  for _ in $(seq 30); do kill -0 "$VLLM_PID" 2>/dev/null || break; sleep 2; done
  kill -KILL -- "-$VLLM_PID" 2>/dev/null; VLLM_PID=""
  for _ in $(seq 30); do [ "$(used)" -ge 2000 ] || break; sleep 2; done
}
trap '[ -z "$ROLL" ] || { kill -TERM -- "-$ROLL" 2>/dev/null; sleep 1; }; stop_vllm; rm -rf "$MERGED"' EXIT
trap 'exit 143' TERM HUP INT
pgrep -u "$(id -u)" -f 'bash ops/rl_queue.sh' >/dev/null && stop_here "the queue of the trainings is still running; start this when it is over"
exec 8>"$B/gpu.lock"; flock -n 8 || stop_here "another run holds $B/gpu.lock; start this when it is over"
[ "$(used)" -lt 2000 ] || stop_here "another program uses the card"
t0=$(date +%s)
HW_PYTHON="$TAU2PY" HW_PROFILE=h100 source ops/lib/hw_profile.sh || stop_here "no hardware profile"
export HW_PROFILE=h100 CUDA_HOME=${CUDA_HOME:-/usr/local/cuda} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PATH="$(dirname "$VLLM_BIN"):$CUDA_HOME/bin:$PATH"
for p in ${PORT:-8000 8017 8034 8051}; do (exec 3<>"/dev/tcp/127.0.0.1/$p") 2>/dev/null || { PORT=$p; break; }; done
say "merging the SFT adapter"
rm -rf "$MERGED"
"$PY" serving/merge_adapter.py --adapter-path "$ADAPTER" --output-path "$MERGED" --hw-profile h100 >>"$LOG" 2>&1 8>&- 9>&- || stop_here "the merge failed: $(last)"
say "the server starts"
VLLM_ALLOW_RUNTIME_LORA_UPDATING=True VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_FLASHINFER_SAMPLER="$HW_VLLM_USE_FLASHINFER_SAMPLER" setsid "$VLLM_BIN" serve "$MERGED" --dtype bfloat16 \
  --served-model-name "$MERGED" --max-model-len 32768 --gpu-memory-utilization 0.85 --max-num-seqs "$CONCURRENCY" --host 127.0.0.1 --port "$PORT" \
  --enable-lora --max-lora-rank "$RANK" >>"$WORK/vllm.log" 2>&1 </dev/null 8>&- 9>&- &
VLLM_PID=$!; t1=$(date +%s)
until curl -sf -m 10 "localhost:$PORT/health" >/dev/null 2>&1; do
  kill -0 "$VLLM_PID" 2>/dev/null || stop_here "vLLM cannot serve the model (see $WORK/vllm.log)"
  [ $(($(date +%s) - t1)) -lt "${SERVE_LIMIT:-900}" ] || stop_here "the server was not ready in time"
  sleep "${SERVE_POLL:-5}"
done
LORA=sft-rl-s$SEED-step$STEP
curl -sf -m 600 -H 'Content-Type: application/json' -d "{\"lora_name\": \"$LORA\", \"lora_path\": \"$RL_ADAPTER\"}" "localhost:$PORT/v1/load_lora_adapter" >>"$LOG" 2>&1 \
  || stop_here "vLLM cannot load the RL adapter (see $WORK/vllm.log)"
go() {      # go NAME MODEL
  local t2 n; t2=$(date +%s)
  say "$1 continues its $(wc -l <"$WORK/jobs_$1.jsonl") attempts (progress: tail -f $LOG)"
  setsid "$TAU2PY" evaluation/causal_test.py run --pool "$POOL" --jobs "$WORK/jobs_$1.jsonl" --out "$WORK/results_$1.jsonl" --model "$2" --api-base "http://localhost:$PORT/v1" \
    --max-tokens "$TOKENS" --concurrency "$CONCURRENCY" --processes "$PROCESSES" >>"$LOG" 2>&1 8>&- 9>&- & ROLL=$!
  wait "$ROLL" || { ROLL=""; stop_here "$1 is not complete, the same command continues: $(last)"; }
  ROLL=""; n=$(($(date +%s) - t2)); echo "$1: $((n / 60)) min $((n % 60)) s on the card in this start" >>"$SUM"
}
go sft "$MERGED"; go sft_rl "$LORA"
stop_vllm; exec 8>&-
echo "the card was used for $((($(date +%s) - t0) / 60)) min" >>"$SUM"
for m in sft sft_rl; do
  { echo; echo "######## $m"; } >>"$SUM"
  "$TAU2PY" evaluation/causal_test.py report --pool "$POOL" --results "$WORK/results_$m.jsonl" >>"$SUM" 2>>"$LOG" || stop_here "the report failed: $(last)"
done
echo "finished $(date '+%d %b %H:%M')" >>"$SUM"; say "DONE, send back $SUM"

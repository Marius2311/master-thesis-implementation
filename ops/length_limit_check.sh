#!/usr/bin/env bash
# =============================================================================
# ops/length_limit_check.sh — SFT and SFT + RL of one seed each solve all dev tickets once with 16,384 instead of 3,072 tokens per message
#                             (docs/length-limit.md). Everything else is dev_run of ops/rl_run.sh. The result under every lower limit is read off the same attempts
#   bash ops/length_limit_check.sh          start it in tmux at any time, also long before the RL model exists
# - waits until the RL run is finished (its summary says so) and takes the card in the gap right after it: it already queues for the lock
#   $B/gpu.lock while that run holds it. If the run stopped without a result, the lock is given back at once and the waiting goes on
# - holds the card for at most LIMIT per model plus about 20 min for merging and loading; the next training waits and goes on by itself
# - the RL adapter is loaded next to the SFT model and never merged, as in the dev runs of ops/rl_run.sh. Both models use the same server
# - reads the adapters and the stored dev runs; writes only to $WORK. The merged SFT model (8 GB) is deleted at the end
#   cat /data/msc/length_both2/status.txt      what it does right now
#   cat /data/msc/length_both2/summary.txt     send this back
# The same command continues after a stop. Stop: tmux kill-session -t lengthboth2
# Env: SEED (42), TOKENS (16384), POOL ($B/fill/pool_0), WORK ($B/length_both2), LIMIT (90m), CONCURRENCY (48), PORT, RETRY (120)
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
export B=${B:-/data/msc}
SEED=${SEED:-42} TOKENS=${TOKENS:-16384} SFT=${SFT:-$B/sft} POOL=${POOL:-$B/fill/pool_0} RL=${RL:-$B/rl} WORK=${WORK:-$B/length_both2} LIMIT=${LIMIT:-90m} CONCURRENCY=${CONCURRENCY:-48}
PY=${SFT_PY:-$SFT/venv/bin/python}
TAU2PY=${TAU2PY:-$B/pool2_boosted/venv-tau2/bin/python} VLLM_BIN=${VLLM_BIN:-$B/wp0_smoke/venv-vllm/bin/vllm}
export PYTHONPATH=$PWD LOGURU_LEVEL=ERROR PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export no_proxy="localhost,127.0.0.1${no_proxy:+,$no_proxy}"; export NO_PROXY=$no_proxy
mkdir -p "$WORK/tmp" || exit 1
export TMPDIR=$WORK/tmp XDG_CACHE_HOME=$WORK/cache HF_HOME=$WORK/cache/hf
unset HF_HUB_CACHE HUGGINGFACE_HUB_CACHE TRANSFORMERS_CACHE AGENT_SETUP
SUM=$WORK/summary.txt LOG=$WORK/check.log MERGED=$WORK/merged
exec 9>"$WORK/.lock"; flock -n 9 || { echo "already active, see $WORK/status.txt"; exit 1; }
say() { echo "== $(date '+%d %b %H:%M') $*" | tee -a "$LOG"; echo "$(date '+%d %b %H:%M') $*" >"$WORK/status.txt"; }
stop_here() { say "STOPPED: $*"; echo "STOPPED: $* (details: $LOG)" >>"$SUM"; exit 1; }
last() { grep -v '^ *$' "$LOG" | tail -1 | cut -c1-300; }
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "this clone holds uncommitted changes, so its version could not be named"; exit 1; }
COMMIT=$(git rev-parse HEAD)
echo "length limit, commit $COMMIT, seed $SEED, $TOKENS tokens, started or continued $(date '+%d %b %H:%M')" >"$SUM"

# --- CPU: everything that can fail without the card fails here -----------------------------------------
# the epoch that ops/rl_run.sh starts from, by the same rule
BEST=$("$TAU2PY" ops/lib/sft_stats.py best --within 0.01 "$SFT/full_s$SEED"/dev_ep*.jsonl 2>>"$LOG") || stop_here "no results of the SFT epochs on dev"
EPOCH=${BEST#dev_} ADAPTER=$(readlink -f "$SFT/full_s$SEED/run/${BEST#dev_}"); STORED=$SFT/full_s$SEED/dev_$EPOCH.jsonl
for f in "$ADAPTER/adapter_config.json" "$ADAPTER/adapter_model.safetensors" "$STORED" "$STORED.done" "$POOL/tasks.json" "$POOL/answer_keys.json" "$POOL/split_tasks.json" "$POOL/db.json"; do [ -e "$f" ] || stop_here "missing: $f"; done
for f in "$PY" "$TAU2PY" "$VLLM_BIN"; do [ -x "$f" ] || stop_here "missing: $f"; done
room() { local free=$(($(df --output=avail "$WORK" | tail -1) / 1048576)); [ "$free" -ge "${NEED_GB:-40}" ] || stop_here "only $free GB free in $WORK, ${NEED_GB:-40} needed (8 for this check, the rest is the reserve of the trainings)"; }
room
export DB_BAHN_DATA=$POOL
FLAGS=$("$TAU2PY" ops/lib/setup_flags.py config/agent_setup.json 2>>"$LOG") || stop_here "the frozen setup cannot be used: $(last)"
read -ra FLAGS <<<"$FLAGS"
WANT=$("$TAU2PY" -c 'import json, sys; print(len(json.load(open(sys.argv[1]))["dev"]))' "$POOL/split_tasks.json") || stop_here "the dev tickets cannot be read"
sha() { sha256sum "$1/adapter_model.safetensors" | cut -c1-16; }
echo "SFT seed $SEED: $EPOCH, adapter $(sha "$ADAPTER"); vLLM $("$VLLM_BIN" --version 2>/dev/null | tail -1)" | tee -a "$SUM"
RANK=$("$TAU2PY" -c 'from training_pipeline.rl_core import load; print(load("rl_only")[0]["lora"]["r"])' 2>>"$LOG") || stop_here "config/rl.yaml cannot be read: $(last)"
say "a few reference solutions go through the same path"
rm -f "$WORK/oracle.jsonl"
"$TAU2PY" evaluation/length_limit.py run -- --split dev --stratify --n-tasks 12 --k 1 --max-regen 0 --max-turns 20 "${FLAGS[@]}" --rollout-timeout-s 1800 --dry-run --output "$WORK/oracle.jsonl" >>"$LOG" 2>&1 \
  && [ "$(grep -c '"finish_reason": "final_answer"' "$WORK/oracle.jsonl")" -ge 12 ] || stop_here "the dry run failed: $(last)"

# --- GPU -------------------------------------------------------------------------------------------------
VLLM_PID="" ROLL=""
used() { command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 || echo 0; }
stop_vllm() {
  [ -n "$VLLM_PID" ] || return 0
  kill -TERM -- "-$VLLM_PID" 2>/dev/null
  for _ in $(seq 30); do kill -0 "$VLLM_PID" 2>/dev/null || break; sleep 2; done
  kill -KILL -- "-$VLLM_PID" 2>/dev/null; VLLM_PID=""
  for _ in $(seq 30); do [ "$(used)" -ge 2000 ] || break; sleep 2; done      # the lock is given back with an empty card
}
trap '[ -z "$ROLL" ] || kill "$ROLL" 2>/dev/null; stop_vllm; rm -rf "$MERGED"' EXIT
trap 'exit 143' TERM HUP INT
RUN=$RL/sft_rl_s$SEED DONE=$RL/summary_sft_rl_s$SEED.txt
rl_finished() { grep -q '^finished' "$DONE" 2>/dev/null && [ -e "$RUN/run/selected/adapter_config.json" ]; }
have() { cat "$1" 2>/dev/null | wc -l; }
bad='"finish_reason": "\(teacher_\)\?error:[^"]*\(Connect\|Timeout\|HTTP 5\|[Dd]isconnected\|ProtocolError\|ReadError\|WriteError\)'
solve() {     # solve NAME MODEL ADAPTER: all dev tickets once; an attempt that the server broke off is made again
  local runs=$WORK/runs_$1.jsonl stamp="$COMMIT $TOKENS $(sha "$3")" rc
  [ ! -f "$runs.done" ] || [ "$(cat "$runs.version")" != "$stamp" ] || return 0
  [ ! -s "$runs" ] || [ "$(cat "$runs.version" 2>/dev/null)" = "$stamp" ] || stop_here "$runs belongs to another version; move it away"
  echo "$stamp" >"$runs.version"
  # evaluation/length_limit.py repeats a request whose connection broke; an attempt that was lost all the same is made again, up to twice
  for try in 1 2 3; do
    if [ -s "$runs" ]; then grep -v "$bad" "$runs" >"$runs.part"; mv "$runs.part" "$runs"; fi
    say "$1 solves the $WANT dev tickets with $TOKENS tokens per message, at most $LIMIT ($(have "$runs") done before)"
    timeout -k 30 "$LIMIT" "$TAU2PY" evaluation/length_limit.py run -- --config config/pipeline_config.yaml --model "$2" --teacher-name "$1-s$SEED-$TOKENS" --native-tools \
      --tool-parser client --api-base "http://localhost:$PORT/v1" --k 1 --max-regen 0 --max-turns 20 "${FLAGS[@]}" --max-tokens-per-turn "$TOKENS" --concurrency "$CONCURRENCY" \
      --rollout-timeout-s 1800 --request-timeout-s 1800 --split dev --output "$runs" >>"$LOG" 2>&1 8>&- 9>&- & ROLL=$!
    wait "$ROLL"; rc=$?; ROLL=""
    [ "$rc" = 0 ] && grep -q "$bad" "$runs" || break
    echo "$1: $(grep -c "$bad" "$runs") attempts were lost through the server in round $try" >>"$SUM"
  done
  [ "$rc" = 0 ] && [ "$(have "$runs")" = "$WANT" ] && ! grep -q "$bad" "$runs" && touch "$runs.done" \
    || echo "$1 NOT COMPLETE: code $rc, $(have "$runs") of $WANT tickets, $(grep -c "$bad" "$runs" 2>/dev/null) lost through the server; the same command continues" >>"$SUM"
}
if [ ! -f "$WORK/runs_sft.jsonl.done" ] || [ ! -f "$WORK/runs_sft_rl.jsonl.done" ]; then
  while :; do
    # commits.txt is written when the RL run already holds the lock; queueing earlier would take a gap before it
    say "waiting for the RL run sft_rl_s$SEED to start"
    until rl_finished || [ -s "$RUN/commits.txt" ]; do sleep "${LOOK:-20}"; done
    say "waiting for the end of the training that holds $B/gpu.lock, then this check is next"
    exec 8>"$B/gpu.lock"
    flock 8 9>&-        # not a loop: whoever waits like this is next, before the trainings, which only look now and then
    ! rl_finished || break
    exec 8>&-; say "the RL run is not finished yet: the card is given back"; sleep "${RETRY:-120}"
  done
  room
  for i in $(seq 60); do [ "$(used)" -ge 2000 ] || break; [ "$i" -lt 60 ] || stop_here "another program uses the card without the lock"; sleep "${GPU_POLL:-10}"; done
  t0=$(date +%s)
  HW_PYTHON="$TAU2PY" HW_PROFILE=h100 source ops/lib/hw_profile.sh || stop_here "no hardware profile"
  export HW_PROFILE=h100 CUDA_HOME=${CUDA_HOME:-/usr/local/cuda} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  export PATH="$(dirname "$VLLM_BIN"):$CUDA_HOME/bin:$PATH"
  for p in ${PORT:-8000 8017 8034 8051}; do (exec 3<>"/dev/tcp/127.0.0.1/$p") 2>/dev/null || { PORT=$p; break; }; done
  RL_ADAPTER=$(readlink -f "$RUN/run/selected"); STEP=$((10#$(basename "$(dirname "$RL_ADAPTER")")))
  grep -q "^starting model: SFT $EPOCH, adapter $(sha "$ADAPTER")" "$DONE" || stop_here "the RL run started from another SFT model than $EPOCH ($(grep '^starting model' "$DONE"))"
  echo "$STEP" >"$WORK/step"
  say "merging the SFT adapter"
  rm -rf "$MERGED"
  timeout -k 30 15m "$PY" serving/merge_adapter.py --adapter-path "$ADAPTER" --output-path "$MERGED" --hw-profile h100 >>"$LOG" 2>&1 8>&- 9>&- || stop_here "the merge failed: $(last)"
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
  solve sft "$MERGED" "$ADAPTER"
  curl -sf -m 600 -H 'Content-Type: application/json' -d "{\"lora_name\": \"sft-rl-step$STEP\", \"lora_path\": \"$RL_ADAPTER\"}" "localhost:$PORT/v1/load_lora_adapter" >>"$LOG" 2>&1 || stop_here "vLLM cannot load the RL adapter (see $WORK/vllm.log)"
  solve sft_rl "sft-rl-step$STEP" "$RL_ADAPTER"
  stop_vllm; exec 8>&-
  say "the card is free again after $((($(date +%s) - t0) / 60)) min"
  echo "the card was used for $((($(date +%s) - t0) / 60)) min" >>"$SUM"
  [ "$(have "$WORK/runs_sft.jsonl")" -gt 0 ] && [ "$(have "$WORK/runs_sft_rl.jsonl")" -gt 0 ] || stop_here "one of the models finished no ticket: $(last)"
fi
STEP=$(cat "$WORK/step"); echo "SFT + RL seed $SEED: step $STEP, adapter loaded next to the SFT model" >>"$SUM"
"$TAU2PY" evaluation/length_limit.py report --pool "$POOL" --runs "$WORK/runs_sft.jsonl" --stored "$STORED" --rl "$WORK/runs_sft_rl.jsonl" --rl-stored "$RUN/dev_ep$STEP.jsonl" >>"$SUM" 2>>"$LOG" || stop_here "the report failed: $(last)"
echo "finished $(date '+%d %b %H:%M')" >>"$SUM"; say "DONE, send back $SUM"

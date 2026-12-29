#!/usr/bin/env bash
# =============================================================================
# ops/new_templates_check.sh — the untrained 27B solves 100 other tickets of the 10 new templates (docs/new-templates.md, section 7), to find
#                              unclear wording and wrong answer keys before the test group `test_new` is frozen
#   bash ops/new_templates_check.sh          start it in tmux, also while a training is running
# - builds the tickets on the CPU, then waits for the lock $B/gpu.lock that every training holds from its start to its end. It takes the card when a
#   training ends, before the next one starts; the next one waits and goes on by itself. A running training is never touched
# - gives the card back after at most LIMIT for the tickets plus SERVE_LIMIT for loading the model; what is done by then is reported
# - touches no file of the trainings; everything is in $WORK
#   cat /data/msc/new_templates/status.txt      what it does right now
#   cat /data/msc/new_templates/summary.txt     send this back
# The same command continues after a stop. Stop: tmux kill-session -t newcheck
# Env: DB (folder with the db.json of the frozen pool), WORK ($B/new_templates), LIMIT (60m), SERVE_LIMIT (seconds, 1200), CONCURRENCY (48), PORT
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
export B=${B:-/data/msc}
DB=${DB:-$B/fill/pool_0} WORK=${WORK:-$B/new_templates} LIMIT=${LIMIT:-60m} SERVE_LIMIT=${SERVE_LIMIT:-1200} CONCURRENCY=${CONCURRENCY:-48}
TAU2PY=${TAU2PY:-$B/pool2_boosted/venv-tau2/bin/python} VLLM_BIN=${VLLM_BIN:-$B/wp0_smoke/venv-vllm/bin/vllm}
export PYTHONPATH=$PWD LOGURU_LEVEL=ERROR PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export no_proxy="localhost,127.0.0.1${no_proxy:+,$no_proxy}"; export NO_PROXY=$no_proxy
mkdir -p "$WORK/tmp" || exit 1
export TMPDIR=$WORK/tmp XDG_CACHE_HOME=$WORK/cache
SUM=$WORK/summary.txt LOG=$WORK/check.log RUNS=$WORK/runs.jsonl POOL=$WORK/pool
exec 9>"$WORK/.lock"; flock -n 9 || { echo "already active, see $WORK/status.txt"; exit 1; }
say() { echo "== $(date '+%d %b %H:%M') $*" | tee -a "$LOG"; echo "$(date '+%d %b %H:%M') $*" >"$WORK/status.txt"; }
stop_here() { say "STOPPED: $*"; echo "STOPPED: $* (details: $LOG)" >>"$SUM"; exit 1; }
last() { grep -v '^ *$' "$LOG" | tail -1 | cut -c1-300; }
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "this clone holds uncommitted changes, so its version could not be named"; exit 1; }
COMMIT=$(git rev-parse HEAD)
echo "check of the new templates, commit $COMMIT, started or continued $(date '+%d %b %H:%M')" >"$SUM"
snapshot() { local c d; for c in "${HF_HOME:-}" /data/slm/cache/hf "$B/cache/hf"; do for d in "$c/hub/models--Qwen--$1"/snapshots/*/; do [ -r "$d/config.json" ] && { echo "$d"; return; }; done; done; }
MODEL=${MODEL:-$(snapshot Qwen3.8-27B)}
export HF_HOME=$WORK/cache/hf
unset HF_HUB_CACHE HUGGINGFACE_HUB_CACHE TRANSFORMERS_CACHE AGENT_SETUP

# --- CPU: everything that can fail without the card fails here -----------------------------------------
for f in "$MODEL/config.json" "$DB/db.json"; do [ -s "$f" ] || stop_here "missing: $f"; done
for f in "$TAU2PY" "$VLLM_BIN"; do [ -x "$f" ] || stop_here "missing: $f"; done
free=$(($(df --output=avail "$WORK" | tail -1) / 1048576)); [ "$free" -ge 5 ] || stop_here "only $free GB free in $WORK, 5 needed"
[ ! -s "$RUNS" ] || [ "$(cat "$WORK/version.txt" 2>/dev/null)" = "$COMMIT" ] || stop_here "$RUNS belongs to another version; move $WORK away"
echo "$COMMIT" >"$WORK/version.txt"
if [ ! -f "$POOL/ok" ]; then
  say "building the tickets on the CPU"
  rm -rf "$POOL"
  nice "$TAU2PY" sdg_pipeline/db_bahn/gen_new_test.py --pilot --pool "$DB" --out "$POOL" >"$WORK/pool.txt" 2>>"$LOG" || stop_here "the tickets could not be built: $(last)"
  touch "$POOL/ok"
fi
grep '^new_pilot' "$WORK/pool.txt" | tee -a "$SUM"
export DB_BAHN_DATA=$POOL
FLAGS=$("$TAU2PY" ops/lib/setup_flags.py config/agent_setup.json 2>>"$LOG") || stop_here "the frozen setup cannot be used: $(last)"
read -ra FLAGS <<<"$FLAGS"
TASKS=$(("$(grep -c '"t_new' "$POOL/split_tasks.json")"))
done_runs() { cat "$RUNS" 2>/dev/null | wc -l; }
if [ ! -f "$WORK/oracle_ok" ]; then
  say "the reference solutions go through the same path"
  rm -f "$WORK/oracle.jsonl"
  nice "$TAU2PY" sdg_pipeline/db_bahn/rollout.py --split new_pilot --k 1 --max-regen 0 --max-turns 20 "${FLAGS[@]}" --rollout-timeout-s 1800 --dry-run --output "$WORK/oracle.jsonl" >>"$LOG" 2>&1 || stop_here "the dry run failed: $(last)"
  nice "$TAU2PY" evaluation/new_template_check.py --data "$POOL" --runs "$WORK/oracle.jsonl" >"$WORK/oracle.txt" 2>>"$LOG" || stop_here "the report failed: $(last)"
  ! grep -q '^## ' "$WORK/oracle.txt" && [ "$(wc -l <"$WORK/oracle.jsonl")" = "$TASKS" ] || stop_here "a reference solution does not pass, see $WORK/oracle.txt"
  touch "$WORK/oracle_ok"
fi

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
trap '[ -z "$ROLL" ] || kill "$ROLL" 2>/dev/null; stop_vllm' EXIT
trap 'exit 143' TERM HUP INT
if [ ! -f "$RUNS.done" ]; then
  exec 8>"$B/gpu.lock"
  say "waiting for the end of the training that holds $B/gpu.lock"
  flock 8 9>&-        # not a loop: whoever waits like this is next, before the trainings, which only look now and then
  for i in $(seq 60); do [ "$(used)" -ge 2000 ] || break; [ "$i" -lt 60 ] || stop_here "another program uses the card without the lock"; sleep "${GPU_POLL:-10}"; done
  HW_PYTHON="$TAU2PY" HW_PROFILE=h100 source ops/lib/hw_profile.sh || stop_here "no hardware profile"
  export HW_PROFILE=h100 CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
  export PATH="$(dirname "$VLLM_BIN"):$CUDA_HOME/bin:$PATH"
  for p in ${PORT:-8000 8017 8034 8051}; do (exec 3<>"/dev/tcp/127.0.0.1/$p") 2>/dev/null || { PORT=$p; break; }; done
  say "the 27B starts"; t0=$(date +%s)
  VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_FLASHINFER_SAMPLER="$HW_VLLM_USE_FLASHINFER_SAMPLER" setsid "$VLLM_BIN" serve "$MODEL" --dtype bfloat16 \
    --served-model-name "$MODEL" --max-model-len 32768 --gpu-memory-utilization 0.85 --max-num-seqs "$CONCURRENCY" $HW_GDN_ARGS --host 127.0.0.1 --port "$PORT" \
    >>"$WORK/vllm.log" 2>&1 </dev/null 8>&- 9>&- &
  VLLM_PID=$!
  until curl -sf -m 10 "localhost:$PORT/health" >/dev/null 2>&1; do
    kill -0 "$VLLM_PID" 2>/dev/null || stop_here "vLLM cannot serve the model (see $WORK/vllm.log)"
    [ $(($(date +%s) - t0)) -lt "$SERVE_LIMIT" ] || stop_here "the server was not ready after $SERVE_LIMIT s"
    sleep "${SERVE_POLL:-5}"
  done
  say "the 27B solves the tickets, at most $LIMIT ($(done_runs) of $TASKS done before)"
  timeout -k 30 "$LIMIT" "$TAU2PY" sdg_pipeline/db_bahn/rollout.py --config config/pipeline_config.yaml --model "$MODEL" --teacher-name Qwen3.8-27B --native-tools \
    --tool-parser client --api-base "http://localhost:$PORT/v1" --split new_pilot --k 1 --max-regen 0 --max-turns 20 "${FLAGS[@]}" --max-tokens-per-turn 3072 \
    --concurrency "$CONCURRENCY" --rollout-timeout-s 1800 --request-timeout-s 1800 --seed 43 --output "$RUNS" >>"$LOG" 2>&1 8>&- 9>&- & ROLL=$!
  wait "$ROLL"; rc=$?; ROLL=""
  stop_vllm; exec 8>&-
  say "the card is free again after $((($(date +%s) - t0) / 60)) min"
  echo "the card was used for $((($(date +%s) - t0) / 60)) min, code $rc" >>"$SUM"
  [ "$(done_runs)" -gt 0 ] || stop_here "no ticket was finished: $(last)"
  case $rc in 0|124|137) touch "$RUNS.done" ;; *) stop_here "rollout.py ended with code $rc: $(last)" ;; esac
fi
"$TAU2PY" evaluation/new_template_check.py --data "$POOL" --runs "$RUNS" --full "$WORK/failures_full.txt" >>"$SUM" 2>>"$LOG" || stop_here "the report failed: $(last)"
echo "finished $(date '+%d %b %H:%M')" >>"$SUM"; say "DONE, send back $SUM"

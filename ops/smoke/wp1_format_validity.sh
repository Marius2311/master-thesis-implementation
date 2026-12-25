#!/usr/bin/env bash
# =============================================================================
# ops/smoke/wp1_format_validity.sh — WP1 GPU smoke test (implementation brief §6, WP1)
#
# Target environment: the CLOUD JOB-SCHEDULED GPU environment (one script per job). Any GPU with
# >= 80 GB works (the 35B-A3B teacher in bf16); on the H100 use HW_PROFILE=h100.
#
# Question: do the teacher and the untrained base student follow the agent format (O1: plan with
# expectations, one check per step, revise after a deviation) when they get the one shared system
# prompt (agent_format.prompt)? Reports per model: format validity, format-error codes, behaviour
# flags, verdict distribution, the verified yield and the cost per USABLE trace (format-valid and solved):
# GPU seconds and generated tokens. All models run on the same stratified tasks with identical settings (D3).
# This is also the teacher comparison (O6): SPLIT=dev on the WP2 pool, one MODELS list with both teachers.
# Numbers from the cluster are for debugging only, never thesis results.
#
# GENERATE=1 answers another question: how many COMPLETE TWIN PAIRS does a teacher give in the training-data mode
# (rollout.py --generation: broken or dishonest turns are sampled again, then the run goes back to the last good
# step), and what does a pair cost? It selects with the answer key, so its rates are no evaluation of the model.
#
# Tool calls (same for every model): the model's own chat template renders the tools and rollout.py parses
# the raw text, so the server needs no parser flags. A call nobody could read ends up in
# `unparsed_tool_calls` and as format error `malformed_tool_call`.
#
# Single self-contained script: it builds its own environments, generates the task pool if none is
# given, starts each vLLM server itself and always stops it again.
#
# Usage (from the repo root, on a GPU node):
#   bash ops/smoke/wp1_format_validity.sh
#   TASKS_DIR=/path/with/db.json+tasks.json bash ops/smoke/wp1_format_validity.sh   # reuse a pool
#   MODELS="Qwen/Qwen3-4B" bash ops/smoke/wp1_format_validity.sh                     # student only
#
# Inputs (env, all optional):
#   WORK          work dir for venvs, data, logs and results          (default: ./wp1_smoke)
#   TASKS_DIR     existing English pool (db.json, tasks.json, split_tasks.json, answer_keys.json);
#                 without it the pool is generated on this node (CPU, small profile, a few minutes)
#   MODELS        space-separated models, in this order  (default: "Qwen/Qwen3.6-35B-A3B Qwen/Qwen3-4B")
#   N_TASKS       tasks per model                                       (default: 30)
#   SPLIT         bakeoff_dev or dev (dev exists in WP2 pools)          (default: bakeoff_dev); test is refused
#   GENERATE      1 = training-data mode, see above                     (default: 0)
#   CONCURRENCY   parallel rollouts and server slots                    (default: 8)
#   VLLM_EXTRA_ARGS / ROLLOUT_EXTRA_ARGS   more flags for vllm serve / rollout.py, e.g. for one model family
#                 (ops/smoke/qwen4_teacher.sh); they apply to every model of the run
#   HW_PROFILE    hardware profile, config/hardware/*.yaml              (default: generic)
#   VLLM_BIN      an existing vllm executable; else a venv is built with pip install "$VLLM_SPEC"
#   VLLM_SPEC     pip spec for that venv                                (default: vllm==0.33.0, checked on the H100)
#   CUDA_HOME     CUDA toolkit; its bin/ is put on PATH          (default: /usr/local/cuda)
#   VLLM_GPU_UTIL / VLLM_MAX_MODEL_LEN / PORT                           (defaults: 0.85 / 32768 / 8000)
# Needs: python3.12 (for the tau2 venv), an NVIDIA GPU, network access to PyPI, GitHub and Hugging Face.
#
# Output: $WORK/result.json (send this back) + $WORK/traces_<model>.jsonl + $WORK/vllm_<model>.log
# Exit code 0 = the smoke ran (whatever the numbers); non-zero = it could not run.
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")/../.."
REPO=$(pwd)
WORK=$(mkdir -p "${WORK:-$REPO/wp1_smoke}" && cd "${WORK:-$REPO/wp1_smoke}" && pwd)
MODELS=${MODELS:-"Qwen/Qwen3.6-35B-A3B Qwen/Qwen3-4B"}
N_TASKS=${N_TASKS:-30}
SPLIT=${SPLIT:-bakeoff_dev}
GENERATE=${GENERATE:-0}
CONCURRENCY=${CONCURRENCY:-8}
GEN_ARGS=""; [ "$GENERATE" = 1 ] && GEN_ARGS="--generation"
PORT=${PORT:-8000}
VLLM_SPEC=${VLLM_SPEC:-vllm==0.33.0}
export HW_PROFILE=${HW_PROFILE:-generic}
LOG="$WORK/smoke.log"
T0=$(date +%s)
say() { echo "== $*" | tee -a "$LOG"; }
slug() { echo "$1" | tr '/:' '__'; }
case "$SPLIT" in bakeoff_dev|dev) ;; *) say "SPLIT=$SPLIT refused: only bakeoff_dev or dev (hard rule 1)"; exit 1 ;; esac
# a second start in the same WORK would overwrite the traces of the first one
exec 9>"$WORK/.lock"
flock -n 9 || { echo "another run is active in $WORK — not started"; exit 1; }

# --- 1. environments ------------------------------------------------------------------------------
if [ ! -x "$WORK/venv-tau2/bin/python" ]; then
  say "[1/5] tau2 venv from requirements/tau2.lock.txt"
  python3.12 -m venv "$WORK/venv-tau2" && "$WORK/venv-tau2/bin/pip" install -q --no-deps \
    -r requirements/tau2.lock.txt >>"$LOG" 2>&1 || { say "tau2 venv failed (see $LOG)"; exit 1; }
fi
TAU2PY="$WORK/venv-tau2/bin/python"
HW_PYTHON="$TAU2PY" source ops/lib/hw_profile.sh || exit 1
if [ -z "${VLLM_BIN:-}" ]; then
  if [ ! -x "$WORK/venv-vllm/bin/vllm" ]; then
    say "[1/5] vLLM venv (pip install $VLLM_SPEC)"
    python3.12 -m venv "$WORK/venv-vllm" && "$WORK/venv-vllm/bin/pip" install -q "$VLLM_SPEC" \
      >>"$LOG" 2>&1 || { say "vLLM venv failed (see $LOG)"; exit 1; }
  fi
  VLLM_BIN="$WORK/venv-vllm/bin/vllm"
fi
# vLLM compiles GPU kernels at startup and calls ninja and nvcc by name: without them on PATH it dies with
# FileNotFoundError: 'ninja'. ninja lives next to the vllm executable; CUDA_HOME can be preset.
VLLM_DIR=$(cd "$(dirname "$(command -v "$VLLM_BIN")")" && pwd) || { say "vllm not found: $VLLM_BIN"; exit 1; }
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH="$VLLM_DIR:$CUDA_HOME/bin:$PATH"
command -v ninja >/dev/null || say "warning: ninja not found (looked in $VLLM_DIR) — vLLM may fail to start"

# --- 2. task pool + CPU checks --------------------------------------------------------------------
export DB_BAHN_DATA="${TASKS_DIR:-$WORK/data}"
if [ ! -f "$DB_BAHN_DATA/tasks.json" ]; then
  say "[2/5] generating the small task pool into $DB_BAHN_DATA (CPU)"
  mkdir -p "$DB_BAHN_DATA"
  PYTHONPATH="$REPO" LOGURU_LEVEL=ERROR "$TAU2PY" sdg_pipeline/db_bahn/seed_worldstate.py \
    --gtfs-dir data/raw/db_sandbox/gtfs_de_fv --out "$DB_BAHN_DATA/db.json" --seed 42 >>"$LOG" 2>&1 \
  && PYTHONPATH="$REPO" LOGURU_LEVEL=ERROR "$TAU2PY" sdg_pipeline/db_bahn/gen_tasks.py --seed 42 --profile small \
    --out-dir "$DB_BAHN_DATA" >>"$LOG" 2>&1 || { say "pool generation failed (see $LOG)"; exit 1; }
else
  say "[2/5] using the pool in $DB_BAHN_DATA"
fi
# CPU acceptance on this pool: format parser, prompt builder, verifier. A failure does not stop the
# smoke; its verdict goes into the result file.
PYTHONPATH="$REPO" LOGURU_LEVEL=ERROR "$TAU2PY" -m pytest -q tests/test_agent_format_parser.py \
  tests/test_prompt_builder.py tests/test_tool_call_parsing.py tests/test_trajectory_reward.py >"$WORK/cpu_checks.txt" 2>&1
CPU_CHECKS_RC=$?
# the scripted oracle through the real harness: must be 100% format-valid and solved
rm -f "$WORK/oracle.jsonl"
PYTHONPATH="$REPO" LOGURU_LEVEL=ERROR "$TAU2PY" sdg_pipeline/db_bahn/rollout.py --split "$SPLIT" \
  --n-tasks "$N_TASKS" --stratify --dry-run --max-regen 0 --output "$WORK/oracle.jsonl" >>"$LOG" 2>&1

# --- 3./4. serve each model, roll out, stop -------------------------------------------------------
VLLM_PID=""
stop_vllm() {
  if [ -n "$VLLM_PID" ] && kill -0 "$VLLM_PID" 2>/dev/null; then
    kill -TERM -- "-$VLLM_PID" 2>/dev/null || kill -TERM "$VLLM_PID"
    for _ in $(seq 30); do kill -0 "$VLLM_PID" 2>/dev/null || break; sleep 2; done
    kill -KILL -- "-$VLLM_PID" 2>/dev/null || true
  fi
  VLLM_PID=""
}
trap stop_vllm EXIT
echo "{}" >"$WORK/timings.json"

for MODEL in $MODELS; do
  S=$(slug "$MODEL")
  if curl -sf "localhost:$PORT/health" >/dev/null 2>&1; then
    say "port $PORT is already in use — abort (stop that server first)"; exit 1
  fi
  say "[3/5] serving $MODEL (profile $HW_PROFILE: sampler=$HW_VLLM_USE_FLASHINFER_SAMPLER gdn='$HW_GDN_ARGS')"
  T_START=$(date +%s)
  # shellcheck disable=SC2086  # HW_GDN_ARGS and VLLM_EXTRA_ARGS are deliberately word-split
  VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_FLASHINFER_SAMPLER="$HW_VLLM_USE_FLASHINFER_SAMPLER" \
    setsid "$VLLM_BIN" serve "$MODEL" --dtype bfloat16 --served-model-name "$MODEL" \
    --max-model-len "${VLLM_MAX_MODEL_LEN:-32768}" --gpu-memory-utilization "${VLLM_GPU_UTIL:-0.85}" \
    --max-num-seqs "$CONCURRENCY" $HW_GDN_ARGS ${VLLM_EXTRA_ARGS:-} --host 127.0.0.1 --port "$PORT" >"$WORK/vllm_$S.log" 2>&1 < /dev/null 9>&- &
  VLLM_PID=$!
  for _ in $(seq 360); do   # up to 60 min: first start downloads the weights
    curl -sf "localhost:$PORT/health" >/dev/null 2>&1 && break
    kill -0 "$VLLM_PID" 2>/dev/null || { say "vLLM died during start (tail of vllm_$S.log):"; tail -30 "$WORK/vllm_$S.log"; break; }
    sleep 10
  done
  if ! curl -sf "localhost:$PORT/health" >/dev/null 2>&1; then
    say "$MODEL could not be served — skipped"; stop_vllm; continue
  fi
  T_SERVED=$(date +%s)
  # identical settings for every model (D3); without GENERATE a single sample per task and no re-sampling
  say "[4/5] rolling out $N_TASKS stratified $SPLIT tasks with $MODEL"
  rm -f "$WORK/traces_$S.jsonl"
  # shellcheck disable=SC2086  # GEN_ARGS and ROLLOUT_EXTRA_ARGS are flags
  PYTHONPATH="$REPO" LOGURU_LEVEL=ERROR "$TAU2PY" sdg_pipeline/db_bahn/rollout.py $GEN_ARGS ${ROLLOUT_EXTRA_ARGS:-} \
    --config config/pipeline_config.yaml --split "$SPLIT" --n-tasks "$N_TASKS" --stratify --k 1 \
    --model "$MODEL" --teacher-name "wp1-smoke-$S" --native-tools --tool-parser client --api-base "http://localhost:$PORT/v1" \
    --max-regen 0 --max-turns 20 --max-tokens-per-turn 3072 --concurrency "$CONCURRENCY" \
    --rollout-timeout-s 1800 --output "$WORK/traces_$S.jsonl" >>"$LOG" 2>&1
  echo "$S $? $T_START $T_SERVED $(date +%s)" >>"$WORK/runs.txt"
  stop_vllm
done

# --- 5. result file -------------------------------------------------------------------------------
say "[5/5] writing $WORK/result.json"
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
VLLM_VERSION=$("$VLLM_BIN" --version 2>/dev/null | tail -1)
PYTHONPATH="$REPO" WORK="$WORK" GPU="$GPU" VLLM_VERSION="$VLLM_VERSION" MODELS="$MODELS" \
CPU_CHECKS_RC="$CPU_CHECKS_RC" N_TASKS="$N_TASKS" SPLIT="$SPLIT" GENERATE="$GENERATE" CONCURRENCY="$CONCURRENCY" "$TAU2PY" - <<'PY'
import json, os, re, subprocess
from collections import Counter
from agent_format.parser import format_validity, parse_trace
from agent_format.prompt import prompt_sha
from evaluation.label_check import pair_yield
from sdg_pipeline.db_bahn.rollout import extract_think
e = os.environ
W = e["WORK"]


def load(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


KEYS = json.load(open(f"{e['DB_BAHN_DATA']}/answer_keys.json"))


def by_group(recs, traces):
    """Solved, format-valid and usable with/without a labelled deviation (WP2 pools)."""
    out = {}
    for r, t in zip(recs, traces):
        key = KEYS.get(r["task_id"], {})
        if "twin_role" not in key:
            continue
        solved = r["score"]["score"] == 1.0
        for g in ("deviation" if key.get("deviations") else "no_deviation",):
            c = out.setdefault(g, {"n": 0, "solved": 0, "format_valid": 0, "usable": 0})
            c["n"] += 1
            c["solved"] += solved
            c["format_valid"] += t.format_valid
            c["usable"] += solved and t.format_valid
    return out


def cost(recs, usable, seconds):
    """Rollout wall-clock of the whole server (tasks overlap, so not the sum of wall_s) and generated tokens.
    The time includes the harness's own CPU work (tools, verifier), about the same for every model."""
    tokens = sum((r.get("usage") or {}).get("completion_tokens", 0) for r in recs)
    return {"seconds_rollout": seconds, "completion_tokens": tokens,
            "completion_tokens_per_rollout": round(tokens / len(recs)) if recs else None,
            "gpu_seconds_per_usable_trace": round(seconds / usable, 1) if usable and seconds else None,
            "completion_tokens_per_usable_trace": round(tokens / usable) if usable else None}


FOREIGN = re.compile(r"[\u0370-\u05ff\u0600-\u06ff\u0e00-\u0e7f\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")


def stops(recs, traces):
    """Runs in which the model wrote only the plan: how many the harness continued (one neutral message) and solved,
    and how many never called a tool, apart from how well the model solves what it does start. And runs with characters of another script in the visible text or in the reasoning."""
    plan_only = [any(f.code == "plan_without_action" for f in t.format_errors) for t in traces]
    solved = [r["score"]["score"] == 1.0 for r in recs]
    going = [s for s, p in zip(solved, plan_only) if not p]
    texts = [[extract_think(m.get("content") or "") for m in r["messages"] if m["role"] == "assistant"] for r in recs]
    cont = [bool(r.get("continued_after_plan")) for r in recs]
    return {"continued_after_plan": sum(cont), "continued_and_solved": sum(c and s for c, s in zip(cont, solved)),
            "continued_after_revision": sum(bool(r.get("continued_after_revision")) for r in recs),
            "continued_after_revision_and_solved": sum(bool(r.get("continued_after_revision")) and s for r, s in zip(recs, solved)),
            "stopped_after_plan": sum(plan_only), "without_any_tool_call": sum(not t.actions for t in traces),
            "solved_if_not_stopped": round(sum(going) / len(going), 3) if going else None,
            "foreign_script_visible": sum(any(FOREIGN.search(v) for _, v in t) for t in texts),
            "foreign_script_reasoning": sum(any(FOREIGN.search(k or "") for k, _ in t) for t in texts)}


def search(recs):
    """GENERATE=1: the effort of the search, and what it could not repair."""
    g = [r["generation"] for r in recs if "generation" in r]
    if not g:
        return {}
    return {"generation": {"kept_at_once": sum(x["segments"] == 1 and x["usable"] for x in g),
                           "usable": sum(x["usable"] for x in g),
                           "rollouts_per_task": dict(sorted(Counter(x["segments"] for x in g).items())),
                           "continued": sum(x["continued"] for x in g), "restarts": sum(x["restarts"] for x in g),
                           "turns_rejected": dict(sum((Counter(x["turns_rejected"]) for x in g), Counter()).most_common()),
                           "why_not": dict(Counter(w for x in g for w in x["why_not"]).most_common())}}


def summary(recs):
    n = len(recs)
    if not n:
        return {"rollouts": 0}
    traces = [parse_trace(r["messages"]) for r in recs]
    fv = format_validity(traces)
    checks = [c for t in traces for c in t.checks]
    sys_prompts = {prompt_sha(r["messages"][0]["content"]) for r in recs if r["messages"]}
    return {
        "rollouts": n,
        "format_valid_rate": fv["format_valid_rate"],
        "format_error_counts": fv["error_counts"],
        "episodes_with_error": fv["episodes_with_error"],
        "behavior_flags": dict(Counter(f.code for t in traces for f in t.behavior_flags)),
        "verdicts": dict(Counter(c.verdict + (":" + c.kind if c.kind else "") for c in checks)),
        "episodes_with_plan": sum(bool(t.plan_versions) for t in traces),
        "episodes_with_revision": sum(bool(t.revisions) for t in traces),
        "verified_yield": round(sum(r["score"]["score"] == 1.0 for r in recs) / n, 3),
        "yield_among_format_valid": round(sum(r["score"]["score"] == 1.0 and t.format_valid
                                              for r, t in zip(recs, traces)) / max(1, fv["format_valid"]), 3),
        "usable_traces": sum(r["score"]["score"] == 1.0 and t.format_valid for r, t in zip(recs, traces)),
        **stops(recs, traces),
        "gen_params": recs[0].get("gen_params"),
        "by_group": by_group(recs, traces),
        "failed_components": dict(Counter(k for r in recs if r["score"]["score"] != 1.0
                                          for k, v in (r["score"].get("components") or {}).items() if v is False)),
        "unparsed_tool_calls": sum(r.get("n_unparsed_calls", 0) for r in recs),
        "finish_reasons": dict(Counter(r["finish_reason"] for r in recs)),
        "truncated": sum(bool(r.get("truncated")) for r in recs),
        "avg_turns": round(sum(r["score"].get("turns_used", 0) for r in recs) / n, 2),
        "system_prompt_sha": sorted(sys_prompts),
        "invalid_examples": [{"task_id": r["task_id"], "errors": [f.code for f in t.format_errors][:5]}
                             for r, t in zip(recs, traces) if not t.format_valid][:5],
    }


runs = {}
if os.path.exists(f"{W}/runs.txt"):
    for line in open(f"{W}/runs.txt"):
        s, rc, t0, ts, td = line.split()
        runs[s] = {"rollout_exit_code": int(rc), "minutes_to_serve": round((int(ts) - int(t0)) / 60, 1),
                   "minutes_rollout": round((int(td) - int(ts)) / 60, 1), "seconds_rollout": int(td) - int(ts)}
oracle = summary(load(f"{W}/oracle.jsonl"))
res = {
    "smoke": "wp1_format_validity",
    "git_commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(),
    "hw_profile": e["HW_PROFILE"], "gpu": e["GPU"], "vllm_version": e["VLLM_VERSION"],
    "split": e["SPLIT"], "tasks_requested": int(e["N_TASKS"]),
    "generation_mode": e["GENERATE"] == "1", "concurrency": int(e["CONCURRENCY"]), "cpu_checks_passed": e["CPU_CHECKS_RC"] == "0",
    "oracle": {k: oracle.get(k) for k in ("rollouts", "format_valid_rate", "verified_yield", "verdicts")},
    "models": {},
}
for m in e["MODELS"].split():
    s = m.replace("/", "_").replace(":", "_")
    recs, run = load(f"{W}/traces_{s}.jsonl"), runs.get(s, {"rollout_exit_code": None})
    summ = summary(recs)
    twins = pair_yield(recs, KEYS, run.get("seconds_rollout")) if recs and all("template" in k for k in KEYS.values()) else {}
    res["models"][m] = {**run, **summ, **cost(recs, summ.get("usable_traces", 0), run.get("seconds_rollout")),
                        "twins": twins, **search(recs)}
json.dump(res, open(f"{W}/result.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(res, indent=1, ensure_ascii=False))
PY
"$TAU2PY" - "$WORK/result.json" <<'PY' | tee -a "$LOG"
import json, sys
print(f"{'model':42s} {'valid':>7s} {'solved':>7s} {'usable':>7s} {'GPU s/usable':>13s} {'tok/run':>8s} {'pairs':>8s} {'GPU s/pair':>11s}")
for m, r in json.load(open(sys.argv[1]))["models"].items():
    n = r.get("rollouts", 0)
    if not n:
        print(f"{m[-42:]:42s} no rollouts"); continue
    tw = r.get("twins") or {}
    print(f"{next((p[8:] for p in m.split('/') if p.startswith('models--')), m)[-42:]:42s} "
          f"{r['format_valid_rate']:7.0%} {r['verified_yield']:7.0%} {r['usable_traces']:4d}/{n:<3d}"
          f"{r['gpu_seconds_per_usable_trace'] or '-':>13} {r['completion_tokens_per_rollout'] or '-':>8}"
          f" {str(tw.get('complete_pairs', '-')) + '/' + str(tw.get('pairs', '-')):>8} {tw.get('gpu_seconds_per_complete_pair') or '-':>11}")
PY
say "done — send back $WORK/result.json (and cpu_checks.txt if cpu_checks_passed is false)"

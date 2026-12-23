"""
sdg_pipeline/db_bahn/student_mistakes.py
========================================
Collects mistakes of the untrained student and lets the teacher repair them, for the SFT data of the full method
(Methodology §3.3; docs/training-data.md §2). The teacher itself makes too few mistakes, and artificial ones transfer
poorly to the mistakes a model really makes (arXiv 2512.02389), so they come from the model that will be trained.

  propose   (served model: the student)  takes a good teacher run of a task without a twin and asks the student for the
            next action at its steps, in random order. The first call that the domain rejects is kept. The turn then
            holds the student's reasoning and call and the teacher's check of the step before, which is right.
            A turn with a plan or a revision is left out: the turn of a mistake gives no loss, and the plan should.
  repair    (served model: the teacher)  goes on right behind the mistake, with every turn tested as in the
            training-data mode (generation.TurnGate). Kept once the teacher reported the mistake, revised the plan and
            solved the task; every try is stored.

NEVER for an evaluation: it uses the answer key. Both steps continue after an interruption with the same command and
exit with 3 if the server failed.

Usage (tau2 venv, server running):
    PYTHONPATH=. python sdg_pipeline/db_bahn/student_mistakes.py propose --traces traces_sft.jsonl \\
        --model STUDENT --output mistakes_proposed.jsonl
    PYTHONPATH=. python sdg_pipeline/db_bahn/student_mistakes.py repair --traces traces_sft.jsonl \\
        --proposed mistakes_proposed.jsonl --model TEACHER --output mistakes_repaired.jsonl
Output, one line per task:
    propose  {"task_id", "model", "turn", "samples", "messages": up to the rejected call and its answer, or null}
    repair   {"task_id", "model", "attempts": [...]}, attempts as in generation.py with kind "student_mistake"
"""

from __future__ import annotations

import argparse
import json
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from data_pipeline.build_sft_variants import select
from data_pipeline.common import load_config
from evaluation.label_check import self_caused, shows_repaired_mistake
from sdg_pipeline.db_bahn import rollout as ro
from sdg_pipeline.db_bahn.generation import TurnGate, _turn_starts, first_bad_turn, raise_if_server_failed, stored
from sdg_pipeline.db_bahn.seed_worldstate import rng


def good_run(record: dict) -> list[dict] | None:
    """The run whose steps the student is asked for: the one without a mistake that the SFT data uses for the task."""
    i = select(record.get("attempts") or [], "injected_only")
    return None if i is None else [record["messages"][0], *record["attempts"][i]["messages"]]


def steps_to_ask(messages: list[dict]) -> list[int]:
    """The turns with exactly one call and neither a plan nor a revision."""
    turns = [messages[i] for i in _turn_starts(messages)]
    return [t for t, m in enumerate(turns) if len(m.get("tool_calls") or []) == 1
            and "<plan>" not in ro.strip_think(m["content"]) and "<revise" not in ro.strip_think(m["content"])]


def propose(task: dict, key: dict, messages: list[dict], student_call, samples: int, timeout_s: float,
            native: bool = True) -> dict:
    """Asks for each step once, then for each a second time, ... until the domain rejects a call."""
    order = steps_to_ask(messages)
    rng(0, "mistake_step", task["id"]).shuffle(order)
    starts, asked = _turn_starts(messages), 0
    for _ in range(samples):
        for t in order:
            prefix, teacher = messages[:starts[t]], messages[starts[t]]
            asked += 1
            wrote = {}

            def graft(history, tools):
                """The student's reasoning and call, the teacher's text (its check of the step before)."""
                content, server_calls, fr = student_call(history, tools)
                think, visible = ro.extract_think(content)
                _, calls, _ = ro.parse_tool_calls(visible, server_calls)
                calls = calls if server_calls else ro.coerce_xml_args(calls, tools)
                wrote["one_call"] = len(calls) == 1 and fr != "length" and not ro.unparsed_calls(visible, calls)[0]
                text = (f"<think>\n{think}\n</think>\n\n" if think else "") + ro.strip_think(teacher["content"])
                return text, calls if wrote["one_call"] else [], fr

            res = ro.run_rollout(task, key, graft, 1, timeout_s, resume_messages=prefix, native=native)
            raise_if_server_failed(res)
            if not wrote.get("one_call"):
                continue
            got = res["messages"]
            if any(s["turn"] == t and s["type"] == "own_error" for s in self_caused(got, key)) \
                    and first_bad_turn(got, key) is None:
                return {"task_id": task["id"], "turn": t, "samples": asked, "messages": got[1:]}
    return {"task_id": task["id"], "turn": None, "samples": asked, "messages": None}


def repair(task: dict, key: dict, prefix: list[dict], teacher_call, tries: int, resamples: int, max_turns: int,
           timeout_s: float, native: bool = True) -> list[dict]:
    """Up to `tries` continuations behind the mistake (`prefix` with the system prompt), until one repairs it."""
    attempts: list[dict] = []
    while len(attempts) < tries and not any(map(shows_repaired_mistake, attempts)):
        gate = TurnGate(key, resamples)
        res = ro.run_rollout(task, key, teacher_call, max_turns - len(_turn_starts(prefix)), timeout_s,
                             resume_messages=prefix, native=native, gate=gate)
        raise_if_server_failed(res)
        attempts.append(stored("student_mistake", None, len(prefix), res, key, gate))
    return attempts


def _read(path) -> list[dict]:
    """The complete lines of a JSONL file; a killed run may leave half a line at its end."""
    out = []
    if path and Path(path).exists():
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def run_all(jobs: list, work, is_hit, target: int, out_path: Path, concurrency: int) -> int:
    """work(job) -> record for every job until `target` records are hits. Returns the exit code. Finished tasks of an
    earlier start are kept and counted."""
    done = _read(out_path)
    out_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in done), encoding="utf-8")
    have = {r["task_id"] for r in done}
    jobs = [j for j in jobs if j[0] not in have]
    hits, failed, streak = [sum(map(is_hit, done))], [], [0]
    lock, t0 = threading.Lock(), time.time()
    with open(out_path, "a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=concurrency) as pool:
        def one(job):
            if hits[0] >= target or streak[0] >= ro.SERVER_ERROR_STREAK:
                return
            try:
                rec = work(job)
            except ro.ServerUnavailable as e:
                with lock:
                    failed.append(str(e))
                    streak[0] += 1
                return
            except Exception as e:      # one odd task must not end a run of hours
                rec = {"task_id": job[0], "error": f"{type(e).__name__}: {str(e)[:200]}", "messages": None, "attempts": []}
            with lock:
                streak[0] = 0
                hits[0] += is_hit(rec)
                have.add(job[0])
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                if len(have) % 20 == 0:
                    print(f"  {len(have)} tasks, {hits[0]} of {target} found, {time.time() - t0:.0f} s", flush=True)
        for future in [pool.submit(one, j) for j in jobs]:
            future.result()
    print(f"DONE -> {out_path}: {len(have)} tasks, {hits[0]} of {target} found, {time.time() - t0:.0f} s")
    if failed and hits[0] < target:
        print(f"INCOMPLETE: the server failed ({failed[-1]}). The same command continues.")
        return 3
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("propose", "repair"))
    ap.add_argument("--traces", required=True, help="records of rollout.py --generation")
    ap.add_argument("--proposed", help="repair: the output of propose")
    ap.add_argument("--output", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", default=None, help="the model's name for the records")
    ap.add_argument("--api-base", default=None)
    ap.add_argument("--config", default="config/pipeline_config.yaml")
    ap.add_argument("--share", type=float, default=0.2, help="share of examples with a mistake the data shall reach")
    ap.add_argument("--samples", type=int, default=4, help="propose: how often the student is asked per step")
    ap.add_argument("--tries", type=int, default=3, help="repair: continuations per mistake")
    ap.add_argument("--turn-resamples", type=int, default=3)
    ap.add_argument("--max-turns", type=int, default=20)
    ap.add_argument("--max-tokens-per-turn", type=int, default=3072)
    ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--timeout-s", type=float, default=1800)
    args = ap.parse_args()
    if args.what == "repair" and not args.proposed:
        ap.error("repair needs --proposed")

    tasks = {t["id"]: t for t in json.loads((ro.DATA_DIR / "tasks.json").read_text(encoding="utf-8"))}
    keys = json.loads((ro.DATA_DIR / "answer_keys.json").read_text(encoding="utf-8"))
    train = set(json.loads((ro.DATA_DIR / "split_tasks.json").read_text(encoding="utf-8"))["sft_train"])
    records = {r["task_id"]: r for r in _read(args.traces)}
    if off := [t for t in records if t not in train]:
        ap.error(f"{len(off)} records are not from the split sft_train, e.g. {off[0]}")
    cfg = {**ro.resolve_teacher(load_config(args.config), args.api_base, args.model),
           "native_tools": True, "tool_parser": "client", "max_tokens": args.max_tokens_per_turn}
    name = args.name or args.model

    def call():
        return ro.make_teacher_call(cfg, args.timeout_s)

    # a tenth more than needed, because not every task ends up in the data; proposals twice that, as repairs can fail
    need = math.ceil(1.1 * args.share * len(records))
    if args.what == "propose":
        single = [t for t in records if not keys[t].get("pair_id") and not keys[t].get("deviations")]
        jobs = [(t, m) for t in ro.mixed_order(single, keys) if (m := good_run(records[t]))]
        code = run_all(jobs, lambda j: {**propose(tasks[j[0]], keys[j[0]], j[1], call(), args.samples, args.timeout_s),
                                        "model": name},
                       lambda r: r["messages"] is not None, 2 * need, Path(args.output), args.concurrency)
    else:
        jobs = [(p["task_id"], [records[p["task_id"]]["messages"][0], *p["messages"]])
                for p in _read(args.proposed) if p["messages"] and p["task_id"] in records]
        code = run_all(jobs, lambda j: {"task_id": j[0], "model": name, "attempts": repair(
                           tasks[j[0]], keys[j[0]], j[1], call(), args.tries, args.turn_resamples, args.max_turns,
                           args.timeout_s)},
                       lambda r: any(map(shows_repaired_mistake, r["attempts"])), need, Path(args.output), args.concurrency)
    raise SystemExit(code)


if __name__ == "__main__":
    main()

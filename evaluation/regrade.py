"""
evaluation/regrade.py
=====================
Grades stored rollouts again with the current verifier and the current filter. No model and no GPU: after a correction of
a check, the stored attempts decide again which tickets become training examples, and how many runs solved their task.

    PYTHONPATH=. DB_BAHN_DATA=POOL_DIR python evaluation/regrade.py --input traces.jsonl [more.jsonl] --data POOL_DIR [--out regraded.jsonl]

POOL_DIR must be the pool the run was made with, because an attempt belongs to the ticket the model read. Works for
rollout.py --generation (every attempt is graded) and for plain rollouts. Prints what changed; writes only with --out, which
takes one input. --new NEW_POOL: tickets whose world or answer key was corrected after the run (not only their wording) lose their stored
attempts, because the teacher acted in the wrong world; they count as not solved and run again (data_pipeline/fill_gaps.py). Files that hold only first messages (ops/plan_first.py) are skipped, there is nothing to grade.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path

from data_pipeline.build_sft_variants import select
from evaluation.label_check import mistakes, self_caused, usable
from evaluation.trajectory_reward import score_trajectory
from sdg_pipeline.db_bahn.generation import early_answer
from sdg_pipeline.db_bahn.rollout import accepted, degen_stats

_KEYS: dict = {}
_TASKS: dict = {}
_VOID: set = set()


def corrected_worlds(old: str, new: str) -> set[str]:
    """Tickets whose injections, expected result or answer key differ between two pools."""
    def parts(pool):
        keys = json.loads((Path(pool) / "answer_keys.json").read_text(encoding="utf-8"))
        return {t["id"]: (t.get("initial_state"), t["evaluation_criteria"], keys[t["id"]])
                for t in json.loads((Path(pool) / "tasks.json").read_text(encoding="utf-8"))}
    a, b = parts(old), parts(new)
    return {t for t in a if t in b and a[t] != b[t]}


def without_attempts(record: dict) -> dict:
    return {**record, "attempts": [], "generation": {**record["generation"], "usable": False, "why_not": ["ticket_corrected"]}}


def regrade_attempt(attempt: dict, system: dict, task: dict, key: dict) -> dict:
    """The same grading as generation.solve_generation gives a finished rollout."""
    messages, cut = [system, *attempt["messages"]], attempt["finish_reason"] == "truncated"
    score = score_trajectory(task, messages, key, cut_off=cut)
    res = {"messages": messages, "score": score, "truncated": cut, "degen": degen_stats(messages)}
    ok = accepted(res)
    why = usable(res, key)
    if not ok and not why:
        why = ["degenerate"]
    solved = score["score"] == 1.0
    caused = self_caused(messages, key, solved)
    if solved:
        caused = sorted(caused + early_answer(messages, task, key), key=lambda s: s["turn"])
    return {**attempt, "score": score, "solved": solved, "accepted": ok, "why_not": why, "self_caused": caused}


def regrade(record: dict, task: dict, key: dict) -> dict:
    if "attempts" not in record:
        if not record.get("messages"):          # an error of the harness: nothing to grade
            return record
        cut = bool(record.get("truncated"))
        return {**record, "score": score_trajectory(task, record["messages"], key, cut_off=cut)}
    attempts = [regrade_attempt(a, record["messages"][0], task, key) for a in record["attempts"]]
    good = next((a for a in attempts if not a["why_not"] and not mistakes(a)), None)
    gen = {**record["generation"], "usable": good is not None}
    if good is not None:
        gen["why_not"] = []
    return {**record, "attempts": attempts, "generation": gen}


def _state(record: dict) -> str:
    if "attempts" in record:
        a = record["attempts"]
        return "demonstration" if select(a, "full") is not None else "solved, no demonstration" if any(x["solved"] for x in a) else "not solved"
    return "solved" if (record.get("score") or {}).get("score") == 1.0 else "not solved"


def _load(data: str, void: frozenset = frozenset()) -> None:
    global _KEYS, _TASKS, _VOID
    _VOID = void
    _KEYS = json.loads((Path(data) / "answer_keys.json").read_text(encoding="utf-8"))
    _TASKS = {t["id"]: t for t in json.loads((Path(data) / "tasks.json").read_text(encoding="utf-8"))}


def _one(line: str) -> tuple[str, str, str, str, str]:
    r = json.loads(line)
    if r["task_id"] in _VOID:
        new = without_attempts(r)
    else:
        new = regrade(r, _TASKS[r["task_id"]], _KEYS[r["task_id"]])
    return r["task_id"], r["template"], _state(r), _state(new), json.dumps(new, ensure_ascii=False)


def only_first_messages(path: str, look: int = 30) -> bool:
    with open(path, encoding="utf-8") as f:
        runs = [json.loads(x) for x in islice((x for x in f if x.endswith("\n")), look)]
    return bool(runs) and all("attempts" not in r and sum(m["role"] == "assistant" for m in r.get("messages") or []) <= 1 for r in runs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, nargs="+")
    ap.add_argument("--data", required=True, help="folder of the task pool the run was made with")
    ap.add_argument("--out", default=None, help="write the regraded records here; the input is never changed")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--new", default=None, help="corrected pool; only for the output of rollout.py --generation")
    args = ap.parse_args()
    args.void = frozenset(corrected_worlds(args.data, args.new)) if args.new else frozenset()
    if Path(os.environ.get("DB_BAHN_DATA") or ".").resolve() != Path(args.data).resolve():
        raise SystemExit("set DB_BAHN_DATA to the folder given with --data, or the runs are graded in another world")
    if args.out and (len(args.input) > 1 or Path(args.out).resolve() == Path(args.input[0]).resolve()):
        raise SystemExit("--out needs exactly one input and must not be the input")
    for path in args.input:
        if len(args.input) > 1:
            print(f"== {Path(path).name}", flush=True)
            if only_first_messages(path):
                print("only first messages, skipped")
                continue
        run(path, args)


def run(path: str, args: argparse.Namespace) -> None:
    before, after, moved, templates = Counter(), Counter(), Counter(), Counter()
    out = open(args.out, "w", encoding="utf-8") if args.out else None
    with open(path, encoding="utf-8") as f, ProcessPoolExecutor(args.workers, initializer=_load, initargs=(args.data, args.void)) as pool:
        lines = (x for x in f if x.endswith("\n"))          # a running generation may be in the middle of a line
        # in batches: pool.map would read the whole file at once
        batches = iter(lambda: list(islice(lines, 200)), [])
        for _, template, old, new, text in (x for batch in batches for x in pool.map(_one, batch, chunksize=4)):
            before[old] += 1
            after[new] += 1
            if old != new:
                moved[f"{old} -> {new}"] += 1
                templates[f"{template}: {old} -> {new}"] += 1
            if out:
                out.write(text + "\n")
    if out:
        out.close()
    n = max(1, sum(before.values()))
    for name in sorted(before | after):
        print(f"{name}: {before[name]} ({before[name] / n:.1%}) before, {after[name]} ({after[name] / n:.1%}) after")
    if args.void:
        print(f"attempts of {len(args.void)} tickets of the pool do not count any more, their world or answer key was corrected")
    print("changed:", dict(moved) or "nothing")
    for name, k in templates.most_common():
        print(f"  {k}  {name}")


if __name__ == "__main__":
    main()

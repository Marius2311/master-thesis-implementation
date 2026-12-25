"""
evaluation/generation_checks.py
===============================
The automatic checks of ops/night_run.sh (docs/training-data.md §7): may the next step start without a person looking at it?

    STOP    something would spoil the full generation or waste it; the night run ends here
    WARN    unusual, but no reason to stop; for the report

The limits (LIMITS) were fixed on 24 Dec 2026, before the trial. They lie far below what earlier runs of the 27B gave, so that normal
variation in 120 tasks does not stop the night: with retries 94-96% solved and 81-90% of the twin pairs complete (22 Dec), without
selection 79% solved (24 Dec). They judge the training data and the machine, never a condition of the thesis.

    PYTHONPATH=. python evaluation/generation_checks.py pool  --data POOL --out checks.json
    DB_BAHN_DATA=POOL PYTHONPATH=. python evaluation/generation_checks.py trial --data POOL --work WORK --setup SETUP --full-tasks 7965 --out checks.json
Exit code 0: go on, 1: at least one STOP. A check that cannot be computed is a STOP.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

from agent_format.harness import NOTE
from agent_format.prompt import prompt_sha
from evaluation.label_check import mistakes, self_caused, usable
from evaluation.trajectory_reward import score_trajectory

FROZEN_POOL = Path(__file__).resolve().parents[1] / "config/frozen_pool.json"
POOL_FILES = ("db.json", "tasks.json", "answer_keys.json", "split_tasks.json")

LIMITS = {                      # name: (STOP, WARN)
    "usable_share": (0.65, 0.80),          # tasks that became a demonstration
    "pairs_kept": (0.40, 0.60),            # twin pairs complete in the main training set
    "first_run_solved": (0.50, 0.65),      # the teacher without any selection
    "kind_usable": (0.25, 0.50),           # of the tasks with one kind of deviation; STOP only with at least KIND_MIN tasks
    "thinking": (0.50, 0.90),              # turns of the demonstrations that hold reasoning
    "harness_errors": (0.02, 0.0),         # from here on it is a maximum
    "context_full": (0.05, 0.0),
    "long_rows": (1.0, 0.05),              # rows of the full data set with 16,384 tokens or more; only the training limit follows from it
    "hours": (96, 36),                     # of the full generation, if all slots stay busy
}
KIND_MIN = 8
_THINK = re.compile(r"<think>\s*\S.*?</think>", re.S)


class Checks(list):
    """(level, name, text); level is ok, WARN or STOP."""

    def least(self, name: str, value: float | None, text: str, stop: bool = True) -> None:
        low, warn = LIMITS[name]
        bad = value is None or value < low
        self.append(("STOP" if bad and stop else "WARN" if bad or value < warn else "ok", name, f"{text}; stop below {low:.0%}"))

    def most(self, name: str, value: float, text: str, limit: str = "") -> None:
        high, warn = LIMITS[name]
        self.append(("STOP" if value > high else "WARN" if value > warn else "ok", name, f"{text}; {limit or f'stop above {high:.0%}'}"))

    def must(self, name: str, good: bool, text: str) -> None:
        self.append(("ok" if good else "STOP", name, text))

    @property
    def stopped(self) -> bool:
        return any(level == "STOP" for level, _, _ in self)


def _share(a: int, b: int) -> float | None:
    return a / b if b else None


def _json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def pool_sha(data: Path) -> str:
    h = hashlib.sha256()
    for n in POOL_FILES:
        h.update((data / n).read_bytes())
    return h.hexdigest()


def check_pool(data: Path, frozen: dict) -> Checks:
    """The full pool: the sizes, no overlap between training and measurement, whole pairs, and the hash of the pool that was tested."""
    out = Checks()
    splits, keys = _json(data / "split_tasks.json"), _json(data / "answer_keys.json")
    tickets = {t["id"]: t["ticket"] for t in _json(data / "tasks.json")}
    sizes = {s: len(splits.get(s, ())) for s in frozen["sizes"]}
    out.must("pool_sizes", sizes == frozen["sizes"], f"tasks per split {sizes}, expected {frozen['sizes']}")
    out.must("pool_keys", all(t in keys and t in tickets for ids in splits.values() for t in ids), "every task has a ticket and an answer key")

    held = {t for s in ("test", "dev") for t in splits[s]}
    train = {t for s in splits if s.endswith(("_train", "_clean")) for t in splits[s]}
    same = held & train or {tickets[t] for t in held if t in tickets} & {tickets[t] for t in train if t in tickets}
    out.must("pool_overlap", not same, f"{len(same)} tickets stand in training and in dev or test")
    where = defaultdict(set)
    for s in frozen["sizes"]:
        for t in splits.get(s, ()):
            if pair := keys.get(t, {}).get("pair_id"):
                where[pair].add(s)
    out.must("pool_pairs", all(len(s) == 1 for s in where.values()), "both tickets of a pair stand in the same split")
    out.must("pool_held_out", not any(d.get("held_out") for t in train | set(splits["dev"]) for d in keys.get(t, {}).get("deviations") or []),
             "the deviations kept for the test stand only in the test")
    sha = pool_sha(data)
    out.append(("ok" if sha == frozen["sha256"] else "WARN", "pool_hash", f"sha256 {sha[:16]}, the pool tested before has {frozen['sha256'][:16]}"))
    return out


def check_demonstrations(records: list[dict], keys: dict, tasks: dict, rows: dict[str, list[dict]]) -> list[str]:
    """Grades every training example again from its messages, without believing what the generation wrote. Returns the faults."""
    faults, by_task = [], {r["task_id"]: r for r in records}
    ids = {v: {r["_meta"]["task_id"] for r in rs} for v, rs in rows.items()}
    if ids["outcome_only"] - ids["full"]:
        faults.append("the outcome-only set holds tasks that the main training set does not")
    for v, rs in rows.items():
        for t, i in sorted({(r["_meta"]["task_id"], r["_meta"]["attempt"]) for r in rs}):
            rec, key = by_task.get(t) or {}, keys[t]
            if i >= len(rec.get("attempts") or ()):
                faults.append(f"{v} {t}: the generation holds no such run")
                continue
            msgs = [rec["messages"][0], *rec["attempts"][i]["messages"]]
            score = score_trajectory(tasks[t], msgs, key)
            why = [] if score["score"] == 1.0 else ["not_solved"]
            if v == "full":
                why = usable({"messages": msgs, "score": score}, key) + [m["type"] for m in mistakes({"self_caused": self_caused(msgs, key)})]
            faults += [f"{v} {t}: {w}" for w in why]
        for r in rs:
            if r["messages"][0]["role"] != "system" or not any(m["role"] == "assistant" for m in r["messages"]):
                faults.append(f"{v} {r['_meta']['task_id']}: no system prompt or no answer")
    return faults


def check_generation(records: list[dict], keys: dict, tasks: dict, rows: dict[str, list[dict]], result: dict, setup: dict,
                     full_tasks: int, slots: int, bytes_written: int, bytes_free: int) -> Checks:
    out, n = Checks(), len(records)
    errors = [r for r in records if "attempts" not in r]
    good = [r for r in records if (r.get("generation") or {}).get("usable")]

    # 1. does every run show the model exactly the chosen setup?
    flags = dict(zip(setup["rollout_flags"][::2], setup["rollout_flags"][1::2]))
    want = {f[2:].replace("-", "_"): float(flags[f]) for f in ("--temperature", "--top-p", "--top-k", "--presence-penalty")}
    other = [r["task_id"] for r in records if "attempts" in r and not (
        prompt_sha(r["messages"][0]["content"]) == setup["prompt_sha"]
        and prompt_sha(r["messages"][1].get(NOTE) or "") == setup["ticket_note_sha"]
        and all(float(r["gen_params"][k]) == v for k, v in want.items())
        and set(r.get("harness") or ()) == set(setup["changes"]))]
    out.must("setup", not other, f"{len(other)} of {n} tasks ran with another prompt, rule or sampling than the chosen setup")

    # 2. are the training examples what they claim to be?
    faults = check_demonstrations(records, keys, tasks, rows)
    out.must("demonstrations", bool(rows["full"]) and not faults,
             f"{len({r['_meta']['task_id'] for r in rows['full']})} demonstrations graded again, {len(faults)} faults {faults[:3] or ''}".strip())
    turns = [m["content"] for r in rows["full"] for m in r["messages"] if m["role"] == "assistant"]
    out.least("thinking", _share(sum(bool(_THINK.search(c)) for c in turns), len(turns)),
              f"{sum(bool(_THINK.search(c)) for c in turns)} of {len(turns)} turns of the demonstrations hold reasoning")

    # 3. is the yield high enough?
    out.least("usable_share", _share(len(good), n), f"{len(good)} of {n} tasks became a demonstration")
    sets = result["training_sets"]
    out.least("pairs_kept", _share(sets["pairs_kept"], sets["pairs_in"]), f"{sets['pairs_kept']} of {sets['pairs_in']} twin pairs complete")
    first = result["first_free_run"]
    out.least("first_run_solved", _share(first["solved"], first["n"]), f"{first['solved']} of {first['n']} tasks solved at the first try")
    for kind, value in result["usable_by_kind"].items():
        a, b = map(int, value.split("/"))
        out.least("kind_usable", _share(a, b), f"{kind}: {a} of {b} tasks became a demonstration", stop=b >= KIND_MIN)

    # 4. do harness and server hold?
    out.most("harness_errors", len(errors) / max(1, n), f"{len(errors)} of {n} tasks ended with an error of our own code")
    full = [r for r in records if any("HTTP 4" in str(a["finish_reason"]) for a in r.get("attempts") or [])]
    out.most("context_full", len(full) / max(1, n), f"{len(full)} of {n} tasks had a request the server refused (mostly: too long)")
    parts = [v for k, v in result["token_check"].items() if k.startswith("full_")]
    long, total = sum(p["over_limit"]["16384"] for p in parts), sum(p["traces"] for p in parts)
    out.most("long_rows", long / max(1, total),
             f"{long} of {total} training examples have 16,384 tokens or more, the longest {max(p['length_max'] for p in parts)}", limit="only a warning")

    # 5. does the full run fit into the time and onto the disk?
    hours = sum(r["wall_s"] for r in records) / max(1, n) * full_tasks / slots / 3600
    out.most("hours", hours, f"about {hours:.0f} h for {full_tasks} tasks with {slots} at a time", limit=f"stop above {LIMITS['hours'][0]} h")
    need = 2.5 * bytes_written / max(1, n) * full_tasks + 5e9      # traces, the training sets made from them, a reserve
    out.must("disk", need < bytes_free, f"about {need / 1e9:.0f} GB needed, {bytes_free / 1e9:.0f} GB free")
    return out


def load_and_check(data: Path, work: Path, setup: dict, full_tasks: int) -> Checks:
    def lines(p: Path) -> list[dict]:
        with open(p, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    result = _json(work / "result.json")
    rows = {v: [r for part in ("train", "val") for r in lines(work / "sft" / f"{v}_{part}.jsonl")] for v in ("full", "outcome_only")}
    traces = work / "traces_sft.jsonl"
    return check_generation(lines(traces), _json(data / "answer_keys.json"), {t["id"]: t for t in _json(data / "tasks.json")}, rows, result,
                            setup, full_tasks, int(result["concurrency"]), traces.stat().st_size, shutil.disk_usage(work).free)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("pool", "trial"))
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--work", type=Path)
    ap.add_argument("--setup", type=Path)
    ap.add_argument("--full-tasks", type=int, default=7965)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    from sdg_pipeline.db_bahn.tau2_domain.environment import DATA_DIR
    if a.what == "trial" and DATA_DIR.resolve() != a.data.resolve():       # the runs would be graded against another world
        ap.error(f"DB_BAHN_DATA must name the pool {a.data}, not {DATA_DIR}")
    try:
        out = check_pool(a.data, _json(FROZEN_POOL)) if a.what == "pool" else load_and_check(a.data, a.work, _json(a.setup), a.full_tasks)
    except Exception as e:      # an unreadable result must not count as a good one
        out = Checks([("STOP", "unreadable", f"a check could not be computed: {type(e).__name__}: {e}")])
    for level, name, text in out:
        print(f"{level:4} {name}: {text}")
    if a.out:
        a.out.write_text(json.dumps([dict(zip(("level", "name", "text"), c)) for c in out], indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return int(out.stopped)


if __name__ == "__main__":
    sys.exit(main())

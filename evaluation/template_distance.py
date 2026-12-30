"""
evaluation/template_distance.py
===============================
How different are the new templates of `test_new` from the ones used in training, and are their tickets harder on paper
(docs/new-templates.md)? CPU only, reads answer keys and tickets, no model and no run.

    PYTHONPATH=. python evaluation/template_distance.py --data NEW_POOL [--out distance.json]

Distance of a ticket: its reference path is written as the sequence of tools (repeats of a tool in a row count once, so three
trains instead of two make no difference) and compared with every path in `sft_train` by the edit distance, divided by the
length of the longer path. 0: a training ticket has the same sequence; 1: nothing in common. The same number for the
normal test tickets is the yardstick. Only tickets without a deviation are compared, because a deviation changes the path itself.
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path


def path(key: dict) -> tuple[str, ...]:
    out: list[str] = []
    for c in key["oracle_calls"]:
        if not out or out[-1] != c["name"]:
            out.append(c["name"])
    return tuple(out)


def distance(a: tuple, b: tuple) -> float:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1] / max(len(a), len(b), 1)


def nearest(p: tuple, known: dict[tuple, Counter]) -> tuple[float, str, tuple]:
    d, q = min((distance(p, q), q) for q in known)
    return d, known[q].most_common(1)[0][0], q


def difficulty(ks: list[dict]) -> dict:
    s = [k["structure"] for k in ks]
    return {"tickets": len(ks), "calls": st.mean(len(k["oracle_calls"]) for k in ks), "tools": st.mean(len(set(c["name"] for c in k["oracle_calls"])) for k in ks),
            **{f: st.mean(x[f] for x in s) for f in ("chain", "conditions", "constraints", "lookups")},
            "changes": st.mean(sum(c["name"] in ("assign_crew", "schedule_maintenance", "set_maintenance_status") for c in k["oracle_calls"]) for k in ks),
            "facts": st.mean(k["n_facts"] for k in ks), "goal_only": st.mean(k["goal_only"] for k in ks),
            "verdict": st.mean(bool(k["status"]) for k in ks)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    load = lambda n: json.loads((args.data / f"{n}.json").read_text(encoding="utf-8"))      # noqa: E731
    keys, splits = load("answer_keys"), load("split_tasks")
    for t in load("tasks"):
        keys[t["id"]]["n_facts"] = len(t["evaluation_criteria"]["communicate_info"] or [])
    clean = {s: [keys[i] for i in splits[s] if keys[i]["twin_role"] != "manipulated"] for s in ("sft_train", "test", "test_new")}
    known: dict[tuple, Counter] = defaultdict(Counter)
    for i in splits["sft_train"] + splits["rl_train"]:
        if keys[i]["twin_role"] != "manipulated":
            known[path(keys[i])][keys[i]["template"]] += 1
    out: dict = {"distance": {}, "difficulty": {s: difficulty(ks) for s, ks in clean.items()}}
    for s in ("test", "test_new"):
        got = [(k["template"], *nearest(path(k), known)) for k in clean[s]]
        by = defaultdict(list)
        for t, d, near, _ in got:
            by[t].append((d, near))
        out["distance"][s] = {"mean": st.mean(x[1] for x in got), "same_sequence": st.mean(x[1] == 0 for x in got),
                              "templates": {t: {"mean": st.mean(d for d, _ in v), "same_sequence": st.mean(d == 0 for d, _ in v),
                                                "nearest": Counter(n for _, n in v).most_common(2)} for t, v in sorted(by.items())}}
    out["difficulty_new"] = {t: difficulty([k for k in clean["test_new"] if k["template"] == t]) for t in sorted({k["template"] for k in clean["test_new"]})}
    for s, d in out["distance"].items():
        print(f"{s:9s} mean distance {d['mean']:.2f}, same sequence of tools as a training ticket: {d['same_sequence']:.0%}")
    for t, d in out["distance"]["test_new"]["templates"].items():
        print(f"  {t:34s} {d['mean']:.2f}  same {d['same_sequence']:4.0%}  nearest {d['nearest']}")
    for s, d in {**out["difficulty"], **out["difficulty_new"]}.items():
        print(f"{s:34s} " + "  ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}" for k, v in d.items()))
    if args.out:
        args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

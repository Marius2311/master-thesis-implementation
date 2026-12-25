"""
evaluation/generation_losses.py
===============================
Which training tickets did not become a training example, and is there a pattern? Read only: it reads the traces of a
generation (also a running one) and prints a short text to send back. It describes the data generation, not the model.

    PYTHONPATH=. python evaluation/generation_losses.py --traces WORK/traces_sft.jsonl --data POOL_DIR

Every finished task gets exactly one outcome (REASONS). A pair is in the main training set if both sides have a demonstration
("ok" or "no_free_run"), the rule of data_pipeline/build_sft_variants.py, whose `select` is used here. There are no difficulty levels in the pool; the number of
tool calls of the reference solution stands in for the length of a task.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from data_pipeline.build_sft_variants import select

REASONS = {
    "ok": "became an example for both training sets",
    "no_free_run": "good demonstration exists, only the run for the outcome-only set is missing",
    "own_mistake": "solved with correct checks, but only with a mistake of the teacher in it",
    "bad_checks": "solved in a valid format, but with a wrong or missing check",
    "bad_format": "solved, but only in an invalid format",
    "never_solved": "no attempt solved it",
    "error": "error of our own code",
}


def outcome(record: dict) -> str:
    attempts = record.get("attempts") or []
    if not attempts:
        return "error"
    if select(attempts, "full") is not None:
        return "ok" if select(attempts, "outcome_only") is not None else "no_free_run"
    if any(not a["why_not"] for a in attempts):
        return "own_mistake"
    solved = [a for a in attempts if a["solved"]]
    if not solved:
        return "never_solved"
    return "bad_format" if all("format_invalid" in a["why_not"] for a in solved) else "bad_checks"


def slim(record: dict, key: dict) -> dict:
    """What the report needs of a record; the traces themselves are too large to keep."""
    attempts, why = record.get("attempts") or [], outcome(record)
    solved = [a for a in attempts if a["solved"]]
    codes: set[str] = set()
    if why in ("bad_checks", "bad_format"):
        codes = set(min(solved, key=lambda a: len(a["why_not"]))["why_not"])
    elif why == "own_mistake":
        codes = {s["type"] for a in attempts if not a["why_not"] for s in a["self_caused"]}
    elif why == "never_solved":       # how its attempts ended
        codes = {"every attempt gave a wrong result" if all(a["finish_reason"] == "final_answer" for a in attempts)
                 else "some attempts stopped, no valid next turn found" if any(a["finish_reason"] == "turn_rejected" for a in attempts)
                 else "other end: " + ", ".join(sorted({a["finish_reason"].split(":")[0] for a in attempts}))}
    return {"task": record["task_id"], "why": why, "codes": codes, "template": key["template"], "pair": key.get("pair_id"),
            "group": "goal-only" if key["goal_only"] else "detailed",
            "side": "with deviation" if key.get("deviations") else "normal",
            "kinds": sorted({d["kind"] for d in key.get("deviations") or []}),
            "recipes": sorted({d["recipe"] for d in key.get("deviations") or []}),
            "n_dev": len(key.get("deviations") or []), "calls": key["expected_calls"],
            "minutes": (record.get("wall_s") or 0) / 60,
            "rejected": Counter(x for a in attempts for t in a["rejected"] for x in t["reasons"])}


def _calls(n: int) -> str:
    return "1-3 calls" if n <= 3 else "4-5 calls" if n <= 5 else "6-8 calls" if n <= 8 else "9+ calls"


def _table(title: str, groups: dict[str, list[dict]], order=None, limit: int | None = None) -> list[str]:
    names = [w for w in REASONS if w != "ok"]
    out = [f"\n{title}", f"  {'':34s}{'tasks':>6s}{'demo':>6s}{'both':>6s}  " + " ".join(f"{w:>12s}" for w in names)]
    rows = sorted(groups.items(), key=order or (lambda kv: kv[0]))
    for name, xs in rows[:limit]:
        c, n = Counter(x["why"] for x in xs), len(xs)
        out.append(f"  {name[:33]:34s}{n:6d}{(c['ok'] + c['no_free_run']) / n:6.0%}{c['ok'] / n:6.0%}  " + " ".join(f"{c[w] or '.':>12}" for w in names))
    return out


def _by(rows: list[dict], field) -> dict[str, list[dict]]:
    out = defaultdict(list)
    for x in rows:
        v = field(x)
        for name in v if isinstance(v, list) else [v]:
            out[name].append(x)
    return out


def losses(rows: list[dict], window: int = 200) -> str:
    n = len(rows)
    if not n:
        return "no finished task yet"
    c = Counter(x["why"] for x in rows)
    out = [f"{n} tasks finished", *(f"  {c[w]:5d} {c[w] / n:6.1%}  {w}: {text}" for w, text in REASONS.items())]

    pairs = [p for name, p in _by([x for x in rows if x["pair"]], lambda x: x["pair"]).items() if len(p) == 2]
    lost = [sorted((x for x in p if x["why"] != "ok"), key=lambda x: x["side"]) for p in pairs]
    lost = [p for p in lost if p]
    kept = {x["task"] for p in pairs if all(y["why"] in ("ok", "no_free_run") for y in p) for x in p}
    main = sum(all(x["why"] in ("ok", "no_free_run") for x in p) for p in pairs)
    out.append(f"\npairs: {main} of {len(pairs)} complete in the main training set, {len(pairs) - len(lost)} of them also in the outcome-only set")
    for text, k in Counter("only the run for the outcome-only set is missing" if all(x["why"] == "no_free_run" for x in p)
                           else "both sides failed" if len(p) == 2 else f"only the side {p[0]['side']} failed"
                           for p in lost).most_common():
        out.append(f"  {k:5d}  lost: {text}")

    out.append("\n'demo' = share with a good demonstration, 'both' = share usable for both training sets; then the number of lost tasks")
    out += _table("by ticket text", _by(rows, lambda x: x["group"]))
    out += _table("by side of the pair", _by(rows, lambda x: x["side"]))
    out += _table("by number of deviations", _by(rows, lambda x: str(x["n_dev"])))
    out += _table("by kind of deviation", _by(rows, lambda x: x["kinds"]))
    out += _table("by recipe of the deviation", _by(rows, lambda x: x["recipes"]))
    out += _table("by length of the reference solution", _by(rows, lambda x: _calls(x["calls"])))
    good = lambda kv: (sum(x["why"] == "ok" for x in kv[1]) / len(kv[1]), kv[0])   # noqa: E731
    out += _table("the 20 templates with the lowest share", _by(rows, lambda x: x["template"]), good, 20)

    out.append("\ndetails of the lost tasks")
    for w in ("own_mistake", "bad_checks", "bad_format", "never_solved"):
        if part := [x for x in rows if x["why"] == w]:
            out.append(f"  {w} ({len(part)}): " + "; ".join(f"{k} {v}" for k, v in Counter(y for x in part for y in x["codes"]).most_common(8)))
    bad = [x for x in rows if x["why"] not in ("ok", "no_free_run")]
    if bad:
        out.append("  turns thrown away in them, by reason: "
                   + "; ".join(f"{k} {v}" for k, v in sum((x["rejected"] for x in bad), Counter()).most_common(8)))

    out.append("\ndoes dropping the lost pairs shift the data? (finished pairs, before and after)")
    both = [x for p in pairs for x in p]
    for name, xs in (("before", both), ("after", [x for x in both if x["task"] in kept])):
        if xs:
            share = {k: len(v) / len(xs) for k, v in sorted(_by(xs, lambda x: _calls(x["calls"])).items())}
            out.append(f"  {name:7s}{len(xs):6d} tasks, goal-only {sum(x['group'] == 'goal-only' for x in xs) / len(xs):.0%}, mean "
                       f"{sum(x['calls'] for x in xs) / len(xs):.2f} calls, {len({x['template'] for x in xs})} templates, "
                       + ", ".join(f"{k} {v:.0%}" for k, v in share.items()))

    out.append("\nspeed and the automatic stop (it ends the run below 50% 'demo' in 200 tasks in a row)")
    for g, xs in sorted(_by(rows, lambda x: x["group"]).items()):
        out.append(f"  {g}: {sum(x['minutes'] for x in xs) / len(xs):.1f} minutes per task")
    demo = [x["why"] in ("ok", "no_free_run") for x in rows]
    if n >= window:
        out.append(f"  lowest share in {window} tasks in a row so far: {min(sum(demo[i:i + window]) for i in range(n - window + 1)) / window:.0%}")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True)
    ap.add_argument("--data", required=True, help="folder of the task pool the run used")
    args = ap.parse_args()
    keys = json.loads((Path(args.data) / "answer_keys.json").read_text(encoding="utf-8"))
    rows = []
    with open(args.traces, encoding="utf-8") as f:
        for line in f:
            if line.endswith("\n"):        # a running generation may be in the middle of a line
                r = json.loads(line)
                rows.append(slim(r, keys[r["task_id"]]))
    print(losses(rows))


if __name__ == "__main__":
    main()

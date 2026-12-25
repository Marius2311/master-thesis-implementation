"""
evaluation/repeated_failures.py
===============================
Finds tickets whose attempts keep failing in the same way. A strong teacher that fails eleven times with the same result
points to the ticket, the answer key or a check that is too strict, rather than to the teacher. Only a list of suspects: each
one has to be read (evaluation/lost_tickets.py), and a real error of the teacher stays as it is. Read only.

    PYTHONPATH=. python evaluation/repeated_failures.py --traces WORK/traces_sft.jsonl --data POOL_DIR

1. Tickets with at least MIN_SAME finished attempts of which SHARE end in the same rejected result, grouped by template.
2. Over ALL finished attempts, also of tickets that were solved in the end: what the checks for invented values rejected and
   which required words were missing. This shows a check that only fails now and then.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from evaluation.label_check import mistakes
from evaluation.lost_tickets import _calls, _failed, _short, outcome
from evaluation.trajectory_reward import WRITE_TOOLS, _answer_text, missing_facts

MIN_SAME, SHARE = 3, 0.8


def _general(text: str) -> str:
    """Without the values of the ticket, so that tickets of a template can be compared."""
    text = re.sub(r"\b(?:MA|WO|AS)-[\d-]+|\b(?:ICE|IC|EC|ECE|RJ|EN) \d+|\b[\w]+-9\d{3}\b", "<id>", text)
    return re.sub(r"\d{4}-\d\d-\d\d(?: \d\d?:\d\d)?|\b\d\d?:\d\d\b|\b\d+(?= min\b)", "<value>", text)


def _changes(attempt: dict) -> str:
    calls = [re.sub(r" -> .*", " -> refused", c) for c in _calls(attempt["messages"]) if c.split("(")[0] in WRITE_TOOLS]
    return "; ".join(_general(c) for c in calls) or "none"


def signature(attempt: dict, facts: list[str]) -> str | None:
    """How a finished attempt was rejected; None if it was not finished or is fine."""
    if attempt["finish_reason"] != "final_answer":
        return None
    if attempt["solved"]:
        if attempt["why_not"]:
            return f"solved, faults: {', '.join(attempt['why_not'])}"
        own = sorted({m["type"] for m in mistakes(attempt)})
        return f"solved, mistakes: {', '.join(own)}" if own else None
    lost = missing_facts(facts, _answer_text(attempt["messages"]))
    # not the value of a missing name or id, but the fixed words of the rules
    words = sorted({w if w in FIXED else "<a value>" for w in lost})
    return f"failed: {_failed(attempt)} | changes: {_changes(attempt)}" + (f" | missing: {', '.join(words)}" if words else "")


FIXED = {"not found", "not possible", "needs approval", "already", "not changed", "on time", "no cause recorded", "no position report"}


def repeated(record: dict, facts: list[str]) -> tuple[str, int, int] | None:
    """(signature, how often, finished attempts) if nearly all finished attempts of a lost ticket were rejected alike."""
    if outcome(record) == "ok":
        return None
    done = [a for a in record["attempts"] if a["finish_reason"] == "final_answer"]
    seen = Counter(s for a in done if (s := signature(a, facts)))
    if not seen:
        return None
    text, n = seen.most_common(1)[0]
    return (text, n, len(done)) if n >= MIN_SAME and n >= SHARE * len(done) else None


def _facts(task: dict) -> list[str]:
    return [str(x) for x in (task.get("evaluation_criteria") or {}).get("communicate_info") or []]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True)
    ap.add_argument("--data", required=True, help="folder of the task pool the run used")
    args = ap.parse_args()
    tasks = {t["id"]: t for t in json.loads((Path(args.data) / "tasks.json").read_text(encoding="utf-8"))}
    total, lost, groups = Counter(), Counter(), defaultdict(list)
    finished, invented, missing, required = 0, defaultdict(set), Counter(), Counter()
    tokens: Counter = Counter()
    with open(args.traces, encoding="utf-8") as f:
        for line in f:
            if not line.endswith("\n"):        # a running generation may be in the middle of a line
                continue
            r = json.loads(line)
            if not r.get("attempts"):
                continue
            facts, template = _facts(tasks[r["task_id"]]), r["template"]
            total[template] += 1
            lost[template] += outcome(r) != "ok"
            if hit := repeated(r, facts):
                groups[template, hit[0]].append((r["task_id"], hit[1], hit[2]))
            for a in r["attempts"]:
                if a["finish_reason"] != "final_answer":
                    continue
                finished += 1
                gone = missing_facts(facts, _answer_text(a["messages"]))
                for w in facts:
                    name = w if w in FIXED else "<a value>"
                    required[name] += 1
                    missing[name] += w in gone
                for tok in re.findall(r"'([^']+)'", str(a["score"].get("error") or "").partition("ungrounded_tokens:")[2]):
                    tokens[tok] += 1
                    invented[tok].add(r["task_id"])
    n = sum(map(len, groups.values()))
    print(f"{sum(total.values())} tickets, {sum(lost.values())} without a demonstration, {n} of them rejected in the same way every time\n")
    for (template, text), hits in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        print(f"{template}: {len(hits)} tickets ({lost[template]} lost of {total[template]})\n    {_short(text, 330)}")
        print("    e.g. " + ", ".join(f"{t} ({k} of {m})" for t, k, m in hits[:3]))
    print(f"\nall {finished} finished attempts: values rejected as invented (attempts, tickets)")
    print("    " + ("; ".join(f"{t} {k} ({len(invented[t])})" for t, k in tokens.most_common(15)) or "none"))
    print("required words that were missing (missing / required)")
    print("    " + "; ".join(f"{w} {missing[w]}/{required[w]}" for w in sorted(required, key=lambda w: -missing[w] / required[w])))


if __name__ == "__main__":
    main()

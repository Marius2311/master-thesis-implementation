"""
evaluation/lost_tickets.py
==========================
The lost training tickets of a generation as short text: what the ticket asked, what the reference solution expects, and what
the teacher did instead. To judge whether the teacher, the ticket or the answer key is wrong. Read only, also during a run.

    PYTHONPATH=. python evaluation/lost_tickets.py --traces WORK/traces_sft.jsonl --data POOL_DIR [--templates a,b] [--per-template 3]

At the end one line per template: why its finished attempts were not accepted (failed parts of the grading, missing words, checks, format,
own mistakes); one attempt can have several reasons. Tickets that only lack the run for the outcome-only set are left out: nothing went
wrong in them.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from agent_format.parser import parse_trace
from data_pipeline.common import args_dict
from evaluation.label_check import mistakes
from evaluation.trajectory_reward import _final_answer, missing_facts
from sdg_pipeline.db_bahn.action_injection import MARK
from sdg_pipeline.db_bahn.rollout import _WRITE_TOOLS


def outcome(record: dict) -> str:
    attempts = record.get("attempts") or []
    if any(not a["why_not"] for a in attempts):
        return "ok" if any(not a["why_not"] and not mistakes(a) for a in attempts) else "only with a mistake"
    if not any(a["solved"] for a in attempts):
        return "never solved"
    return "solved, but format or checks are wrong"


def _short(x, n: int) -> str:
    x = " ".join(str(x).split())
    return x if len(x) <= n else x[:n] + " ..."


def _call(name: str, args: dict) -> str:
    return f"{name}({', '.join(str(v) for v in args.values())})"


def _calls(messages: list[dict]) -> list[str]:
    result = {m.get("tool_call_id"): m.get("content") or "" for m in messages if m.get("role") == "tool"}
    out = []
    for m in messages:
        altered = {x["call_id"] for x in m.get(MARK) or []}
        for c in m.get("tool_calls") or []:
            f, r = c["function"], result.get(c.get("id"), "")
            text = _call(f["name"], args_dict(f.get("arguments"))) + (" [altered by the harness]" if c.get("id") in altered else "")
            if "error" in r[:40].lower() or "not found" in r[:200] or "rejected" in r[:200]:
                text += f" -> {_short(r, 130)}"
            out.append(text)
    return out


def _failed(attempt: dict) -> str:
    comp = attempt["score"].get("components") or {}
    return ", ".join(k for k, v in comp.items() if v is False) or "-"


def reasons(attempt: dict, facts: list[str]) -> set[str]:
    """Why one attempt is no demonstration, in short words."""
    if attempt["finish_reason"] != "final_answer":
        return {attempt["finish_reason"].split(":")[0]}
    out = {k for k, v in (attempt["score"].get("components") or {}).items() if v is False}
    if "communicate" in out:
        lost = missing_facts(facts, _final_answer(attempt["messages"]))
        out = out - {"communicate"} | {"without " + re.sub(r"\b[\w-]*\d[\w:-]*", "<value>", x) for x in lost}
    return out | {w for w in attempt["why_not"] if w != "not_solved"} | {f"own mistake: {m['type']}" for m in mistakes(attempt)}


def show(record: dict, key: dict, task: dict) -> list[str]:
    system, attempts = record["messages"][0], record["attempts"]
    facts = [str(x) for x in (task.get("evaluation_criteria") or {}).get("communicate_info") or []]
    out = [f"\n### {record['task_id']}: {outcome(record)}", f"ticket: {_short(task['ticket'], 700)}",
           "expected changes: " + ("; ".join(_call(c["name"], c["arguments"]) for c in key["oracle_calls"] if c["name"] in _WRITE_TOOLS) or "none")
           + f" | words: {', '.join(facts)}" + (" | other people or dates are right too" if key.get("choices") else "")]
    for d in key.get("deviations") or []:
        ev = {k: v for k, v in (d.get("evidence") or {}).items() if k != "type"}
        out.append(f"deviation: {d['recipe']} at {_call(d['trigger']['tool'], d['trigger']['match'])} {_short(json.dumps(ev, ensure_ascii=False), 200)}")
    ends = Counter()
    for a in attempts:
        final = _final_answer(a["messages"]) if a["finish_reason"] == "final_answer" else ""
        lost = missing_facts(facts, final) if final else []
        writes = [c for c in _calls(a["messages"]) if c.split("(")[0] in _WRITE_TOOLS]
        ends[f"{a['finish_reason'].split(':')[0]}, {'solved' if a['solved'] else 'failed: ' + _failed(a)}, changes: "
             f"{'; '.join(writes) or 'none'}" + (f", missing words: {', '.join(lost)}" if lost else "")] += 1
    out += [f"  {n}x {_short(text, 420)}" for text, n in ends.most_common(5)]
    if rejected := Counter(x for a in attempts for t in a["rejected"] for x in t["reasons"]):
        out.append(f"turns thrown away: {dict(rejected.most_common(4))}")
    # the closest attempt in full: the fewest faults, finished ones first
    best = min(attempts, key=lambda a: (len(a["why_not"]), a["finish_reason"] != "final_answer"))
    codes = Counter(e.code for e in parse_trace([system, *best["messages"]]).format_errors)
    out.append(f"closest attempt ({best['kind']}): faults {best['why_not']}"
               + (f", format {dict(codes)}" if codes else "") + (f", mistakes {[m['type'] for m in mistakes(best)]}" if mistakes(best) else ""))
    out += [f"    {i}. {c}" for i, c in enumerate(_calls(best["messages"]), 1)]
    out.append(f"    answer: {_short(_final_answer(best['messages']), 500) if best['finish_reason'] == 'final_answer' else '(none)'}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True)
    ap.add_argument("--data", required=True, help="folder of the task pool the run used")
    ap.add_argument("--templates", default="", help="only these templates, separated by commas")
    ap.add_argument("--per-template", type=int, default=3, help="at most so many tickets per template")
    args = ap.parse_args()
    pool, only = Path(args.data), set(filter(None, args.templates.split(",")))
    keys = json.loads((pool / "answer_keys.json").read_text(encoding="utf-8"))
    tasks = {t["id"]: t for t in json.loads((pool / "tasks.json").read_text(encoding="utf-8"))}
    shown: Counter = Counter()
    seen: Counter = Counter()
    why: dict[str, Counter] = defaultdict(Counter)
    with open(args.traces, encoding="utf-8") as f:
        for line in f:
            if not line.endswith("\n"):        # a running generation may be in the middle of a line
                continue
            r = json.loads(line)
            template = r["template"]
            if only and template not in only or not r.get("attempts"):
                continue
            seen[template] += 1
            if outcome(r) == "ok":
                continue
            shown[template] += 1
            facts = [str(x) for x in tasks[r["task_id"]]["evaluation_criteria"].get("communicate_info") or []]
            for a in r["attempts"]:
                why[template].update(reasons(a, facts) or {"nothing"})
                why[template]["attempts"] += 1
            if shown[template] <= args.per_template:
                print("\n".join(show(r, keys[r["task_id"]], tasks[r["task_id"]])))
    print("\nlost tickets per template, and what was wrong in their attempts:")
    for t, n in shown.most_common():
        print(f"  {t}: {n} of {seen[t]} tickets, {why[t].pop('attempts')} attempts: " + ", ".join(f"{w} {k}" for w, k in why[t].most_common(9)))


if __name__ == "__main__":
    main()

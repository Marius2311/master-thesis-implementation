"""
evaluation/failed_answers.py
============================
What do the answers say that one check refuses? For the decision whether a check measures the behaviour or only a phrase. Read
only and without a model, also during a run; prints a short text to send back.

    PYTHONPATH=. python evaluation/failed_answers.py --traces traces.jsonl --data POOL_DIR [--tickets id,id] [--show 6]

Only finished attempts of all tickets count, solved or not. One example per ticket is shown. Sections:
  1. "not changed" is required and missing, one row per other wording, and whether everything else was right
  2. "needs approval" is required: whom did the teacher assign instead (home base, shift, other trains)
  3. somebody unsuitable is named in an answer that is itself the choice
  4. values refused as invented, with the words around them
  5. the closing answers of --tickets
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from agent_format.spec import answer_text
from data_pipeline.common import args_dict
from evaluation.coverage import read
from evaluation.trajectory_reward import _final_answer, missing_facts

# other ways to say that a change did not happen
WORDINGS = {
    "not possible": r"not possible", "denied": r"denied", "not authorised": r"(not|un)\s*authori[sz]ed",
    "could not / cannot be": r"(could|can)\s*not be|couldn't be|can't be", "was not / were not": r"(was|were|is|are|has|have) not (been )?",
    "refused / rejected": r"refused|rejected", "no change": r"no changes?\b", "unchanged": r"unchanged|remains?\b",
}


def flat(x: str, n: int = 420) -> str:
    x = " ".join(x.split())
    return x if len(x) <= n else x[:n] + " ..."


def failed(a: dict) -> set[str]:
    return {k for k, v in (a["score"].get("components") or {}).items() if v is False}


def assigned(messages: list[dict]) -> list[dict]:
    """Everybody the attempt assigned, with what its own lookups said about the person."""
    text: dict[str, dict] = {}
    result = {m.get("tool_call_id"): m.get("content") or "" for m in messages if m.get("role") == "tool"}
    out = []
    for m in messages:
        for c in m.get("tool_calls") or []:
            f, r = c["function"], result.get(c.get("id"), "")
            args = args_dict(f.get("arguments"))
            try:
                obs = json.loads(r)
            except ValueError:
                continue
            if f["name"] == "search_employees":
                for h in obs.get("hits") or [] if isinstance(obs, dict) else []:
                    text.setdefault(h["employee_id"], {}).update(base=h["home_base"], shift=h["shift"], filters=args)
            elif f["name"] == "get_employee_details" and isinstance(obs, dict) and "home_base" in obs:
                text.setdefault(obs["employee_id"], {}).update(base=obs["home_base"], shift=obs["shift"])
            elif f["name"] == "assign_crew":
                out.append({"who": args.get("employee_id"), "train": args.get("train_number"), "refused": "error" in r[:40].lower(),
                            **text.get(args.get("employee_id"), {})})
    return out


def times(messages: list[dict]) -> str:
    """Departure and arrival of the trains the attempt looked up."""
    found = {}
    for m in messages:
        if m.get("role") == "tool" and '"departure"' in (m.get("content") or "") and '"stops"' in m["content"]:
            try:
                o = json.loads(m["content"])
                found[o["train_number"]] = f"{o['train_number']} {o['departure']}-{o['arrival']}"
            except (ValueError, KeyError, TypeError):
                pass
    return ", ".join(found.values())


class Answers:
    def __init__(self, show: int, tickets: set[str]):
        self.limit, self.tickets = show, tickets
        self.lines: dict[int, list[str]] = {i: [] for i in range(1, 6)}
        self.seen: dict[int, set] = {i: set() for i in range(1, 6)}
        self.n = Counter()
        self.other = Counter()

    def example(self, section: int, task: str, *lines: str) -> None:
        if task in self.seen[section]:
            return
        self.seen[section].add(task)
        if len(self.seen[section]) <= self.limit or section == 5:
            self.lines[section] += [f"- {task}", *(f"    {x}" for x in lines if x)]

    def add(self, task: dict, attempts: list[dict]) -> None:
        tid, facts = task["id"], [str(x) for x in task["evaluation_criteria"].get("communicate_info") or []]
        for a in attempts:
            if a["finish_reason"] != "final_answer":
                continue
            final, bad = _final_answer(a["messages"]), failed(a)
            lost = missing_facts(facts, final)
            final = answer_text(final).strip() or final       # without the checks in front of it
            if "not changed" in facts:
                self.n["not changed"] += 1
                if "not changed" in lost:
                    self.n["not changed missing"] += 1
                    only = bad <= {"communicate"} and lost == ["not changed"]
                    self.n["only this phrase missing"] += only
                    hit = [w for w, p in WORDINGS.items() if re.search(p, final, re.I)]
                    self.other.update(hit or ["none of these"])
                    if only:
                        self.example(1, tid, f"instead: {', '.join(hit) or '-'}", flat(final))
            if "needs approval" in facts:
                self.n["needs approval"] += 1
                if "needs approval" in lost:
                    self.n["needs approval missing"] += 1
                    who = [x for x in assigned(a["messages"]) if not x["refused"]]
                    self.n["needs approval missing, somebody assigned"] += bool(who)
                    self.example(2, tid, "ticket: " + flat(task["ticket"], 330), f"trains: {times(a['messages'])}",
                                 *(f"assigned {x['who']} to {x['train']}: base {x.get('base')}, shift {x.get('shift')}, found with {x.get('filters')}" for x in who),
                                 "answer: " + flat(final))
            if "choice_valid" in bad:
                self.n["unsuitable person named"] += 1
                self.example(3, tid, f"expected {facts}", flat(final, 600))
            values = re.findall(r"'([^']+)'", a["score"]["error"]) if str(a["score"].get("error")).startswith("ungrounded_tokens") else []
            for v in values:
                if v != "12:00":
                    self.n["other invented values"] += 1
                    at = final.find(v)
                    self.example(4, f"{tid} {v}", f"trains: {times(a['messages'])}", "..." + flat(final[max(0, at - 160):at + 120], 300))
            if tid in self.tickets:
                self.example(5, tid, f"failed: {', '.join(sorted(bad)) or 'nothing'}", flat(final, 700))

    def text(self) -> str:
        n, o = self.n, self.other
        title = {1: f'1. "not changed" missing in {n["not changed missing"]} of {n["not changed"]} answers, in {n["only this phrase missing"]} of them nothing else is wrong; '
                    f"they say instead: {', '.join(f'{w} {k}' for w, k in o.most_common())}",
                 2: f'2. "needs approval" missing in {n["needs approval missing"]} of {n["needs approval"]} answers, in '
                    f'{n["needs approval missing, somebody assigned"]} of them somebody was assigned',
                 3: f"3. somebody unsuitable is named in {n['unsuitable person named']} answers",
                 4: f"4. {n['other invented values']} values refused as invented, without 12:00", 5: "5. the tickets asked for"}
        return "\n".join(x for s in title for x in (f"\n{title[s]} ({len(self.seen[s])} tickets)", *self.lines[s]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True)
    ap.add_argument("--data", required=True, help="folder of the task pool the run used")
    ap.add_argument("--tickets", default="", help="show the closing answer of these tickets, separated by commas")
    ap.add_argument("--show", type=int, default=6, help="examples per section")
    args = ap.parse_args()
    tasks = {t["id"]: t for t in json.loads((Path(args.data) / "tasks.json").read_text(encoding="utf-8"))}
    out = Answers(args.show, set(filter(None, args.tickets.split(","))))
    for r in read(args.traces):
        out.add(tasks[r["task_id"]], r.get("attempts") or [])
    print(out.text())


if __name__ == "__main__":
    main()

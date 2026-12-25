"""
sdg_pipeline/db_bahn/choices.py
===============================
Tasks with several correct answers (docs/deviations.md §6.1).

Many requests leave something open on purpose: any driver who meets all constraints is right, and a repair may be due
on any day within the next three. The answer key then holds one reference solution as before, plus `choices`: which of
its values are only examples, and which values are just as right.

    {"value": "MA-4100", "arg": "employee_id",                 the example in the reference solution
     "tool": "assign_crew", "match": {"train_number": "IC 2022", "role": "train driver"},     the call that decides
     "valid": ["MA-4100", "MA-4377", ...]}                     every right value, computed from the world data
    {"value": "2026-07-01 08:00", "arg": "due_at", "tool": "schedule_maintenance", "match": {...}, "range": [from, to]}
    {"value": "MA-4100", "arg": "employee_id", "tool": None, "known": [...], "valid": [...]}  the answer itself decides

`resolve(messages, key, task)` puts the value the agent really chose into the reference solution, if it is a right one.
Everything that compares a run with the reference (verifier, check scoring, metrics, training-data search) resolves
first and then works as if there had been one solution. A wrong choice changes nothing: it is compared with the
example and fails. No judge is involved.
"""

from __future__ import annotations

import copy
import re
from typing import Any, Optional

from agent_format.parser import parse_trace
from agent_format.spec import answer_text
from data_pipeline.common import final_answer
from sdg_pipeline.db_bahn.action_injection import call_matches, intended_calls

EMPLOYEE_RE = re.compile(r"\bMA-\d+\b")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$")
# the read that shows whether a change was saved, and the argument of the change it must be about
_READ_BACK = {"assign_crew": ("get_train_crew", "train_number"), "schedule_maintenance": ("get_maintenance_status", "vehicle_id")}


def is_valid(choice: dict, value: Any) -> bool:
    value = str(value or "").strip()
    if "range" in choice:
        return bool(_DATE_RE.match(value)) and choice["range"][0] <= value <= choice["range"][1]
    return value in choice["valid"]


def _final(messages: list[dict]) -> str:
    text = (final_answer(messages) or "").replace("\u2011", "-")
    return answer_text(re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL))


def _mentioned(messages: list[dict]) -> list[str]:
    return list(dict.fromkeys(EMPLOYEE_RE.findall(_final(messages))))


# Why a person was not taken. Only what stands directly behind the id counts, so a reason given for somebody else does not help.
_REJECTED = re.compile(
    r"not suitable|unsuitable|not available|unavailable|not qualified|\blacks?\b|passed over|ruled out|"
    r"\bcannot\b|\bcan't\b|\bcould(?: not|n't)\b|\bdo(?:es)?(?: not|n't) (?:cover|last|fit|meet)|"
    r"\b(?:is|are|was|were)\s+(?:(?:already|also|currently)\s+)*(?:driving|busy|assigned(?! to no\b)|on\s+(?:ICE|IC|EC|ECE|RJ|EN)\b)|"
    r"(?<!not )(?<!no )(?<!without )\boverlap|\btoo (?:early|late|short)\b|\bends?\b[^,;]{0,25}\bbefore\b|\boff duty\b|\bday off\b", re.I)
_OFFERED = re.compile(r"(?<!not )\bsuitable\b|\b(?:can|could) (?:also )?(?:drive|step in|take|do)\b|\bwould do\b|\balternative", re.I)
_OTHER_ID = re.compile(r"\b(?:higher|lower|larger|smaller)(?: employee)? id\b", re.I)     # the ticket asks for the lowest or highest


def _passed_over(person: str, text: str) -> bool:
    """Is `person` only named to explain why somebody else was taken? True if every mention gives a reason against them."""
    for sentence in re.split(r"(?<=[.!?;])\s+|\n+", re.sub(r"[*`]", "", text)):
        ids = list(EMPLOYEE_RE.finditer(sentence))
        for n, m in enumerate(ids):
            if m[0] != person:
                continue
            end = n
            # "MA-1 and MA-2 were already driving": the reason holds for the whole group
            while end + 1 < len(ids) and re.fullmatch(r"(?:\s*\([^()]*\))?[\s,]*(?:and|or|&)?\s*", sentence[ids[end].end():ids[end + 1].start()]):
                end += 1
            reason = sentence[ids[end].end():ids[end + 1].start() if end + 1 < len(ids) else len(sentence)]
            start = n
            while start and re.fullmatch(r"(?:\s*\([^()]*\))?[\s,]*(?:and|or|&)?\s*", sentence[ids[start - 1].end():ids[start].start()]):
                start -= 1
            ahead = sentence[:ids[start].start()] if start == 0 else ""      # "Not suitable: MA-1, MA-2"
            if _OTHER_ID.search(reason) or (_REJECTED.search(reason) and not _OFFERED.search(reason)):
                continue
            if re.search(r"(?:not suitable|unsuitable|unavailable|not available|passed over|ruled out)\W*$", ahead, re.I):
                continue
            return False
    return True


def _attempts(choice: dict, messages: list[dict]) -> list[str]:
    """Every value the agent put into the deciding call, refused attempts included."""
    spec = {"tool": choice["tool"], "match": choice["match"]}
    return [str(args.get(choice["arg"])).strip() for m in messages if m.get("role") == "assistant"
            for name, args in intended_calls(m) if call_matches(spec, name, args)]


def choices_valid(messages: list[dict], key: dict) -> bool:
    """What the final state alone cannot show. If the system refuses the change for good, an unsuitable person leaves
    the same state as a suitable one, so at least one attempt must have been right. Where the answer itself is the
    choice, nobody unsuitable may be offered along with a suitable person, or a list of all employees would do. Naming
    somebody together with the reason why they were passed over offers nobody."""
    for c in key.get("choices") or []:
        if c["tool"] is None:
            text = _final(messages)
            if not all(e in c["valid"] or e in c["known"] or _passed_over(e, text) for e in _mentioned(messages)):
                return False
        elif (tried := _attempts(c, messages)) and not any(is_valid(c, v) for v in tried):
            return False
    return True


def as_chosen(name: str, args: dict, key: dict) -> dict:
    """The arguments of a change with the agent's final choice (a resolved key) in place of another right value: after
    a change that was not saved, the first person was no mistake although the reference now holds the second."""
    for c in key.get("choices") or []:
        if c["tool"] and call_matches({"tool": c["tool"], "match": c["match"]}, name, args) and is_valid(c, args.get(c["arg"])):
            return {**args, c["arg"]: c["value"]}
    return args


def _made(choice: dict, messages: list[dict]) -> Optional[str]:
    """The right value the agent chose. If it submitted several, the first one whose change was not lost: after a
    change that was not saved, another suitable person is as good as the first one."""
    if choice["tool"] is None:
        return next((e for e in _mentioned(messages) if e in choice["valid"]), None)
    actions = parse_trace(messages).actions
    calls = [c for m in messages if m.get("role") == "assistant" for c in intended_calls(m)]
    spec = {"tool": choice["tool"], "match": choice["match"]}
    tries = [(j, str(args.get(choice["arg"])).strip()) for j, (name, args) in enumerate(calls)
             if call_matches(spec, name, args) and is_valid(choice, args.get(choice["arg"]))]
    good = [(j, v) for j, v in tries if not actions[j].error]
    if not good:
        return tries[0][1] if tries else None       # refused: still the change the agent wanted
    read, about = _READ_BACK[choice["tool"]]
    target = str(choice["match"][about])
    for n, (j, v) in enumerate(good):
        end = good[n + 1][0] if n + 1 < len(good) else len(calls)
        # an answer about another train or vehicle says nothing about this record
        seen = [a.observation for a in actions[j + 1:end] if a.tool == read and target in a.observation]
        if not seen or v in seen[-1]:
            return v
    return good[-1][1]


def _swap(calls: list[dict], choice: dict, new: str) -> None:
    for c in calls:
        if c["arguments"].get(choice["arg"]) == choice["value"]:
            c["arguments"][choice["arg"]] = new


def with_values(values: list[Optional[str]], key: dict, task: Optional[dict] = None) -> tuple[dict, Optional[dict]]:
    """Copies of key and task with these values in place of the examples (None: keep the example)."""
    todo = [(i, v) for i, (c, v) in enumerate(zip(key.get("choices") or [], values)) if v is not None and v != c["value"]]
    if not todo:
        return key, task
    key = {**key, **{f: copy.deepcopy(key[f]) for f in ("choices", "oracle_calls", "plan_forks", "deviations") if key.get(f)}}
    if task is not None:
        task = {**task, "evaluation_criteria": copy.deepcopy(task["evaluation_criteria"])}
    for i, new in todo:
        choice = key["choices"][i]
        _swap(key.get("oracle_calls") or [], choice, new)
        for f in key.get("plan_forks") or []:
            _swap(f["planned"], choice, new)
        for lab in key.get("deviations") or []:
            _swap(lab.get("planned") or [], choice, new)
        if task is not None:
            crit = task["evaluation_criteria"]
            _swap(crit.get("actions") or [], choice, new)
            _swap(crit.get("env_assertions") or [], choice, new)
            crit["communicate_info"] = [new if x == choice["value"] else x for x in crit.get("communicate_info") or []] or None
        choice["value"] = new
    return key, task


def resolve(messages: list[dict], key: Optional[dict], task: Optional[dict] = None) -> tuple[dict, Optional[dict]]:
    """(key, task) with the agent's own right choices. Without `choices` both come back unchanged."""
    key = key or {}
    if not key.get("choices"):
        return key, task
    return with_values([_made(c, messages) for c in key["choices"]], key, task)


def same_outcome(clean: tuple[dict, dict], other: dict) -> bool:
    """Does the task `other` (acted out differently) end in one of the right outcomes of the clean (task, key)?"""
    task, key = clean
    crit, values = other["evaluation_criteria"], []
    for c in key.get("choices") or []:
        got = [a["arguments"].get(c["arg"]) for a in crit["actions"] or []
               if c["tool"] and call_matches({"tool": c["tool"], "match": c["match"]}, a["name"], a["arguments"])] \
            if c["tool"] else list(crit["communicate_info"] or [])
        values.append(next((v for v in got if is_valid(c, v)), None))
    want = with_values(values, key, task)[1]["evaluation_criteria"]
    return want["actions"] == crit["actions"] and want["env_assertions"] == crit["env_assertions"] and \
        set(want["communicate_info"] or []) <= set(crit["communicate_info"] or [])


def alternatives(key: dict, shown: int = 12) -> str:
    """What else is right, in words, for whoever reads the reference solution (LM judge, manual labels)."""
    out = []
    for c in key.get("choices") or []:
        if "range" in c:
            out.append(f"{c['arg']} may be any time from {c['range'][0]} to {c['range'][1]}; {c['value']} is one example.")
        elif len(c["valid"]) > 1:
            some = ", ".join(c["valid"][:shown]) + (f" and {len(c['valid']) - shown} more" if len(c["valid"]) > shown else "")
            out.append(f"Several people are equally right; {c['value']} is one example of: {some}.")
    return "\n".join(out)



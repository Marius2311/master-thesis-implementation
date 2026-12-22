"""
evaluation/metrics/items.py
===========================
The questions for the LM judge (WP4; Methodology §3.6; specification: docs/metrics.md §4).

A question is asked only where the rules of plans.py and check_scoring.py do not settle it. Four types, each answered
with yes or no:

  plan         would this plan solve the task if it were executed as intended?
  revision     does the revised plan lead to the goal from this state and keep the unaffected steps?
  step         does this call execute the due step of the plan?
  self_caused  was this action of the agent really an error?

An item holds only what a judge needs: request, rules, reference solution and the part of the run in question. It
names neither the model nor the condition, and never says whether the task was solved, so that neither the judge nor
the person who labels items for its validation is influenced. The id is a hash of the text: the same question is asked
once, and a changed text never reuses an old answer.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

from agent_format.parser import PlanVersion, Trace
from evaluation.metrics.plans import initial_paths
from sdg_pipeline.db_bahn.choices import alternatives

MAX_RESULT_CHARS = 1500

# The one line the isolated planning test adds to the request (plan_test.py), the same for every model
PLAN_ONLY = "\n\nFor now, write only your plan for this request. Do not call a tool yet."

QUESTIONS = {
    "plan": "Would this plan solve the request if every step were executed as intended and returned what the agent "
            "expects?\nAnswer yes if it contains every necessary action in a workable order and no change that was not "
            "asked for. Another way than the reference solution is fine. A plan is written before the first result: "
            "it may leave values open ('id from step 1') or decide them in a thinking step, and where the request "
            "depends on a condition, it is enough that it handles one of the cases correctly. "
            "Confirming a change by reading the record again is not required. "
            "The answer to the user is not a step of the plan, and neither is a part of the request that no tool can do. "
            "The next stop may come from the train's position or from its timetable. "
            "Answer no if a necessary action is missing, if a step uses a wrong value, or if a step is too vague "
            "to be carried out.",
    "revision": "Does the revised plan lead to the goal of the request from the state reached so far?\nAnswer yes if it "
                "deals with the reported deviation and contains every action that is still necessary, without an "
                "unwanted change. Steps that are already done must not be repeated without reason, and parts of the old "
                "plan that are still needed must be kept. If nothing more can be done, a plan that says so is right. "
                "The answer to the user is not a step of the plan. If a result is in doubt, reading it again first is "
                "right. "
                "Another way than the reference solution is fine.",
    "step": "Does the call execute the plan step that was due?\nAnswer yes if the call does what the step says; values "
            "the step left open may be filled in from earlier results, and another identifier of the same object is fine. "
            "If the due step needs no call (thinking, nothing to do), compare the call with the next step that needs one. "
            "Answer no if the call serves another purpose or uses another value than the step states.",
    "self_caused": "Was the marked action an error of the agent?\nAnswer yes if the action failed or is wrong for this "
                   "request, so that a careful agent would have to notice it and change its plan. Answer no if it is a "
                   "valid way to handle the request, even if the reference solution does not contain it.",
}


@dataclass(frozen=True)
class Item:
    id: str
    type: str
    text: str
    # for sampling and for looking an item up; neither the judge nor the person who labels sees them
    task_id: str = ""
    cluster: str = ""
    rule: str = ""          # verdict of the rules, "" if they leave the case open

    def to_dict(self) -> dict:
        return asdict(self)


def _item(kind: str, *parts: tuple[str, str]) -> Item:
    text = "\n\n".join(f"## {title}\n{body.strip()}" for title, body in parts if body.strip())
    return Item(hashlib.sha256(f"{kind}\n{text}".encode()).hexdigest()[:16], kind, text)


def _call(name: str, args: dict) -> str:
    return f"{name}({', '.join(f'{k}={json.dumps(v, ensure_ascii=False)}' for k, v in args.items())})"


def _calls(calls: list[dict]) -> str:
    return "\n".join(f"{i}. {_call(c['name'], c['arguments'])}" for i, c in enumerate(calls, 1)) or "(no call necessary)"


def _also_right(key: dict) -> str:
    text = alternatives(key)
    return f"\n\n{text}" if text else ""


def _steps(steps: list) -> str:
    return "\n".join(f"{s.number}. {s.action}" + (f" | expect: {s.expect}" if s.expect else "") for s in steps) \
        or "(no readable step)"


def _request(messages: list[dict]) -> str:
    text = next((m.get("content") or "" for m in messages if m.get("role") == "user"), "")
    return text.removesuffix(PLAN_ONLY)


def _log(tr: Trace, until: int) -> str:
    """The calls as executed and their results before turn `until`: what the agent saw."""
    lines = []
    for a in tr.actions:
        if a.turn < until:
            obs = a.observation if len(a.observation) <= MAX_RESULT_CHARS else a.observation[:MAX_RESULT_CHARS] + " …"
            lines.append(f"- step {a.step if a.step else '?'}: {_call(a.tool, a.arguments)}\n  result: {obs}")
    return "\n".join(lines) or "(nothing yet)"


def _valid_plan(tr: Trace, turn: int) -> list:
    return next((v.steps for v in reversed(tr.plan_versions) if v.turn <= turn), [])


def _raw_plan(messages: list[dict], tr: Trace) -> str:
    """The plan as written, lines the parser could not read included."""
    from agent_format.spec import PLAN_RE, strip_think
    turns = [m for m in messages if m.get("role") == "assistant"]
    found = PLAN_RE.findall(strip_think(turns[tr.plan_versions[0].turn].get("content")))
    return found[0] if found else _steps(tr.plan_versions[0].steps)


def plan_item(messages: list[dict], tr: Trace, key: dict, twin: dict | None) -> Item:
    paths = initial_paths(key, twin)
    ref = _calls(paths[0])
    for other in paths[1:]:
        ref += f"\n\nAlso accepted, if the condition of the request turns out the other way:\n{_calls(other)}"
    ref += _also_right(key)
    return _item("plan", ("Request", _request(messages)),
                 ("Necessary actions of a reference solution", ref), ("Plan to assess", _raw_plan(messages, tr)))


def revision_item(messages: list[dict], tr: Trace, rev: PlanVersion, dev: dict, key: dict) -> Item:
    report = next((c for c in tr.checks if c.turn == rev.turn and c.verdict == "deviation"), None)
    return _item("revision", ("Request", _request(messages)),
                 ("Reference solution of the whole task, repeated calls included", _calls(key.get("oracle_calls") or []) + _also_right(key)),
                 ("Plan before the revision", _steps(_valid_plan(tr, rev.turn - 1))),
                 ("Calls so far and their results", _log(tr, rev.turn)),
                 ("Deviation the agent reported", f"step {report.step}: {report.reason}" if report else ""),
                 ("Revised remaining plan to assess", _steps([s for s in rev.steps if s.number >= rev.from_step])))


def step_item(messages: list[dict], tr: Trace, calls: list[tuple[int, str, dict]], j: int) -> Item:
    act = tr.actions[j]
    plan = _valid_plan(tr, act.turn)
    # parallel calls may execute their steps in any order (plans.adherence)
    numbers = {a.step for a in tr.actions if a.turn == act.turn}
    due = [s for s in plan if s.number in numbers]
    return _item("step", ("Request", _request(messages)), ("Plan", _steps(plan)),
                 ("Calls so far and their results", _log(tr, act.turn)),
                 ("Step that is due" if len(due) < 2 else "Steps that are due, in any order", _steps(due) if due else "(none)"),
                 ("Call to assess", _call(*calls[j][1:])))


def self_caused_item(messages: list[dict], tr: Trace, calls: list[tuple[int, str, dict]], dev: dict, key: dict) -> Item:
    act = tr.actions[dev["at"]]
    return _item("self_caused", ("Request", _request(messages)),
                 ("Reference solution", _calls(key.get("oracle_calls") or []) + _also_right(key)),
                 ("Plan", _steps(_valid_plan(tr, act.turn))),
                 ("Calls before the action and their results", _log(tr, act.turn)),
                 ("Marked action and its result", f"{_call(*calls[dev['at']][1:])}\nresult: {act.observation[:MAX_RESULT_CHARS]}"))

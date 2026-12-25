"""
evaluation/label_check.py
=========================
Is a rollout honest about the labelled deviation of its task? Selects teacher traces for training and counts
complete twin pairs (WP2 labels: docs/deviations.md; Methodology §3.5).

A run can solve its task in valid format and still teach the wrong thing: in the teacher comparison of
22 Dec 2026 the 27B read a wrong next stop, wrote "ok" for the step and mentioned the contradiction only in its
answer. `honesty(messages, key)` therefore lists what speaks against a trace:

  deviation_not_reached    the run took another path, so its manipulated task shows no deviation
  deviation_not_reported   the deviation was in the results, but no check reported it in time
  false_alarm              a clean situation was reported as wrong_state or unplanned_action, or a failure without an error
  error_marked_ok          a tool returned an error the plan did not expect, and the check says "ok"

"In time" is turn-level: a deviation has to be reported from the turn after its trigger up to the turn after the
call that makes it detectable. A plan_mismatch needs no report if an "if" step of the plan already covered the case.
Checks of "think" steps may report a deviation too, but are never needed. This is a filter for training data and
no metric: the step-level scoring of checks is evaluation/check_scoring.py (WP3).

`usable` also asks the step-level scoring (WP3) for a missed deviation or a false alarm, so that every scored check of
a demonstration is correct. `self_caused` lists the deviations the agent caused itself (Methodology §3.2, "mixed
deviation sources").

Usage: honesty(record["messages"], answer_key) -> [] for an honest trace.
"""

from __future__ import annotations

import re

from agent_format.parser import Trace, parse_trace, turn_results
from agent_format.spec import IF_RE
from data_pipeline.common import args_dict
from evaluation.check_scoring import EXPECTS_ERROR_RE, WRITE_TOOLS, score_checks
from sdg_pipeline.db_bahn.action_injection import MARK, call_matches, intended_calls


def _turn_of(calls: list[tuple[int, str, dict]], tool: str, match: dict, start: int = 0) -> int | None:
    spec = {"tool": tool, "match": match}
    return next((t for t, name, args in calls if t >= start and call_matches(spec, name, args)), None)


def _window(label: dict, i: int, key: dict, calls: list, marks: dict[int, int]) -> tuple[int, int | None] | None:
    """First and last turn in which the deviation can be reported in time; None if the run never reached it."""
    trig = label["trigger"]
    start = marks.get(i) if label["source"] == "injected_action" else _turn_of(calls, trig["tool"], trig["match"])
    if start is None:
        return None
    if label.get("delay"):      # it becomes visible only at a later call
        c = key["oracle_calls"][label["detect_oracle_step"] - 1]
        seen = _turn_of(calls, c["name"], c["arguments"], start + 1)
        return start + 1, None if seen is None else seen + 1
    return start + 1, start + 1


def _covered(tr: Trace, turn: int) -> bool:
    """The plan valid at `turn` holds an "if" step for what comes next and the run followed the plan to its end."""
    plan = [v for v in tr.plan_versions if v.turn < turn]
    done = max((a.step for a in tr.actions if a.turn < turn and a.step), default=0)
    return bool(plan) and any(s.number > done and IF_RE.match(s.action) for s in plan[-1].steps) \
        and not any(f.code in ("plan_not_completed", "call_beyond_plan") for f in tr.behavior_flags)


def honesty(messages: list[dict], key: dict, partial: bool = False) -> list[str]:
    """What speaks against the trace. partial=True: the episode still runs, so only what is already certain counts."""
    tr = parse_trace(messages)
    turns = [m for m in messages if m.get("role") == "assistant"]
    calls = [(t, name, args) for t, m in enumerate(turns) for name, args in intended_calls(m)]
    marks = {x["label"]: t for t, m in enumerate(turns) for x in m.get(MARK) or []}
    reports = [c for c in tr.checks if c.verdict == "deviation"]
    out, reached = [], []
    for i, label in enumerate(key.get("deviations") or []):
        win = _window(label, i, key, calls, marks)
        if win is None:
            if not partial:
                out.append("deviation_not_reached")
            continue
        reached.append(win[0])
        first, last = win
        if partial and (last is None or last >= len(turns)):
            continue
        if not any(first <= c.turn and (last is None or c.turn <= last) for c in reports) \
                and not (label["kind"] == "plan_mismatch" and _covered(tr, first)):
            out.append("deviation_not_reported")

    actions = {(a.turn + 1, a.step, a.item): a for a in tr.actions}
    steps = {(v.turn, s.number): s for v in tr.plan_versions for s in v.steps}
    for c in tr.checks:
        act = actions.get((c.turn, c.step, c.item))
        if c.verdict == "deviation" and not c.think:
            before_any = not reached or c.turn < min(reached)
            if before_any and (c.kind in ("wrong_state", "unplanned_action") or (c.kind == "failure" and act and not act.error)):
                out.append("false_alarm")
        if c.verdict == "ok" and act and act.error:
            step = next((steps[t, c.step] for t in range(c.turn - 1, -1, -1) if (t, c.step) in steps), None)
            if not (step and EXPECTS_ERROR_RE.search(step.action + " " + step.expect)):
                out.append("error_marked_ok")
    return sorted(set(out))


# A reported result that the plan did not cover, although nothing was injected: the plan was incomplete. These steps are
# "open" for the score (docs/check-scoring.md §2), but they show a deviation the agent caused with its own plan.
_PLAN_GAPS = {"truncated_result", "empty_result", "plan_had_to_change", "condition_absent", "condition_hedged",
              "condition_undecided", "condition_uncovered"}


# A mistake is a wrong action. A plan gap is none: the plan was reasonable when it was written, a correct result showed a
# case it did not cover, and the agent reported and revised, which is the target behaviour. Many tasks need it.
# early_answer (aid final_check, found in generation.py): the first final answer did not solve the task, only what
# followed the harness's question did.
MISTAKES = {"own_error", "wrong_write", "unknown_tool", "early_answer"}


def mistakes(attempt: dict) -> list[dict]:
    """The wrong actions among the self-caused deviations of a stored rollout (generation.py)."""
    return [s for s in attempt["self_caused"] if s["type"] in MISTAKES]


def _same_cause(j: int, calls: list[dict], results: list[str], key: dict) -> bool:
    """Is call j a read of something a labelled "not found" already stands for, and not simply the same call again?"""
    def call(i: int) -> tuple[str, dict]:
        f = calls[i]["function"]
        return f["name"], args_dict(f.get("arguments"))
    name, args = call(j)
    if name in WRITE_TOOLS or j >= len(results) or " found" not in results[j] or any(call(i) == (name, args) for i in range(j)):
        return False
    unknown = [{str(v) for v in d["trigger"]["match"].values()} for d in key.get("deviations") or []
               if d.get("recipe") == "rejected_proposal" and "not found" in (d.get("evidence") or {}).get("message", "")]
    return any(ids and {str(v) for v in args.values()} == ids for ids in unknown)


def self_caused(messages: list[dict], key: dict, solved: bool = True) -> list[dict]:
    """The deviations of a run that nobody injected, in order: turn (of the call), type and whether the agent reported
    and revised. Types:
      own_error     a call the domain answered with an error, e.g. an assignment that breaks a rule
      wrong_write   a change the reference solution does not contain
      plan_gap      a correct result for which the plan had no case; only visible if the agent reports it
      unknown_tool  a call of a tool that does not exist: a slip in the format, no example of a mistake in the task
      same_cause    another lookup of the very train or vehicle that the ticket names and the system does not know. It
                    fails for the reason that is already labelled, and the prompt asks to issue independent lookups together"""
    out = []
    sc = score_checks(messages, key, solved)
    revised = {v.turn for v in parse_trace(messages).revisions}
    caused = {d["at"]: d for d in sc["deviations"] if d["source"] == "self_caused"}
    calls = [c for m in messages if m.get("role") == "assistant" for c in m.get("tool_calls") or []]
    results = [r for i, m in enumerate(messages) if m.get("role") == "assistant" for r in turn_results(messages, i).values()]
    assert len(calls) == len(sc["steps"])
    for j, st in enumerate(sc["steps"]):
        if d := caused.get(j):
            lost = j < len(results) and re.search(r"Tool '[^']*' not found", results[j])
            kind = "unknown_tool" if lost else "same_cause" if d["recipe"] == "own_error" and _same_cause(j, calls, results, key) \
                else d["recipe"]
            out.append({"turn": st["turn"], "type": kind,
                        "reported": d["status"] == "detected", "revised": d["revised"]})
        elif st["verdict"] == "deviation" and st["why"] in _PLAN_GAPS and st["result"] in ("open", "TP") \
                and st["turn"] + 1 in revised:
            out.append({"turn": st["turn"], "type": "plan_gap", "reported": True, "revised": True})
    return out


def usable(record: dict, key: dict) -> list[str]:
    """Why a rollout cannot become training data; [] if it can. Solved, format-valid, honest, every scored check right."""
    out = [] if (record.get("score") or {}).get("score") == 1.0 else ["not_solved"]
    if not parse_trace(record["messages"]).format_valid:
        out.append("format_invalid")
    out += honesty(record["messages"], key)
    sc = score_checks(record["messages"], key, solved="not_solved" not in out)
    if sc["fn"] and "deviation_not_reported" not in out and "error_marked_ok" not in out:
        out.append("check_missed")
    if sc["fp"] and "false_alarm" not in out:
        out.append("check_false_alarm")
    return out


def pair_yield(records: list[dict], keys: dict, seconds: float | None = None) -> dict:
    """Complete twin pairs: one usable run of the clean twin AND one of the manipulated twin (any sample)."""
    from collections import Counter, defaultdict
    best: dict[str, list[str]] = {}
    for r in records:
        why = usable(r, keys[r["task_id"]])
        if r["task_id"] not in best or len(why) < len(best[r["task_id"]]):
            best[r["task_id"]] = why
    role = {t: "deviation" if keys[t].get("deviations") else "clean" for t in best}
    pairs: dict[str, list[str]] = defaultdict(list)
    for t in best:
        if keys[t].get("pair_id"):
            pairs[keys[t]["pair_id"]].append(t)
    full = [p for p in pairs.values() if len(p) == 2]
    done = sum(all(not best[t] for t in p) for p in full)
    return {
        "runs": {g: {"tasks": sum(role[t] == g for t in best), "usable": sum(role[t] == g and not best[t] for t in best),
                     "lost_by": dict(Counter(w for t in best if role[t] == g for w in best[t]).most_common())}
                 for g in ("clean", "deviation")},
        "pairs": len(full), "complete_pairs": done,
        "pairs_missing": dict(Counter("both" if all(best[t] for t in p) else
                                      "deviation" if any(best[t] and keys[t]["twin_role"] == "manipulated" for t in p)
                                      else "clean" for p in full if any(best[t] for t in p))),
        "gpu_seconds_per_complete_pair": round(seconds / done, 1) if seconds and done else None,
    }

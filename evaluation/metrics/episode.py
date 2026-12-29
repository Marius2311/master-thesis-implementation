"""
evaluation/metrics/episode.py
=============================
Everything the metrics need to know about ONE run (WP4; Methodology §3.6; specification: docs/metrics.md).

`analyse(record, key, twin)` combines the outcome of the verifier, the step results of WP3 (check_scoring.py) and the
plan rules (plans.py) into one row. The step results are computed again from the messages, so that all runs in a
report are scored by the same rules, whatever commit wrote the record.

`measures(row)` turns a row into pairs (numerator, denominator) per metric. Every metric of Table "Computation of the
metrics" is the sum of its numerators divided by the sum of its denominators, over any group of runs.

The questions the rules leave open are in row["items"]; `decisions` (item id -> yes/no) answers them. Without an answer
an item stays "unclear" and is reported as such, never counted silently.
"""

from __future__ import annotations

from dataclasses import replace

from agent_format.parser import Trace, parse_trace
from evaluation.check_scoring import score_checks
from evaluation.metrics.items import Item, plan_item, revision_item, self_caused_item, step_item
from evaluation.metrics.plans import (NO, UNCLEAR, YES, adherence, plan_quality, left_to_do, revision_missing,
                                      revision_quality, written_revision)
from sdg_pipeline.db_bahn.action_injection import intended_calls
from sdg_pipeline.db_bahn.choices import resolve

# Verdicts that follow from what is not there: nobody has to read a plan to see them, so they need no validation
OBVIOUS = ("no_plan", "plan_after_action", "beyond_plan", "no_revision")
REACHED = ("detected", "late", "missed")
FAMILIES = {"t_goal": "goal only", "t_info": "information", "t_action": "change", "t_long": "long", "t_refusal": "refusal",
            "t_new": "new templates"}

# The first point at which the target behaviour broke down, in the order used for ties within one turn
CAUSES = ("stopped_after_plan", "no_plan", "wrong_plan", "missed_deviation", "missing_revision", "failed_revision", "unnecessary_revision",
          "left_plan", "cut_off", "wrong_answer", "other")


def family(template: str) -> str:
    return next((name for prefix, name in FAMILIES.items() if template.startswith(prefix)), "other")


def cluster_of(record: dict, key: dict) -> str:
    """Tasks that are drawn together: both versions of a matched ticket, both twins of a pair, all runs of a task."""
    return key.get("match_id") or key.get("pair_id") or record["task_id"]


def intended(messages: list[dict]) -> list[tuple[int, str, dict]]:
    turns = [m for m in messages if m.get("role") == "assistant"]
    return [(t, name, args) for t, m in enumerate(turns) for name, args in intended_calls(m)]


def _causes(row: dict, tr: Trace, calls: list) -> list[tuple[int, str]]:
    """Every breakdown of a failed run as (turn, cause), first one first."""
    events = []
    if any(e.code == "plan_without_action" for e in tr.format_errors):
        events.append((-1, "stopped_after_plan"))
    if row["plan"][0] == NO:
        events.append((0, "no_plan" if row["plan"][1] in ("no_plan", "plan_after_action") else "wrong_plan"))
    for d in row["deviations"]:
        if d["status"] in ("missed", "late"):
            seen = d["seen_at"] if d["seen_at"] is not None else d["at"]
            events.append((calls[seen][0] + 1, "missed_deviation"))
        elif d["quality"] and d["quality"][0] == NO:
            events.append((d["reported_turn"], "missing_revision" if d["answer"] == "missing" else "failed_revision"))
    events += [(a["turn"], "unnecessary_revision") for a in row["false_alarms"] if a["revised"]]
    if tr.plan_versions:
        events += [(calls[j][0], "left_plan") for j, (v, _) in enumerate(row["adherence"]) if v == NO]
    if not events:
        parts = {k for k, v in row["components"].items() if v is False}
        events.append((10 ** 6, "cut_off" if "completed" in parts else
                       "wrong_answer" if parts and parts <= {"communicate", "grounding"} else "other"))
    return sorted(set(events), key=lambda e: (e[0], CAUSES.index(e[1])))


def _settler(record: dict, cluster: str, decisions: dict[str, str] | None, items: list[Item], decided: list[Item] | None):
    """settle(verdict, make) -> final verdict. Open cases become items; the judge's answer decides them. If `decided`
    is a list, it collects the cases the rules decided, as candidates for the validation (labels.py)."""
    def settle(verdict: tuple[str, str], make) -> tuple[str, str]:
        if verdict[0] != UNCLEAR:
            if decided is not None and verdict[1] not in OBVIOUS:
                decided.append(replace(make(), task_id=record["task_id"], cluster=cluster, rule=verdict[0]))
            return verdict
        items.append(replace(make(), task_id=record["task_id"], cluster=cluster))
        answer = (decisions or {}).get(items[-1].id)
        return (answer, "judge") if answer in (YES, NO) else verdict
    return settle


def analyse_plan(record: dict, key: dict, twin: dict | None = None, decisions: dict[str, str] | None = None,
                 decided: list[Item] | None = None) -> dict:
    """One row of the isolated planning test (plan_test.py): only the plan counts, whatever else the model wrote."""
    tr = parse_trace(record["messages"])
    items: list[Item] = []
    cluster = cluster_of(record, key)
    plan = _settler(record, cluster, decisions, items, decided)(
        plan_quality(tr, key, twin), lambda: plan_item(record["messages"], tr, key, twin))
    plan_errors = {"empty_plan", "step_without_expect", "unparsed_step_line", "step_numbering", "malformed_for_each",
                   "several_calls_in_step", "malformed_if", "duplicate_plan", "unclosed_tag"}
    return {"task_id": record["task_id"], "cluster": cluster, "plan": plan, "items": items,
            "plan_readable": bool(tr.plan_versions) and not any(e.code in plan_errors for e in tr.format_errors),
            "tokens": (record.get("usage") or {}).get("completion_tokens")}


def analyse(record: dict, key: dict, twin: dict | None = None, decisions: dict[str, str] | None = None,
            decided: list[Item] | None = None) -> dict:
    """One row. twin: the answer key of the unmanipulated twin of a manipulated task."""
    messages = record["messages"]
    # the reference solution with the agent's own choice where several are right
    key, twin = resolve(messages, key)[0], resolve(messages, twin)[0] if twin else None
    score = record.get("score") or {}
    solved = score.get("score") == 1.0
    tr, calls = parse_trace(messages), intended(messages)
    checks = score_checks(messages, key, solved)
    items: list[Item] = []
    settle = _settler(record, cluster_of(record, key), decisions, items, decided)

    plan = settle(plan_quality(tr, key, twin), lambda: plan_item(messages, tr, key, twin))
    steps = [settle(v, lambda j=j: step_item(messages, tr, calls, j)) for j, v in enumerate(adherence(tr, calls))]

    deviations, rejected, answered = [], 0, set()
    for d in checks["deviations"]:
        if d.get("covered"):
            continue
        d = {**d, "quality": None, "answer": None, "stopped": False}
        if d["source"] == "self_caused" and d["status"] in REACHED:
            confirmed = settle((UNCLEAR, "self_caused"), lambda d=d: self_caused_item(messages, tr, calls, d, key))[0]
            if confirmed == NO:             # another valid way, so nothing deviated (D7)
                rejected += 1
                continue
        deviations.append(d)
    # One report asks for one revision, also if it covers two deviations; the injected one then decides what is left.
    for d in sorted(deviations, key=lambda d: d["source"] != "injected"):
        turn = d["reported_turn"]
        if d["status"] not in ("detected", "late") or turn in answered:
            continue
        answered.add(turn)
        ended, open_ = not any(t >= turn for t, _, _ in calls), bool(left_to_do(tr, turn, d, key, calls)[0][0])
        if written := written_revision(messages, tr, turn):
            rev, in_form, read = written
            open_ |= any(s.kind == "call" for s in rev.steps if s.number >= rev.from_step)
            d["answer"] = "revised" if in_form else "other_form"
            d["quality"] = settle(revision_quality(tr, rev, d, key, calls, not read),
                                  lambda d=d, rev=rev: revision_item(messages, tr, rev, d, key))
        elif revision_missing(tr, turn, d, key, calls):
            d["answer"], d["quality"] = "missing", (NO, "no_revision")
        else:
            d["answer"] = "not_needed"
        d["stopped"] = ended and open_
    alarms = [{**a, "revised": written_revision(messages, tr, a["turn"]) is not None} for a in checks["false_alarms"]]

    results = [s["result"] for s in checks["steps"]]
    row = {
        "task_id": record["task_id"], "sample": record.get("sample_idx") or 0, "split": record.get("split"),
        "domain": record.get("domain", "db_bahn"), "template": key["template"], "family": family(key["template"]),
        "role": key.get("twin_role", "none"), "cluster": cluster_of(record, key), "selection": key.get("selection"),
        "kinds": sorted({d["kind"] for d in key.get("deviations") or []}),
        "held_out": any(d.get("held_out") for d in key.get("deviations") or []),
        "solved": solved, "format_valid": tr.format_valid, "components": score.get("components") or {},
        "error": str(score.get("error") or ""),
        "n_calls": len(tr.actions), "tokens": (record.get("usage") or {}).get("completion_tokens"),
        "plan": plan, "adherence": steps, "deviations": deviations, "self_caused_rejected": rejected,
        "false_alarms": alarms, "n_unattached": checks["n_unattached"],
        "n_steps": checks["n_steps"], "n_checked": checks["n_checked"],
        "fp": results.count("FP"), "correct_steps": sum(results.count(r) for r in ("TN", "FP", "unchecked")),
        "items": items,
    }
    row["causes"] = [] if solved else _causes(row, tr, calls)
    return row


def measures(row: dict, kind: str | None = None, held_out: bool | None = None) -> dict[str, tuple[float, float]]:
    """Metric -> (numerator, denominator) of this run. kind / held_out restrict the metrics that count deviations to
    the deviations of this kind; without them all deviations count."""
    devs = [d for d in row["deviations"] if (kind is None or d["kind"] == kind)
            and (held_out is None or d["held_out"] == held_out)]
    reached = [d for d in devs if d["status"] in REACHED]
    found = [d for d in reached if d["status"] == "detected"]
    injected = [d for d in devs if d["source"] == "injected"]
    revisions = [d["quality"][0] for d in reached if d["quality"]]
    answers = [d["answer"] for d in reached if d["answer"]]
    reported = [d for d in reached if d["latency_calls"] is not None]
    follows = [v for v, _ in row["adherence"]]
    harmful = not row["solved"] and any(a["revised"] for a in row["false_alarms"])

    def share(ds: list[dict]) -> tuple[int, int]:
        return sum(d["status"] == "detected" for d in ds), len(ds)

    return {
        "task_success": (row["solved"], 1),
        "format_valid": (row["format_valid"], 1),
        "tool_calls": (row["n_calls"], 1),
        "tokens": (row["tokens"] or 0, row["tokens"] is not None),
        "plan_quality": (row["plan"][0] == YES, 1),
        "plan_quality_open": (row["plan"][0] == UNCLEAR, 1),
        "adherence": (follows.count(YES), len(follows)),
        "adherence_open": (follows.count(UNCLEAR), len(follows)),
        "revision_quality": (revisions.count(YES), len(revisions)),
        "revision_quality_open": (revisions.count(UNCLEAR), len(revisions)),
        "checked_steps": (row["n_checked"], row["n_steps"]),
        "detection": share(reached),
        "detection_injected": share([d for d in reached if d["source"] == "injected"]),
        "detection_self_caused": share([d for d in reached if d["source"] == "self_caused"]),
        "reported_late": (sum(d["status"] == "late" for d in reached), len(reached)),
        "detection_delay": (sum(d["latency_calls"] for d in reported), len(reported)),
        "not_reached": (sum(d["status"] == "not_reached" for d in injected), len(injected)),
        "false_alarm_rate": (row["fp"], row["correct_steps"]),
        "runs_with_false_alarm": (row["fp"] > 0 or row["n_unattached"] > 0, 1),
        "revision_missing": (answers.count("missing"), len(revisions)),
        "revision_other_form": (answers.count("other_form"), len(revisions)),
        "stopped_after_report": (sum(d["stopped"] for d in reached), len(answers)),
        "revision_success": (row["solved"] and bool(found), bool(found)),
        "over_correction": (harmful and row["role"] == "twin", row["role"] == "twin"),
        "kind_accuracy": (sum(d["stated_kind"] == d["kind"] for d in found if d["source"] == "injected"),
                          sum(d["source"] == "injected" for d in found)),
    }

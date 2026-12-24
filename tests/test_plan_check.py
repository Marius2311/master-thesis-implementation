"""ops/plan_check.py: where a plan went, whether plans pay, and the rules that decide on prompt_B (invented rows)."""

import json
import random

import pytest

from ops.plan_check import large_rule, more_missing, plan_facts, plan_or_not, small_rule

PLAN = "<plan>\n1. find_a(x) | expect: the status\n</plan>"


def record(first: str) -> str:
    return json.dumps({"task_id": "t", "sample_idx": 1, "finish_reason": "final_answer", "messages": [
        {"role": "user", "content": "u"},
        {"role": "assistant", "content": first, "tool_calls": [{"id": "a", "type": "function", "function": {"name": "find_a", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "a", "content": "{}"}, {"role": "assistant", "content": '<check step="1">ok</check> Done.'}]})


@pytest.mark.parametrize("first, missing, in_reasoning, untagged", [
    (PLAN, False, False, False),
    (f"<think>\n{PLAN}\n</think>\n\nOk.", True, True, False),
    ("<think>\nhm\n</think>\n\n1. find_a(x) | expect: the status", True, False, True),
    ("<think>\nhm\n</think>", True, False, False)])
def test_where_the_plan_went(first, missing, in_reasoning, untagged):
    f = plan_facts(record(first))
    assert (f["missing"], f["in_reasoning"], f["untagged"], f["sample"]) == (missing, in_reasoning, untagged, 1)


def rows(solved=0.5, no_plan=0.7, valid=0.4, k=2, n=200):
    out = []
    for t in range(n):
        for s in range(k):
            r = random.Random(f"{t}-{s}")
            clean, u, v, w = t % 2 == 0, r.random(), r.random(), r.random()
            out.append({"task_id": f"t{t}", "sample": s, "cluster": f"c{t // 2}", "clean": clean, "solved": u < solved,
                        "m": {"task_success": [u < solved, 1], "format_valid": [v < valid, 1], "revision_success": [0, 0], "missing_plan": [w < no_plan, 1],
                              "detection_injected": [0, 0] if clean else [1, 1], "tokens": [100, 1], "runs_with_false_alarm": [0, 1]}})
    return out


def test_rules_look_at_plans_and_format():
    old = rows()
    assert large_rule(old, rows(), 300)[0]
    assert "format validity" in large_rule(old, rows(valid=0.2), 300)[1]
    assert "plans missing" in large_rule(old, rows(no_plan=0.95), 300)[1]
    assert "lower end" in large_rule(old, rows(solved=0.3), 300)[1]
    assert small_rule(old, rows(solved=0.6), 300)[0]
    assert small_rule(old, rows(solved=0.6, no_plan=0.99), 300)[1].startswith("plans missing")      # what prompt_C would have failed
    assert not small_rule(old, rows(solved=0.51), 300)[0]
    assert more_missing(old, rows(no_plan=0.9, k=3), 300)["diff"] > 0.1                              # only the same runs count


def test_plans_are_compared_within_the_tickets():
    def row(t, plan, solved):
        return {"task_id": t, "solved": solved, "m": {"missing_plan": [not plan, 1]}}
    # plans only look good because they are frequent on the easy ticket; inside each ticket they make no difference
    easy = [row("easy", True, True)] * 7 + [row("easy", False, True)]
    hard = [row("hard", True, False)] + [row("hard", False, False)] * 7
    p = plan_or_not(easy + hard)
    assert p["with"] == 7 / 8 and p["without"] == 1 / 8 and p["within"] == 0 and p["tickets"] == 2

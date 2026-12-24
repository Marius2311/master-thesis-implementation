"""ops/plan_first.py: visible plans, the choice of the place and the rules (invented rows)."""

import json
import random

import pytest

from agent_format.harness import NOTE, opening_note, parse_aids, wire_view, with_prompt_aids
from agent_format.prompt import build_system_prompt
from agent_format.prompt_variants import ENVIRONMENT_BLOCK, PLAN_FIRST
from ops.plan_first import PLACES, first_message, large_rule, more_missing, pick, plan_or_not, small_rule

PLAN = "<plan>\n1. find_a(x) | expect: the status\n</plan>"


@pytest.mark.parametrize("content, call, found", [
    (PLAN, True, (True, True)), (PLAN, False, (True, False)), (f"<think>\n{PLAN}\n</think>\n\n", True, (False, False)), ("", True, (False, False))])
def test_only_a_visible_plan_counts(content, call, found):
    calls = {"tool_calls": [{"id": "a", "type": "function", "function": {"name": "find_a", "arguments": "{}"}}]} if call else {}
    assert first_message(json.dumps({"messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": content, **calls}]})) == found


def test_place_with_more_plans_or_none():
    system, ticket = places = PLACES["C"]
    assert pick(places, {system: 0.60, ticket: 0.80}) == ticket
    assert pick(places, {system: 0.76, ticket: 0.80}) == system
    assert pick(places, {system: 0.10, ticket: 0.49}) is None


def test_the_rule_stands_once_and_at_its_place():
    base = build_system_prompt("POLICY", [{"name": "t"}], "native")
    d, e = (with_prompt_aids(base, (v,)) for v in ("prompt_D", "prompt_E"))
    assert d.startswith(with_prompt_aids(base, ("prompt_B",))) and all(p.endswith(PLAN_FIRST) and p.count(PLAN_FIRST) == 1 for p in (d, e))
    f, c = (with_prompt_aids(base, (v,)) for v in ("prompt_F", "prompt_C"))
    assert e.startswith(f) and PLAN_FIRST not in f and ENVIRONMENT_BLOCK in f
    assert f == c.replace("every message ends with a real tool call.", "every message has two parts: first the visible text (plan, checks, revision), "
                          "then a real tool call.") != c
    aids = parse_aids("plan_first,prompt_B")
    assert aids == ("prompt_B", "plan_first") and PLAN_FIRST not in with_prompt_aids(base, aids)
    sent = wire_view([{"role": "user", "content": "ticket", NOTE: opening_note(aids)}], aids)
    assert sent[0]["content"].startswith("ticket\n\n") and sent[0]["content"].endswith(PLAN_FIRST) and opening_note(("prompt_E",)) == ""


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
    fewer = {"no_plan": 0.2}
    assert small_rule(old, rows(**fewer), 300)[0] and small_rule(old, rows(solved=0.6, **fewer), 300)[0]      # no gain needed
    assert small_rule(old, rows(solved=0.6), 300)[1].startswith("runs without a plan")      # a gain alone is not enough
    assert "solved may be lower" in small_rule(old, rows(solved=0.42, **fewer), 300)[1]
    assert "format validity" in small_rule(old, rows(valid=0.2, **fewer), 300)[1]
    assert more_missing(old, rows(no_plan=0.9, k=3), 300)["diff"] > 0.1                              # only the same runs count


def test_plans_are_compared_within_the_tickets():
    def row(t, plan, solved):
        return {"task_id": t, "solved": solved, "m": {"missing_plan": [not plan, 1]}}
    # plans only look good because they are frequent on the easy ticket; inside each ticket they make no difference
    easy = [row("easy", True, True)] * 7 + [row("easy", False, True)]
    hard = [row("hard", True, False)] + [row("hard", False, False)] * 7
    p = plan_or_not(easy + hard)
    assert p["with"] == 7 / 8 and p["without"] == 1 / 8 and p["within"] == 0 and p["tickets"] == 2

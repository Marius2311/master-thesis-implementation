"""ops/round_numbers.py: a check of a passed-over "nothing" step is found, any other wrong check is not counted as one."""

import json

import pytest

from ops.round_numbers import format_findings

PLAN = ("<plan>\n1. find_a(x) | expect: the status\n2. if the item is open: close_a(x), otherwise: nothing | expect: closed\n"
        "3. find_b(x) | expect: one item\n</plan>")


def run(last: str) -> str:
    def turn(text, i, name):
        return [{"role": "assistant", "content": text, "tool_calls": [{"id": i, "type": "function", "function": {"name": name, "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": i, "content": "{}"}]
    return json.dumps({"finish_reason": "final_answer", "n_unparsed_calls": 1, "messages": [{"role": "user", "content": "u"}, *turn(PLAN, "a", "find_a"),
                                    *turn('<check step="1">ok</check>', "b", "find_b"), {"role": "assistant", "content": last}]})


@pytest.mark.parametrize("last, codes, passed_over", [
    ('<check step="3">ok</check> Done.', [], False),
    ('<check step="2">ok</check><check step="3">ok</check> Done.', ["check_wrong_step"], True),
    ('<check step="1">ok</check><check step="3">ok</check> Done.', ["check_wrong_step"], False)])
def test_check_of_a_passed_over_step(last, codes, passed_over):
    assert format_findings(run(last)) == (codes, True, passed_over, "final_answer", True)

"""evaluation/rejected_turns.py: counts the tries per turn and names the rejected line."""

from evaluation.rejected_turns import lines, tries_per_turn

PLAN = '<plan>\n1. get_delay("ICE 1") | expect: a delay\n</plan>'


def _call(name, i="c0"):
    return {"id": i, "type": "function", "function": {"name": name, "arguments": "{}"}}


def _attempt(messages, rejected, resumed_at=0, kind="gated"):
    return {"kind": kind, "messages": messages, "rejected": rejected, "resumed_at": resumed_at}


USER = {"role": "user", "content": "t"}
FIRST = {"role": "assistant", "content": PLAN, "tool_calls": [_call("get_delay")]}
RESULT = {"role": "tool", "tool_call_id": "c0", "content": "{}"}


def _thrown(turn, content="x", calls=()):
    return {"turn": turn, "reasons": ["missing_check"], "content": content, "tool_calls": list(calls)}


def test_tries_are_counted_per_turn():
    a = _attempt([USER, FIRST, RESULT], [_thrown(0), _thrown(0), *[_thrown(1)] * 4])
    assert tries_per_turn(a) == [(0, 2, True), (1, 4, False)]


def test_turns_taken_over_from_another_attempt_do_not_count():
    # resumed_at counts the system prompt, which the stored messages leave out
    a = _attempt([USER, FIRST, RESULT, {"role": "assistant", "content": '<check step="1">ok</check> Done.'}], [], resumed_at=4)
    assert tries_per_turn(a) == [(1, 0, True)]
    assert tries_per_turn({**a, "kind": "free"}) == []


def test_the_rejected_plan_line_is_named():
    bad = _thrown(0, '<plan>\n1. get_delay("A") + get_delay("B") | expect: two\n</plan>', [_call("get_delay")])
    assert lines(_attempt([USER], [bad]), bad) == [("several_calls_in_step", 'plan: 1. get_delay("A") + get_delay("B") | expect: two')]


def test_a_missing_check_names_the_call_it_belongs_to():
    bad = _thrown(1, "Done.")
    (code, text), = lines(_attempt([USER, FIRST, RESULT], [bad]), bad)
    assert code == "missing_check" and "1: get_delay" in text and '1. get_delay("ICE 1")' in text

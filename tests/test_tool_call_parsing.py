"""
tests/test_tool_call_parsing.py
===============================
Calls the model wrote but nobody could parse must never pass for a final answer. The WP0 GPU smoke lost 6 of
20 episodes that way: Qwen mixed the prompted JSON syntax with its native XML one. The malformed strings
below are verbatim from its traces. Needs the tau2 venv (rollout.py imports the domain), no generated pool.
"""
import json

import pytest

from agent_format.parser import parse_trace
from agent_format.spec import answer_text, strip_tool_markup

pytest.importorskip("tau2")
from sdg_pipeline.db_bahn.rollout import coerce_xml_args, parse_tool_calls, unparsed_calls  # noqa: E402

GARBLED = [
    '<tool_call>\n{"function=get_train_crew>\n<parameter=tool\n</parameter>\n</function>\n</tool_call>',
    '<tool_call>\n{"set_maintenance_status>\n<parameter=order_id>\nWO-2026-1320\n</parameter>\n</function>\n</tool_call>',
    '<tool_call>\n{"name": "get_train_position">\n<parameter=train_number>\nICE 1291\n</parameter>\n</function>\n</tool_call>',
    '<tool_call>{"name": "f", "argume',
]
GOOD_JSON = '<tool_call>\n{"name": "get_delay", "arguments": {"train_number": "ICE 1"}}\n</tool_call>'
GOOD_XML = "<tool_call>\n<function=get_delay>\n<parameter=train_number>\nICE 1\n</parameter>\n</function>\n</tool_call>"


def _parse(text):
    _, calls, _ = parse_tool_calls(text, [])
    return calls, *unparsed_calls(text, calls)


@pytest.mark.parametrize("bad", GARBLED)
def test_garbled_call_is_counted_and_kept_in_the_record(bad):
    calls, n, rest = _parse("Checking.\n\n" + bad)
    assert calls == [] and n == 1 and bad in rest


@pytest.mark.parametrize("good", [GOOD_JSON, GOOD_XML, GOOD_JSON + "\n" + GOOD_JSON, "ICE 1 is on time.", "",
                                  '{"name": "get_delay", "arguments": {"train_number": "ICE 1"}}'])
def test_parsed_calls_and_plain_answers_are_not_counted(good):
    assert _parse(good)[1] == 0


def test_garbled_call_next_to_a_good_one_is_counted():
    calls, n, rest = _parse(GOOD_XML + "\n" + GARBLED[0])
    assert [c["function"]["name"] for c in calls] == ["get_delay"]
    assert n == 1 and GARBLED[0] in rest and "function=get_delay" not in rest


def test_format_parser_reports_a_malformed_tool_call():
    msgs = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "Checking.\n" + GARBLED[1]}]
    tr = parse_trace(msgs)
    assert [e.code for e in tr.format_errors] == ["malformed_tool_call"] and not tr.format_valid
    msgs[1]["content"] = "<think>\nI could write " + GOOD_JSON + "\n</think>\n\nDone."
    assert parse_trace(msgs).format_valid   # markup inside the reasoning is not a call


@pytest.mark.parametrize("bad", GARBLED)
def test_a_lost_call_never_counts_as_a_reported_fact(bad):
    assert "WO-2026-1320" not in answer_text("Setting it now. " + bad)
    assert strip_tool_markup("Setting it now. " + bad).strip() == "Setting it now."


def test_xml_arguments_are_converted_by_schema():
    tools = [{"type": "function", "function": {"name": "s", "parameters": {"properties": {
        "n": {"anyOf": [{"type": "integer"}, {"type": "null"}]}, "t": {"type": "string"}}}}}]
    text = "<function=s>\n<parameter=n>\n30\n</parameter>\n<parameter=t>\n42\n</parameter>\n</function>"
    calls = coerce_xml_args(parse_tool_calls(text, [])[1], tools)
    assert json.loads(calls[0]["function"]["arguments"]) == {"n": 30, "t": "42"}


def test_special_tokens_are_kept_for_models_that_need_them(monkeypatch):
    """Qwen4: </think> and <tool_call> are special tokens, so vLLM would drop them from the raw text."""
    import httpx
    from sdg_pipeline.db_bahn.rollout import extract_think, make_teacher_call, parse_tool_calls, resolve_teacher
    raw = ("I need the delay.</think><plan>\n1. get_delay(...) | expect: minutes\n</plan>\n<tool_call>\n<function=get_delay>\n"
           "<parameter=train_number>\nICE 1\n</parameter>\n</function>\n</tool_call><|im_end|>")
    sent = []

    def post(self, url, json=None, headers=None):
        sent.append(json)
        return httpx.Response(200, json={"choices": [{"message": {"content": raw}, "finish_reason": "stop"}]})
    monkeypatch.setattr(httpx.Client, "post", post)
    cfg = {**resolve_teacher({}, "http://x/v1", "m"), "native_tools": True, "tool_parser": "client"}
    content, _, _ = make_teacher_call({**cfg, "keep_special_tokens": True})([{"role": "user", "content": "x"}], [])
    assert sent[0]["skip_special_tokens"] is False and sent[0]["spaces_between_special_tokens"] is False
    think, visible = extract_think(content)
    clean, calls, _ = parse_tool_calls(visible, [])
    assert think == "I need the delay." and "im_end" not in content and clean.startswith("<plan>")
    assert calls[0]["function"]["name"] == "get_delay" and "ICE 1" in calls[0]["function"]["arguments"]
    make_teacher_call(cfg)([{"role": "user", "content": "x"}], [])
    assert "skip_special_tokens" not in sent[1]          # other models: request unchanged

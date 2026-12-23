"""The check of the other models (ops/model_check.py) and the patch of a chat template that hides the agent's earlier calls."""

import json

import jinja2
import pytest

from agent_format.chat_template import DATE, patch, read_template
from ops import model_check as mc

# built like the published template of SmolLM3-3B in the parts that matter (read on 23.12.2026)
TEMPLATE = """{{- "<|im_start|>system\\nToday Date: " + strftime_now("%d %B %Y") + "\\n<|im_end|>\\n" -}}
{%- for message in messages -%}
    {%- set content = message.content if message.content is string else "" -%}
    {%- if message.role == "user" -%}
        {{ "<|im_start|>" + message.role + "\\n"  + content + "<|im_end|>\\n" }}
    {%- elif message.role == "assistant" -%}
        {{ "<|im_start|>assistant\\n" + content.lstrip("\\n") + "<|im_end|>\\n" }}
    {%- elif message.role == "tool" -%}
        {{ "<|im_start|>" + "user\\n"  + content + "<|im_end|>\\n" }}
    {%- endif -%}
{%- endfor -%}"""
MESSAGES = [
    {"role": "user", "content": "How late?"},
    {"role": "assistant", "content": "<plan>P</plan>", "reasoning_content": "hm", "tool_calls": [
        {"function": {"name": "get_delay", "arguments": {"train_number": "Köln 1"}}}, {"function": {"name": "b", "arguments": "{}"}}]},
    {"role": "tool", "content": '{"delay": 5}'}, {"role": "assistant", "content": "5 min"}]


def render(template):
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = lambda x: json.dumps(x, ensure_ascii=False)
    return env.from_string(template).render(messages=MESSAGES, strftime_now=lambda f: "today")


def test_patch_shows_reasoning_and_calls_and_changes_nothing_else():
    before, after = render(TEMPLATE), render(patch(TEMPLATE))
    assert "get_delay" not in before and "hm" not in before and "today" in before
    shown = ('<|im_start|>assistant\n<think>\nhm\n</think>\n\n<plan>P</plan>\n<tool_call>\n{"name": "get_delay", "arguments": '
             '{"train_number": "Köln 1"}}\n</tool_call>\n<tool_call>\n{"name": "b", "arguments": {}}\n</tool_call><|im_end|>')
    assert after == before.replace("today", DATE).replace("<|im_start|>assistant\n<plan>P</plan><|im_end|>", shown)


def test_patch_leaves_other_templates_alone(tmp_path):
    assert patch("{% for m in messages %}{{ m.content }}{% endfor %}") is None and patch(TEMPLATE + "{{ message.tool_calls }}") is None
    assert read_template(tmp_path) is None
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"chat_template": "x"}))
    assert read_template(tmp_path) == "x"
    (tmp_path / "chat_template.jinja").write_text("y")
    assert read_template(tmp_path) == "y"


def test_a_half_downloaded_model_is_not_taken(tmp_path):
    d = tmp_path / "hub/models--a--b/snapshots/1"
    assert mc.find_model("a/b", [tmp_path]) == (None, "not on the machine")
    d.mkdir(parents=True)
    (d / "config.json").write_text("{}")
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"x": "1.safetensors", "y": "2.safetensors"}}))
    (d / "1.safetensors").write_text("w")
    assert mc.find_model("a/b", [tmp_path])[0] is None and "1 of 2" in mc.find_model("a/b", [tmp_path])[1]
    (d / "2.safetensors").write_text("w")
    assert mc.find_model("a/b", [tmp_path])[0] == d


GOOD = {"runs": 96, "calls": 300, "unreadable_calls": 3, "runs_without_a_call": 0.0, "turns_with_reasoning": 0.9, "cut_off_turns": 2,
        "context_errors": 0, "longest_run_tokens": 20000, "server_errors": 0}
SEEN = dict.fromkeys(("tools", "calls", "results", "reasoning"), True)


@pytest.mark.parametrize("change, word", [
    ({}, None), ({"unreadable_calls": 60}, "cannot be read"), ({"runs_without_a_call": 0.5}, "never call"),
    ({"turns_with_reasoning": 0.1}, "reasoning"), ({"cut_off_turns": 20}, "cut off"), ({"longest_run_tokens": 30000}, "context"),
    ({"context_errors": 1}, "context"), ({"server_errors": 1}, "server error")])
def test_problems(change, word):
    got = mc.problems(SEEN, {**GOOD, **change})
    assert (len(got) == 1 and word in got[0]) if word else got == []
    assert "calls" in mc.problems({**SEEN, "calls": False}, GOOD)[0]

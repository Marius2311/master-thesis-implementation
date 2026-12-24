"""
tests/test_prompt_builder.py
============================
The system prompt is one of the equal conditions (D3, CLAUDE.md hard rule 2): every condition and model
gets the same instructions for the same policy and tools. The builder therefore has no condition or model
parameter, is deterministic, and the text/native modes differ only in the tool protocol. The format block
is domain-neutral (it is reused for τ²-bench and BFCL) and its example is itself valid format.
Plain python3.
"""
import inspect
import json
import re

import pytest

from agent_format.parser import parse_trace
from agent_format.prompt import FORMAT_BLOCK, build_system_prompt, prompt_sha

POLICY = "# Policy\n\nDomain rules only."
TOOLS = [{"type": "function", "function": {"name": "get_x", "description": "d",
                                           "parameters": {"type": "object", "properties": {}}}}]


def test_builder_has_no_condition_or_model_parameter():
    assert list(inspect.signature(build_system_prompt).parameters) == ["policy", "tools", "tool_mode"]


def test_builder_is_deterministic():
    assert build_system_prompt(POLICY, TOOLS) == build_system_prompt(POLICY, TOOLS)
    assert prompt_sha(build_system_prompt(POLICY, TOOLS)).startswith("v1-")


def test_text_and_native_differ_only_in_the_tool_protocol():
    text = build_system_prompt(POLICY, TOOLS, "text")
    native = build_system_prompt(POLICY, TOOLS, "native")
    assert "<tools>" in text and '"name": "get_x"' in text and "<tool_call>" in text
    assert "<tools>" not in native and "<tool_call>" not in native and "function-calling interface" in native
    for p in (text, native):
        assert p.startswith(POLICY) and p.endswith(FORMAT_BLOCK)


def test_invalid_tool_mode_is_rejected():
    with pytest.raises(ValueError):
        build_system_prompt(POLICY, TOOLS, "xml")


def test_format_block_is_domain_neutral():
    from sdg_pipeline.db_bahn.translation_map import TOOLS as DOMAIN_TOOLS
    for name in DOMAIN_TOOLS.values():
        assert name not in FORMAT_BLOCK, f"domain tool {name} in the generic format block"
    assert not re.search(r"[äöüß]", FORMAT_BLOCK)


def test_format_block_names_every_deviation_kind_and_tag():
    from agent_format.spec import DEVIATION_KINDS
    for kind in DEVIATION_KINDS:
        assert f"- {kind}:" in FORMAT_BLOCK
    for tag in ("<plan>", "</plan>", '<check step="k">', '<revise from="k">'):
        assert tag in FORMAT_BLOCK


def test_the_example_in_the_prompt_is_valid_format():
    """The worked example must parse cleanly, or the prompt would teach an invalid format."""
    ex = FORMAT_BLOCK.split("Example with placeholder tools", 1)[1]
    heads = re.findall(r"^\[message \d.*\]$", ex, flags=re.M)
    turns = re.split(r"^\[message \d.*\]$", ex.split("\n\nThink before each step")[0], flags=re.M)[1:]
    calls = [["find_item", "list_stores"], ["move_item"], ["unlock_item"], ["move_item"], ["find_item"], []]
    assert len(turns) == len(calls)
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
    for i, (body, head, names) in enumerate(zip(turns, heads, calls)):
        # the call is named in the heading only: in the WP1 smoke a model copied "+ call X" from the message
        # text instead of calling the tool
        assert (f"of {' and '.join(names)}]" in head) if names else ("without a tool call" in head)
        assert "tool call" not in body and "+ call" not in body
        body = "\n".join(line.strip() for line in body.splitlines())
        m = {"role": "assistant", "content": body}
        if names:
            m["tool_calls"] = [{"id": f"t{k}", "type": "function", "function": {"name": n, "arguments": "{}"}}
                               for k, n in enumerate(names)]
        msgs.append(m)
        msgs += [{"role": "tool", "tool_call_id": f"t{k}",
                  "content": '{"error": "ValueError: locked"}' if i == 1 else "{}"} for k in range(len(names))]
    tr = parse_trace(msgs)
    assert tr.format_valid, tr.format_errors
    assert not tr.behavior_flags, tr.behavior_flags
    assert [c.verdict for c in tr.checks] == ["ok", "ok", "ok", "deviation", "ok", "ok", "ok"]
    assert [c.step for c in tr.checks if c.think] == [3]
    assert tr.final_answer.startswith("Item X is now in store S2")


def test_format_block_carries_the_generic_behaviour_rules_removed_from_the_policy():
    """Marius, 21 Dec 2026: only generic behaviour (planning, replanning, conciseness, bundling) left
    policy.md, and all of it must reappear in the shared format block."""
    text = " ".join(FORMAT_BLOCK.split())
    assert "<plan>" in text and "<revise" in text                                                       # planning, replanning
    assert "Think briefly and with a purpose, without repeating yourself" in text                       # conciseness
    assert "Independent calls that you know already may go out together in one message" in text         # bundling


def test_format_block_asks_for_one_plan_not_a_plan_per_step():
    """Marius, 21 Dec 2026: one plan before the first action, a check after every observation, a change of the
    plan only after a deviation. The wording must not invite a new plan at every step."""
    text = " ".join(FORMAT_BLOCK.split())
    assert "Write one plan for the whole task" in text and "This is the only <plan> of the task" in text
    assert "call the tool of step 1 in the same message" in text
    assert "the rest of the plan stays as it is. Then write no <revise>" in text
    assert "One step is one tool call" in text and '<check step="2.1">' in text                         # "for each" steps, checked per call
    assert "for each call that was just executed, and no other check" in text                           # a passed-over case gets none
    assert "outside all tags" in text                                                                   # the final answer


def test_the_frozen_prompt():
    """Prompt round of 24 Dec 2026 (docs/harness-selection.md, §5). If this fails, the prompt is another one than the one the
    selection chose and the training data show: that needs a new selection, not a new number here."""
    from ops.lib.setup_flags import FROZEN
    from sdg_pipeline.db_bahn.tau2_domain.environment import POLICY_PATH
    policy = POLICY_PATH.read_text(encoding="utf-8")
    assert prompt_sha(build_system_prompt(policy, None, "native")) == json.loads(FROZEN.read_text())["prompt_sha"]


def test_environment_section_names_only_real_tools_and_gives_no_hint():
    """Noticing a manipulated result is what is measured, so the section must not point to it."""
    from sdg_pipeline.db_bahn.tau2_domain.environment import POLICY_PATH
    from sdg_pipeline.db_bahn.tau2_domain.tools import MAX_HITS, BahnTools
    section = POLICY_PATH.read_text(encoding="utf-8").split("## How things belong together")[1]
    named = {n for n in re.findall(r"`([a-z_]+)`", section) if n not in ("total_hits", "available_at")}
    assert named and all(hasattr(BahnTools, n) for n in named) and f"at most {MAX_HITS} hits" in section
    assert not re.search(r"deviat|not saved|wrong (train|result)|manipulat|mismatch|<(plan|check|revise)", section, re.I)


def test_policy_keeps_every_domain_rule_and_no_generic_behaviour_rule():
    from pathlib import Path
    pol = (Path(__file__).resolve().parents[1] / "sdg_pipeline/db_bahn/tau2_domain/policy.md").read_text()
    for domain_rule in ("search_employees", "never conclude from a truncated hit list", "never repeat the same",
                        "repeated if its result", 'role "train driver"', "ICE/IC/EC", "terminal status", "YYYY-MM-DD HH:MM",
                        "write tool", "Make NO change", "do NOT do it again"):
        assert domain_rule in pol, domain_rule
    for generic in ("Plan in steps", "Replan when surprised", "Be concise", "Bundle independent", "Answer in English"):
        assert generic not in pol, generic

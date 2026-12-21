"""
agent_format/spec.py
====================
The output format of the target behavior (Methodology §3.2; decision O1 in docs/implementation-brief.md):
an explicit plan whose steps state their expected observation, one check verdict per executed step, and a
revision of the remaining plan after a detected deviation. One format for every condition, model and
corpus (decision D3) — this module holds its vocabulary and syntax; docs/agent-format.md describes it.

    <plan>
    1. <action> | expect: <expected observation>
    2. for each <item> from step 1: <tool(arguments)> | expect: <expected observation per call>
    </plan>
    <check step="k">ok</check>          (the i-th call of a "for each" step k is checked as step="k.i")
    <check step="k">deviation: <kind> – <reason></check>
    <revise from="k">
    k. <action> | expect: <expected observation>
    </revise>

Stdlib only.
"""

from __future__ import annotations

import re

FORMAT_VERSION = "v1"

# The three deviation kinds of Methodology §3.2 / Related Work (sec:agents-joint):
#   failure     — a step fails visibly (tool error or rejection)
#   departure   — the action departs from the plan
#   wrong_state — the step looks successful, but leaves a wrong state / returns a wrong result
DEVIATION_KINDS = ("failure", "departure", "wrong_state")

PLAN_RE = re.compile(r"<plan>(.*?)</plan>", re.DOTALL)
REVISE_RE = re.compile(r'<revise\s+from="(\d+)"\s*>(.*?)</revise>', re.DOTALL)
CHECK_RE = re.compile(r'<check\s+step="(\d+)(?:\.(\d+))?"\s*>(.*?)</check>', re.DOTALL)   # step, item ("2.1"), body
# one plan/revision step: "<n>. <action> | expect: <observation>" (also "<n>)")
STEP_RE = re.compile(r"^\s*(\d+)\s*[.)]\s*(.+?)\s*\|\s*expect\s*:\s*(.+?)\s*$", re.IGNORECASE)
# a step whose number of calls is only known after an earlier result: "for each <item> from step 1: tool(args)"
FOR_EACH_RE = re.compile(r"^for\s+(?:each|every)\b", re.IGNORECASE)
_FOR_EACH_TOOL_RE = re.compile(r"^for\s+(?:each|every)\b.*?:\s*([A-Za-z_]\w*)\s*\(", re.IGNORECASE)
STEP_NO_EXPECT_RE = re.compile(r"^\s*(\d+)\s*[.)]\s*(.+?)\s*$")
CHECK_OK_RE = re.compile(r"^ok\.?$", re.IGNORECASE)
# "deviation: <kind> – <reason>"; the separator may be an en/em dash, a hyphen or a colon
# the kind is one or two words ("wrong_state", "wrong-state", "Wrong State"), read greedily before the
# separator so a hyphenated kind is not cut at its hyphen
CHECK_DEV_RE = re.compile(r"^deviation\s*:\s*(\w+(?:[-_ ]\w+)?)\s*[–—:\-]\s*(.+)$", re.IGNORECASE | re.DOTALL)
CHECK_DEV_BARE_RE = re.compile(r"^deviation\b", re.IGNORECASE)
# the kind is optional for validity: "deviation: <reason>" or "deviation – <reason>" is a valid check
# (a reason is still required). Kind accuracy is a diagnostic only (WP4), never part of the reward.
CHECK_DEV_NOKIND_RE = re.compile(r"^deviation\s*[:–—\-]\s*(\S.*)$", re.IGNORECASE | re.DOTALL)

# any opening/closing format tag, for detecting unclosed or stray tags
TAG_OPEN_RE = re.compile(r"<(plan|check|revise)\b[^>]*>")
TAG_CLOSE_RE = re.compile(r"</(plan|check|revise)>")
# everything a format tag spans (removed to obtain the answer text)
ALL_TAGS_RE = re.compile(r"<plan>.*?</plan>|<revise\b[^>]*>.*?</revise>|<check\b[^>]*>.*?</check>", re.DOTALL)

# Reasoning dialects (parity with sdg_pipeline/db_bahn/rollout.py strip_think): tags inside reasoning
# never count — the format is visible output.
_THINK_RE = re.compile(r"<(?:seed:)?think>.*?</(?:seed:)?think>\s*", re.DOTALL)
_THINK_BRACKET_RE = re.compile(r"\[THINK\].*?\[/THINK\]\s*", re.DOTALL)


def strip_think(text: str | None) -> str:
    text = _THINK_RE.sub("", text or "")
    text = _THINK_BRACKET_RE.sub("", text)
    for close in ("</seed:think>", "</think>", "[/THINK]"):
        if close in text:
            text = text.rsplit(close, 1)[1]
    return text.strip()


# Tool-call markup that is still in the VISIBLE text after the harness took out every call it could parse:
# a call the model wrote but nobody executed (WP0 smoke: 6 of 7 failures). Qwen/Hermes tags plus the home
# formats of Gemma (<|tool_call>), Muse (<atem:) and gpt-oss (to=functions.).
TOOL_MARKUP_RE = re.compile(r"<\|tool_call>|<atem:|to=functions\.|</?tool_call>|<function=|</function>|<parameter=")
_TOOL_SPAN_RE = re.compile(
    r"<tool_call>.*?(?:</tool_call>|\Z)|<function=.*?(?:</function>|\Z)|<\|tool_call>.*?(?:<tool_call\|>|\Z)"
    r"|<atem:.*\Z|to=functions\..*\Z", re.DOTALL)
_TOOL_STRAY_RE = re.compile(r"</tool_call>|</function>|</?parameter\b[^>]*>")


def strip_tool_markup(text: str) -> str:
    """Drop unparsed tool calls: a call that was never executed tells the user nothing."""
    return _TOOL_STRAY_RE.sub(" ", _TOOL_SPAN_RE.sub(" ", text or ""))


def answer_text(visible: str) -> str:
    """Visible text minus format tags and unparsed tool calls: what the agent tells the user (graded by communicate)."""
    return ALL_TAGS_RE.sub(" ", strip_tool_markup(visible)).strip()


def for_each_tool(action: str) -> str | None:
    """The one tool a "for each" step names; None when it names no tool as `tool(arguments)` or more than one."""
    m = _FOR_EACH_TOOL_RE.match(action)
    if not m:
        return None
    depth, end = 1, m.end()
    while end < len(action) and depth:
        depth += {"(": 1, ")": -1}.get(action[end], 0)
        end += 1
    return None if re.search(r"\b[A-Za-z_]\w*\(", action[end:]) else m.group(1)


def normalize_kind(raw: str) -> str | None:
    k = raw.strip().lower().replace("-", "_").replace(" ", "_")
    return k if k in DEVIATION_KINDS else None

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
    3. if <condition>: <tool(arguments)>, otherwise: <tool(arguments) or nothing> | expect: <...>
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

# The deviation kinds. The first three are those of Methodology §3.2 / Related Work (sec:agents-joint);
# plan_mismatch was added by Marius on 21 Dec 2026 (WP1 smoke: the 27B wrote "ok" and changed its plan):
#   failure     — a step fails visibly (tool error or rejection)
#   departure   — the action departs from the plan
#   wrong_state — the step looks successful, but leaves a wrong state / returns a wrong result
#   plan_mismatch — the result is correct, but the plan covers no case for it and has to change
DEVIATION_KINDS = ("failure", "departure", "wrong_state", "plan_mismatch")

PLAN_RE = re.compile(r"<plan>(.*?)</plan>", re.DOTALL)
REVISE_RE = re.compile(r'<revise\s+from="(\d+)"\s*>(.*?)</revise>', re.DOTALL)
CHECK_RE = re.compile(r'<check\s+step="(\d+)(?:\.(\d+))?"\s*>(.*?)</check>', re.DOTALL)   # step, item ("2.1"), body
# one plan/revision step: "<n>. <action> | expect: <observation>" (also "<n>)")
STEP_RE = re.compile(r"^\s*(\d+)\s*[.)]\s*(.+?)\s*\|\s*expect\s*:\s*(.+?)\s*$", re.IGNORECASE)
# a step whose number of calls is only known after an earlier result: "for each <item> from step 1: tool(args)"
FOR_EACH_RE = re.compile(r"^for\s+(?:each|every)\b", re.IGNORECASE)
_FOR_EACH_TOOL_RE = re.compile(r"^for\s+(?:each|every)\b.*?:\s*([A-Za-z_]\w*)\s*\(", re.IGNORECASE)
# a step that covers foreseeable cases: "if <condition>: tool(args), otherwise: tool(args) | nothing"
IF_RE = re.compile(r"^if\b", re.IGNORECASE)
# a comma does as well as the colon: the call is still unambiguous
_IF_CASE_RE = re.compile(r"^if\b.*?[:,]\s*(?:then\s+)?([A-Za-z_]\w*)\s*\(", re.IGNORECASE)
_OTHER_CASE_RE = re.compile(r"^[:,]?\s*([A-Za-z_]\w*)\s*\(")
_NO_CALL_RE = re.compile(r"^[:,]?\s*(?:nothing|no\b[\w ]*\b(?:call|change|action)|skip|stop)\b", re.IGNORECASE)
_OTHERWISE_RE = re.compile(r"\b(?:otherwise|else)\b", re.IGNORECASE)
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


def _only_tool(pattern: re.Pattern, action: str) -> str | None:
    """The tool of the call `tool(arguments)` that `pattern` ends in; None if there is none or another one follows."""
    m = pattern.match(action)
    if not m:
        return None
    depth, end = 1, m.end()
    while end < len(action) and depth:
        depth += {"(": 1, ")": -1}.get(action[end], 0)
        end += 1
    return None if re.search(r"\b[A-Za-z_]\w*\(", action[end:]) else m.group(1)


def for_each_tool(action: str) -> str | None:
    """The one tool a "for each" step names; None when it names no tool as `tool(arguments)` or more than one."""
    return _only_tool(_FOR_EACH_TOOL_RE, action)


def _split_cases(action: str) -> list[str]:
    """Split at "otherwise"/"else" outside parentheses and quotes (an argument may contain the word)."""
    cases, depth, quoted, start, i = [], 0, False, 0, 0
    while i < len(action):
        ch = action[i]
        if ch == '"':
            quoted = not quoted
        elif not quoted:
            depth += {"(": 1, ")": -1}.get(ch, 0)
            if depth <= 0 and (i == 0 or not action[i - 1].isalnum()) and (m := _OTHERWISE_RE.match(action, i)):
                cases.append(action[start:i])
                start = i = m.end()
                continue
        i += 1
    return cases + [action[start:]]


def if_tools(action: str) -> tuple[tuple[str, ...], bool] | None:
    """An "if" step -> (the tools of its cases, may the step pass without a call?). Every case holds exactly one
    call; only the last may be "nothing", and a missing "otherwise" means nothing. None if malformed."""
    cases, tools = _split_cases(action), []
    for i, case in enumerate(cases):
        case, last = case.strip(), i == len(cases) - 1
        conditional = bool(IF_RE.match(case.lstrip(":, ")))
        if i and last and _NO_CALL_RE.match(case):
            return tuple(tools), True
        if not i or conditional:
            tool = _only_tool(_IF_CASE_RE, case.lstrip(":, "))
        else:
            tool = _only_tool(_OTHER_CASE_RE, case)
        if tool is None or (i and not last and not conditional):
            return None
        tools.append(tool)
    return tuple(tools), conditional


def normalize_kind(raw: str) -> str | None:
    k = raw.strip().lower().replace("-", "_").replace(" ", "_")
    return k if k in DEVIATION_KINDS else None

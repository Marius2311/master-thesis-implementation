"""
agent_format/parser.py
======================
Turns a trajectory (the messages of one episode) into a structured trace of the target behavior
(Methodology §3.2): the plan and every revision of it (with expected observations), each action with the
plan step it executes, each check verdict, and the final answer. This trace is what the verifier (WP3) and
the metrics (WP4) score — the behavior is measured from the agent's explicit output, not inferred.

Two kinds of findings are kept apart:
  - FORMAT ERRORS (`trace.format_errors`): the output breaks the syntax of agent_format/spec.py — no plan
    before the first action, a plan that is never acted on, a step without expectation, a missing/extra/duplicate check, a
    deviation without a reason, a revision although every check says ok, a malformed or unclosed tag, a tool call nobody could parse. The deviation KIND is optional for validity. `trace.format_valid` is False if there is any; per O3 the
    check score of such an episode is 0. Base-model format failures are a finding, not something to fix
    per condition (O1).
  - BEHAVIOR FLAGS (`trace.behavior_flags`): well-formed output that departs from the target behavior —
    acting on after a deviation without a revision, an action beyond the plan, a final answer
    while plan steps are left, a deviation without a known kind (diagnostic for WP4 kind accuracy). They are scored by WP3/WP4, not by format validity.

Step semantics (docs/agent-format.md): tool calls execute the steps of the currently valid plan in order;
a turn with several calls executes consecutive steps. A "for each" step (number of calls unknown when planning)
names one tool and takes every call of that tool until another tool is called or a revision ends it; its calls
are the items k.1, k.2, …, each with its own check. An "if … otherwise …" step holds one call per case, so whichever
case applies is one planned call; if a case is "nothing", the step is passed over without a check. The next assistant turn must check exactly the steps
executed in the previous turn. `<revise from="k">` replaces steps k.. of the current plan; if k is not
after the next pending step, execution continues at step k (a retry or a re-plan of executed steps).

Input: OpenAI-style messages as stored by sdg_pipeline/db_bahn/rollout.py — assistant `content` (reasoning
inline as <think>…</think>, tool-call markup already parsed out) and `tool_calls`, followed by `tool`
messages. Tags inside reasoning are ignored. Stdlib only.

    from agent_format.parser import parse_trace
    trace = parse_trace(record["messages"])
    trace.format_valid, trace.format_errors, trace.checks, trace.to_dict()
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

from agent_format.spec import (
    CONTINUE_MESSAGE,
    CHECK_DEV_BARE_RE, CHECK_DEV_NOKIND_RE, CHECK_DEV_RE, CHECK_OK_RE, CHECK_RE, FOR_EACH_RE, IF_RE, PLAN_RE, REVISE_RE,
    STEP_NO_EXPECT_RE, STEP_RE, TAG_CLOSE_RE, TAG_OPEN_RE, TOOL_MARKUP_RE, answer_text, for_each_tool, if_tools,
    normalize_kind, planned_calls, step_kind, strip_think)


@dataclass
class Step:
    number: int
    action: str
    expect: str
    each_tool: str | None = None   # the tool of a "for each" step, None for a normal step (= one call)
    kind: str = "call"             # "call" | "think" (internal action, own check) | "note" (no action)
    skip_unless: tuple[str, ...] | None = None   # an "if" step that may pass without a call: the tools of its cases


@dataclass
class PlanVersion:
    """The full plan valid after `turn` (version 0 = the initial plan; later ones after a revision)."""
    turn: int
    from_step: int          # 1 for the initial plan, k for <revise from="k">
    steps: list[Step]


@dataclass
class Action:
    turn: int
    step: int | None        # the plan step this call executes (None: no plan yet)
    tool: str
    arguments: dict
    observation: str
    error: bool             # the tool returned an error/rejection (a visible failure)
    item: int | None = None   # i for the i-th call of a "for each" step


@dataclass
class Check:
    turn: int
    step: int
    verdict: str            # "ok" | "deviation" | "malformed"
    kind: str | None        # one of DEVIATION_KINDS for a deviation
    reason: str
    item: int | None = None   # i in step="k.i" (a call of a "for each" step)
    think: bool = False       # check of a "think" step: no tool result behind it, so no part of the detection measures


@dataclass
class Finding:
    code: str
    turn: int
    detail: str = ""


@dataclass
class Trace:
    plan_versions: list[PlanVersion] = field(default_factory=list)
    actions: list[Action] = field(default_factory=list)
    checks: list[Check] = field(default_factory=list)
    final_answer: str = ""
    format_errors: list[Finding] = field(default_factory=list)
    behavior_flags: list[Finding] = field(default_factory=list)

    @property
    def format_valid(self) -> bool:
        return not self.format_errors

    @property
    def plan(self) -> list[Step]:
        """The plan valid at the end of the episode."""
        return self.plan_versions[-1].steps if self.plan_versions else []

    @property
    def revisions(self) -> list[PlanVersion]:
        return self.plan_versions[1:]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["format_valid"] = self.format_valid
        return d


def _label(step: int, item: int | None) -> str:
    return f"{step}" if item is None else f"{step}.{item}"


def _parse_steps(body: str, first: int, turn: int, where: str, errors: list[Finding]) -> list[Step]:
    steps: list[Step] = []
    for line in body.splitlines():
        if not line.strip():
            continue
        m, bare = STEP_RE.match(line), STEP_NO_EXPECT_RE.match(line)
        if not bare:
            errors.append(Finding("unparsed_step_line", turn, f"{where}: {line.strip()[:120]}"))
            continue
        action, expect = (m.group(2).strip(), m.group(3).strip()) if m else (bare.group(2).strip(), "")
        step = Step(int(bare.group(1)), action, expect, kind=step_kind(action, bool(m)))
        steps.append(step)
        if step.kind == "note":
            continue
        if not m:
            errors.append(Finding("step_without_expect", turn, f"{where}: {line.strip()[:120]}"))
        if step.kind == "think":
            continue
        if FOR_EACH_RE.match(action):
            step.each_tool = for_each_tool(action)
            if step.each_tool is None:   # its calls cannot be matched to the step without exactly one tool
                errors.append(Finding("malformed_for_each", turn, f"{where}: {line.strip()[:120]}"))
        elif IF_RE.match(action):
            cases = if_tools(action)
            if cases is None:
                errors.append(Finding("malformed_if", turn, f"{where}: {line.strip()[:120]}"))
            elif cases[1]:
                step.skip_unless = cases[0]
        elif planned_calls(action) > 1:
            # one step is one action: with several calls in it, a check could not say which one deviated
            errors.append(Finding("several_calls_in_step", turn, f"{where}: {line.strip()[:120]}"))
    if not steps:
        errors.append(Finding("empty_plan", turn, where))
    numbers = [s.number for s in steps]
    if numbers != list(range(first, first + len(steps))):
        errors.append(Finding("step_numbering", turn, f"{where}: expected {first}.. got {numbers}"))
    return steps


def _check_tag_balance(visible: str, turn: int, errors: list[Finding]) -> None:
    opens = [m.group(1) for m in TAG_OPEN_RE.finditer(visible)]
    closes = [m.group(1) for m in TAG_CLOSE_RE.finditer(visible)]
    for tag in ("plan", "check", "revise"):
        if opens.count(tag) != closes.count(tag):
            errors.append(Finding("unclosed_tag", turn, f"<{tag}>: {opens.count(tag)} open, "
                                                        f"{closes.count(tag)} close"))


def _parse_check_body(body: str) -> tuple[str, str | None, str, str | None]:
    """-> (verdict, kind, reason, error_code)"""
    body = " ".join(body.split())
    if m := CHECK_OK_RE.match(body):
        return "ok", None, (m.group(1) or "").strip(), None
    m = CHECK_DEV_RE.match(body)
    if m and (kind := normalize_kind(m.group(1))):
        return "deviation", kind, m.group(2).strip(), None
    # no known kind: still a valid deviation verdict (the kind is optional, see spec); the whole text
    # after "deviation:" is the reason, so an unknown word is not silently mistaken for a kind
    m = CHECK_DEV_NOKIND_RE.match(body)
    if m and m.group(1).strip(" –—-:"):
        return "deviation", None, m.group(1).strip(), None
    if CHECK_DEV_BARE_RE.match(body):
        return "deviation", None, body, "malformed_check"
    return "malformed", None, body, "malformed_check"


def _reachable(plan: list[Step], next_step: int, items: int, step: int) -> bool:
    """May the "think" step `step` be done now? Everything open before it can be passed over without a call."""
    return step >= next_step and all(s.kind == "note" or s.skip_unless or s.each_tool
                                     for s in plan[next_step - 1:step - 1])


def _pass_internal(plan: list[Step], next_step: int, items: int, turn: int, errors: list[Finding]) -> tuple[int, int]:
    """Moves a call past steps that are no call. A "think" step it passes was never checked."""
    while next_step <= len(plan) and plan[next_step - 1].kind != "call":
        if plan[next_step - 1].kind == "think":
            errors.append(Finding("missing_check", turn, f"step {next_step} (think)"))
        next_step, items = next_step + 1, 0
    return next_step, items


def turn_results(messages: list[dict], i: int) -> dict[str, str]:
    """Call id -> result for the assistant message at index i. Only the results that follow it directly: the
    harness numbers the calls of every turn from 0, so an id is not unique within an episode."""
    out: dict[str, str] = {}
    for m in messages[i + 1:]:
        if m.get("role") != "tool":
            break
        out[m.get("tool_call_id")] = m.get("content") or ""
    return out


def is_plan_only(visible: str, calls: list) -> bool:
    """A complete plan and nothing else: no call, no answer. Such a message cannot be meant as the end."""
    return not calls and "</plan>" in visible and not answer_text(visible).strip() \
        and not TOOL_MARKUP_RE.search(visible)


def is_revision_only(visible: str, calls: list) -> bool:
    """A new plan for the remaining steps (also one written as a second <plan>) and nothing else but checks."""
    return not calls and ("</revise>" in visible or "</plan>" in visible) and not answer_text(visible).strip() \
        and not TOOL_MARKUP_RE.search(visible)


def is_continue(messages: list[dict], i: int) -> bool:
    """The harness answered the assistant message at index i with CONTINUE_MESSAGE."""
    nxt = messages[i + 1] if i + 1 < len(messages) else {}
    return nxt.get("role") == "user" and nxt.get("content") == CONTINUE_MESSAGE


def parse_trace(messages: list[dict]) -> Trace:
    tr = Trace()
    errors, flags = tr.format_errors, tr.behavior_flags
    plan: list[Step] = []
    next_step = 1               # the plan step the next tool call executes
    items = 0                   # calls made so far by the "for each" step at next_step
    pending: list[tuple[int, int | None]] = []   # (step, item) executed in the previous turn, awaiting checks
    acted = False               # a tool call has happened
    turn = -1
    for i, m in enumerate(messages):
        if m.get("role") != "assistant":
            continue
        turn += 1
        results = turn_results(messages, i)
        visible = strip_think(m.get("content"))
        calls = m.get("tool_calls") or []
        _check_tag_balance(visible, turn, errors)
        # rollout.py removes every call it parsed, so markup left in the text is a call that was lost
        if m_lost := TOOL_MARKUP_RE.search(visible):
            errors.append(Finding("malformed_tool_call", turn, visible[m_lost.start():][:120]))

        # 1. plan (only one, before the first action)
        plans = PLAN_RE.findall(visible)
        if len(plans) > 1:
            errors.append(Finding("duplicate_plan", turn))
        if plans:
            if acted or tr.plan_versions:
                errors.append(Finding("plan_after_action" if acted else "duplicate_plan", turn))
            else:
                plan = _parse_steps(plans[0], 1, turn, "plan", errors)
                tr.plan_versions.append(PlanVersion(turn, 1, list(plan)))
        if calls and not tr.plan_versions:
            errors.append(Finding("missing_plan", turn))

        # 2. checks: exactly the calls executed in the previous turn, once each, plus the "think" steps that are due
        seen: set[tuple[int, int | None]] = set()
        turn_has_deviation = False

        def read_checks(text: str) -> None:
            nonlocal next_step, items, turn_has_deviation
            for step_s, item_s, body in CHECK_RE.findall(text):
                step, item = int(step_s), int(item_s) if item_s else None
                own = [p for p in pending if p[0] == step]
                if item is None and len(own) == 1:   # one call only: "3" and "3.1" mean the same call
                    item = own[0][1]
                key, label = (step, item), _label(step, item)
                planned = plan[step - 1] if 1 <= step <= len(plan) else None
                if planned and planned.kind == "note" and key not in pending:
                    continue
                verdict, kind, reason, err = _parse_check_body(body)
                think = bool(planned and planned.kind == "think" and key not in pending)
                tr.checks.append(Check(turn, step, verdict, kind, reason, item, think))
                if err:
                    errors.append(Finding(err, turn, f"step {label}: {body.strip()[:120]}"))
                if verdict == "deviation":
                    turn_has_deviation = True
                    if kind is None:
                        flags.append(Finding("deviation_without_kind", turn, f"step {label}"))
                if key in seen:
                    errors.append(Finding("duplicate_check", turn, f"step {label}"))
                elif think and _reachable(plan, next_step, items, step):
                    next_step, items = step + 1, 0
                    if not reason:
                        flags.append(Finding("think_without_result", turn, f"step {label}"))
                elif key not in pending:
                    errors.append(Finding("check_wrong_step", turn,
                                          f"step {label}, pending [{', '.join(_label(*p) for p in pending)}]"))
                seen.add(key)

        # a revision may put a "think" step first and do it in the same turn, so checks behind it see the new plan
        cut = visible.find("</revise>")
        read_checks(visible if cut < 0 else visible[:cut])
        for _, _, body in CHECK_RE.findall(visible[cut:] if cut >= 0 else ""):
            turn_has_deviation |= _parse_check_body(body)[0] == "deviation"

        # 3. revision of the remaining plan
        revisions = REVISE_RE.findall(visible)
        if len(revisions) > 1:
            errors.append(Finding("duplicate_revise", turn))
        n_open, n_close = (sum(m.group(1) == "revise" for m in rx.finditer(visible)) for rx in (TAG_OPEN_RE, TAG_CLOSE_RE))
        if n_open == n_close > len(revisions):   # e.g. from="2.1": a revision starts at a whole step
            errors.append(Finding("malformed_revise", turn, visible[visible.find("<revise"):][:120]))
        if revisions:
            k = int(revisions[0][0])
            if not tr.plan_versions:
                errors.append(Finding("revise_without_plan", turn))
            elif not 1 <= k <= len(plan) + 1:
                errors.append(Finding("revise_out_of_range", turn, f"from={k}, plan has {len(plan)} steps"))
            else:
                new = _parse_steps(revisions[0][1], k, turn, f"revise from {k}", errors)
                plan = plan[:k - 1] + new
                tr.plan_versions.append(PlanVersion(turn, k, list(plan)))
                # a revision right behind a running "for each" step ends it: a retry of one item is a new step
                if k <= next_step or (items and k == next_step + 1):
                    next_step, items = k, 0
            # "ok" says that the plan can stay, so an ok-turn that revises contradicts itself: the model noticed
            # something and did not report it. Visible from the output alone, hence a format error (Marius, 21 Dec 2026)
            if not turn_has_deviation:
                errors.append(Finding("revise_without_deviation", turn))
        elif turn_has_deviation and calls:
            # acting on after a deviation without revising; a deviation followed by the final answer is
            # a legitimate stop (e.g. "train not found" -> report and change nothing)
            flags.append(Finding("deviation_without_revise", turn))

        if cut >= 0:
            read_checks(visible[cut:])
        for key in pending:
            if key not in seen:
                errors.append(Finding("missing_check", turn, f"step {_label(*key)}"))

        # 4. actions execute the next steps of the current plan, in order
        pending = []
        for tc in calls:
            fn = tc.get("function") or {}
            raw = fn.get("arguments")
            try:
                args = raw if isinstance(raw, dict) else json.loads(raw or "{}")
            except (json.JSONDecodeError, TypeError):
                args = {}
            obs = results.get(tc.get("id"), "")
            step = item = None
            if tr.plan_versions:
                next_step, items = _pass_internal(plan, next_step, items, turn, errors)
                # another tool than the one of the "for each" step: the step is over, or had nothing to do
                # (likewise an "if" step whose case is "nothing": foreseen by the plan, so not even a flag)
                while (next_step <= len(plan) and (items or next_step < len(plan))
                       and (own := plan[next_step - 1].skip_unless or (plan[next_step - 1].each_tool,)) != (None,)
                       and fn.get("name") not in own):
                    if not items and plan[next_step - 1].each_tool:
                        flags.append(Finding("for_each_not_executed", turn, f"step {next_step}"))
                    next_step, items = _pass_internal(plan, next_step + 1, 0, turn, errors)
                step = next_step
                if step > len(plan):
                    flags.append(Finding("call_beyond_plan", turn, f"step {step} beyond plan ({len(plan)})"))
                if step <= len(plan) and plan[step - 1].each_tool:
                    items += 1
                    item = items
                else:
                    next_step += 1
                pending.append((step, item))
            tr.actions.append(Action(turn, step, fn.get("name", ""), args if isinstance(args, dict) else {},
                                     obs, obs.lstrip().startswith('{"error"'), item))
            acted = True

        if not calls and is_continue(messages, i):   # a plan or revision came without its next call; the harness went on
            errors.append(Finding("revision_without_call" if acted else "plan_without_call", turn))
        elif not calls:   # the final turn of an episode (or a turn that ends it)
            tr.final_answer = answer_text(visible)
            first_open = next_step + bool(items)   # a "for each" step with at least one call counts as executed
            while first_open <= len(plan) and (plan[first_open - 1].skip_unless   # its case was "nothing"
                                               or plan[first_open - 1].kind != "call"):
                if plan[first_open - 1].kind == "think" and acted:
                    errors.append(Finding("missing_check", turn, f"step {first_open} (think)"))
                first_open += 1
            if tr.plan_versions and first_open <= len(plan):
                flags.append(Finding("plan_not_completed", turn, f"steps {first_open}..{len(plan)} not executed"))

    if pending:   # the episode was cut after a tool call (max turns / timeout): unchecked, not a format error
        flags.append(Finding("ended_without_check", turn, f"steps [{', '.join(_label(*p) for p in pending)}]"))
    elif turn >= 0 and not tr.final_answer:
        flags.append(Finding("no_final_answer", turn))
    # a plan alone shows none of the behavior (act, check, revise): without this rule a model that stops after
    # its plan counts as format-valid (WP1 smoke: all 3 "valid" base-model episodes). A lost call has its own code.
    if tr.plan_versions and not acted and not any(e.code == "malformed_tool_call" for e in errors):
        errors.append(Finding("plan_without_action", turn))
    if turn == -1:
        errors.append(Finding("no_assistant_turn", -1))
    return tr


def format_validity(traces: list[Trace]) -> dict:
    """Share of format-valid episodes and the frequency of each error code (the WP1 metric)."""
    from collections import Counter
    n = len(traces)
    codes = Counter(e.code for t in traces for e in t.format_errors)
    eps_with = Counter(c for t in traces for c in {e.code for e in t.format_errors})
    return {"episodes": n, "format_valid": sum(t.format_valid for t in traces),
            "format_valid_rate": round(sum(t.format_valid for t in traces) / n, 4) if n else None,
            "error_counts": dict(codes.most_common()), "episodes_with_error": dict(eps_with.most_common())}

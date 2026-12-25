"""
evaluation/metrics/plans.py
===========================
Plan quality, revision quality and plan adherence by rule (WP4; Methodology §3.6; specification: docs/metrics.md §3).

Every function answers "yes", "no" or "unclear". The rules only decide what the reference solution settles:

  yes      the plan covers every necessary call of a reference solution, in order, and plans no other change
  no       it cannot work: there is no plan, or a tool the outcome requires is not planned at all
  unclear  anything else, e.g. another way to the goal or a step in free words -> LM judge (judge.py)

What a plan can know: it is written before the first result. A manipulated task is therefore compared with the
reference path of its unmanipulated twin, and where the ticket holds a condition, each of its branches is accepted
(the plan may cover one branch and be revised later, docs/deviations.md §4).

Steps are matched to reference calls by the tool they name and by the values they state. A placeholder ("id from
step 1") fits every value; a stated value that differs from the reference makes the match fail.
"""

from __future__ import annotations

import re
from collections import Counter

from agent_format.parser import Action, PlanVersion, Step, Trace, _parse_steps
from agent_format.spec import IF_RE, strip_think
from sdg_pipeline.db_bahn.choices import is_valid, with_values
from evaluation.check_scoring import WRITE_TOOLS     # schedule_maintenance, assign_crew, set_maintenance_status

YES, NO, UNCLEAR = "yes", "no", "unclear"

# the verifier accepts the timetable as a source of the next stop (trajectory_reward._SAME_SOURCE)
SAME_SOURCE = {"get_train_position": "get_timetable"}
# a plan that uses the second tool in place of the first is not refuted: whether it works out is for the judge
MAYBE_INSTEAD = {**SAME_SOURCE, "check_connection": "get_delay"}

_ENTITY_RE = re.compile(r"^(?:(?:ICE|IC|EC|ECE|RJ|EN)\s?\d+|MA-\d+|WO-\d{4}-\d+|[A-Za-z0-9]+-9\d{3}|\d{4}-\d{2}-\d{2}.*|\d{1,2}:\d{2})$")
_PLACEHOLDER_RE = re.compile(r"\b(?:step|from|result|each|chosen|selected|first|found|same|that|this|new|its|their|earlier|"
                             r"above|candidate|id|ids|number|time|departure|arrival)\b|[<>\[\]{}…]|\.\.\.", re.IGNORECASE)
_TOOL_RE = re.compile(r"\b([a-z]+(?:_[a-z]+)+)\s*\(")


def _split_args(text: str) -> list[str]:
    parts, depth, quote, cur = [], 0, "", ""
    for ch in text:
        if quote:
            quote = "" if ch == quote else quote
        elif ch in "\"'":
            quote = ch
        elif ch in "([{<":
            depth += 1
        elif ch in ")]}>":
            depth -= 1
        elif ch == "," and depth <= 0:
            parts.append(cur)
            cur = ""
            continue
        cur += ch
    return [p.strip() for p in (*parts, cur) if p.strip()]


def _literal(text: str) -> str | None:
    """The concrete value a plan states for an argument, None for a placeholder."""
    raw = text.strip()
    quoted = len(raw) > 1 and raw[0] == raw[-1] and raw[0] in "\"'"
    value = raw[1:-1].strip() if quoted else raw
    if _ENTITY_RE.match(value) or re.fullmatch(r"-?\d+(?:\.\d+)?|true|false", value, re.IGNORECASE):
        return value
    return value if quoted and value and not _PLACEHOLDER_RE.search(value) else None


def stated_calls(action: str) -> list[tuple[str, dict, list, bool]]:
    """The calls a plan step writes: (tool, stated values by name, stated values without a name, are all arguments
    named?). An argument whose value is a placeholder is kept with the value None."""
    out = []
    for m in _TOOL_RE.finditer(action):
        depth, end, quote = 1, m.end(), ""
        while end < len(action) and depth:
            ch = action[end]
            if quote:
                quote = "" if ch == quote else quote
            elif ch in "\"'":
                quote = ch
            else:
                depth += {"(": 1, ")": -1}.get(ch, 0)
            end += 1
        body = action[m.end():end - 1] if not depth else action[m.end():]
        named, bare = {}, []
        parts = _split_args(body)
        for part in parts:
            kv = re.match(r"^(\w+)\s*[=:]\s*(.+)$", part, re.DOTALL)
            if kv and not _ENTITY_RE.match(part):
                named[kv.group(1)] = _literal(kv.group(2))
            else:
                bare.append(_literal(part))
        out.append((m.group(1), named, bare, bool(parts) and not bare))
    return out


def _same_value(stated: str, value) -> bool:
    a, b = (re.sub(r"\s+", " ", str(v)).strip().lower() for v in (stated, value))
    return a == b or (len(a) > 3 and a in b) or (len(b) > 3 and b in a)   # "Innsbruck" for "Innsbruck Hbf"


def fits(step: Step, tool: str, args: dict, strict: bool = False) -> bool | None:
    """Does the step plan this call? True / False; None if it names the tool, but leaves out a named argument that
    the call needs (strict) or states another value (then the call may still serve the same purpose)."""
    calls = [c for c in stated_calls(step.action) if c[0] == tool]
    if not calls:
        return None if re.search(rf"\b{re.escape(tool)}\b", step.action) else False
    best = False
    for _, named, bare, all_named in calls:
        wrong = any(v is not None and k in args and not _same_value(v, args[k]) for k, v in named.items()) or \
            any(v is not None and k not in args and not any(_same_value(v, x) for x in args.values())
                for k, v in named.items()) or \
            any(v is not None and not any(_same_value(v, x) for x in args.values()) for v in bare)
        missing = strict and all_named and any(k not in named for k in args)
        if not wrong and not missing:
            return True
        best = None
    return best


def is_free_text(step: Step) -> bool:
    """An action in prose that names no tool ("Assign the first available conductor")."""
    return step.kind == "call" and not re.search(r"\b[a-z]+_[a-z_]+\b", step.action)


def _cover(steps: list[Step], need: list[dict]) -> dict[int, int] | None:
    """An assignment need index -> step index, in which a normal step covers one call and a "for each" step any
    number; None if there is none. Calls with the same content need one step only once per repetition."""
    options = [[i for i, s in enumerate(steps) if s.kind == "call" and fits(s, c["name"], c["arguments"], strict=True)]
               for c in need]
    taken: dict[int, int] = {}

    def place(n: int, seen: set[int]) -> bool:
        # free steps first: two calls of one tool keep the order in which the plan names them
        for i in sorted(options[n], key=lambda i: i in taken):
            if i in seen:
                continue
            seen.add(i)
            if steps[i].each_tool or i not in taken or place(taken[i], seen):
                if not steps[i].each_tool:
                    taken[i] = n
                else:
                    many[n] = i
                return True
        return False

    many: dict[int, int] = {}
    for n in range(len(need)):
        if not place(n, set()):
            return None
    return {**many, **{n: i for i, n in taken.items()}}


def _in_order(cover: dict[int, int], need: list[dict]) -> bool:
    """A change comes after the necessary reads before it. The crew list is the exception: it is also asked for as an
    answer, and an assignment does not depend on it."""
    return not any(cover[m] > i for n, i in cover.items() if need[n]["name"] in WRITE_TOOLS
                   for m in cover if m < n and need[m]["name"] not in (*WRITE_TOOLS, "get_train_crew"))


def _extra_change(steps: list[Step], need: list[dict], cover: dict[int, int]) -> bool:
    """A change planned without a condition that the reference solution does not contain."""
    used = set(cover.values())
    return any(any(t in s.action for t in WRITE_TOOLS) and not IF_RE.match(s.action) and not s.each_tool
               for i, s in enumerate(steps) if s.kind == "call" and i not in used)


def _judge_steps(steps: list[Step], paths: list[list[dict]], done: frozenset[str] = frozenset(),
                 unread: bool = False) -> tuple[str, str]:
    """(verdict, reason) for steps against several acceptable lists of necessary calls. done: tools that were already
    used, so that a step without them proves nothing. unread: the plan holds lines the parser could not read."""
    problems = []
    for need in paths:
        cover = _cover(steps, need)
        if cover is None:
            absent = {c["name"] for c in need} - {t for t in {c["name"] for c in need} for s in steps
                                                  if re.search(rf"\b{t}\b", s.action)}
            absent -= {t for t in absent if any(MAYBE_INSTEAD.get(t, "-") in s.action for s in steps)} | done
            problems.append(("missing_tool:" + ",".join(sorted(absent))) if absent else "call_not_covered")
        elif not _in_order(cover, need):
            problems.append("other_order")
        elif _extra_change(steps, need, cover):
            problems.append("extra_change")
        else:
            return YES, "covers_reference"
    if all(p.startswith("missing_tool") for p in problems) and not unread and not any(is_free_text(s) for s in steps):
        return NO, problems[0]
    return UNCLEAR, next((p for p in problems if not p.startswith("missing_tool")), "unread_step" if unread else "free_text")


def _confirms(calls: list[dict], i: int) -> bool:
    """Is call i the re-read of a record that was changed before (policy rule 5)?"""
    c, before = calls[i], calls[:i]
    if c["name"] == "get_train_crew":
        return any(w["name"] == "assign_crew" and w["arguments"].get("train_number") == c["arguments"].get("train_number")
                   for w in before)
    # reference paths look a vehicle up by its train and read it again by its own number
    return c["name"] == "get_maintenance_status" and any(w["name"] in WRITE_TOOLS[::2] for w in before) and \
        re.search(r"-9\d{3}$|^<vehicle", str(c["arguments"].get("identifier"))) is not None


def _necessary(calls: list[dict], tools: set[str]) -> list[dict]:
    """The calls the outcome depends on: all changes and one call per distinct read of a required tool. The re-read
    that only confirms a change is a duty of the policy, not a step towards the goal."""
    out, seen = [], set()
    for i, c in enumerate(calls):
        sig = (c["name"], tuple(sorted((k, str(v)) for k, v in c["arguments"].items())))
        if c["name"] in WRITE_TOOLS or (c["name"] in tools and sig not in seen and not _confirms(calls, i)):
            out.append(c)
        seen.add(sig)
    return out


def initial_paths(key: dict, twin: dict | None) -> list[list[dict]]:
    """The necessary calls as a plan can know them before the first result: one list per branch of the ticket."""
    labels = key.get("deviations") or []
    # a rejected proposal has a twin with another ticket; its own path starts with the proposal, as a plan would
    base = key if twin is None or any(lab.get("recipe") == "rejected_proposal" for lab in labels) else twin
    path, tools = base["oracle_calls"], set(base.get("expected_tools") or [])
    paths = [_necessary(path, tools)]
    for b in [*(base.get("plan_forks") or []), *(lab for lab in labels if lab.get("planned"))]:
        step = b.get("oracle_step") or b["detect_oracle_step"]
        own = path if "oracle_step" in b else key["oracle_calls"]
        calls = own[:step] + b["planned"]
        paths.append(_necessary(calls, _branch_tools(path, calls, b["planned"], tools)))
    return paths


def _branch_tools(reference: list[dict], branch: list[dict], planned: list[dict], tools: set[str]) -> set[str]:
    """The tools another branch requires: without those that only the reference path needs, and with those that only
    this branch uses. Otherwise a plan that handles neither case would pass as a plan for this one."""
    return tools & {c["name"] for c in branch} | {c["name"] for c in planned} - {c["name"] for c in reference}


def _with_timetable(paths: list[list[dict]], key: dict) -> list[list[dict]]:
    """The paths again, with the timetable in place of the position: the verifier accepts it as the source of the next
    stop. Its two exceptions hold here too (trajectory_reward._tools_missing): the task wants to hear that there is no
    position report, or the position tool itself holds the labelled deviation."""
    if any((d.get("trigger") or {}).get("tool") in SAME_SOURCE for d in key.get("deviations") or []) or \
            (key.get("facts") or {}).get("flavor") == "position":
        return paths
    more = []
    for path in paths:
        if not any(c["name"] in SAME_SOURCE for c in path):
            continue
        out: list[dict] = []
        for c in path:
            c = {**c, "name": SAME_SOURCE.get(c["name"], c["name"])}
            if c not in out:                    # one timetable serves both
                out.append(c)
        more.append(out)
    return paths + more


def _unread(tr: Trace, turn: int) -> bool:
    return any(e.code == "unparsed_step_line" and e.turn == turn for e in tr.format_errors)


def _planned_choices(steps: list[Step], key: dict) -> dict:
    """The key with the right values the plan itself states. A plan may name a due date before anything is executed,
    and in the isolated planning test nothing is executed at all."""
    stated = [(tool, named) for s in steps for tool, named, _, _ in stated_calls(s.action)]
    values = [next((n[c["arg"]] for tool, n in stated if tool == c["tool"] and is_valid(c, n.get(c["arg"]))), None)
              for c in key.get("choices") or []]
    return with_values(values, key)[0]


def plan_quality(tr: Trace, key: dict, twin: dict | None = None) -> tuple[str, str]:
    """Would the first plan solve the task if it were executed as intended?"""
    if not tr.plan_versions:
        return NO, "no_plan"
    plan = tr.plan_versions[0]
    if any(a.turn < plan.turn for a in tr.actions):
        return NO, "plan_after_action"      # written with knowledge of results: no plan in the sense of §3.2
    key, twin = _planned_choices(plan.steps, key), twin and _planned_choices(plan.steps, twin)
    return _judge_steps(plan.steps, _with_timetable(initial_paths(key, twin), key), unread=_unread(tr, plan.turn))


_ANY_REVISION_RE = re.compile(r"<(?:revise|function=revise)\b([^>]*)>(.*?)(?=</|<tool_call|<function|<check|<revise|\Z)", re.DOTALL)


def written_revision(messages: list[dict], tr: Trace, turn: int) -> tuple[PlanVersion, bool, bool] | None:
    """The revision the agent wrote in this turn: (revision, in the required form?, all lines read?), or None.

    The parser only takes a revision over into the plan if its form is right. Its quality is a question of content, so
    a revision in another form (tool-call syntax, no plan before it) is assessed all the same; the form is reported
    separately. A revision without a single readable step counts as not written."""
    if rev := next((v for v in tr.revisions if v.turn == turn), None):
        return rev, True, not _unread(tr, turn)
    turns = [m for m in messages if m.get("role") == "assistant"]
    for opening, body in _ANY_REVISION_RE.findall(strip_think(turns[turn].get("content"))):
        errors: list = []
        first = re.search(r"\d+", opening)
        steps = _parse_steps(body, int(first.group()) if first else 1, turn, "revise", errors)
        if steps:
            return PlanVersion(turn, min(s.number for s in steps), steps), False, \
                not any(e.code == "unparsed_step_line" for e in errors)
    if any((c.get("function") or {}).get("name") == "revise" for c in turns[turn].get("tool_calls") or []) \
            and turn + 1 < len(turns) and (again := written_revision(messages, tr, turn + 1)):
        return again[0], False, again[2]    # called as if it were a tool; after the error message, written as text
    return None


def left_to_do(tr: Trace, turn: int, dev: dict, key: dict,
               calls: list[tuple[int, str, dict]]) -> tuple[list[list[dict]], frozenset[str]]:
    """What the reference solution still has to do from the state at `turn`, and the tools that were already used.
    The first list is the way that is really open. If the result that decides a condition of the ticket is still to
    come, the other branch follows: like a first plan (initial_paths), a revision may prepare for either."""
    reference, tools = key.get("oracle_calls") or [], set(key.get("expected_tools") or [])
    need, done = _left(tr, turn, dev, key, calls, reference, tools)
    paths = [[reference[i] for i in need]]
    for b in key.get("plan_forks") or []:
        if b["oracle_step"] - 1 in need:
            other = reference[:b["oracle_step"]] + b["planned"]
            rest = _left(tr, turn, dev, key, calls, other, _branch_tools(reference, other, b["planned"], tools))[0]
            paths.append([other[i] for i in rest])
    return paths, done


def _left(tr: Trace, turn: int, dev: dict, key: dict, calls: list[tuple[int, str, dict]], reference: list[dict],
          tools: set[str]) -> tuple[list[int], frozenset[str]]:
    """left_to_do for one path; the open calls as indices."""
    rest = dev.get("reference_rest")
    made = [j for j, c in enumerate(calls) if c[0] < turn and not tr.actions[j].error]
    left = [calls[j][1:] for j in made]
    # a read the harness executed instead of the planned call has delivered its result all the same
    left += [(tr.actions[j].tool, tr.actions[j].arguments) for j in made
             if (tr.actions[j].tool, tr.actions[j].arguments) != calls[j][1:] and tr.actions[j].tool not in WRITE_TOOLS]
    lab = key["deviations"][dev["label"]] if dev.get("label") is not None else None
    spoiled = reference[lab["trigger"]["oracle_step"] - 1] if lab else None
    need = []
    for i, ref in enumerate(reference):
        hit = next((c for c in left if c[0] == ref["name"] and
                    all(_same_value(str(c[1].get(k, "")), v) for k, v in ref["arguments"].items())), None)
        if hit:
            left.remove(hit)
            continue
        repeat = i == rest and ref == spoiled
        if (rest is None or i >= rest) and (ref["name"] in WRITE_TOOLS or repeat
                                            or (ref["name"] in tools and not _confirms(reference, i))):
            need.append(i)
    return need, frozenset(n for n, _ in left) | {calls[j][1] for j in made}


def revision_quality(tr: Trace, rev: PlanVersion, dev: dict, key: dict, calls: list[tuple[int, str, dict]],
                     unread: bool = False) -> tuple[str, str]:
    """Does the revision that answers `dev` (an entry of score_checks()["deviations"]) lead to the goal from the state
    in which it was written? `calls`: the calls as the agent intended them (turn, tool, arguments)."""
    steps = [s for s in rev.steps if s.number >= rev.from_step]
    paths, done = left_to_do(tr, rev.turn, dev, key, calls)
    verdict, why = _judge_steps(steps, _with_timetable(paths, key), done, unread)
    reads = [c for i, c in enumerate(key.get("oracle_calls") or []) if _confirms(key["oracle_calls"], i)]
    if verdict == YES and not paths[0] and any(
            s.kind == "call" and not any(fits(s, c["name"], c["arguments"]) for c in reads) for s in steps):
        return UNCLEAR, "nothing_left"      # the reference has nothing more to do, so it cannot confirm further steps
    if dev["source"] == "self_caused" and (verdict == NO or dev.get("recipe") == "wrong_write"):
        return UNCLEAR, "self_caused"       # the reference does not know how to undo the agent's own error
    return verdict, why


def revision_missing(tr: Trace, turn: int, dev: dict, key: dict, calls: list[tuple[int, str, dict]]) -> bool:
    """The agent reported a deviation at `turn` and wrote no revision. Did the plan have to change? Not if
    - nothing was left to do and the agent did nothing more (it went straight to its answer), or
    - the open steps of the old plan already cover all that is left, e.g. after the final rejection of one order."""
    paths, done = left_to_do(tr, turn, dev, key, calls)
    if not paths[0] and dev.get("recipe") != "wrong_write" and not any(t >= turn for t, _, _ in calls):
        return False                        # a wrong change of its own would still have to be undone
    plan = next((v.steps for v in reversed(tr.plan_versions) if v.turn < turn), [])
    last = max((a.step for a in tr.actions if a.turn < turn and a.step), default=0)
    return dev.get("recipe") == "wrong_write" or _judge_steps([s for s in plan if s.number > last], _with_timetable(paths, key), done)[0] != YES


def _tools_of(tr: Trace, turn: int, numbers: set) -> set[str]:
    """All tools named in the steps with these numbers. A step should name one (the parser reports the others as a
    format error), but a second call that such a step announces does not deviate from the plan."""
    plan = next((v.steps for v in reversed(tr.plan_versions) if v.turn <= turn), [])
    named = [t for s in plan if s.number in numbers for t in _TOOL_RE.findall(s.action)]
    return set(named) if len(named) > len({s.number for s in plan if s.number in numbers}) else set()


def adherence(tr: Trace, calls: list[tuple[int, str, dict]]) -> list[tuple[str, str]]:
    """Per action chosen by the agent: does it execute the step of the valid plan that is due? `calls`: the intended
    calls, so that a call the harness altered does not count against the agent. Calls of one turn are independent
    and may swap places."""
    out: list[tuple[str, str]] = []
    by_turn: dict[int, list[int]] = {}
    for j, a in enumerate(tr.actions):
        by_turn.setdefault(a.turn, []).append(j)

    def step_of(a: Action) -> Step | None:
        plan = next((v for v in reversed(tr.plan_versions) if v.turn <= a.turn), None)
        return next((s for s in plan.steps if s.number == a.step), None) if plan and a.step else None

    for turn in sorted(by_turn):
        idx = by_turn[turn]
        due = [step_of(tr.actions[j]) for j in idx]
        free = Counter({n: 1 for n in range(len(due))})
        first = {}
        for n, j in enumerate(idx):         # its own step first, then a step of a parallel call
            order = [n, *(m for m in range(len(due)) if m != n)]
            first[j] = next((m for m in order if free[m] and due[m] is not None and fits(due[m], calls[j][1], calls[j][2])), None)
            if first[j] is not None and not due[first[j]].each_tool:
                free[first[j]] = 0
        for n, j in enumerate(idx):
            if first[j] is not None:
                out.append((YES, "planned"))
            elif not tr.plan_versions or tr.plan_versions[0].turn > turn:
                out.append((NO, "no_plan"))
            elif due[n] is None:
                out.append((NO, "beyond_plan"))
            elif is_free_text(due[n]):
                out.append((UNCLEAR, "free_text"))
            elif calls[j][1] in _tools_of(tr, turn, {tr.actions[m].step for m in idx}):
                out.append((UNCLEAR, "several_calls"))
            elif fits(due[n], calls[j][1], calls[j][2]) is None:
                out.append((UNCLEAR, "other_value"))
            else:
                out.append((NO, "other_tool"))
    return out

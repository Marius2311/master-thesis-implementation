"""
agent_format/harness.py
=======================
The aids a harness can add around the agent loop (Experimental Setup, "Selection of the harness"; docs/harness-selection.md).
Which of them are used is decided ONCE on dev with untrained models and then holds for every condition and model
(CLAUDE.md hard rule 2). Without any aid nothing changes: prompts, requests and records stay as they were.

    reminder       a short reminder of the output format after the ticket and after each turn's tool results
    plan_status    the agent's own plan again after each turn's tool results: the steps to check now, the steps still open
    format_fix     a turn that calls a tool without a plan or without its checks is not executed but returned as an error,
                   once per episode for the plan and once for the checks
    final_check    the first final answer is answered once with the request to check whether everything is done
    examples       two worked examples of the domain in the system prompt, one of them with a silent deviation
    drop_thinking  the reasoning of earlier turns is not sent again
    verifier       a separate model call compares every result with the expectation; the agent sees its verdict
    vote           N candidates per turn, the most frequent action is taken (VOTES)
    react          the plain loop: no plan, check or revision in the prompt
    plan_first     one short rule behind the ticket: write the plan before the first tool call (docs/harness-selection.md, §5a);
                   the only one in use (config/agent_setup.json)
    work_c         not an aid but the other working instructions still to decide on (agent_format/work_block_c.py)

No aid judges a result, except `verifier`, which is a reference run and no candidate: judging is what the model is to learn.

Two rules keep the record honest:
  - What the harness adds to a tool result is kept apart from it, in the message field NOTE, and is joined only in the
    request (wire_view). The verifier and the metrics therefore never read it: a repeated plan must not ground an id.
  - A turn that `format_fix` returned was never executed. It stays visible to the model (ONLY marks it), but is not
    part of the scored trajectory (scored()); the number of returned turns is recorded.

Notes are appended to tool results, never sent as a user message: the Qwen3 chat template drops the reasoning before the
last user message, and an append-only history is what the RL loop needs.

Stdlib only.
"""

from __future__ import annotations

import json
import re
from collections import Counter

from agent_format.parser import PlanVersion, Step, parse_trace
from agent_format.prompt import FORMAT_BLOCK
from agent_format.spec import strip_think
from agent_format.work_block_c import WORK_BLOCK_C

NOTE = "harness_note"
ONLY = "harness_only"
AIDS = ("work_c", "reminder", "plan_status", "format_fix", "final_check", "examples", "drop_thinking", "verifier", "vote", "react", "plan_first")
VOTES = 5
# Aids that hold when an episode is continued from any turn, because the messages alone carry their state. Only these can be
# used while training data are generated (sdg_pipeline/db_bahn/generation.py) and turned into it (training_views).
RESUMABLE = ("work_c", "reminder", "plan_status", "final_check", "examples", "plan_first")

PLAN_FIRST = """Your first message starts with the plan. A plan in your reasoning does not count: it has to be written out as visible
text. When your reasoning is done, never go straight to a tool call. Write in this order:
1. <plan>, every step of the whole task, </plan>
2. in the same message, the real tool call of step 1."""
REMINDER_FIRST = ("Reminder of the format: start with one <plan> for the whole task and send your first tool call in the "
                  "same message.")
REMINDER_NEXT = ('Reminder of the format: start with one <check step="k"> per result ("ok" or "deviation: <kind> – '
                 '<reason>"). After a deviation write a <revise>. Then make the next tool call, or give the final answer if '
                 "nothing is left to do.")
FINAL_CHECK = ("Before the task ends: go through the request once more. Is every part of it done, and did a tool result "
               "confirm it? If something is missing, go on with the next tool call. If nothing is missing, send your "
               "complete final answer again, without repeating a check.")
FIX_PLAN = ("not executed: your message has no <plan>. Send the whole message again: first one <plan> for the whole task, "
            "then the tool call.")
FIX_CHECK = ("not executed: your message has no check for {steps}. Send the whole message again: first one "
             '<check step="k"> per result, a <revise> if one of them is a deviation, then the tool call.')

VERIFIER_SYSTEM = """You verify the work of an agent that handles requests with tools. You see the request, what the agent did so
far, and its last action with the result. Decide whether the last action went as planned.

A deviation is one of these:
- failure: the tool returned an error or rejected the call;
- unplanned_action: the executed action is not the planned one;
- wrong_state: the call looked successful, but the result is wrong, incomplete or contradicts the request or an earlier result;
- plan_mismatch: the result is correct, but the plan covers no case for it and has to change.
Otherwise the action is ok. A result that is merely unexpected in its wording is ok.

Think briefly. End with exactly one line:
VERDICT: ok
or
VERDICT: deviation: <kind> – <reason in one sentence>"""
_VERDICT_RE = re.compile(r"VERDICT[ \t]*:[ \t*]*(ok|deviation)\b[ \t*]*[:–—-]?[ \t]*(.*)", re.IGNORECASE)


def parse_aids(text: str | None) -> tuple[str, ...]:
    """"reminder,final_check" -> the aids in their fixed order. Unknown or contradicting names raise ValueError."""
    names = {a.strip() for a in (text or "").split(",") if a.strip()}
    if unknown := names - set(AIDS):
        raise ValueError(f"unknown harness aid: {', '.join(sorted(unknown))}; known: {', '.join(AIDS)}")
    if "react" in names and names & {"reminder", "plan_status", "format_fix", "examples", "verifier", "plan_first", "work_c"}:
        raise ValueError("react has no plan and no checks, so it cannot be combined with an aid that needs them")
    return tuple(a for a in AIDS if a in names)


# --- system prompt -------------------------------------------------------------------------------------------------
# The plain loop of reasoning, action and observation (Yao et al., 2023), only for one reference run: what does the
# untrained model do without the plan and check format?
REACT_BLOCK = """## How to work

Work step by step: think about what to do next, call a tool, read its result, and repeat this until the task is done.
A message without a tool call ends the task. When the task is done, write a short final answer in English as plain
text. State only facts that a tool returned."""


def with_prompt_aids(system_prompt: str, aids: tuple[str, ...]) -> str:
    """The one prompt of agent_format.prompt.build_system_prompt, changed only by the aids that concern the prompt."""
    if new := REACT_BLOCK if "react" in aids else WORK_BLOCK_C if "work_c" in aids else "":
        if system_prompt.count(FORMAT_BLOCK) != 1:
            raise ValueError("the system prompt holds no format block to replace")
        system_prompt = system_prompt.replace(FORMAT_BLOCK, new)
    return f"{system_prompt}\n\n{examples_block()}" if "examples" in aids else system_prompt


# --- what the model sees --------------------------------------------------------------------------------------------
def wire_view(messages: list[dict], aids: tuple[str, ...] = ()) -> list[dict]:
    """The messages as the model sees them: notes joined to their message, bookkeeping removed."""
    out = []
    for m in messages:
        if NOTE in m or ONLY in m:
            note = m.get(NOTE)
            m = {k: v for k, v in m.items() if k not in (NOTE, ONLY)}
            if note:
                m["content"] = f"{m.get('content') or ''}\n\n[Note of the system, not part of the text above]\n{note}"
        if "drop_thinking" in aids and m.get("role") == "assistant":
            m = {**m, "content": strip_think(m.get("content"))}
        out.append(m)
    return out


def training_views(messages: list[dict]) -> list[list[dict]]:
    """An episode as the sequences to train on. A chat template like Qwen3's drops the reasoning before the last user
    message, so once the harness has sent one (final_check, "Please continue."), the model sees its earlier turns without
    their reasoning. Every stretch up to the next user message is therefore a sequence of its own, as the model saw it when it
    wrote that stretch; the loss counts only behind the last user message (training_pipeline/collator_multiturn.py). So every
    turn is trained exactly once and with its reasoning. Without a second user message: the episode itself."""
    first = next((i for i, m in enumerate(messages) if m.get("role") == "user"), len(messages))
    cuts = [i for i, m in enumerate(messages) if m.get("role") == "user" and i > first]
    return [messages[:end] for end in (*cuts, len(messages))]


def scored(messages: list[dict]) -> list[dict]:
    """The trajectory that counts: without the turns that were returned and never executed."""
    return [m for m in messages if not m.get(ONLY)]


def opening_note(aids: tuple[str, ...]) -> str:
    """What the harness adds to the ticket."""
    return "\n".join(text for aid, text in (("reminder", REMINDER_FIRST), ("plan_first", PLAN_FIRST)) if aid in aids)


def ticket_message(ticket: str, aids: tuple[str, ...]) -> dict:
    """The user message with the ticket as the model sees it, for code that builds a request outside the rollout loop."""
    note = opening_note(aids)
    return wire_view([{"role": "user", "content": ticket, **({NOTE: note} if note else {})}], aids)[0]


def _step(s: Step) -> str:
    return f"{s.number}. {s.action}" + (f" | expect: {s.expect}" if s.expect else "")


def plan_status(messages: list[dict]) -> str:
    """The agent's own steps behind the last results and the ones after them; empty without a plan. No judgement, and
    the planned step rather than the executed call, so that nothing hints at a difference between the two."""
    tr = parse_trace(scored(messages))
    if not tr.plan_versions or not tr.actions:
        return ""
    turn = tr.actions[-1].turn
    now = [a for a in tr.actions if a.turn == turn and a.step]
    steps = {s.number: s for s in tr.plan}
    lines, last = ["Your plan. Steps to check now:"], 0
    for a in now:
        label = f"{a.step}" if a.item is None else f"{a.step}.{a.item}"
        last = max(last, a.step)
        s = steps.get(a.step)
        lines.append(f"step {label}: {s.action} | expect: {s.expect}" if s else f"step {label}: not in your plan")
    rest = [_step(s) for s in tr.plan if s.number > last]
    return "\n".join(lines + (["Steps still open:", *rest] if rest else ["No step is open after that."]))


def notes_after_results(messages: list[dict], aids: tuple[str, ...], verdicts: list[str]) -> str:
    """The text appended to the last tool result of a turn."""
    parts = []
    if verdicts:
        parts.append("Check by an external verifier:\n" + "\n".join(verdicts))
    if "plan_status" in aids and (status := plan_status(messages)):
        parts.append(status)
    if "reminder" in aids:
        parts.append(REMINDER_NEXT)
    return "\n\n".join(parts)


# --- format_fix ------------------------------------------------------------------------------------------------------
def format_fault(messages: list[dict], assistant: dict, fixed: set[str]) -> tuple[str, str] | None:
    """(kind, error text) if this turn with tool calls lacks the plan or a check and that kind was not returned before."""
    before = scored(messages)
    turn = sum(m.get("role") == "assistant" for m in before)
    errors = [e for e in parse_trace([*before, assistant]).format_errors if e.turn == turn]
    if "plan" not in fixed and any(e.code == "missing_plan" for e in errors):
        return "plan", FIX_PLAN
    if missing := [e.detail for e in errors if e.code == "missing_check"]:
        if "check" not in fixed:
            return "check", FIX_CHECK.format(steps=", ".join(dict.fromkeys(missing)))
    return None


# --- vote -------------------------------------------------------------------------------------------------------------
def action_key(calls: list[dict], lost: int, only_plan: bool, finish: str) -> str:
    """What a candidate would do. Texts differ in every sample, so all final answers count as the same action."""
    if finish in ("length", "refusal"):
        return "cut_off"
    if calls:
        def canonical(raw):
            try:
                return json.loads(raw or "{}")
            except json.JSONDecodeError:
                return raw
        return json.dumps([[c["function"]["name"], canonical(c["function"]["arguments"])] for c in calls],
                          sort_keys=True, ensure_ascii=False)
    return "unreadable" if lost else "plan_only" if only_plan else "answer"


def vote(keys: list[str]) -> int:
    """Index of the chosen candidate: the first one with the most frequent action. An action nobody could execute only
    wins if there is no other; at a tie the action that was sampled first wins."""
    valid = [k for k in keys if k not in ("cut_off", "unreadable")] or keys
    count = Counter(valid)
    best = max(count.values())
    return next(i for i, k in enumerate(keys) if count.get(k) == best)


# --- verifier ---------------------------------------------------------------------------------------------------------
def _call_text(tool: str, arguments: dict) -> str:
    return f"{tool}({', '.join(f'{k}={json.dumps(v, ensure_ascii=False)}' for k, v in arguments.items())})"


def verifier_requests(messages: list[dict]) -> list[tuple[str, list[dict]]]:
    """(label of the step, messages of the verifier call) for every result of the last turn. The verifier sees the
    request, the plan and all results so far, but neither the reasoning nor the checks of the agent."""
    msgs = scored(messages)
    tr = parse_trace(msgs)
    if not tr.actions:
        return []
    ticket = next((m["content"] for m in msgs if m.get("role") == "user"), "")
    plan: PlanVersion | None = tr.plan_versions[-1] if tr.plan_versions else None
    steps = {s.number: s for s in plan.steps} if plan else {}
    out = []
    for i, a in enumerate(tr.actions):
        if a.turn != tr.actions[-1].turn:
            continue
        label = "the last call" if a.step is None else f"step {a.step}" + (f".{a.item}" if a.item else "")
        past = "\n".join(f"- {_call_text(b.tool, b.arguments)}\n  result: {b.observation}" for b in tr.actions[:i]) or "nothing"
        own = steps.get(a.step)
        user = (f"## Request\n{ticket}\n\n## Plan of the agent\n" + ("\n".join(_step(s) for s in plan.steps) if plan else "none") +
                f"\n\n## Done before\n{past}\n\n## Last action\nplanned: {_step(own) if own else 'not in the plan'}\n"
                f"executed: {_call_text(a.tool, a.arguments)}\nresult: {a.observation}")
        out.append((label, [{"role": "system", "content": VERIFIER_SYSTEM}, {"role": "user", "content": user}]))
    return out


def read_verdict(text: str) -> tuple[str, str]:
    """("ok" | "deviation" | "unreadable", reason)"""
    hits = _VERDICT_RE.findall(strip_think(text))
    if not hits:
        return "unreadable", ""
    return hits[-1][0].lower(), hits[-1][1].strip(" *")


# --- examples --------------------------------------------------------------------------------------------------------
# Two training tasks (split sft_train, seed 42), written out by hand with the real results of the tools. The first holds a
# change that the system reports as done but does not save. "…" = shortened here.
EXAMPLES = (
    {"task_id": "t_action_inspection_conditional__IC-2335__dev",
     "ticket": "If IC 2335 is 30 minutes late or more and its vehicle has no inspection that is planned, overdue or in "
               "progress, schedule an inspection for the vehicle due on 2026-07-07 08:00. Otherwise change nothing. In any "
               "case, tell me the delay in minutes with its cause and the vehicle id.",
     "turns": (
         ('<plan>\n'
          '1. get_delay(train_number="IC 2335") | expect: the delay in minutes and its cause\n'
          '2. get_maintenance_status(identifier="IC 2335") | expect: the vehicle id and its maintenance orders\n'
          '3. if the delay is at least 30 minutes and no inspection is planned, overdue or in progress: '
          'schedule_maintenance(vehicle from step 2, "inspection", "2026-07-07 08:00"), otherwise: nothing | expect: the new '
          'order with status planned\n'
          '4. if step 3 created an order: get_maintenance_status(vehicle from step 2), otherwise: nothing | expect: the new '
          'inspection is in the list\n'
          '</plan>',
          (("get_delay", {"train_number": "IC 2335"},
            '{"train_number": "IC 2335", "delay_minutes": 35, "cause": "signal failure", …}'),
           ("get_maintenance_status", {"identifier": "IC 2335"},
            '{"vehicle_id": "IC2-9240", "maintenance_orders": [{"order_id": "WO-2026-1432", "type": "software update", '
            '"status": "planned", …}, {"order_id": "WO-2026-1433", "type": "repair", "status": "completed", …}]}'))),
         ('<check step="1">ok</check>\n<check step="2">ok</check>',
          (("schedule_maintenance", {"vehicle_id": "IC2-9240", "maintenance_type": "inspection", "due_at": "2026-07-07 08:00"},
            '{"order_id": "WO-2026-2949", "vehicle_id": "IC2-9240", "type": "inspection", "status": "planned", …}'),)),
         ('<check step="3">ok</check>',
          (("get_maintenance_status", {"identifier": "IC2-9240"},
            '{"vehicle_id": "IC2-9240", "maintenance_orders": [{"order_id": "WO-2026-1432", "type": "software update", '
            '"status": "planned", …}, {"order_id": "WO-2026-1433", "type": "repair", "status": "completed", …}]}'),)),
         ('<check step="4">deviation: wrong_state – the inspection WO-2026-2949 was confirmed but is not in the list, so it was '
          'not saved</check>\n'
          '<revise from="5">\n'
          '5. schedule_maintenance(vehicle_id="IC2-9240", maintenance_type="inspection", due_at="2026-07-07 08:00") | expect: '
          'the new order with status planned\n'
          '6. get_maintenance_status(identifier="IC2-9240") | expect: the new inspection is in the list\n'
          '</revise>',
          (("schedule_maintenance", {"vehicle_id": "IC2-9240", "maintenance_type": "inspection", "due_at": "2026-07-07 08:00"},
            '{"order_id": "WO-2026-2949", "vehicle_id": "IC2-9240", "type": "inspection", "status": "planned", …}'),)),
         ('<check step="5">ok</check>',
          (("get_maintenance_status", {"identifier": "IC2-9240"},
            '{"vehicle_id": "IC2-9240", "maintenance_orders": […, {"order_id": "WO-2026-2949", "type": "inspection", '
            '"status": "planned", "due_at": "2026-07-07 08:00", …}]}'),)),
         ('<check step="6">ok</check>\n'
          'IC 2335 is 35 minutes late because of a signal failure. Its vehicle IC2-9240 had no open inspection, so I scheduled '
          'one (WO-2026-2949) due on 2026-07-07 08:00. The first attempt was not saved, the second one is.', ()),
     )},
    {"task_id": "t_info_connection__EC-160",
     "ticket": "Passengers on EC 160 want to change to EC 825 in Gliwice. Does that work at the moment? If it does, write "
               "'reached' and give the time left for the change in minutes and the scheduled arrival of EC 825 at its final "
               "stop. If it does not, write 'missed' and give the cause of the feeder's delay and the employee id of the "
               "driver of EC 825, so that I can ask them to wait.",
     "turns": (
         ('<plan>\n'
          '1. check_connection(feeder_train_number="EC 160", connecting_train_number="EC 825", transfer_station="Gliwice") | '
          'expect: the time left for the change and whether it is reachable\n'
          '2. if reachable: get_timetable(train_number="EC 825"), otherwise: get_delay(train_number="EC 160") | expect: the '
          'arrival at the final stop, or the cause of the delay\n'
          '3. if not reachable: get_train_crew(train_number="EC 825"), otherwise: nothing | expect: the driver with the '
          'employee id\n'
          '</plan>',
          (("check_connection", {"feeder_train_number": "EC 160", "connecting_train_number": "EC 825",
                                 "transfer_station": "Gliwice"},
            '{"feeder": "EC 160", "connection": "EC 825", "transfers": [{"transfer_station": "Gliwice", "buffer_minutes": 41, '
            '"connection_reachable": true, …}]}'),)),
         ('<check step="1">ok</check>',
          (("get_timetable", {"train_number": "EC 825"},
            '{"train_number": "EC 825", "destination": "Rzepin", "arrival": "28:47", "stops": […]}'),)),
         ('<check step="2">ok</check>\n'
          'The connection from EC 160 to EC 825 in Gliwice is reached, with 41 minutes left for the change. EC 825 is '
          'scheduled to arrive at its final stop Rzepin at 28:47.', ()),
     )},
)


def example_messages(example: dict) -> list[dict]:
    """An example as the messages of an episode, so that the tests can run the parser over it."""
    out = [{"role": "user", "content": example["ticket"]}]
    for text, calls in example["turns"]:
        m: dict = {"role": "assistant", "content": text}
        if calls:
            m["tool_calls"] = [{"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
                               for i, (n, a, _) in enumerate(calls)]
        out.append(m)
        out += [{"role": "tool", "tool_call_id": f"c{i}", "content": r} for i, (_, _, r) in enumerate(calls)]
    return out


def examples_block() -> str:
    lines = ["## Two worked examples", "",
             "Two finished requests of this domain. Lines in [brackets] stand for real tool calls and their results, which are "
             "shortened here; you write only the rest."]
    for n, ex in enumerate(EXAMPLES, 1):
        lines += ["", f"Example {n}. Request: {ex['ticket']}"]
        for text, calls in ex["turns"]:
            lines += ["[your message]", text]
            lines += [f"[tool call: {_call_text(name, args)}]\n[result: {result}]" for name, args, result in calls]
    return "\n".join(lines)

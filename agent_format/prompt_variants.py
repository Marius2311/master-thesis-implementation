"""
agent_format/prompt_variants.py
===============================
The prompt round (docs/harness-selection.md, §5): two changes of the one system prompt, written from the failures of the
untrained Qwen3-4B in the main run on dev. Texts and rules were final before any of them was run.

    A  working instructions: replaces FORMAT_BLOCK. Same format, same meaning of every tag, shorter, ordered by message.
    B  environment: a section after the domain policy. Explains how trains, vehicles, people and orders belong together.
    C  both

The last round (§5a) adds one short rule, PLAN_FIRST, because the untrained 4B often plans in its reasoning and then calls the tool
without a visible word:
    D  B, the rule at its end
    E  C, the rule at its end; one sentence of A no longer asks for a tool call before it names the visible text
    F  E without the rule, for the rule behind the ticket: the aid `plan_first` of agent_format/harness.py

At most one of them replaces the prompt, for every condition and model (CLAUDE.md hard rule 2); this file goes then.
Until then they are switched on like an aid of the harness: rollout.py --harness prompt_A[,AID].
B holds only facts of the tools and the policy and no word about manipulated results: noticing them is what is measured.

Stdlib only (+ data_pipeline.common).
"""

from __future__ import annotations

from agent_format.prompt import _TOOL_RULE_NATIVE, FORMAT_BLOCK
from data_pipeline.common import TOOLS_BLOCK_TMPL

# The worked example stays word for word: calls stand only in its headings, because models copied them from the text
_EXAMPLE = FORMAT_BLOCK[FORMAT_BLOCK.index("Example with placeholder tools"):FORMAT_BLOCK.index("\n\nThink before each step")]

WORK_BLOCK = """## How to work: plan, act, check, revise

You work in messages. Only a real tool call does something. A plan, a check or a revision is only text: it runs
nothing and changes nothing. So as long as work is left, every message ends with a real tool call. Write the tags as
visible output, not inside your reasoning.

**First message: the plan and the first call.** Write one plan for the whole task, then call the tool of step 1 in
the same message.
   <plan>
   1. <tool(key arguments)> | expect: <what the tool should return>
   2. ...
   </plan>
- One step is one tool call. If you do not know a value yet, name the step it comes from; never invent it.
- Number of calls not known yet: 2. for each <item> from step 1: <tool(arguments)> | expect: <...>
- The result decides what to do: 3. if <condition>: <tool(arguments)>, otherwise: <tool(arguments) or nothing> |
  expect: <...>
- Something has to be compared before you go on: 4. think: <what to work out> | expect: <kind of conclusion>
- Every step ends with "| expect: ...". The answer is not a step.
- This is the only <plan> of the task. Do not write it again and do not write a new one in a later message.

**After tool results: check, then the next call.** Write one check for each call that was just executed, and no other
check. Compare the result with the expectation, with the request and with earlier results.
   <check step="k">ok</check>
   <check step="k">deviation: <kind> – <reason></check>
- "ok": the result is as expected and the rest of the plan stays as it is. Then write no <revise>, just make the next
  call of the plan.
- "deviation": something is wrong, or the plan has to change. kind is one of:
   - failure: the tool returned an error or rejected the call;
   - unplanned_action: the executed action is not the one you planned;
   - wrong_state: the call looked successful, but the result is wrong or contradicts what you know;
   - plan_mismatch: the result is correct, but your plan covers no case for it and has to change.
  Then replace the rest of the plan and call the tool of its first step in the same message:
   <revise from="k">
   k. <new step> | expect: <...>
   </revise>
  The new steps replace step k and all later ones. To repeat a step, revise from that step. If nothing is left to do,
  write "k. nothing" as the only step.
- Calls of a "for each" step are checked one by one: <check step="2.1">ok</check> <check step="2.2">ok</check>. After
  a deviation in step 2, revise from="3" and include the items still open.
- A think step gets its check with the conclusion when its turn comes: <check step="4">ok – <conclusion></check>
- Never check a call that has not returned a result. If you are asked to continue, your last message had no tool call
  and nothing was executed: make the call now.

**Last message: the answer.** When every part of the request is done, write the checks of the last results once, then
the answer in English as plain text below them, outside all tags. The user reads only this text, not your plan or
checks, so it has to hold everything that was asked for. State only facts that a tool returned. Then stop.

Independent calls that you know already may go out together in one message. Think briefly and with a purpose, without
repeating yourself.

""" + _EXAMPLE

ENVIRONMENT_BLOCK = """## How things belong together

- **Four kinds of ids.** A train has a train number ("ICE 1234"), the vehicle it runs with has its own id ("ICE4-9001"),
  an employee has "MA-1234", a maintenance order has "WO-2026-1234". A train number is not a vehicle id:
  `get_maintenance_status` with the train number returns the vehicle id, and `schedule_maintenance` needs that one.
- **Where values come from.** Take ids, stations, depots and times only from the request or from a tool result. A filter
  you have no value for is left out.
- **Late.** How late a train is, is its delay from `get_delay`. The latest of several trains is the one with the largest
  delay, not the one that departs last.
- **Lists.** A search returns at most 10 hits; `total_hits` says how many there are. If there are more, add filters.
- **Finding somebody for a train.** First read the departure and the arrival at the final stop with `get_timetable`. Search
  with the role, the qualification the train needs, the home base if one is named, and the departure time as
  `available_at`: this finds people who are on duty at that time, not those whose shift lasts until the arrival. So
  compare the end of the shift with the arrival, and look with `get_employee_assignments` for another train in between.
  Go through the hits in order until somebody fits, unless the request says whom to take.
- **Maintenance orders.** "planned" and "overdue" are open, "in_progress" is being worked on now, "completed" is done. A
  vehicle often has several orders of different types: touch only the one the request or the rules are about.
- **Next stop.** `get_train_position` names it. The timetable also lists the stops the train has already passed.
- **Causes.** Report the cause of a delay in the words of the tool.
- **The answer** covers every part of the request, each with its ids and with the fixed wording of rule 7 where it applies."""

PLAN_FIRST = """Your first message starts with the plan. A plan in your reasoning does not count: it has to be written out as visible
text. When your reasoning is done, never go straight to a tool call. Write in this order:
1. <plan>, every step of the whole task, </plan>
2. in the same message, the real tool call of step 1."""

_CALL_SENTENCE = "So as long as work is left, every message ends with a real tool call."
WORK_BLOCK_TEXT_FIRST = WORK_BLOCK.replace(_CALL_SENTENCE, "So as long as work is left, every message has two parts: first the visible "
                                           "text (plan, checks, revision), then a real tool call.")

VARIANTS = {"prompt_A": ("work",), "prompt_B": ("environment",), "prompt_C": ("work", "environment"),
            "prompt_D": ("environment", "start"), "prompt_E": ("work_text_first", "environment", "start"),
            "prompt_F": ("work_text_first", "environment")}


def _swap(prompt: str, old: str, new: str) -> str:
    if prompt.count(old) != 1:
        raise ValueError("the system prompt does not have the expected parts")
    return prompt.replace(old, new)


def apply(system_prompt: str, variant: str) -> str:
    """The prompt of agent_format.prompt.build_system_prompt with the parts of one variant."""
    if "work" in VARIANTS[variant]:
        system_prompt = _swap(system_prompt, FORMAT_BLOCK, WORK_BLOCK)
    if "work_text_first" in VARIANTS[variant]:
        system_prompt = _swap(system_prompt, FORMAT_BLOCK, WORK_BLOCK_TEXT_FIRST)
    if "environment" in VARIANTS[variant]:
        tools = TOOLS_BLOCK_TMPL.split("{tools_block}")[0].strip()     # what follows the policy: the tools or the rule for calls
        behind = tools if tools in system_prompt else _TOOL_RULE_NATIVE
        system_prompt = _swap(system_prompt, behind, f"{ENVIRONMENT_BLOCK}\n\n{behind}")
    if "start" in VARIANTS[variant]:
        system_prompt = f"{system_prompt}\n\n## Your first message\n\n{PLAN_FIRST}"
    return system_prompt

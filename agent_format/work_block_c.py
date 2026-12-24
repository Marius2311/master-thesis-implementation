"""
agent_format/work_block_c.py
============================
The working instructions of prompt_C in the version of the last round (docs/harness-selection.md, §5a), word for word as they were run at
95c941c. The switch `work_c` of agent_format/harness.py puts them in the place of FORMAT_BLOCK. They stay a switch only until the prompt is
decided (config/agent_setup.json: prompt_B, config/agent_setup_c.json: prompt_C); then one of the two texts goes, together with this file.
Same format, same meaning of every tag and same example as FORMAT_BLOCK, but shorter and ordered by message.
"""

from __future__ import annotations

from agent_format.prompt import FORMAT_BLOCK

# The worked example stays word for word: calls stand only in its headings, because models copied them from the text
_EXAMPLE = FORMAT_BLOCK[FORMAT_BLOCK.index("Example with placeholder tools"):FORMAT_BLOCK.index("\n\nThink before each step")]

WORK_BLOCK_C = """## How to work: plan, act, check, revise

You work in messages. Only a real tool call does something. A plan, a check or a revision is only text: it runs
nothing and changes nothing. So as long as work is left, every message has two parts: first the visible text (plan, checks, revision), then a real tool call. Write the tags as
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

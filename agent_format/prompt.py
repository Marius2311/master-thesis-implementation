"""
agent_format/prompt.py
======================
The ONE system-prompt builder for every condition, model and corpus (decisions D3 and O1; CLAUDE.md hard
rule 2). It deliberately takes no condition or model argument: C0 (the instructed base model), every trained
variant, the ablations and the larger reference models all receive byte-identical instructions for the same
policy and tools. Only the tool protocol differs, because it is a property of the serving path, not of the
condition:
  - tool_mode="text":   tool signatures in the prompt (Qwen3 <tools> block) and <tool_call> JSON blocks
                        in the output (vLLM without a tool parser, the student's training format);
  - tool_mode="native": tool signatures travel as the API's `tools` parameter (function-calling interface:
                        API models, native evaluation).

The format block below is domain-neutral, so the same block serves the custom domain and the public
benchmarks (wired for τ²-bench / BFCL in WP7). The domain policy carries only domain rules.

    from agent_format.prompt import build_system_prompt
    sys_prompt = build_system_prompt(policy, tools, tool_mode="text")
    prompt_sha(sys_prompt)  # log it with every run

Stdlib only (+ data_pipeline.common).
"""

from __future__ import annotations

import hashlib
import json
from typing import Literal

from agent_format.spec import FORMAT_VERSION
from data_pipeline.common import TOOLS_BLOCK_TMPL

# The behavior instructions (Methodology §3.2, format O1), chosen on dev among the old text and three new prompts and
# frozen (docs/harness-selection.md, §5): a change needs a new selection. Placeholder tools in the example keep the block
# domain-neutral; the example shows one ok step, one visible failure with a revision, and the final answer.
FORMAT_BLOCK = """## How to work: plan, act, check, revise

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

Example with placeholder tools (your tools and steps will differ). The headings only describe the
messages; you write what is below them.
[message 1, sent together with real tool calls of find_item and list_stores]
   <plan>
   1. find_item(name="X") | expect: one item with its id
   2. list_stores(city="Y") | expect: the stores in Y with their free space
   3. think: which store has the most free space | expect: exactly one store
   4. move_item(id from step 1, store from step 3) | expect: the item with the new store
   5. find_item(name="X") | expect: the item in the new store
   </plan>
[message 2, sent together with a real tool call of move_item]
   <check step="1">ok</check>
   <check step="2">ok</check>
   <check step="3">ok – store S2 with 40 free places</check>
[message 3, after an error result; sent together with a real tool call of unlock_item]
   <check step="4">deviation: failure – the move was rejected: item is locked</check>
   <revise from="5">
   5. unlock_item(id from step 1) | expect: the item unlocked
   6. move_item(id from step 1, store from step 3) | expect: the item with the new store
   7. find_item(name="X") | expect: the item in the new store
   </revise>
[message 4, sent together with a real tool call of move_item]
   <check step="5">ok</check>
[message 5, sent together with a real tool call of find_item]
   <check step="6">ok</check>
[message 6, the last one, without a tool call]
   <check step="7">ok</check>
   Item X is now in store S2 (it had to be unlocked first)."""

_TOOL_RULE_TEXT = """## Tool calls

Call a tool with exactly this block, arguments as JSON, one block per call:
<tool_call>
{"name": "tool_name", "arguments": {"argument": "value"}}
</tool_call>"""

_TOOL_RULE_NATIVE = """## Tool calls

Call tools through the function-calling interface, one call per step."""


def build_system_prompt(policy: str, tools: list[dict] | None,
                        tool_mode: Literal["text", "native"] = "text") -> str:
    """policy (domain rules) + tool signatures (text mode only) + tool-call rule + the format block."""
    if tool_mode not in ("text", "native"):
        raise ValueError(f"tool_mode must be 'text' or 'native', got {tool_mode!r}")
    parts = [policy.strip()]
    if tool_mode == "text":
        tools_block = "\n".join(json.dumps(t, ensure_ascii=False) for t in (tools or []))
        parts.append(TOOLS_BLOCK_TMPL.format(tools_block=tools_block))
        parts.append(_TOOL_RULE_TEXT)
    else:
        parts.append(_TOOL_RULE_NATIVE)
    parts.append(FORMAT_BLOCK)
    return "\n\n".join(parts)


def prompt_sha(system_prompt: str) -> str:
    """Short fingerprint of a system prompt, logged with runs and data manifests."""
    return f"{FORMAT_VERSION}-" + hashlib.sha256(system_prompt.encode()).hexdigest()[:16]

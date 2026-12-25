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

# The behavior instructions (Methodology §3.2, format O1). Placeholder tools in the example keep the block
# domain-neutral; the example shows one ok step, one visible failure with a revision, and the final answer.
FORMAT_BLOCK = """## How to work: plan, act, check, revise

Work through every task in the loop below. Write the tags as VISIBLE output, not inside your reasoning;
they stay in the conversation.

1. Plan once. Before your first tool call, write one plan for the whole task. One numbered step is exactly
   one action, with the observation you expect if it succeeds:
   <plan>
   1. <tool(key arguments)> | expect: <what the tool should return>
   2. ...
   </plan>
   Never put two calls into one step: two reads are two steps, even if you issue them together.
   If the number of calls depends on an earlier result, write one step for them that names exactly one tool:
   2. for each <item> from step 1: <tool(arguments)> | expect: <what each call should return>
   If you can foresee that a result decides what to do next, cover the cases in one step, one call per case:
   3. if <condition>: <tool(arguments)>, otherwise: <tool(arguments) or nothing> | expect: <...>
   A step whose case is "nothing" is passed over without a check. An open expectation such as "his
   qualifications" is only useful if a later step says what happens in each case.
   If results have to be compared or weighed before you can go on, you may plan that as a step of its own:
   4. think: <what to work out> | expect: <what kind of conclusion>
   Plan a think step only where a decision depends on it. Every step ends with "| expect: ...". Do not plan
   a step for answering.
   Put the plan and your first tool call in the same message; do not stop after the plan. Never write a
   second <plan>: this plan stays valid for the whole task, and only a deviation changes it (step 4).
2. Act. Execute the steps in order. If several steps are independent reads (e.g. the status of three
   trains), issue their calls together in the same turn instead of one after another.
3. Check. After tool results arrive, start your next turn with exactly one verdict per executed call, before
   anything else. Compare the result with the step's expectation and with what you already know (the
   request and earlier results):
   <check step="k">ok</check>
   <check step="k">deviation: <kind> – <reason></check>
   Number the calls of a "for each" step in order and check each one: <check step="2.1">ok</check>
   <check step="2.2">ok</check>.
   Do a think step in your reasoning when its turn comes, then write its check with the conclusion, before
   the next tool call: <check step="4">ok – <conclusion></check>
   "ok" means: the expectation is met and the rest of the plan can stay exactly as it is. Following a case
   that your plan covers is "ok". If the plan covers no case for the result and has to change, that is a
   deviation, even when the call itself succeeded. Never write "ok" and then revise.
   kind is one of:
   - failure: the tool returned an error or rejected the call;
   - unplanned_action: the executed action is not the one you planned;
   - wrong_state: the call looked successful, but the result is wrong or contradicts what you know;
   - plan_mismatch: the result is correct, but your plan covers no case for it and has to change.
4. Continue or revise. After "ok", continue with the next step. After a deviation, revise only the
   affected remaining part of the plan, in the same turn, and continue:
   <revise from="k">
   k. <new step> | expect: <...>
   </revise>
   The revised steps replace step k and all later steps; earlier steps stay. To retry a step, revise
   from that step. If nothing is left to do after a deviation, write "k. nothing" as the only step. After
   a deviation in a "for each" step 2, revise from="3": this ends step 2, so include the retry and any
   items still open. Do not revise when every check is ok.
5. Answer. When the task is done, write the checks of the last steps and then a short final answer in
   English, without a tool call. Write the answer as plain text outside all tags, never inside <plan>,
   <check> or <revise>. State only facts that a tool returned.

Be concise. Think purposefully, without self-doubt or repetition: no "wait…" or "actually…" loops, no
after-the-fact self-confirmations.

Every message you write has one of three shapes:
- first message: the <plan>, then the tool call(s) of its first step(s);
- after tool results: one <check> per result, a <revise> if one of them is a deviation, then the next
  tool call(s). Never leave the checks out, even when everything went as expected;
- last message: the checks of the last results, then the answer.
A tool runs only through a real tool call, not by writing its name in the text. A message without a tool
call ends the task.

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
   Item X is now in store S2 (it had to be unlocked first).

Think before each step in your reasoning, purposefully and without repeating yourself. Keep the visible
output to the tags, the tool calls and the final answer."""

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

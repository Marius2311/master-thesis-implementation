# Agent format v1 (decision O1)

This document specifies the output format of the target behaviour (Methodology §3.2: plan, act, check, continue or revise). It is the reference for the prompt builder (`agent_format/prompt.py`), the parser (`agent_format/parser.py`) and the verifier, and it is written so that it can move into the Experimental Setup chapter.

## 1. Why a fixed format

The thesis measures *whether* a model checks its steps and *how well* its verdicts match reality. Both need the plan, the expectations and the verdicts as machine-readable text. One format therefore serves every condition (C0–C3, A1–A3), the larger reference models and the public benchmarks (D3): the instructions are byte-identical, only the tool protocol differs with the serving path (§5).

## 2. The format

**Plan.** One plan per task, written before the first tool call and in the same message as that call: one numbered step per action, each with the observation expected if the step succeeds. **One step is exactly one action**: one tool call or one thinking step. A step that names two calls is a format error (`several_calls_in_step`), also when both could run in the same turn: they are two steps, and one turn may execute both. The plan stays valid for the whole episode; only a detected deviation changes it, through a revision, never through a second plan:

```
<plan>
1. find_item(name="X") | expect: one item with its id
2. update_item(id from step 1, status="done") | expect: the item with status done
</plan>
```

**Act.** Steps run in order, one tool call per step. Several calls in one turn execute consecutive steps.

**Thinking step.** An action can also be internal: comparing or analysing results that are already there. Such a step is optional, starts with `think:`, has an expectation like every step and gets its own check, which names the result:

```
3. think: compare the two delays | expect: one train is later
<check step="3">ok – ICE 5 is later, 20 against 5 minutes</check>
```

Its check comes in the turn that passes it, together with the checks of the calls before it. A missing check is an error; an `ok` without a result is flagged (`think_without_result`). There is no observation to hold the verdict against, so checks of thinking steps are left out of the detection metrics and of the check reward (WP3, WP6). Steps that name neither a call nor `think:` ("report the result to the user") are ignored: no expectation, no check.

**"For each" step.** Sometimes the number of calls depends on an earlier result ("update every order you find"). One step then stands for all of these calls and names exactly one tool; its *i*-th call is step *k.i*:

```
1. list_items(status="open") | expect: the open items
2. for each item from step 1: update_item(id, status="done") | expect: the item with status done
```

Calls that are known when planning keep one step each. The parser assigns every call of the named tool to the step until another tool is called or a revision ends it. If the earlier result is empty, the step has no call (behaviour flag `for_each_not_executed` or `plan_not_completed`). Limit: a planned step right after it must use a different tool, otherwise its call is counted as another item.

**"If" step.** If a result will foreseeably decide what to do next, one step covers the cases, with one call per case:

```
1. get_item(id) | expect: its status
2. if the item is open: update_item(id, status="done"), otherwise: find_item(status="open") | expect: the updated item, or the open items
3. if step 2 was a search: update_item(first hit, status="done"), otherwise: nothing | expect: the item with status done
```

Whichever case applies is a planned call, so following it is `ok`. If the case is `nothing` (or there is no `otherwise`), the step is passed over without a check. A case that needs two calls continues in a further "if" step, as above. An open expectation ("its status") is only useful if a later step says what happens in each case; otherwise almost every result fits and the check has nothing to detect. The parser recognises a passed-over step because the next call uses a tool that none of its cases names. Limit: if the following step uses the same tool, its call is counted for the "if" step.

**Check.** The turn after tool results opens with exactly one verdict per call executed in the previous turn; the calls of a "for each" step are checked one by one (`step="2.1"`, `step="2.2"`; if there was only one call, `step="2"` is accepted too). Checks come before anything else in the turn. A short comment may follow `ok` (`ok – 3 orders found`).

`ok` means that the expectation is met **and** the rest of the plan can stay as it is. A result that forces a change of the plan is a deviation even if the call succeeded (kind `plan_mismatch`), unless the plan already covers the case:

```
<check step="2">ok</check>
<check step="2">deviation: failure – the update was rejected: item is locked</check>
```

The prompt and every demonstration always name the kind, one of:

| kind | meaning |
|---|---|
| `failure` | the tool returned an error or rejected the call |
| `unplanned_action` | the executed action is not the planned one |
| `wrong_state` | the call looked successful, but the result is wrong or contradicts what is known |
| `plan_mismatch` | the result is correct, but the plan covers no case for it and has to change |

The kind is **optional for format validity**: `deviation: <reason>` without a (known) kind is a valid check and is flagged `deviation_without_kind`. The kind is **never a reward component**; the check reward uses the binary verdict only (O3). Kind accuracy against the true kind of injected deviations is a diagnostic metric (WP4).

**Revise.** After a deviation, in the same turn, the affected remaining part of the plan is replaced:

```
<revise from="3">
3. unlock_item(id from step 1) | expect: the item unlocked
4. update_item(id from step 1, status="done") | expect: the item with status done
</revise>
```

The revised steps replace step *k* and all later steps; earlier steps stay. *k* may not lie beyond the next pending step. If nothing is left to do after the deviation, the revision says so in one step, `k. nothing`, without an expectation. A retry is a `failure` deviation plus a revision from the failed step. Revisions start at whole steps: after a deviation in a "for each" step *k*, the revision starts at *k*+1, ends step *k*, and contains the retry and the items still open.

**Answer.** The last turn holds the checks of the last steps and a short final answer without a tool call. The answer is plain text outside all tags.

## 3. Validity rules

A trace is *format-valid* when the parser records no format error. The errors are:

| group | codes |
|---|---|
| plan | `missing_plan` (a tool call without a plan), `plan_without_action` (a plan, but no tool call in the whole episode), `plan_without_call` (the first message held only the plan, so the harness had to continue the run, §4), `revision_without_call` (the same for a later message with only checks and a new plan), `plan_after_action`, `duplicate_plan`, `empty_plan`, `step_without_expect`, `unparsed_step_line`, `step_numbering`, `malformed_for_each` (a "for each" step without exactly one tool), `several_calls_in_step`, `malformed_if` (an "if" step without exactly one call per case) |
| tags | `unclosed_tag` |
| tool calls | `malformed_tool_call` (a call the model wrote but nobody could parse, so it was never executed) |
| checks | `malformed_check` (incl. a deviation without a reason), `missing_check`, `check_wrong_step`, `duplicate_check` |
| revisions | `revise_without_deviation` (every check of the turn says `ok`, yet the plan changes: the output contradicts itself), `duplicate_revise`, `malformed_revise` (e.g. `from="2.1"`), `revise_without_plan`, `revise_out_of_range` |
| trace | `no_assistant_turn` |

A plan is required only once the agent acts: a direct answer without any tool call (e.g. to an infeasible request) is format-valid. A plan that is never acted on is not: it shows none of the behaviour the format is meant to record.

Behaviour that is well-formed but questionable is reported separately as **behaviour flags**, never as format errors: `deviation_without_revise` (only in a turn that goes on with tool calls; a deviation followed by the final answer is a legitimate stop), `call_beyond_plan`, `plan_not_completed`, `for_each_not_executed`, `ended_without_check`, `no_final_answer`, `deviation_without_kind`, `think_without_result`.

## 4. How the verifier uses the format

- `format_valid` and `n_format_errors` are reported for every episode (also as GRPO reward keys). They never gate the outcome (`score`). An invalid format sets `check_score` and `combined_reward` to 0 (O3, `docs/check-scoring.md`).
- The `communicate` criterion is graded only on the answer text **outside** the format tags. An expectation in a plan is a guess written before the observation and can never pass for a reported fact.
- An episode counts as solved only if it **ended with an answer** (component `completed`): its last message is a visible assistant turn without a tool call. Episodes cut off by the context limit, the turn limit, the timeout or the token limit of a turn are never solved, even if the database state is already right.
- **A message with nothing but the plan does not end the episode.** Many agent loops take any message without a tool call as the final answer; here that would measure the harness, not the model (Qwen3.6-35B-A3B stopped this way in 117 of 288 runs and solved 81% of the runs it did start). `rollout.py` therefore answers once per run with "Please continue.", the same for every model and without a hint about the task or the format. The run can be solved, but stays format-invalid (`plan_without_call`) and is counted (`continued_after_plan`). In the training-data mode such a turn is sampled again instead. **The same holds for a message with nothing but checks and a revision** (agreed with Marius on 22 Dec 2026): it ended 105 of 288 runs of the untrained Qwen3-4B, 104 of them unsolved, and none of Qwen3.8-27B. It is also answered once per run, stays format-invalid (`revision_without_call`) and is counted separately (`continued_after_revision`). The GRPO loop (WP6) and the benchmark harnesses (WP7) need both rules.
- Think blocks are stripped before parsing, so tags inside the reasoning do not count.

## 5. Prompt and rendering

`build_system_prompt(policy, tools, tool_mode)` returns: the domain policy, the tool protocol, then the domain-neutral format block with a worked example on placeholder tools. The policy keeps every domain-specific rule (searching, rejections and the one retry after a temporary error, assignment and maintenance rules, write confirmations, infeasible requests). Only the generic behaviour instructions (planning, replanning, conciseness, bundling independent reads, the final answer) moved into the format block, so that it serves the public benchmarks unchanged. Its hash (`prompt_sha`, prefix `v1-`) is logged with every run.

- `tool_mode="text"`: tool signatures in the prompt and `<tool_call>` JSON blocks in the output (teacher rollouts on vLLM without a tool parser).
- `tool_mode="native"`: tool signatures travel through the function-calling interface; the model's own chat template renders them, so every model calls tools in the syntax it was trained on. API models and both smoke scripts use it. For models served with vLLM, `rollout.py --tool-parser client` parses the raw text itself (JSON and Qwen XML), because vLLM's Qwen parser drops garbled calls without a trace.

**Canonical student rendering.** verl's ToolAgentLoop always passes the tool schemas to the chat template. The student's canonical prompt is therefore the *native* builder prompt with the tools rendered by the chat template. The GRPO pool uses it, and `grpo_preflight.py` refuses to start when the verl prompt and the evaluation prompt differ in any line. SFT conversion and the student evaluation switch to this rendering in WP5/WP7.

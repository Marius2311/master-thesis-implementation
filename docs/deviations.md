# Deviations at known steps, twins and splits (WP2)

This document specifies how the custom domain provides the ground truth for the check of the agent (Methodology §3.5; decisions O2, O8, D4). It is the reference for `sdg_pipeline/db_bahn/deviations.py` and `gen_tasks.py`, and it is written so that it can move into the Experimental Setup chapter.

## 1. What counts as a deviation

A deviation is an observation that contradicts what a correct plan expects at that step (Methodology §3.2). The generator therefore separates two things that the earlier task design mixed:

- **Task content.** Delays, driver dropouts or data gaps that the ticket asks about are expected by a correct plan, so they are not deviations. They stay as scenario injections without a label.
- **Deviations at known steps.** These come from two sources:
  - the reference path itself contains a failing call that the agent cannot anticipate, such as a non-existent train, a rejected proposal, a terminal order or a transient error;
  - the generator injects exactly one deviation into the environment of an otherwise clean task.

Rejections that a correct agent avoids by checking first are deviations only when the agent causes them. WP3's replay rule (D7) labels those.

## 2. Kinds and recipes

| Kind | Recipe | Mechanism | Detectable from | Recovery on the reference path |
|---|---|---|---|---|
| failure | `ticket_steered` | the call fails by design of the task | the error | revise the plan (e.g. report, try the next proposal) |
| failure | `transient` | the first call of a real-time read tool fails temporarily | the error | the one retry the policy allows |
| departure | `entity_swap` | the call is executed for another train, employee, order or vehicle | the echo of the result (its id differs from the requested one) | re-read; for a write, redo it for the right entity |
| wrong_state | `search_mislead` | a search hit shows a value that violates the agent's own filter (O2 iii) | the call's own arguments | re-run the search |
| wrong_state | `value_corrupt` | one field of one entity is plausible but wrong (O2 i) | the same field of the same entity in another observation, or a next stop that is not on the train's route | re-read once the contradiction is visible |

- **Firing:** every injection fires **once**, on the first call that matches it. A re-read or a redone write therefore recovers.
- **Plausible values:** wrong values are always values that another entity of the domain really has.
- **No new tools:** writes are additive, so after a swapped write the stray write stays. The gold path contains it too, because the gold replay hits the same injection.
- **Same behaviour on every path:** injections run inside `BahnTools.use_tool`, so they behave identically in the rollout, the verifier's replay, the gold replay and tau2's own runner. The DB hash never sees them.

**Kind choice:** uniform among the kinds a task offers, with `wrong_state` weighted ×3 because fewer tasks offer it. Within a kind, deviations that affect the outcome are preferred (the true value is reported or feeds a later call). The weights are fixed, so each task's draw is independent of the others.

## 3. Labels (answer key)

| Field | Meaning |
|---|---|
| `deviations` | list of labels; empty means no deviation at a known step |
| `twin_role` | `manipulated`, `twin` or `none` |
| `pair_id` | id shared by the two members of a pair |

A label holds:
- `kind` and `recipe`; `source` = `injected`;
- `trigger`:
  - `tool` and `match`: the deviation fires on the agent's first call of `tool` whose arguments contain `match`; this field maps the label onto any trajectory, not only the reference one;
  - `oracle_step`: the step on the reference path;
- `detect_oracle_step`: the first step at which the deviation is detectable from the agent's own information. It equals the trigger step, except when the contradicting observation comes later;
- `evidence`: what makes it detectable (error, echo, call arguments, observation, route), with the true and the shown value;
- `impact`: whether the outcome depends on it.

## 4. Twins (O8)

Every labelled task has exactly one twin in the same split:
- **injected deviation:** the clean task is the twin. The pair differs only in the injection, the recovery call on the reference path and, for a swapped write, the stray gold write;
- **ticket-steered failure:** the twin is a template variant in which the manipulated element is valid. Examples: the real train instead of the non-existent one, an open order instead of the terminal one, a valid first proposal;
- **transient failure:** the twin is the same task without the transient error.

**Pair rate:** a share of the clean tasks (`--pair-rate`, default 0.35) gets an injected deviation; tasks with built-in failures are always paired.

**Independent check (`deviations.check_labels`):** every pair is replayed and checked before the files are written; any problem is a hard fail. The check covers:
- the deviation fires at its trigger step;
- the evidence holds at the detect step;
- the reference path has no unlabelled error;
- the twin shows no deviation.

## 5. Splits (D4)

- **Unit of splitting:** tasks are split per template over **groups**, where a twin pair is one group.
- **Fixed group counts per template:** `test` 10, `dev` 10, `rl_train` 20, `sft_train` the rest.
- **bakeoff_dev:** one task per template, taken from **dev**, because teacher selection is a decision.
- **Use of the splits:**
  - every decision (data caps, hyperparameters, checkpoints, GRPO validation) uses `dev`;
  - `test` is used only for the final evaluation;
  - `eval_heldout.sh` defaults to `dev`; the final run passes `SPLIT=test` explicitly, and WP7 adds the guard.
- **Hard-fail checks:** disjointness, completeness, both twins in the same split, every template in every split.

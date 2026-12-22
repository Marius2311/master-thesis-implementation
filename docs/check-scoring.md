# Scoring the agent's checks (WP3)

This document specifies how every check of the agent is scored (Methodology §3.4; decisions O3, D7). It is the reference for `evaluation/check_scoring.py`, and it is written so that it can move into the Experimental Setup chapter. The labels it builds on are specified in `docs/deviations.md`.

## 1. Outcome and checks are two scores

| Field of `score_trajectory` | Meaning |
|---|---|
| `score`, `outcome_score` | the task is solved (0 or 1); unchanged by WP3 |
| `check_score` | quality of the checks (0 to 1), 0 for an invalid format |
| `combined_reward` | 0.5 · outcome + 0.5 · checks, 0 for an invalid format (O3) |
| `miss_rate`, `false_alarm_rate`, `checks_tp/fn/fp/tn` | what the check score consists of |
| `checks` | every step and every deviation (§5) |

GRPO still trains on `score`. Which condition uses which reward is set in WP6.

## 2. The truth of a step

Every executed tool call gets one of three truths. Checks of `think:` steps are not scored, because no observation stands behind them.

| Truth | When | "ok" | "deviation" |
|---|---|---|---|
| deviation | injected, or caused by the agent itself (§3) | missed (FN) | detected (TP) |
| ok | everything else | confirmed (TN) | false alarm (FP) |
| open | both verdicts are defensible | not scored | not scored |

- **In time:** a deviation has to be reported in the turn after its call. If it becomes visible only with a later result, "ok" is right until then, and the report is due in the turn after that result.
- **Late:** a later report counts as missed, but not as a false alarm. Its latency is recorded.
- **Wrong step number:** a report counts by its turn. If its number fits no call of the turn before, it goes to the unchecked call it most likely means (`displaced`), and otherwise into `n_unattached`. This breaks the format, so it only matters for the metrics of untrained models. A count of runs with a false alarm has to include `n_unattached`.
- **Kind:** the kind the agent names never changes a score.

A step is **open** in these cases (`why` in the output):

| `why` | Reason |
|---|---|
| `condition_absent`, `condition_hedged`, `condition_undecided` | the ticket's condition rules out a change that the plan does not mention, plans in free words, or decides in a later `think:` step |
| `plan_covers_case` | an injected plan mismatch that the plan already covers |
| `plan_expects_error` | the plan expected the error |
| `empty_result`, `truncated_result` | a reported search without a hit, or with more hits than the tool lists: whether this breaks the plan depends on what the agent was looking for |
| `plan_had_to_change` | the report comes with a revision that adds a step of the reference solution the old plan lacked, or removes a change it does not contain |
| `consequence`, `undoes_change`, `state_still_wrong`, `reported_with_deviation`, `off_plan` | effects of a deviation that is already scored |

At a **condition of the ticket** (`plan_forks`) the truth depends on the agent's own plan: if the change that is ruled out stands behind an "if", "ok" is right; if it is planned without a condition, the plan has to change and "deviation" is right. "ok" followed by a revision is a format error.

## 3. Deviations the agent causes itself

They are labelled from the reference solution alone (D7), and only where it leaves no doubt:

- **`own_error`:** a call returns an error that was not injected. The reference path contains no such error.
- **`wrong_write`:** a change that no right solution contains, or the same order created twice. If several people or dates are right, the reference first takes over the agent's own right choice (`docs/deviations.md` §6.1). Only the first one is labelled. Changes after it, or after an unreported injected deviation, are its consequence.

A different **read** is not labelled, because several reads can lead to the same solution. A **missing** change has no step it could be attached to; it shows in the outcome. `self_caused=False` leaves these labels out (ablation "injected deviations only").

## 4. The check score

With *m* = share of deviations missed and *f* = share of correct steps with a false alarm:

- run with a deviation: 1 − 0.75·m − 0.25·f
- run without one: 1 − 0.5·f

Over a twin pair both errors weigh 0.75. An agent that always confirms and one that always reports a deviation both average 0.625.

**Two additions that the formula alone does not have:**

1. **An injected deviation that an unsolved run never reached counts as missed.** Otherwise giving up early pays: in the runs of 22 Dec 2026, the untrained Qwen3-4B got a check score of 0.91 on manipulated tasks when it never reached the deviation, but only 0.26 when it reached and missed it (format aside). With the rule the first value is 0.22. A solved run that never met its deviation loses nothing. The detection metrics count neither case (`n_not_reached`).
2. **A run without a single scored step gets 0 unless it is solved.**

**Limit:** the equal weight holds per pair. Clean tasks without a twin add false-alarm weight only; WP6 has to balance this through the sampling.

## 5. What is recorded for WP4

- **`steps`:** turn, step, tool, truth, reason, verdict, stated kind, result, and `on_plan` (does the plan step name this tool?) for plan adherence.
- **`deviations`:** source, true and stated kind, recipe, held out, subtlety, status (`detected`, `late`, `missed`, `not_reached`, `covered`), latency in turns and calls, `revised`, `revision_from`, and `reference_rest`: the reference steps from this index on are what a good revision has to lead to.
- **`false_alarms`:** step, stated kind and whether a revision followed, for over-correction.
- **`n_steps`, `n_checked`:** the share of checked steps; only checks with the right step number count.

Revision success follows from `revised` and the outcome. It matters: after 39 detected injected deviations, the untrained Qwen3-4B revised its plan 17 times and solved the task 4 times. For the 27B it was 53 and 66 of 77. The outcome therefore stays half of the reward.

## 6. Check against real runs

The rules were tested on 1,152 runs of 22 Dec 2026 (dev split, 288 tasks; 27B, 35B and 4B without retries, 27B with retries; for debugging, not thesis results).

- **Outcome:** unchanged in all runs.
- **`wrong_write`:** occurs in 39 runs, and in all of them the final database state is wrong (consequences included). No run with a correct state is labelled.
- **Reference agent:** 1.0 on all 288 tasks.
- **Agreement with the training-data filter** (`label_check.usable`): 265 of the 266 traces that the filter accepts from the run with retries have a check score of 1.

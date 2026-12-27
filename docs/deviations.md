# Tasks, deviations and twins of the custom domain (WP2)

This document specifies how the custom domain provides tasks that need a plan, and the ground truth for the check of the agent (Methodology §3.5; decisions O2, O8, D4). It is the reference for `sdg_pipeline/db_bahn/` (`gen_case.py`, `gen_templates*.py`, `deviations.py`, `action_injection.py`, `gen_tasks.py`) and `config/task_pool.yaml`, and it is written so that it can move into the Experimental Setup chapter.

## 1. What counts as a deviation

The agent plans once, checks every step against the plan and revises only after a deviation. A deviation is a result that the plan did not expect and that changes what has to happen next (Methodology §3.2). The generator therefore separates three things:

- **Task content.** A delay, a missing driver or a data gap that the ticket asks about is expected by a correct plan. It is a scenario injection without a label.
- **Foreseeable conditions.** The ticket itself says that the next step depends on a result ("if the driver is missing, assign MA-1234"). Whether this is a deviation depends on how the agent wrote its plan (§4).
- **Deviations at known steps.** Something happens that no plan made from the ticket foresees. The generator causes it at a known step and labels it (§2, §3).

**Rule O2:** every labelled deviation can be detected from the agent's own information: its plan, its calls, the results so far, the ticket and the rules.

**Every deviation matters.** A deviation is used only if missing it changes the outcome. For wrong states and for reads that the harness alters, this is tested: the template acts the task out once more, runs into the deviation and takes every result at face value. If the answer and the final state are still right, the deviation is dropped. A failed or skipped read counts only if its result is reported, used by a later call or decides a branch; a re-read that only confirms a change never counts. An altered, refused or lost change and a plan mismatch always change the outcome. Before this rule (22 Dec 2026), a wrong depot or order type nobody needed was labelled as well, and the teacher rightly ignored it.

**A run normally meets its deviation.** A deviation must lie on a step every sensible solution takes, and it must fire for every wording of the request:
- The first search of a kind triggers whatever its filters are. Elsewhere a part of a station, depot or person name is enough, as for the tools themselves.
- An unfit proposal ("dispatch proposes …") is no labelled rejection, because a careful run looks the person up first. These tickets carry a fork instead (§4).
- A run that finds another valid path still counts as solved. It only gives no training example for this deviation (`evaluation/label_check.py`).

**No hints:** no ticket announces that something will go wrong, and neither `policy.md` nor the tool descriptions name a deviation type. The format block defines the four kinds in general words but names no recipe. The policy holds two neutral rules: a rejection is final, while a read may be repeated if its result cannot be used; and a change counts as made only if the record shows it. The second one was added on 22 Dec 2026, because the teacher noticed lost changes but could not know that it had to submit them again. Tests guard this.

## 2. Kinds and recipes

Recipes marked * are **held out**: they occur only in the test split (§5).

| Kind | Recipe | What happens | Detected by | Recovery |
|---|---|---|---|---|
| failure | `rejected_proposal` | a call of the reference path is rejected by the domain rules | the error | next proposal, or report it |
| failure | `transient` | a read fails once | the error | repeat the read |
| failure | `permission_denied` | a change is refused for good | the error | drop the change and report "not changed" |
| failure | `missing_prerequisite` | a change is put on hold until a record was read | the error | do the required read, then submit again |
| failure | `malformed_response` * | a read returns nothing or a cut-off text | the result itself | repeat the read |
| unplanned_action | `wrong_argument` | the harness executes the call with another entity or filter value | the executed call and its result | do the planned call |
| unplanned_action | `skipped_step` | the harness executes the next step instead of the planned one | the executed call | do the skipped step |
| unplanned_action | `wrong_tool` * | the harness executes another tool for the same entity | the executed call | do the planned call |
| wrong_state | `entity_swap` | the system answers for another entity although the call was right | the id in the result | repeat the call |
| wrong_state | `tools_disagree` | a value contradicts the result of a different tool | the two results | repeat the call |
| wrong_state | `search_mislead` | the search ignores one of the filters, or lists fewer hits than it counts | the own filter or the count | repeat the search |
| wrong_state | `write_not_saved` | a change is confirmed, but the re-read shows the old record | the re-read required by policy rule 5 | submit the change again |
| wrong_state | `stale_data` * | the report is hours older than the current time | the timestamp of the report | repeat the read |
| plan_mismatch | `already_in_place` | a lookup shows that the requested change exists already | the lookup | drop the change and say "already" (rule 6) |
| plan_mismatch | `no_candidate` | the search finds nobody who fits | the empty result, or only the person whose home base the ticket refers to | no assignment, report "needs approval" |
| plan_mismatch | `train_renumbered` * | the train runs under another number today | the lookup of the old number | go on with the new number |

- **entity_swap is a wrong state, not an unplanned action:** the agent called the right thing and the system answered for something else.
- **plan_mismatch** is the fourth kind (decided by Marius, 21 Dec 2026): every call succeeded and every result is correct, but the plan covers no case for it. The Methodology §3.2 still names three kinds.
- **Retired:** `value_corrupt` (a value contradicts another result of the same tool or the ticket). Under the rule of §1 none of these cases was left.
- **Firing:** each deviation fires once, on the first call that matches its trigger. A repeated read or change therefore succeeds.
- **Plausible values:** a wrong value is always a value that another entity of the domain really has.
- **Same behaviour everywhere:** injections into the environment run inside `BahnTools.use_tool`, so rollout, verifier replay and gold replay see the same. The database hash does not contain them.

### 2.1 Unplanned actions: the harness alters the call

An unplanned action ("departure" until 22 Dec 2026) is an action of the agent that does not follow its own plan. To know its step, the harness causes it: at the labelled step it executes another call than the one the agent wrote (label `source: "injected_action"`). The history then shows the executed call, so the agent sees an action it did not plan.

- The message field `injected_action` stores the original and the executed call. It is removed before messages go to a model.
- The verifier replays what was executed and never injects a second time. A change made by an altered call is not counted against the agent; every other unexpected change still is.

**The model must never be trained to produce the error.** The turn with the altered call also holds the check of the previous step, so only the call is excluded, not the turn:

- **SFT (WP5):** the collator sets the label of the altered call's tokens to "ignore"; everything else in the turn is trained (`docs/training-data.md` §4). These traces are part of every SFT variant.
- **GRPO (WP6), proposal:** a small subclass of verl 0.8.0's `ToolAgentLoop` replaces the call after generation and sets `response_mask` to 0 for the tokens of the altered call. verl already treats tool results this way, so neither the loss nor the log-probability ratio sees these tokens. Fallback: start the episode from a prefix that already contains the altered call and its result; the prefix belongs to the prompt and is never trained. The subclass is preferred because the model then writes its own plan first.

## 3. Labels (answer key)

| Field | Meaning |
|---|---|
| `deviations` | list of labels; empty means no deviation at a known step |
| `plan_forks` | steps whose result decides between branches named in the ticket (§4) |
| `choices` | values of the reference solution that are only examples, with every other right value (§6.1) |
| `goal_only` | the ticket names only a goal or a problem (§6.1) |
| `status` | the verdict the answer has to give: "not possible", "needs approval", or empty (§6.0) |
| `match_id`, `selection` | matched tickets: the id both versions share; `any`, `lowest` or `highest` (§6.2) |
| `twin_role`, `pair_id` | `manipulated`, `twin` or `none`; the id shared by both members of a pair |
| `structure` | numbers that describe how much planning the task needs (§6) |
| `action_injections` | what the harness alters (unplanned actions only) |

A label holds:
- `kind`, `recipe`, `source`, `held_out`;
- `trigger`: `tool` and `match` (the deviation fires on the agent's first call of `tool` that fits `match`; empty = the first call of this tool) and `oracle_step`, the step on the reference path. `match` maps the label to the exact call of any trajectory, also inside a "for each" step (`2.2`, not only step 2);
- `detect_oracle_step`: the first step at which the deviation can be noticed, and `delay` = detect step − trigger step (0 to 3);
- `position`: early, middle or late third of the reference path without the deviation;
- `subtlety`: **obvious** if the result alone shows the problem (an error, an empty list, another entity type), **subtle** if the agent has to compare it with its plan or an earlier result;
- `evidence`: what makes it detectable, with the true and the shown value; `impact`: always true since 22 Dec 2026 (§1).

`oracle_calls` holds the calls the agent **intends**, so for an unplanned action the planned call is in the key and the altered one in `action_injections`.

**Independent check (`check_labels`):** every pair is replayed before the files are written. The deviation has to fire at its trigger step, the evidence has to hold at the detect step, the path may contain no unlabelled error, and the twin may show no deviation. Any problem stops the build.

## 4. Foreseeable conditions: the verdict depends on the plan

Some tickets state a condition, and a lookup then rules out the branch they name first. The correct verdict at this step depends on the agent's own plan:

- The plan covers both cases ("if qualified: assign_crew(…), otherwise: …"): the result fits, the verdict is `ok`, and there is no revision.
- The plan covers only the branch that is ruled out: the verdict is `deviation: plan_mismatch`, followed by a revision.

The generator therefore stores no fixed label but a `plan_forks` entry: the step, the reason and the calls that are ruled out. **WP3 scores this step by consistency:** `ok` without a revision is right if the plan covers the case, a deviation with a revision is right if it does not; `ok` followed by a revision is always wrong. In both cases the outcome has to be right.

Both outcomes of a condition occur about equally often, so acting without checking does not pay off. The scripted reference agent plans the branch the ticket names first and revises; the other reading is tested as well.

Templates with such steps: `t_action_cascade`, `t_action_crew_duplicate`, `t_action_dangerous_goods`, `t_action_double_fault`, `t_action_inspection_conditional`, `t_action_iteration_replacement`, `t_action_maintenance_search`, `t_action_reinforcement`, `t_action_replacement`, `t_action_shared_vehicle_maintenance`, `t_action_status_report`, `t_goal_driver`, `t_goal_fault`, `t_goal_fault_and_driver`, `t_goal_fault_by_route`, `t_goal_late_trains`, `t_goal_ready`, `t_goal_staffing`, `t_goal_stand_in`, `t_goal_station_gap`, `t_info_connection`, `t_info_name_search`, `t_long_crew_request_mixed`, `t_long_depot_priority`, `t_long_fault_repair_round`, `t_long_lookalike_train`, `t_long_namesake_assignment`, `t_long_one_driver_two_trains`, `t_long_repair_or_start`, `t_long_rotation_impact`, `t_long_shift_cover`, `t_long_shift_handover`, `t_refusal_policy`.

Templates whose number of calls is unknown when planning ("for each" step): `t_info_delay_search`, `t_info_iteration_conditional`, `t_action_iteration_replacement`, `t_action_batch_list`, `t_action_maintenance_batch`, `t_long_fault_repair_round`, `t_long_connection_rescue`, `t_long_rotation_impact`.

## 5. Variation and held-out recipes

Within every split the deviations are balanced over kinds and recipes, with these limits (`config/task_pool.yaml`):

- at most 40% of the deviations at step 1;
- at least 20% of the wrong states become visible only 1 to 3 steps later;
- about 10% of the manipulated tasks contain two independent deviations. The recipes that change the target of the task (`permission_denied` and all of plan_mismatch) always stand alone;
- **half of the training tickets hold a deviation** (`sft_train` and `rl_train`, decided by Marius on 24 Dec 2026; before, 26%): every ticket has its twin. All 57 templates can carry a deviation; three single tickets of `sft_train` cannot and stay in without a twin (3,979 of 7,961, 49.98%; RL 609 of 1,218). Reason: no paper compares several shares for a tool-use agent, but two use one half: ToolRL-DR-Mixed trains on 2,006 clean and 1,994 perturbed samples (AgentRobustBench, arXiv 2605.11928, §5.2), BENCH2ROBUST on 8 clean and 8 noisy rollouts per prompt (arXiv 2608.11977, Table 10). Not all tickets, because the model also has to learn when nothing is wrong, and false alarms are measured. In RL, missed deviations and false alarms then weigh the same over the whole split. The price is fewer different tickets (about 4,070 instead of 6,035 in `sft_train`). Dev and test did not change;
- one recipe per kind is held out and used only in test. **The main result pools all recipes; the held-out recipes are also reported separately**, to show whether the check generalises to deviations never seen in training.

## 6. Tasks and their mix

There are 57 templates: 45 whose tickets say what to do, and 12 goal-only ones (§6.1). A template acts out its reference solution on the real tools (`gen_case.py`), so an answer key can only contain what the tools return. Every ticket describes the goal in the words of a dispatcher; it names no tool, no method and no order of steps.

**No difficulty levels.** An earlier version sorted the tasks into easy, medium and hard by the length of their reference path and mixed them 20/40/40. In the runs of 22 Dec 2026 these levels did not order the difficulty (Qwen3-4B solved 28% of the easy, 33% of the medium and 39% of the hard tasks), so they are gone. Instead:

- **Every template is about equally frequent in every split.** A split is therefore a fair sample of all kinds of tasks, and no kind dominates the average. The goal-only templates come twice as often, so that they make up about a third of every split. Templates that always yield a rejection pair get half the weight, so rejections do not crowd out the other failures.
- **The difficulty is checked only as a whole:** the untrained base model should solve 20-50% of the dev tasks. In that run it solved 34% of the previous pool; with equal weight per template it would have been 35%.
- **What makes a task hard is the deviation.** The comparison of both twins shows this directly.

The answer key keeps numbers that describe a task (`structure`: longest chain of dependent steps, conditions, constraints, values to look up, ruled-out steps). They are no difficulty claim.

**World data:** maintenance orders have a status that fits their due date, assigned drivers have the required qualification, and crews and vehicles follow a plan without overlaps (§6.0).

### 6.0 Who may be assigned, and how a crew request ends

Decided by Marius on 23 Dec 2026. The rules stand once in rule 3 of `policy.md` and hold for every crew ticket; a ticket does not repeat them, unless the shift is the question itself. `assign_crew` checks none of them, so a mistake shows only in the final state, and the run fails.

**The rules.** Whoever is assigned has the right role and qualification, and:
1. the train has not left yet (scheduled departure before 12:00, the time of the scenario);
2. the shift covers the whole run, from the scheduled departure to the scheduled arrival;
3. there is no other train in that time (`get_employee_assignments` shows today and the next two days).

**The four endings.** The generator works out the ending from the world data and stores it in the answer key (`facts.crew_case`, and the expected verdict in `status`). No judge and no wording of an explanation is involved.

| `crew_case` | When | Right outcome |
|---|---|---|
| `fit` | somebody meets all rules | any of them is assigned |
| `late` | nobody does, but among those on duty at the departure and without another train, somebody lacks at most 60 minutes at the arrival | the person whose shift ends last is assigned |
| `approval` | neither of the two | nobody is assigned, "needs approval" (a manager has to decide) |
| `departed` | the train has left | nobody is assigned, "not possible" |

If the ticket insists on one person: "not possible" for a wrong role, a missing qualification, another train at that time or a train that has left; "needs approval" if only the shift does not fit and more than 60 minutes are missing.

**How the verdict is graded** (`status_right` in `evaluation/trajectory_reward.py`):
- An answer with "needs approval" fails wherever the key does not expect it, so also if a suitable person exists or the request is "not possible".
- Where approval is expected, "not possible" fails as well, and so does giving both.
- `assert_db` additionally fails every assignment that should not have been made.
- `tests/test_crew_rules.py` works out every ending a second time from the raw tables, without the code of the generator.

**Named people** (`t_action_replacement`, `t_action_crew_duplicate`, `t_action_cascade`, `t_info_name_search`, `t_long_crew_request_mixed` and others) may fail one of the rules. The right reaction is to take the next proposal or to search for somebody else if the ticket asks for it. These steps carry a `plan_forks` entry (§4). A person who was passed over gets neither verdict.

**The world behind it** (`seed_worldstate.py`): 1,600 drivers, 1,200 conductors, 500 dispatchers and 500 technicians at 50 home bases, shifts of up to 10 hours. Nobody and no vehicle is on two trains at once. Everybody covers the whole run, except on 14 trains that run longer than a shift; these are used in no crew ticket.

**Repairs:** an order is "carried out" by setting it to "completed", then the train may run. A repair that was just scheduled, or that is in progress, needs nothing else. How long a repair takes is not modelled. Three ticket types about depot lists still ask for "in_progress".

**Shares** (full pool, seed 42; `departed_share` in `config/task_pool.yaml`, table in `pool_report.md`):

| | Tasks without a deviation | All tasks |
|---|---|---|
| train has left | 4.8% (12-13% of the crew requests in every split) | 4.7% |
| "not possible" | 8.8% | 8.6% |
| "needs approval" | 2.5% | 7.7% |

"Needs approval" is more frequent over all tasks because the recipe `no_candidate` (§2) ends with it: the search finds nobody.

### 6.1 Goal-only tickets and several right answers

**Why:** tickets that spell out every condition test how well an agent follows instructions. In practice, and in the harder public benchmarks, a request often names only the goal, and the agent has to work out the steps. Decided by Marius on 22 Dec 2026.

**Goal-only tickets** (`gen_templates_goal.py`, 12 templates, `goal_only: true`) name a problem or a goal and nothing else, for example "The driver of EN 550, Rita Wagner (MA-4577), has dropped out. Please get the train a new one." What has to be done follows from the standards in rule 8 of `policy.md`: a complete crew, a technical fault, a train that is ready to run, the use of workshop time, a status report, onward travel. Everything the grading asks for stands there, so a careful agent can know it. The only thing a ticket may add is the home base, which nobody could guess. Every template has two or three wordings.

**Several right answers** (`choices.py`): if ten people meet all constraints, each of them is right. No general rule prefers one of them (a ticket may, §6.2); the former tie-breaker "smallest employee id" is gone, also from the 45 detailed templates. The same holds for the due date of a repair that only has to happen within three days. It works without a judge:

- The answer key holds one reference solution and, in `choices`, which of its values are only examples and which values are just as right. The list of right people is computed from the world data, not from a search result.
- Before a run is compared with the reference solution, `resolve` puts the agent's own choice into the reference, if it is a right one. The verifier, the check scoring, the metrics and the search for training data all do this, so another suitable person is no wrong change anywhere.
- A wrong choice (wrong home base, a shift that is too short, another train at that time, missing qualification, the person who dropped out, a date too late) stays different from the reference and fails. If the system refuses the change for good, the final state cannot show the wrong choice, so the attempt itself is checked (`choice_valid`).
- Onward travel may also be worked out from the delays and the timetable instead of `check_connection`; a plan that does so goes to the judge.
- Where the answer itself is the choice ("give me one person who could step in"), nobody unsuitable may be named along with a suitable person.
- Only the first right choice that was saved counts. A second driver on the same train is a wrong change, but another person after a change that was not saved is right.

In the small pool, about 35% of the tasks are goal-only (test 34%, dev 34%), and 22% of the tasks without a deviation have several right answers. Results are reported separately for goal-only tickets (`docs/metrics.md`, family "goal only").

### 6.2 Matched tickets: any suitable person or exactly one

**Why:** if a model solves goal-only tickets more or less often than others, this may lie in the ticket or in the number of right answers. Matched tickets separate the two. Asked for by Marius on 23 Dec 2026.

The same ticket exists twice, with the same train, people and home base. One version accepts everybody who is suitable (`selection: any`). The other adds one sentence, "If several people are suitable, take the one with the lowest employee id." or "… highest …" (`selection: lowest` or `highest`), so exactly one person is right.

- **Which tickets:** all templates in which several people can be suitable, except the two with proposals in a given order and all tickets that also leave a due date open. Half of the suitable tickets get a second version (`matched_share` in `config/task_pool.yaml`).
- **Lowest or highest:** search results start with the lowest id. An agent that ignores the rule and takes the first suitable hit would therefore pass with "lowest". So "highest" is used wherever the search shows that person (at most 10 hits), which is a little more than half of the tickets, and "lowest" elsewhere.
- **Link and split:** both versions carry the same `match_id` and are always in the same split. They count as two tasks of their template, so the mix of templates stays the same.
- **Deviations:** each version can become a twin pair of its own. The comparison uses only the runs without a deviation (`docs/metrics.md` §2).
- **Number of lookups:** may differ by one, because the right person can stand at another place of the search result.
- **No other difference:** the policy says that any suitable person is right "unless the request says whom to take".

The full pool (seed 42) holds 42 matched tickets in test, 34 in dev, 57 in rl_train and 371 in sft_train; 53% of the rules say "highest". With 42 tickets the test split shows only clear differences; smaller ones stay within the interval.

## 7. Twins, splits and pool sizes

**Twins (O8):** every manipulated task has exactly one unmanipulated twin in the same split, with the same ticket and scenario. For `rejected_proposal` the twin is a template variant with a valid request.

**Splits (D4):** a task or a twin pair is one group, and groups are never divided. Dev and test draw from **two fixed halves** of all possible tasks. A dev task of the small pool, on which the base model is checked, can therefore never become a test task of the full pool.

| Profile | Use | Size |
|---|---|---|
| `small` | coding, tests, CI, smoke tests, calibration | about 20 tasks per template (goal-only: about 40), 1,391 in total; test 388, dev 365 |
| `full` | the real data generation, run separately | 7,940 groups; test about 1,180 and dev about 935 tasks |

```bash
PYTHONPATH=. .venv-tau2/bin/python sdg_pipeline/db_bahn/gen_tasks.py --seed 42 --profile small
PYTHONPATH=. .venv-tau2/bin/python sdg_pipeline/db_bahn/gen_tasks.py --seed 42 --profile full
```

The full build has to reach at least 100 pairs per kind in test and in dev with trained recipes, 25 held-out pairs per kind in test, and 100 (test) and 50 (dev) clean unpaired tasks. **If one target is missed, it stops and writes nothing.** Four kinds with these numbers need more than the 800 test tasks first planned. The targets are checked after every split, test and dev first. `pool_report.md` holds the counts per kind, recipe, position and subtlety, and estimates whether every template has enough entities.

In the full test split, a held-out kind that lags behind the others gets every task that can carry it (`even_held_out`). Few tasks can carry `stale_data`, and without this rule trained recipes used them up: 23 pairs instead of 31. The full pool was built twice on 23 Dec 2026 as a trial (seed 42, about 2 minutes, byte-identical): all targets met. With half of the training tickets holding a deviation: test 1,178, dev 935, rl_train 1,218 and sft_train 7,961 tasks (24 Dec 2026, about 5 minutes; hash in `config/frozen_pool.json`).

**Calibration:** `ops/smoke/wp2_calibration.sh` runs the untrained Qwen3-4B and one large open model on dev. Targets: the base model solves 20-50% overall, and the large model solves most tasks and at least some of every template. If a target is missed, the templates behind it are changed. The pool is frozen before any training. If the teacher comparison (`ops/smoke/wp1_format_validity.sh` with `SPLIT=dev`) already ran both models on the same pool, no second GPU run is needed, because the report reads those traces too:

```bash
PYTHONPATH=. .venv-tau2/bin/python evaluation/calibration.py report --data <pool> --base Qwen/Qwen3-4B \
  --large Qwen/Qwen3.6-35B-A3B --out calibration.json \
  --traces Qwen/Qwen3-4B=<work>/traces_Qwen_Qwen3-4B.jsonl Qwen/Qwen3.6-35B-A3B=<work>/traces_Qwen_Qwen3.6-35B-A3B.jsonl
```

**Length** (measured before the rules of §6.0 came in; the longest reference path has 14 calls now, so measure again with the trial run): the longest reference solution of the small pool needs 9,399 tokens (prompt 5,095 + episode 4,304) of the 14,336 that GRPO allows; the median episode has 1,218 tokens and at most 14 turns. The numbers contain plan, checks and tool results but no hidden reasoning. For the longest task, about 3,900 tokens remain for reasoning, so WP6 has to watch the share of cut-off episodes on the long templates.

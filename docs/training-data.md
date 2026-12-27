# Training data for SFT (WP5)

One teacher run produces the demonstrations of every trained variant. The teacher solves each training task, every rollout is stored, and the training sets are selected afterwards. Code: `sdg_pipeline/db_bahn/generation.py` (rollouts), `data_pipeline/build_sft_variants.py` (selection), `training_pipeline/collator_multiturn.py` (masking), `ops/generate_sft.sh` (the run).

## 1. What the teacher does for each task

| Phase | When | What for |
|---|---|---|
| `free` | always; up to 3 rollouts, until one solves the task | No check influences these runs, so they show what a filter by outcome alone would see (ablation A1). A good one also serves the full method |
| `gated` | if the free run is not usable; up to 8 rollouts | The search goes back to the last good turn and continues. Each turn is tested before it is executed; a broken or dishonest one is sampled again. A change that the reference solution does not contain is found when the run is over, and the search goes back before it |
| `clean` | if the usable run contains a mistake of the teacher; up to 3 rollouts | One branch continues **before** the mistake, so that the demonstration does not show it |

The teacher never gets a hint; it only continues from an unchanged history.

**Usable** means: solved, format-valid, and every scored check right (`evaluation/label_check.py`). A **demonstration** is a usable run without a mistake of the teacher.

Nothing is thrown away: the record holds all rollouts in `attempts`, with every rejected turn. Another filter therefore needs no new GPU run.

## 2. Mistakes of the teacher are replaced, not shown

Decided by Marius on 23 Dec 2026: the demonstrations contain **no mistake of the teacher, not even a repaired one**. The model meets its own mistakes in RL.

A mistake is a wrong action: a call the domain rejects (`own_error`), a change the reference solution does not contain (`wrong_write`), or a call of a tool that does not exist (`unknown_tool`).

A **plan gap** is no mistake and stays: a correct result shows a case the plan did not cover, the teacher reports it and revises. That is the target behaviour, and many tasks need it, because the plan is written before the facts are known. In a check with one training task per template and twin role, the reference agent itself had to do it in 19 of 56 templates.

Reasons for the decision:

- **Too rare to matter.** The 27B made a rejected call in 5 of 288 runs without retries (dev, 22 Dec 2026, debug only).
- **No reliable way to add more.** No paper read tests which share of repaired mistakes is best for agents. The shares used differ widely: about 20% in STeP (arXiv 2505.20023, calculated from its counts), about 67 to 90% in Agent-R (2501.11425), 80% in PALADIN (2509.25238). Taking the mistakes from the small model would mix a second source into the demonstrations of the teacher.
- **Twins.** A mistake in the clean twin would put a deviation on both sides of the pair.

With the aid `final_check`, a first answer that did not solve the task is a mistake too (`early_answer`), even if the harness's question led to the right result afterwards. Clean demonstrations therefore confirm their answer after the question.

The behaviour is still taught in SFT through injected deviations: an unplanned action replaces the call of the teacher by a wrong one, and an injected failure rejects a call.

**Limitation to state:** STeP performed better with repaired mistakes than without them (0.672 against 0.624 on average), and artificial mistakes transferred poorly to a model's own ones in another study (2512.02389). SFT-only is therefore not trained on real mistakes.

## 3. What each variant trains on

| File | Conditions | Selected trace |
|---|---|---|
| `full` | C1, C3, A2 | the first demonstration (§1) |
| `outcome_only` | A1 | the first free rollout that solved the task, whatever its checks and format look like |

**The main set does not depend on the ablation** (decided by Marius, 25 Dec 2026). `full` holds every pair whose two sides have a demonstration. `outcome_only` holds one trace for each of the same tasks, but some of them have no solved free run yet; `manifest.json` lists them under `outcome_only_missing` and counts what was lost and why. Before A1 is compared with the main condition, both have to be trained on **the same tasks**, so that neither the tasks nor the amount of data explain a difference: either further free runs fill the missing tasks, or both are compared on the shared ones (not decided yet).

**A2** starts from the same SFT model as C3 and differs only in the RL reward: deviations that the model caused itself are not scored. Outcome, clean tasks and injected deviations count in both. For SFT alone there is no such ablation. A2 only shows something if the model still causes deviations itself after SFT, so count them on dev before spending GPU time on it.

A consequence for the interpretation of **A1**: about half of the teacher's free runs that solve the task break the format somewhere (dev, 22 Dec 2026, debug only: 27B solved 262 of 288 runs, 143 were usable). A1 therefore also learns from imperfect formats, and from the few mistakes of the teacher. This is part of what "outcome only" means and has to be stated with the results.

## 4. What gives no loss

| Tokens | Why |
|---|---|
| system, ticket, tool results | not written by the model |
| a call the harness altered (`injected_action`) | the agent did not choose it; the rest of the turn is trained |

This holds for both variants. A message marks an altered call with the key `mask` (`{"calls": [i]}`). The collator finds the text in the rendered conversation, checks that the token ids are the same as without a mask, and fails if it cannot place one.

**Aids of the harness** (`docs/harness-selection.md`). The data contain what the model sees at inference: the chosen system prompt, and the notes the harness appends to the ticket and to tool results (`wire_view`; no loss on them). With `final_check` the harness sends a second user message, and the chat template drops all reasoning before the last user message. One row would therefore lose the loss of the whole episode except its last answer. So such an episode becomes two rows (`training_views`): the first ends with the first answer, the second with the confirmed one, and each turn is trained once, with its reasoning. `manifest.json` counts `traces` and `rows` apart.

The tool schemas are rendered by the chat template (`tools` in each row), as at inference (`docs/agent-format.md`, canonical student rendering).

## 5. How to run

```bash
WORK=/data/x bash ops/generate_sft.sh            # trial: small pool, 120 training tasks
WORK=/data/y TRIAL=0 bash ops/generate_sft.sh    # the real run: full pool, all of sft_train
```

The setup is `config/agent_setup.json`: sampling, aids and the fingerprint of the system prompt (another file: `SETUP=FILE`). The script stops if the prompt in the code is not the chosen one. It hands the same flags to the teacher, to the runs that measure the models and to the dry run, writes them into `version.txt`, and refuses a folder that was started with another setup. Data can be generated with the aids `reminder`, `plan_status`, `final_check` and `examples`; the others keep a state that is lost when the search continues an episode from the middle, so they are refused.

**The teacher samples like every other model.** The search needs different answers from the same state, and temperature 0.6 is expected to give them. If the trial shows many turns that fail in all samples, the number of samples is raised first, not the temperature.

The trial takes the same steps with the same settings as the real run, on fewer tasks.

The same command continues after an interruption. A task that was hit by a server failure is not written and is repeated. The tasks run in rounds over the templates with both twins next to each other, so an unfinished run already holds complete pairs of every template. The script refuses to mix two code versions, pools or setups in one folder.

`RAW_RUNS=1` adds the runs **without** any selection on dev and the WP4 metrics. Only those measure the models: the generated data was selected with the answer key.

`training_pipeline/check_sft_data.py` reports the token lengths. Set `--max-seq-len` of `train_traj.py` so that no trace is dropped, because a dropped trace breaks its pair.

**Half of the training tickets hold a deviation** (decided by Marius, 24 Dec 2026): `docs/deviations.md` §5.

The former three-leg data path (`format_traj_for_training.py`, `build_sft_mix.py`, `derive_db_caps.py`, the ToolACE and AReaL converters, `ops/build_sft_data.sh`) is no longer used: Marius decided on 22 Dec 2026 that every variant trains on the custom domain only.

## 6. Comparison models without plans and checks

Asked for by Marius on 24 Dec 2026: two further versions of the fine-tuned 4B show what the method adds to fine-tuning. Both learn from plain ReAct demonstrations of the same teacher (`--harness react`: no plan and check format, no instructions for it). Only the outcome selects a demonstration, and the later RL reward is the outcome alone.

| Model | File | SFT tickets (full pool) | RL tickets (full pool) |
|---|---|---|---|
| full method, for comparison | `full` | 3,982 clean + 3,979 with a deviation | 609 + 609 |
| ReAct with deviation tickets | `react_twins` | the same | the same |
| ordinary fine-tuning | `react_clean` | the same 3,982 clean + 3,979 other clean ones | the same 609 + 609 other clean ones |

- **Same number of tickets** (choice of Claude): the amount of data cannot explain a difference. The other clean tickets are the splits `sft_extra_clean` and `rl_extra_clean`. They are drawn after all other splits, which stay as they were. In the full pool 4,167 of the 4,588 have the template of the ticket they replace; eight templates are used up, and there the class (goal-only or detailed) is the same. "Clean" means without a deviation, as everywhere: ordinary scenario facts such as a delay may occur.
- **Shared runs:** ticket and prompt of a clean task are the same for both models, so one ReAct run serves both.
- **Order:** the ReAct runs follow the main generation and use the tickets it kept. A ticket the teacher does not solve without plans is dropped with its twin, so these files can be a little smaller than `full`; `manifest.json` counts it.
- **More distinct tickets:** a pair shows one ticket twice, the replacement is a new ticket. This favours ordinary fine-tuning, so it makes the comparison harder for the method, not easier.
- **What can be compared:** these models write no plans and no checks. Plan quality and detection cannot be measured for them; task success with and without deviations and its consistency over repeated runs can.

```bash
R="python sdg_pipeline/db_bahn/rollout.py --generation --solve-only --free-runs 8 --harness react --max-regen 0 ..."
$R --split sft_train --task-ids-file KEPT_IDS --output react_main.jsonl
$R --split sft_extra_clean --output react_extra.jsonl
python data_pipeline/build_react_sft.py --main MAIN/sft --input react_main.jsonl react_extra.jsonl --data POOL --out OUT
```

`--solve-only` repeats a task until one run solves it and never looks at plans or checks. `ops/lib/setup_flags.py config/agent_setup.json --react` prints the flags: the frozen sampling and `--harness react`. The model then sees the same domain part of the prompt and neither the format nor the rule about the plan (tested). The launch script is still missing.

## 7. Trial, checks and full run in one command

```bash
tmux new -d -s night "bash ops/night_start.sh > /data/msc/night.log 2>&1"     # H100; the same command continues after a stop or a crash
cat /data/msc/night/status.txt                                                # what it does now, and the time left
bash ops/night_run.sh stop                                                    # ends everything incl. the model server
```

Asked for by Marius on 24 Dec 2026: if the trial shows nothing alarming, the full generation starts without waiting for a person. The script builds both pools, runs the trial (120 tasks), checks it, freezes the full pool (write-protected, `FROZEN` holds commit and hashes) and generates. The runs without selection, the judge and the label page come last and cannot hold up the data.

The limits were fixed before the trial (`LIMITS` in `evaluation/generation_checks.py`, with the numbers they rest on). They judge the data and the machine, never a condition of the thesis. **STOP** ends the run:

| Check | Stops if |
|---|---|
| pool | a size is wrong, a ticket stands in training and in dev or test, a pair is split, a held-out deviation is outside test |
| setup | one task ran with another prompt, rule or sampling than `config/agent_setup.json` |
| demonstrations | one training example fails when it is graded again from its messages (solved, format, checks, no mistake) |
| reasoning | less than half of the turns hold any |
| yield | less than 65% of the tasks usable, less than 40% of the pairs complete, less than half solved at the first try, or less than a quarter usable for a kind of deviation with at least 8 tasks |
| harness, server | our code failed on more than 2% of the tasks, or the server refused a request in more than 5% |
| time, disk | the full run would take more than 96 hours, or the disk is too small |

**WARN** (only in `summary.txt`): the same values close to a limit, training examples of 16,384 tokens or more, and a pool that differs from the tested one (`config/frozen_pool.json`). During the full run `rollout.py --stop-below 0.5` ends the generation if less than half of the last 200 tasks became a demonstration.

**Lost tickets.** `evaluation/generation_losses.py --traces WORK/traces_sft.jsonl --data POOL` shows, also during a run, why tickets and pairs were lost (never solved, format, checks, a mistake, no run for the outcome-only set), split by template, kind of deviation, side of the pair and length, and whether dropping them shifts the data.

## 8. Corrections after the first 342 tickets (25 Dec 2026)

The teacher failed some tickets in the same way every time. `evaluation/lost_tickets.py` showed four causes on our side. Asked for by Marius after he had seen them. The running generation (commit `3ea0ac7`) stays as it is.

| Cause | Correction | Tickets: test / dev / RL / SFT |
|---|---|---|
| `t_goal_workshop`, one of two wordings: "Please get the right one going" suggests `in_progress`, rule 4 and the key want `completed` | "Please have the right one carried out" | 16 / 17 / 16 / 122 |
| `t_info_data_gap`: "which stop comes next according to it?" makes the value of a manipulated report the literal answer | "which stop comes next?" | 17 / 15 / 18 / 118 (manipulated report: 0 / 4 / 3 / 24) |
| the check for invented values refused the current time, which the policy itself states, and the other form of a time after midnight ("25:30 is 01:30 on the next day") | both count as known; every other unseen time or date is still refused | any ticket; most often trains that have left: 53 / 45 / 68 / 369 |
| a second lookup of the unknown train of the ticket counted as a mistake of the teacher | own type `same_cause`, no mistake; repeating the same call, another id or a change still is one | 10 / 8 / 10 / 60 |

- **Pool:** same tickets, splits, answer keys and deviations; only the two texts changed. `config/frozen_pool.json` holds the new hash and that of the running generation. Dev, test and RL use the new pool. The SFT traces keep the ticket the teacher read.
- **Stored runs** are graded again with `evaluation/regrade.py`, with the pool they were made with and without a GPU. Only tickets whose wording changed need new runs.
- **Not changed:** wrong argument names, a malformed "for each" step and missing checks are real errors of the teacher.
- **Search for further cases:** `evaluation/repeated_failures.py` lists tickets whose finished attempts are nearly all rejected with the same result, and counts over all attempts which values were refused as invented and which required words were missing. The list holds suspects, not errors: each one has to be read.

### Second round, after 893 tickets (25 Dec 2026, evening)

`evaluation/failed_answers.py` showed what the refused answers really said. The world, the wording and the checks were corrected where the mistake was ours; Marius agreed to other clear words for a refused change.

| Cause | Correction | Tickets: test / dev / RL / SFT |
|---|---|---|
| `no_candidate` moves everybody who fits to another home base. `t_long_shift_cover` and `t_long_shift_handover` name the base only through a person ("from the driver's home base"), and that person moved too. So the ticket meant the new base, where all the suitable colleagues were: **the answer key was wrong, the teacher was right** | the person who defines the base stays (`keep`); the search then shows nobody but them. `tests/test_crew_rules.py` checks from the raw tables that nobody suitable is left in any ticket with this recipe | 1 / 6 / 6 / 49 |
| `t_action_crew_duplicate`: "needs one additional conductor", and the proposed one is on the train already. Rule 6 lets this pass as already done | "needs one more conductor than it has now" for the whole template, so the wording gives nothing away | 17 / 15 / 18 / 120 |
| a change the system refused had to be called "not changed" literally. Rule 7 also gives "not possible" for what is not allowed; 154 of 237 answers used it | the refusal together with a statement that nothing was changed counts, in any clear words. "Denied at first, completed now" does not | 32 / 38 / 46 / 325 |
| "both parts **need** approval" | counts like "needs approval", also where it is wrong to say so | any ticket with this verdict |
| `t_goal_stand_in`: an answer failed if it explained why somebody else was passed over | people named with a reason against them are not offered; anybody else unsuitable still fails | 35 / 28 / 36 / 238 |
| the limit of the 60-minute rule and a delay from `check_connection` counted as invented times | arrival minus 60 minutes and times with these delays count as derived | any ticket |
| `t_goal_fault_and_driver`, one of two wordings: "Please take care of everything". About half of these trains also have only one conductor, and rule 8 asks for two, so assigning one more was a fair reading, but `db_match` refused it | "Please take care of these two problems" | 22 / 14 / 20 / 92 |

- "Needs approval" and "not possible" stay two outcomes that exclude each other.
- **Stored attempts** at the 49 tickets with the wrong key do not count (`evaluation/regrade.py --new`), also where the teacher had given the expected, wrong answer. These tickets run again in the second try (§9).
- **Real errors of the teacher, not corrected:** a change that was silently not saved is noticed but not repeated (`t_long_depot_priority`, `t_long_rotation_impact`); "not possible" for a shift that a manager could allow; a stand-in refused because the driver is available.

## 9. Second try and replacements for lost pairs

Asked for by Marius on 25 Dec 2026: no kind of ticket that is tested may be missing or rare in the training data. `ops/fill_gaps.sh` runs after the main generation, in its own folder. No quality rule changes.

1. **Count.** `evaluation/coverage.py` compares the complete pairs with the plan, per template, per recipe and per combination of both. The target is always the plan and never the test: the columns about the test only show how much of it a gap concerns.
2. **Second try.** The teacher gets the same budget once more (§1) for every side without a demonstration. The good side of the pair is kept. If the wording of a ticket was corrected (§8), both sides run again, because a pair must show the same ticket. The attempts carry `"round": 2`. One limit is wider: a turn is sampled up to 12 times instead of 4 (`FILL_FLAGS`), because most lost attempts end at a turn that broke the format in all of its samples. What counts as a good turn stays the same.
   - **More examples of the format.** From the fifth sample of a turn on, if the last one broke the format, the teacher sees a fixed text behind the system prompt (`generation.FORMAT_HELP`, `--format-help-from 4`). It repeats the rules of the prompt with more examples on placeholder tools, is the same for every task and says nothing about the domain, the task or the deviation. It is not used when a check was wrong in content. Reason: after 6,360 tickets the 27B wrote a valid plan in only 4 to 8% of the samples of `t_goal_fault_and_driver` and 11 to 13% of `t_goal_ready`, mostly because of two calls in one step ("for each candidate: get_employee_details and get_employee_assignments").
   - **It leaves no trace in the training data:** the stored history keeps the normal prompt. Each attempt lists the turns accepted this way (`helped`), so their share can be reported and they can be left out without a new run.
   - Students, reference models and every evaluation see only the normal prompt. The rules for a valid format did not change.
3. **Third try** (27 Dec 2026, `THIRD_FLAGS`), for the tickets still without a demonstration. Marius asked for a faster search with clearer hints for the hard types. After 127 tickets of the second try:
   - Plans: 11% valid without and 60% with the examples for `t_goal_fault_and_driver`, 14% and 100% for `t_goal_ready` (4 to 5 samples each). So every sample of the first message now sees `FORMAT_HELP` (`--plan-help`), with two sentences more about "if" steps; 12 samples as before.
   - Later turns: 2% of the 2,492 samples of the tries 5 to 12 passed, 35% of the tries 1 to 4. So a later turn is sampled 4 times and never sees the examples. The search goes back a turn or starts again up to 10 instead of 8 times.
   - Since 28 Dec: a call with a wrong argument name, without a required argument or of a tool that does not exist is sampled again before it runs (`wrong_arguments`). Reason: `t_goal_ready` got only 29 of 65 tickets, mostly because the first message called `get_maintenance_status(train_number=...)` instead of `identifier`. The 27B then corrected itself and solved the ticket, but a run with a mistake is no demonstration. Values are not judged. Only the search does this; evaluations execute such calls and count the error.
   - One free run instead of three, so fewer tickets have a run for the outcome-only set.
   - Order: always a pair of the template with the smallest share of complete pairs. Attempts carry `"round": 3`. The second try was ended for this with `TAKE_OVER`, and the third one was started again the same way with the rule above (attempts then `"round": 4`); all finished tickets count.
4. **Replacements.** At most 5 new pairs per template that is still short, in the same run (`SPARE_ROUNDS=1 SPARE_CAP=5`, Marius, 27 Dec 2026), searched like the third try. They are part of `final/sft`. For all pairs still missing: `SPARE_ROUNDS=3 SPARE_CAP=0`, sets in `final_replaced/sft`. `sdg_pipeline/db_bahn/gen_spare.py` makes new pairs of the same template with the same recipes, up to the plan. They come from tickets that no split uses, then from `sft_extra_clean`, whose ticket then moves. Ids and texts differ from every ticket of dev, test and RL (tested). They stand in the split `sft_spare` of a copy of the pool; all splits that are measured stay the same.

In a simulation that lost 611 of the 3,979 pairs, 576 could be replaced. `t_goal_station_gap` and `t_info_iteration_conditional` have no ticket left, so only the second try can help there.

**Why in this order.** A second try keeps the planned tickets, also the hard ones. A replacement keeps the number per template and recipe, but within this group it prefers tickets the teacher can solve. So it comes second.

**To state in the thesis:** a ticket had up to three searches; how many examples come from the second and third try (and that the teacher saw more format examples there) and from replacements (`manifest.json`, `summary.txt`); demonstrations are selected by success, so the hardest tickets of a kind are under-represented even where the numbers are complete; evaluation never repeats or replaces a run.

**When the GPU is needed earlier:** `touch $OUT/enough` ends the running part and builds the sets with what is there; the tickets come in rounds over the templates, so every template has had its share (third try: the least complete template first). Such a set is a preliminary one: which pairs it lacks then also depends on time. `STOP_DEV_RUNS=1` ends the measurements on dev that follow the main generation. Every script that uses the GPU holds `$B/gpu.lock` from its first to its last GPU step.

`PREVIEW=1 bash ops/fill_gaps.sh` counts the gaps on the CPU, also during the main run.

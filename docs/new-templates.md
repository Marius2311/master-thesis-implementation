# New ticket templates: the generalization test inside the domain (`test_new`)

**Status: approved by Marius (29 Dec 2026), checked with the 27B and frozen (30 Dec 2026, section 7).** No trained model has seen the tickets.

The normal test uses new tickets, but the same 57 templates as the training. A good result there could partly come from recognising the kind of ticket. `test_new` asks for combinations of steps that no training template has, in the same world and with the same tools, rules, prompt and answer format. Code: `gen_templates_new.py` (templates), `gen_new_test.py` (builds the group), `evaluation/template_distance.py` (distance and difficulty), `tests/test_new_templates.py`.

## 1. Rules

- **Test only.** No training, no dev task, no choice of a checkpoint or setting uses these tickets.
- **Only the combination is new.** Every single step occurs in training. A failure then comes from the combination, not from an unknown tool or rule. Two answer words are new and stated in the ticket itself ("too few technicians"; "day off" is a word of the tool).
- **Deviations use the trained recipes only.** The held-out recipes stay in the normal test, so that the two kinds of novelty are not mixed. Compare with the tickets of the normal test that have a trained recipe or none.
- **The frozen pool does not change.** `gen_new_test.py` reads it and writes a copy with the extra split. It stops unless removing `test_new` gives the original bytes.

## 2. Templates

300 tasks = 10 templates × 15 pairs; every ticket exists without and with a deviation. Distance: share of the tool sequence that has to be edited to get the nearest training ticket (0 = same sequence, average of the 15 undisturbed tickets).

| Template | What is new | Nearest training template | Distance |
|---|---|---|---|
| `t_new_sick_person` (goal only) | known is a person, not the train they leave behind | `t_goal_driver` | 0.23 |
| `t_new_driver_of_other_train` | the person is only known as the driver of another train, that one only by its route | `t_action_replacement` | 0.17 |
| `t_new_smaller_crew` | compare two crews, staff the smaller one, report its delay | `t_goal_staffing` | 0.15 |
| `t_new_most_open_orders` | compare three vehicles, then schedule and find the driver | `t_long_depot_balance` | 0.20 |
| `t_new_order_and_technician` | an order starts only if enough technicians are on duty | `t_action_batch_list` | 0.25 |
| `t_new_missed_connection_repair` | missed connection, its cause, then the repair | `t_goal_late_trains` | 0.24 |
| `t_new_station_faults` | late trains of a station, repair where a fault is the cause | `t_goal_late_trains` | 0.20 |
| `t_new_free_on_day` | compare three people on another day | `t_info_employee` | 0.50 |
| `t_new_fault_and_onward` (goal only) | one fault, two consequences: vehicle and passengers | `t_goal_fault_and_driver` | 0.31 |
| `t_new_status_of_late_train` (goal only) | find the late train first, then its status report | `t_goal_status` | 0.20 |

In the normal test, every undisturbed ticket has the tool sequence of some training ticket (distance 0.00). In `test_new` none has (average 0.24). The distance sees only the order of the tools, not the wording or which value goes where. The new tickets are related to the training on purpose; they are not another domain.

## 3. Answer keys

- Every answer of the 150 undisturbed tickets is worked out a second time from the ticket text and the raw tables, without the templates and tools. This includes the full list of right people where several are.
- The reference solution of all 300 tasks passes the real grader and the real agent loop. Leaving out any required fact, or the change, fails.
- Every deviation passes `check_labels`, as in the pool.
- **Known limit of the pool, avoided here:** `search_trains` finds a train only by its first and last station. In "how do the passengers get on to X" an earlier train that only passes through both stations therefore stays hidden. `t_new_fault_and_onward` leaves such tickets out. The frozen pool has some in `t_goal_onward` (test: 2 of 19 undisturbed tickets; `t_long_connection_rescue` asks for trains that *start* at the station, so it is not affected).

## 4. Difficulty

| Undisturbed tickets, average | Normal test | `test_new` |
|---|---|---|
| calls of the reference solution | 4.9 | 5.5 |
| different tools | 3.6 | 4.1 |
| longest chain of dependent steps | 2.7 | 3.0 |
| conditions | 1.1 | 1.5 |
| facts in the answer | 2.9 | 3.8 |
| goal-only tickets | 35% | 30% |

The new tickets are somewhat longer. A lower score alone therefore does not prove memorisation. The untrained 4B, the 27B and the 122B solve both groups too: they never saw any template, so their difference between the groups measures the difficulty.

## 5. How to read the result

1. **Main number:** gain of a trained model over the untrained 4B, on the normal test and on `test_new`. If the gain stays about the same, the model learned to plan; if it shrinks clearly, part of the normal result is recognition of templates.
2. **Between methods:** the same comparison between SFT, RL, SFT + RL and the ReAct models. Which of them loses less?
3. Always reported as a group of its own, with deviation and check scores as in the normal test, never added to the 1,178 tasks.

If the untrained 4B solves almost nothing in one group, use the 27B as well: a model near 0% cannot show a difference in difficulty.

**How many tickets.** Simulation with 4 runs per task and a success rate of 85% on the normal test. The spread between tickets and between templates is assumed, not measured. A drop is found in at least 80% of the cases from this size on:

| Tasks | About these 300 tickets | About new templates in general |
|---|---|---|
| 200 | about 8 points | about 12 to 15 points or more |
| **300** | **about 7 points** | **about 10 to 15 points** |
| 400 | about 6 points | about 10 to 15 points |

More tickets per template hardly help for the general statement; only more templates would. 15 pairs are therefore enough. `t_new_status_of_late_train` could not give many more (38 suitable tickets in this world).

**Time.** 300 tasks are a quarter of the normal test, so every model needs about 25% more test time: about 40 minutes for a 4B with four runs (estimated from dev: 935 tasks in 30 minutes).

## 6. Use

```bash
PYTHONPATH=. python sdg_pipeline/db_bahn/gen_new_test.py --pool POOL --out NEW_POOL
DB_BAHN_DATA=NEW_POOL PYTHONPATH=. python sdg_pipeline/db_bahn/rollout.py --split test_new --k 4 ...     # same options as for `test`
```

Results go in their own file and are reported on their own; `evaluation/metrics/report.py` accepts them only with `--final-eval`, like the test. The step in the final evaluation script is still to be written. sha256 of the frozen group (tasks and answer keys): `0dfce908d2d50b60a413a194ef3e515f70ad433909793925521a10c5ec91745f`.

**Not tested yet:** no model has solved these 300 tickets, only the 100 others of section 7.

## 7. The 27B check before the freeze

An unclear sentence or a wrong answer key would look like a weakness of every model. The untrained 27B therefore tries 100 **other** tickets of the same ten templates first (`new_pilot`: 5 pairs per template, own seed, no ticket shared with `test_new`), once each, with the frozen setup.

```bash
bash ops/new_templates_check.sh      # waits for the lock of the trainings, result in /data/msc/new_templates/summary.txt
```

**Fixed before the result is known:**

- Every failure on a ticket without a deviation is read by hand. Failures with a deviation are read where the ticket without it was solved.
- A template is changed only if its ticket can be read in more than one way or its answer key is wrong. Never because it is hard, and never to reach a certain success rate.
- After a change, `test_new` is built again and the changed templates are checked again. Then the hash is written down here as frozen.
- The 27B is one of the compared models. It only sees tickets outside `test_new`, no trained model takes part, and its score on `new_pilot` is not reported as a result.

sha256 of the `new_pilot` that was run: `bf4cb970c77fd22de636b1af2565c1e0619fea5182d08b42469d61853b0ca9b8`.

**Result (30 Dec 2026, commit 7812ce6): 78 of 100 solved,** 44 of 50 without a deviation and 34 of 50 with one. All 22 failures were read against ticket, rules and key (from the shortened runs of `summary.txt`). No key is wrong.

| Cause | Runs |
|---|---|
| Cut off at 3,072 tokens in one turn, no sign of an unclear ticket | 13 |
| Cut off after weighing or misreading whether a wheelset replacement is a repair | 2 |
| Wheelset order carried out instead of scheduling a repair (missed deviation as well) | 1 |
| Mistake of the model: missed deviation, change not repeated after it was not saved, wrong calculation of a shift | 6 |

**The unclear point.** The rules ask for "the open repair order". The world also has the type "wheelset replacement", and no rule says whether that is a repair; the keys count only the type "repair". `unclear_repair` now leaves out every vehicle with an open or running wheelset replacement in the three templates concerned. No wording changed. In the draft, 22 of 300 tasks were affected. The choice of tickets and deviations is drawn in turns over all templates, so part of the other tickets changed as well. A second run of the 27B is not needed: 20 of the 30 pilot tasks of these three templates had no such vehicle, and it solved 18 of them (the other two were cut off).

**The same point in the frozen pool** (not changed, the models are trained on it): 33 of 1,178 test tasks, 54 of 935 dev tasks, 343 of 7,961 SFT tasks. The key always reads it the same way, so trained models learn the reading and untrained ones have to guess it. The final evaluation should therefore also be computed without these 33 test tasks.

**Not tested by this group:** in `t_new_order_and_technician` enough technicians are on duty in all 15 pairs, so the answer "too few technicians" does not occur.

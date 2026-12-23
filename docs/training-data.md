# Training data for SFT (WP5)

One teacher run produces the demonstrations of every trained variant. The teacher solves each training task, every rollout is stored, and the training sets are selected afterwards. Code: `sdg_pipeline/db_bahn/generation.py` (rollouts), `sdg_pipeline/db_bahn/student_mistakes.py` (mistakes of the student), `data_pipeline/build_sft_variants.py` (selection), `training_pipeline/collator_multiturn.py` (masking), `ops/generate_sft.sh` (the run).

## 1. What the teacher does for each task

| Phase | When | What for |
|---|---|---|
| `free` | always; up to 3 rollouts, until one solves the task | No check influences these runs, so they show what a filter by outcome alone would see (ablation A1). A usable one also serves the full model |
| `gated` | if the free run is not usable | The search goes back to the last good turn and continues. Each turn is tested before it is executed; a broken or dishonest one is sampled again without any hint |
| `recovery` | if the teacher made a mistake the domain rejected, in any rollout | One branch continues right **behind** the mistake: the teacher has to report it, revise the plan and still solve the task |
| `clean` | if the usable run contains a deviation the teacher caused itself | One branch continues **before** it, so ablation A2 gets the same task without one |

**Usable** means: solved, format-valid, and every scored check right (`evaluation/label_check.py`). A wrong change that the domain accepts is stored but not continued, because it cannot be undone.

Nothing is thrown away: the record holds all rollouts in `attempts`, with every rejected turn. Another filter therefore needs no new GPU run.

## 2. Mistakes and their repair

**Role.** Mistakes are **not negative examples**. SFT has no such thing: it raises the probability of whatever gives loss. A mistake is the start of a demonstration of the target behaviour. The wrong step stays visible in the history but gives no loss; the check that reports it and the revision that follows give loss. The model learns to notice and repair the error, not to make it. STeP masks in the same way, which was better on average than training on the wrong step and better than leaving such traces out (arXiv 2505.20023). Agent-R continues from the first wrong step instead of correcting only at the end, which was better (arXiv 2501.11425). Training on failed expert runs as a whole was worse than leaving them out (EEF, arXiv 2504.13145).

**Share: 20% of the examples of `full`**, set before any training (option `--mistake-share`; suggested by Claude on 23 Dec 2026, Marius's decision is open). None of the papers read tested which share is best for agents, so 20% is a value taken from comparable work and not an optimum:

| Paper | Examples with a repaired mistake | Share varied? |
|---|---|---|
| STeP, 2505.20023 (agents, wrong step masked) | about 20%: 708 against about 2,809, calculated from half of each golden set | no |
| Synthetic error injection, 2512.02389 (arithmetic, Sudoku; wrong step masked) | 20% | no |
| Agent-R, 2501.11425 (agents) | about 67 to 90%, depending on the environment and iteration | no |
| PALADIN, 2509.25238 (tool failures) | 80% | an ablation is listed, its text was not found |
| Physics of LMs 2.2, 2408.16293 (synthetic maths, pretraining) | 5 to 50% chance of a mistake per step | yes; more was better within this range |

The last paper also found that LoRA fine-tuning did not add error correction to a model pretrained without mistakes. We train with LoRA, so whether the mistakes help is an open question that `full` against `injected_only` answers.

**Where.** Only on tasks **without a twin**. A twin pair teaches the difference between a deviation and none. A mistake in the clean twin would put a deviation on both sides, and a mistake in the other twin a second one next to the labelled one. The pairs are therefore the same in `full` and `injected_only`. In the full pool 3,835 of the 7,965 training tasks have no twin; 20% are about 1,590 of them, before losses.

**From whom.** The teacher made a call that the domain rejected in 5 of 288 dev runs, the untrained Qwen3-4B in 21 (22 Dec 2026, debug only). So the student supplies the mistakes: at the steps of a good teacher run it proposes the next action, in random order of the steps, and the first call that the domain rejects is kept. The teacher goes on behind it. STeP also takes the mistakes from the model to be trained, and artificial mistakes transferred poorly to a model's own ones (2512.02389). The turn holds the student's reasoning and call and the teacher's check of the step before; turns with a plan or a revision are left out, because a turn with a mistake gives no loss. A repaired mistake of the teacher itself counts as well.

**Which mistakes.** Only calls the domain rejects, for example a driver who is already assigned. Then the deviation is certain and nothing has to be undone. A wrong change that the domain accepts cannot be repaired without an undo, and a gap in the plan is no wrong step; neither is used.

An example counts only if the teacher reported the mistake, revised the plan and solved the task. If fewer than 20% are found, all of them are used; `manifest.json` (`mistakes`) reports the share reached and the source, and the thesis has to state both.

Failed rollouts and rejected turns are stored but not used. They could serve preference training later.

## 3. What each variant trains on

| File | Condition | Selected trace |
|---|---|---|
| `full` | C1, C3 | the trace of `injected_only`; for 20% of the examples one with a repaired mistake instead |
| `injected_only` | A2 | a usable trace without any deviation the agent caused itself, neither a wrong action nor a gap in the plan |
| `outcome_only` | A1 | the first free rollout that solved the task, whatever its checks and format look like |

All three files hold **one trace of exactly the same tasks**, so the amount of data and the tasks cannot explain a difference. `full` and `injected_only` differ in the examples with a mistake and in nothing else. A task that has no trace for one variant leaves all of them, and its twin with it. `manifest.json` counts what was lost and why.

A consequence for the interpretation of A1: about half of the teacher's free runs that solve the task break the format somewhere (dev, 22 Dec 2026, debug only: 27B solved 262 of 288 runs, 143 were usable). A1 therefore also learns from imperfect formats. This is part of what "outcome only" means and has to be stated with the results.

## 4. What gives no loss

| Tokens | Variants | Why |
|---|---|---|
| system, ticket, tool results | all | not written by the model |
| a call the harness altered (`injected_action`) | all | the agent did not choose it; the rest of the turn is trained |
| a turn with a mistake, except its `<check>` tags | `full` | the checks judge the step before and are right |

`outcome_only` does not mask mistakes: knowing which step was wrong is the step-level signal this ablation leaves out. A gap in the plan is not masked either. The plan was reasonable when it was written, and only the later result shows that a case was missing.

A message marks this with the key `mask` (`{"calls": [i]}` or `{"all_but_checks": true}`). The collator finds the text in the rendered conversation, checks that the token ids are the same as without a mask, and fails if it cannot place one.

The tool schemas are rendered by the chat template (`tools` in each row), as at inference (`docs/agent-format.md`, canonical student rendering).

## 5. How to run

```bash
WORK=/data/x bash ops/generate_sft.sh            # trial: small pool, 120 training tasks
WORK=/data/y TRIAL=0 bash ops/generate_sft.sh    # the real run: full pool, all of sft_train
```

```bash
# only the mistakes, on top of existing traces (e.g. of a trial made before this step existed)
WORK=/data/z TRACES=/data/x/traces_sft.jsonl TASKS_DIR=/data/x/data bash ops/generate_sft.sh
```

The same command continues after an interruption. A task that was hit by a server failure is not written and is repeated. The tasks run in rounds over the templates with both twins next to each other, so an unfinished run already holds complete pairs of every template. The script refuses to mix two code versions or pools in one folder.

`RAW_RUNS=1` adds the runs **without** any selection on dev and the WP4 metrics. Only those measure the models: the generated data was selected with the answer key.

`training_pipeline/check_sft_data.py` reports the token lengths. Set `--max-seq-len` of `train_traj.py` so that no trace is dropped, because a dropped trace breaks its pair.

The former three-leg data path (`format_traj_for_training.py`, `build_sft_mix.py`, `derive_db_caps.py`, the ToolACE and AReaL converters, `ops/build_sft_data.sh`) is no longer used: Marius decided on 22 Dec 2026 that every variant trains on the custom domain only.

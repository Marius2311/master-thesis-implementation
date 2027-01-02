# RL training (WP6, second part)

GRPO training of the primary student (Qwen3-4B) in the environment of the custom domain. Settings and conditions: `config/rl.yaml`. Code: `training_pipeline/rl_core.py` (tickets, reward, token sequences), `rl_loop.py` (attempts and order of the steps), `rl_update.py` (one update). The one command for the H100: `ops/rl_run.sh`.

## 1. Commands on the H100

| Step | Command |
|---|---|
| GPU test | `tmux new -d -s rltest "bash ops/rl_run.sh test > /data/msc/rl_test.log 2>&1"` |
| **everything that is left**, one after the other, after the SFT (section 8) | `tmux new -d -s rlqueue "STEPS=<n> bash ops/rl_queue.sh > /data/msc/rl_queue.log 2>&1"` |
| one real run | `tmux new -d -s rl "CONDITION=sft_rl SEED=42 bash ops/rl_run.sh train > /data/msc/rl_train.log 2>&1"` |

- Both need the environment of the SFT (`ops/sft_run.sh prep`) and, except for `rl_only`, the finished SFT model of the same seed. The test uses seed 42.
- Both take the lock `/data/msc/gpu.lock` and look for it every 2 s; the queued SFT runs look every 30 s, so a waiting RL test most likely goes in between two of them. Not guaranteed.
- `rl_run.sh speed` runs the same step with 48, 72, 96 and 128 attempts at a time (about 40 minutes); all later runs use the fastest if it is at least 10% faster than 48. This changes only the speed: the attempts are the same up to rounding. The load of the card is recorded every 10 s in `/data/msc/rl/gpu_*.csv` and summarized in each summary.
- Each summary compares the chosen step with the model the run started from on the same dev tasks (paired bootstrap, 95% interval).
- `train` is refused until `test` has passed. A test of an earlier commit counts if nothing changed that runs on the GPU or decides about its memory; the number of steps, the tickets per step and their order may change. The same command continues after a stop: complete steps and finished attempts are kept.
- Results: `/data/msc/rl/summary_*.txt`; attempts of every step: `/data/msc/rl/<condition>_s<seed>/run/steps/<step>/episodes.jsonl`; the chosen adapter: `run/selected`, on top of `/data/msc/rl/start_<variant>_s<seed>` (rl_only: on top of the untrained model). The queue deletes a starting model (8 GB) as soon as a run that used it is finished; it is made again from the SFT adapter whenever it is needed (`serving/merge_adapter.py`). **Disk:** an RL run starts with at least 25 GB free, an SFT run with 20, the runs of the 27B with 15. With less the part stops before it uses the GPU, the queue goes on with the next one and tries it again at the end; the start command repeats it later.

## 2. One step

1. The current model attempts 16 tickets (8 twin pairs) eight times each, with the harness, prompt and limits of the evaluation (`run_rollout`, one attempt, no retries, "Please continue." included). Only the sampling is wider (temperature 1.0).
2. The reward of the condition is computed by the verifier. Advantage = reward minus the mean of the eight attempts.
3. The server sleeps and one update of the LoRA adapter is computed in a process of its own. If sleeping fails or memory runs out, the server is stopped and started again for every step instead (slower, same result).
4. The server loads the new adapter under a new name, because vLLM keeps computed prompts per name.

Decisions inside:
- **Exact tokens.** The server returns the token ids it read and wrote; nothing is tokenized again. An attempt is one sequence as long as each prompt continues the one before; where the chat template shows the past differently, a new sequence begins and no token is trained twice.
- **What is trained:** only tokens the model wrote. A call that was altered by the harness (unplanned action) gives no loss, as in the SFT.
- **No importance ratio, no clipping.** There is exactly one update per set of attempts, so the attempts always come from the model that is updated.
- **No division by the standard deviation and none by the length of the attempt** (Dr. GRPO, 2503.20783): every trained token of the step has the same weight.
- **Equal rewards in a group:** no signal, so the group is not computed, and it adds no KL term either.
- **KL penalty** against the model the RL started from (adapter switched off), per token.
- **Check of every step:** the probabilities of the server and of the training must agree (`gap`); above 0.2 on average the run stops.
- **A failure of the server is never a bad attempt.** Such attempts are repeated. A full context (HTTP 400 after the first turn) is one, as in the evaluation.
- `top_p` 0.95 and `top_k` 20 cut off unlikely tokens in the attempts, while the loss uses the full distribution. This is the provisional value of the thesis; several papers sample without a cut (section 4).

## 3. Conditions

| Name | Starts from | Reward |
|---|---|---|
| `rl_only` | untrained | outcome and checks (`combined_reward`) |
| `sft_rl` | SFT `full`, same seed | outcome and checks |
| `outcome_only` | SFT `outcome_only`, same seed | outcome |
| `no_self_caused` | SFT `full`, same seed | outcome and checks, self-caused deviations not scored |
| `react_twins`, `react_clean` | SFT on ReAct demonstrations | outcome; `react_clean` replaces every manipulated ticket by a clean one |

- **Decided by Marius (2026-12-29):** the same RL tickets for all conditions; the checkpoint with the highest task success on dev; SFT + RL starts from the selected SFT epoch of the same seed; own loop instead of verl; three seeds for `rl_only` and `sft_rl`, one for each ablation.
- **Decided by Marius (2026-12-29, before the first RL result):** 64 update steps. The checkpoint: task success on dev first; among all checkpoints at most 1 point below the best one, the highest mean reward on dev. The same rule for SFT and RL; the queued SFT scripts still choose by task success alone, so `ops/rl_run.sh` applies the rule again to the SFT epochs and says so if the result differs. Where the reward is the outcome alone (`outcome_only`, `react_*`), the mean reward is the task success, so it alone decides and neither format nor checks have an influence.
- **Decided by Marius (2026-12-29):** every ticket equally often. A run that prefers half-solved tickets may follow at the very end as an outlook; nothing is built for it.
- The order of the tickets depends only on the seed. Templates, and within them the kinds of deviation, are spread evenly, so a run that uses only a part of the tickets still covers the templates in proportion (idea from Marius's question of 29 Dec 2026). Twins are always in the same step. 64 steps x 16 = 1,024 of the 1,218 tickets are used once and none twice.

## 4. Settings and sources

The values are the provisional ones of the thesis table and were compared with published recipes afterwards (29 Dec 2026), so the thesis can say "in line with", not "taken from".

| Source | Model, task | Trained | Learning rate | Tickets x attempts, steps | KL | Sampling |
|---|---|---|---|---|---|---|
| **ours** | Qwen3-4B, tool use | LoRA 16 / 32 | 2e-5 | 16 x 8, 64 | 0.01 | T 1.0, top-p 0.95, top-k 20 |
| 2610.24294, A.2, A.6 | Qwen3.5-4B and 2B, tau2 retail | LoRA 32 | 3e-5 | 8 x 8, 80 | 0.005 | not stated |
| 2610.28409, F.6 | Qwen3.5-4B, multi-turn agent, Dr. GRPO | all weights | 3e-6 | 32 x 8, 80 | none | T 1.0, no cut |
| 2605.17877 | Qwen2.5-7B, multi-turn agent | LoRA 16 | 3e-7 | group of 4, 500 | 0.01 | not checked |
| 2611.06483 | Qwen3-4B and 8B | not checked | 1e-6 | group of 16 | 0.001 | T 1.0, no cut |
| 2609.17848, A.3 | Qwen3 0.6B-32B, tool calls | not stated for RL | 1e-6 | 256 x 8, 2 epochs | 0.001 | not checked |
| 2503.20783, G | math | all weights | 1e-6 | group of 8 | none | T 1.0, no cut |

- Closest match: 2610.24294, with LoRA on a 4B model and the same kind of task. It uses 5,120 attempts in total (80 x 64), we 8,192 (64 x 128). It also saves candidates at fixed steps and chooses one on validation tasks.
- LoRA needs about ten times the learning rate of full training, and a rank as low as 1 matches full training in RL (Schulman et al. 2025, "LoRA Without Regret", a blog article, not peer-reviewed). This puts 2e-5 between ten times 1e-6 and ten times 3e-6.
- **Against our values:** 2605.17877 uses a rate 67 times lower, for many more steps. 64 steps are fewer than in most of these papers, so a run may end before the reward stops rising; the reward over the steps in the summary shows it.
- **An RL adapter is never merged for an evaluation.** The weights of the starting model lie on the grid of bfloat16. A merge rounds to this grid again, and a change below half a grid step disappears. Estimate for a matrix of the size of `q_proj` (weights with a spread of 0.03, rank 16, scale 2): with adapter entries of 1e-4 about 18% of the update survives, with 3e-4 about 49%. With 2e-5 and 64 updates the entries stay in this range. `ops/rl_run.sh` therefore loads the adapter next to the starting model, as in the training, and the final evaluation has to do the same. The SFT adapter is merged once; its changes are far larger (learning rate 2e-4, 1,386 updates), and the merged model is what was measured on dev and what the RL starts from.
- These numbers were read with an automatic page reader, not by hand. Check them in the PDFs before they are cited.

## 5. What was tested where

| Part | CPU | GPU |
|---|---|---|
| Gradient equals the usual formula, good attempts become more likely and bad ones less, restart is identical | yes, tiny model (`tests/test_rl_update.py`) | - |
| Tickets, rewards, token sequences | yes (`tests/test_rl_loop.py`) | - |
| Whole loop: restart, crash of the server, failed sleep, out of memory, wrong probabilities | yes, simulated server | **no** |
| `ops/rl_run.sh` test and train | rehearsed with stand-ins | **no** |
| Memory for 32,768 tokens next to the sleeping server, speed | - | **no**, part of the test |
| Sleeping, waking and loading adapters in vLLM 0.33 | read in its source only | **no**, part of the test |
| Whether the model learns with these settings | - | shows only in a real run |

The older verl code (`training_pipeline/grpo_*.py`, `config/grpo_db_bahn.yaml`, `ops/grpo_*.sh`) is not used any more. It was built for a Docker image, which the H100 cannot run, and verl 0.8 allows vLLM only up to 0.12.

## 6. Comparison with verl 0.8

Read in the source of verl 0.8.0 (wheel from PyPI) on 29 Dec 2026. The gradient of our update was compared with the one from verl's own functions (`compute_grpo_outcome_advantage`, `compute_policy_loss_vanilla`, `kl_penalty`, `agg_loss`) on a tiny model with two groups: relative difference 5e-8 with the settings below, so the loss is the same.

| Part | verl | Here |
|---|---|---|
| Advantage | reward minus group mean, by default divided by the standard deviation (`norm_adv_by_std_in_grpo`) | without the division (Dr. GRPO), an option verl offers too |
| Clipping | ratio clipped at 0.2 | left out: verl's default is one pass over the attempts, and with a single update the ratio is exactly 1. It would matter with several updates per set of attempts |
| Mean over tokens | `token-mean` over all trained tokens | the same |
| KL | `low_var_kl`, off by default, coefficient 0.001 if on | the same formula, 0.01. **Difference:** groups with equal rewards add no KL term, which saves their computing time (0.6% of the gradient in the comparison) |
| Entropy bonus | 0 by default | none |
| Optimizer | AdamW, weight decay 0.01, clipping 1.0 | AdamW, no weight decay (as in the SFT), clipping 1.0 |
| Masking | tool results get no loss | the same. The altered calls get none either; in verl this would have needed an own agent loop |
| Tokens | keeps the tokens of the server, renders tool results itself | keeps the tokens of the server, prompts come from the server's chat template as in the evaluation |
| Attempts that are cut off | trained with the reward they got | the same |
| Server | vLLM sleeps during the update; adapter or merged weights are loaded | the same, adapter loaded; every adapter under a new name |
| Order of the data | shuffled, every prompt once per epoch | the same, but twins stay together |

**What could cost time:** the trainer starts anew in every step (loading the model, estimated at well under a minute; the GPU test measures the whole update), and sequences are computed one after the other instead of packed. For attempts of about 10,000 tokens packing brings little. Features for several GPUs (sharding, attempts and updates at the same time) are missing and would not help on one card.

**What could cost quality:** nothing found in the loss. What verl has and this loop does not: years of use by others. Therefore the check of the probabilities in every step, the tests against the usual formula, and the proof in the GPU test that the updated model is really served.

## 7. Tickets equally often, one reward per attempt

- Uniform drawing: CurES (2510.01037, ICLR 2026) writes that prevailing approaches often rely on uniform sampling, although it argues for a better one; other papers on sampling (2602.01970, 2611.39369) use uniform sampling as their baseline. "Common" is supported, "the standard" is stronger than what was found.
- Groups in which all eight attempts get the same reward teach nothing. The check score already makes this rarer than a pure outcome reward, because attempts with the same outcome can differ in their checks. The summary reports the share of groups with a signal.
- An advantage per step instead of per attempt exists as a research topic (for example 2505.11821), but it changes the method and is not used here.

## 8. The whole chain (`ops/rl_queue.sh`)

Asked for by Marius on 29 Dec 2026: one command for everything after the SFT seeds, core runs first. Order:

| Part | What | Script |
|---|---|---|
| `speed`, `base` | attempts at a time; the untrained model on dev | `ops/rl_run.sh` |
| `trial` | every part of the later stages once in small, so that a fault shows days before it matters. A failure stops nothing | `ops/chain_trial.sh` |
| `sft_rl`, `rl_only` | seeds 42, 43, 44 in turn | `ops/rl_run.sh` |
| `repair` | after the first seed of both: attempts lost on dev through a failed request (section 9) | `ops/rl_run.sh repair` |
| `teacher`, `sft`, RL of `react_twins` | the 27B solves the tickets of the main set without plans and checks; SFT with the settings of the main SFT; RL with the outcome as reward | `ops/teacher_runs.sh`, `ops/sft_run.sh`, `ops/rl_run.sh` |
| `no_self_caused` | ablation, starts from the main SFT model | `ops/rl_run.sh` |
| `teacher`, `sft`, RL of `outcome_only` | ablation; further free runs only for the tickets without a solved one | the same three |
| `teacher`, `sft`, RL of `react_clean` | ReAct without deviations (asked for by Marius, 29 Dec 2026): the runs of `react_twins` on the clean tickets and further clean tickets instead of those with a deviation | the same three |

- **Fewer seeds of RL only** (`rl_stats.py rl_only`, on dev, fixed before the first RL result): no second seed if the first one is not reliably better than the untrained model (95% interval of the difference in task success; proposed by Claude, no objection); no third seed if both finished ones are more than 20 points below SFT + RL with the same seed (limit set by Marius: a closer model could still be interesting on the public benchmarks). If a number is missing, the seed runs. The numbers and the decision stand in `queue.txt` and belong in the thesis. `touch /data/msc/rl/force_rl_only` and the start command again run the seeds all the same.
- **Independent parts.** A part that stops is continued once, then the next one follows; what is not finished is tried once more at the end. A part whose data or model is missing is skipped. No core run uses anything of a later part.
- **Continue** after a stop or a reboot with the same command, also with a later commit: finished parts are skipped. The GPU tests of SFT and RL count for a later commit as long as the training and the way it is started are the same (`same_training`, `same_on_gpu`).
- **Another version while a part is running:** `TAKEOVER=1 STEPS=64 bash ops/rl_queue.sh` from a new clone. The active queue finishes its part and leaves out all others (skip files, listed in `handover.txt`); the new one then removes these files and goes on. After a reboot start only the new one again.
- **Tables** (`compare.txt`): each further model next to the full method, SFT with SFT and SFT + RL with SFT + RL of the same seed, separately for dev tickets with a deviation and for their twins; `react_clean` also next to `react_twins`.
- **Never run on the GPU before the chain itself:** more than 48 attempts at a time, the 27B with `--solve-only`, SFT and RL with the ReAct prompt, SFT on the outcome-only set, the dev runs with a loaded adapter and the server settings of the evaluation, the queue. `trial` covers all but the first, the last and the outcome-only SFT.
- `react_clean` may lack up to 5% of the replacements if the 27B solves too few further clean tickets; `manifest.json` counts them.

## 9. Attempts lost through a failed request

**Found on 31 Dec 2026:** in every full dev run 1 to 18 of the 935 attempts had ended with `Server disconnected without sending a response` and counted as unsolved. The server had not crashed.

**Cause.** The server closes a kept connection after 5 s without a request (default of vLLM). `rollout.py` kept one connection per attempt. With 48 attempts in one Python process, a thread sometimes gets no computing time for seconds (stalls of up to 6 s measured), so the pause between two requests of an attempt was short in the program and longer than 5 s for the server. A request sent at the moment the server closes the connection is lost. Reproduced on the CPU with a stand-in server that has the same limit and with the unchanged `rollout.py`: 15 of 7,969 requests; in the run that was traced, the server closed idle connections in the same second. On the H100 itself only the error message was seen, so there the cause is inferred.

**Change.** One line in `rollout.py`: every request opens a connection of its own, so there is none the server could have closed. In the same stand-in setup 0 of 4,632 requests were lost, although the program stalled for up to 6 s again. The GPU test still counts: `same_on_gpu` compares `rollout.py` with the tested version and allows exactly this line to differ.

**Training.** In a training step a failed request was never a bad attempt: the attempt is repeated with the same seed, the server is restarted, nothing is left out. Runs before and after the change have the same method, tickets, seeds and settings; the later ones only lose less time. They can be compared as seeds of one condition.

**Repair** (`ops/rl_run.sh repair`, part `repair` of the queue):
- Only the lost attempts of finished dev runs are repeated, each with the model of its file, served as it was then: SFT epochs merged, RL steps as adapters on the SFT epoch named in their summary, whose checksum must match.
- What is lost follows the rule of the training: a failed request, except a full context (HTTP 400 after the first turn), which is the fault of the attempt. It does not depend on the result.
- The files as they were are kept in `before_repair/` next to them. A repeat with another model name, setting or split is refused.
- Then the numbers, intervals, the choice of the checkpoint (the same rule) and the comparisons are computed again. A changed choice is reported.
- Later dev runs of RL and SFT repeat lost attempts at once, before they are evaluated (`ops/lib/mend.sh`). An attempt that is lost three times stops the part.
- **Small remaining bias:** an attempt with many turns sends more requests and was therefore lost a little more often; the repeat is a new draw of the same ticket. With at most 1.9% lost attempts per run the effect on the solved rate is far below the confidence interval.

**The final evaluation** has to use this version, repeat lost attempts by the same rule and report how many there were.

**Runs of the 27B from before the fix.** `ops/teacher_runs.sh` refuses a folder that was filled with another version of the code. On 2 January 2027 it therefore stopped at the 120 tickets of the trial: the changed line is in `rollout.py`. That line changes how a request is sent and not what is asked, so these runs count like the later ones. `ops/lib/code_version.sh` names the version as if the line had not been changed; every other difference still stops the script, and so do other tickets, another pool, teacher or sampling. `bash ops/teacher_runs.sh KIND check` tells within a minute whether the runs that are there can be continued, without the GPU. New runs are only added behind the earlier ones, and a copy of the earlier ones is kept as `traces_before.jsonl`.

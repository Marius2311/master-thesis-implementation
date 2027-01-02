# Training with few demonstrations: plans and checks against ReAct

Asked for by Marius on 2 Jan 2027. Question: **does a small model need fewer demonstrations when they contain an explicit plan and a check of every step?** With all data both formats may end near the ceiling, where no difference can show. Everything in this file was fixed before the first run. Code: `data_pipeline/build_few_sft.py`, `ops/few_examples.sh`, `ops/lib/few_stats.py`.

## 1. Commands on the H100

| Step | Command | GPU |
|---|---|---|
| build and check the small sets, as soon as `compare/react_twins/summary.txt` says "finished" | `bash ops/few_examples.sh prep` | no |
| all runs; waits for the end of `ops/rl_queue.sh` by itself | `tmux new -d -s few "bash ops/few_examples.sh run > /data/msc/few.log 2>&1"` | yes |
| look | `bash ops/few_examples.sh status` | no |

Every run is `ops/sft_run.sh train` (`/data/msc/sft/full_n256_s42`, ...), so the lock of the GPU, the restart and the repair of lost attempts are those of the main runs. The same command continues after a stop or a reboot, at most 50 updates back; nothing restarts by itself after a reboot.

## 2. Design

| | Value | Reason |
|---|---|---|
| Model, training | Qwen3-4B, SFT, all settings of `docs/sft-training.md` except the number of epochs | the same as the runs with all data |
| Formats | `full` and `react_twins` | each with the prompt it is used with |
| Sizes | 256 and 1,024 tickets (128 and 512 twin pairs) | multiples of the 16 examples of a step, so both sizes give exactly the same number of updates |
| Draws | 3 per size, no ticket in two of them; draw 1, 2, 3 = training seed 42, 43, 44 | the choice of tickets matters most when they are few |
| Small in large | the 256 tickets of a draw are part of its 1,024 | the curve of a draw differs in the amount only |
| Tickets | only whole pairs present in both training sets; both formats get the same tickets, in the same order of the file | neither tickets nor their number explain a difference |
| Mix | templates in proportion to the shared pairs (largest remainder) | every template is present in the small set too |
| Updates | 256 steps of 16 examples for every run: 16 epochs of 256 tickets, 4 of 1,024 | with equal epochs the small sets would get only 48 updates, and "few examples" would mean "hardly trained" |
| Checkpoint | after update 128 or 256, chosen on dev by the rule of all other runs | both formats and sizes have the same two chances |

12 runs. Order: both formats of one size and seed directly after each other, so a stop leaves whole comparisons.

**Examples against tokens.** The unit is the ticket: a demonstration is what has to be collected. Ours are longer, so at the same number of tickets our format trains on more tokens, and a lead could come from that alone. No example is cut and no ReAct ticket is added to level it out. Instead `prep` reports tokens and trained tokens of every set, and the table also gives ReAct's success **at the same number of trained tokens** as our 256 tickets, read off the line between its two sizes (tokens on a log scale). If our format still leads there, the lead does not come from more text. If that point lies outside the two sizes, it is not calculated.

## 3. What is compared

- **Main result:** task success on all tickets, 256 training tickets, mean of the three draws.
- **Second:** the same with 1,024; tickets with a deviation; their twins without one.
- **With all data:** the existing runs (`full_s42`-`s44`, `react_twins_s42`) are printed next to it. They have more updates (1,386) and three checkpoints to choose from, so they are a reference and no third point of the same curve.
- **Dev and test.** The table uses dev, on which the checkpoint was chosen. The thesis reports test, once per chosen model, with the final evaluation (up to 16,384 tokens per message). Dev runs use 3,072 as everywhere, and the table shows the share of attempts cut off by this limit, because it can hurt the longer format more.

## 4. Rule for the verdict

Per size, from the three draws. The interval is the 95% bootstrap interval over the tickets, twins kept together, of the mean over the draws.

| Verdict | Condition |
|---|---|
| one format is better | mean lead of at least 5 points, **and** the interval excludes 0, **and** it leads in all three draws |
| no relevant difference | the interval lies completely between -5 and +5 points |
| open | everything else |

The interval does not contain the chance of the draw, which three draws cannot estimate well. That is why a lead in all draws is required as well. Simulated with 935 dev tickets and a training whose success varies by 2 (4) points between draws:

| True lead | found as better | no relevant difference | open |
|---|---|---|---|
| 0 | 1% (4% each way) | 91% (68%) | 9% (23%) |
| 5 points | 33% (33%) | 24% (32%) | 42% (35%) |
| 8 points | 82% (62%) | 2% (10%) | 16% (28%) |
| 10 points | 97% (78%) | 0% (5%) | 3% (17%) |

So differences of about 10 points are found reliably, and one near 5 points may stay open. **"Our format needs fewer demonstrations"** may be written only if it is better with 256 tickets. If it is better with both sizes, the statement is that it is better with few demonstrations, not that the gap closes.

**Expectation, written down before the first run.** Hypothesis: our format leads by at least 5 points with 256 tickets, and the lead is smaller with 1,024. In arXiv 2610.10332 (1.7B, ALFWorld) stage labels brought 67.7% against 48.0% with 200 demonstrations and nothing any more with 404. Against it: the same paper found long reasoning targets to be worst with little data, and the untrained 4B solves fewer dev tickets with our format than with ReAct (22.4% against 32.4% in the selection of the harness, 24 Dec 2026), so our format starts behind. ReAct being better is a possible result and is reported in the same way.

## 5. Limits to state

- The two formats differ in more than the format: our demonstrations were also selected for right checks and for no mistake of the teacher, ReAct's for the outcome alone. The comparison is about the whole method.
- Only tickets the teacher solved in both ways are used, so very hard tickets are missing for both.
- Four kinds of deviation in 128 pairs: the small sets hold few examples of each. `manifest.json` counts them.
- One model, one domain, SFT without RL.

## 6. Time

One update with our examples took 27.6 s in the run with all data (seed 42: 1,386 updates in 10.6 h), so 256 updates take about 2.0 h; ReAct takes at most that. A dev run takes about half an hour. 12 trainings and 24 dev runs: **about 31 to 37 h**. The later test runs are not included, about 40 minutes per model (calculated from dev).

## 7. What was tested where

| Part | Tested |
|---|---|
| sets: same tickets, whole pairs, nested, separate draws, refusals; table; verdict; wait for the queue | `tests/test_few_examples.py` |
| `prep` and `run` from start to end | rehearsed on the CPU with made-up demonstrations on the real ticket pool, a tiny model and a simulated server: all 12 runs (seed 42 really trained for 256 updates, seeds 43 and 44 with its adapters), a hard stop during a training and during a dev run, a run that fails twice and is made up at the end |
| the training itself, merging, vLLM | unchanged since the GPU test of the main SFT (`same_training` in `ops/sft_run.sh` checks it) |
| real ReAct demonstrations in the set builder, tokens, time of a ReAct run, whether 256 updates are enough | **not yet**: shows in `prep` and in the first runs |

# SFT training (WP6, first part)

LoRA training of the primary student (Qwen3-4B) on the demonstrations of `docs/training-data.md`. Code: `training_pipeline/train_traj.py`; the one command for the H100: `ops/sft_run.sh`. RL is not covered here.

## 1. Commands on the H100

| Step | Command | GPU |
|---|---|---|
| **everything below in one command** | `tmux new -d -s sft "bash ops/sft_run.sh all > /data/msc/sft_all.log 2>&1"` | yes |
| install and test the environment, check the data of the trial | `bash ops/sft_run.sh prep` | no |
| short test of the whole chain | `tmux new -d -s sfttest "bash ops/sft_run.sh test > /data/msc/sft_test.log 2>&1"` | yes |
| real training and all epochs on dev | `tmux new -d -s sft "SEED=42 bash ops/sft_run.sh train > /data/msc/sft_train.log 2>&1"` | yes |

- `all` runs `prep` and `test`, gives the card back, waits until `ops/fill_gaps.sh` has finished **and** its own checks have passed (`final/summary.txt` is newer than the data and the script has ended), checks the data and runs `train`. `/data/msc/sft/status.txt` says what it waits for. If the test fails, `ops/fill_gaps.sh` still gets the card.
- It stops with "ALARM" and the reason, and goes on only after `touch /data/msc/sft/go_on` and the same command, if: the loss of the untrained model is above 4; the short training does not lower the validation loss; none of the 48 dev tasks is solved; the training would take more than 24 h; there are fewer than 5,000 examples, an incomplete pair or fewer than 57 kinds of tickets. The training itself stops if a loss or gradient is not finite or the validation loss rises 20% above its start.
- Only the speed setting is chosen automatically. All values of section 2 are fixed.
- `test` and `train` take the lock `/data/msc/gpu.lock`, which `ops/fill_gaps.sh` respects too, wait for the end of `ops/night_run.sh`, and wait while another program uses the card.
- `train` refuses to start until `test` has passed with the same commit. It works on its own copy of the data.
- The same command continues after a stop (`tmux kill-session -t sft`) or a crash, at most 50 steps back.
- Results: `/data/msc/sft/summary_all.txt` (parts: `summary_*.txt`); adapters of all epochs: `/data/msc/sft/full_s42/run/ep{1,2,3}`.

## 2. Settings

| Setting | Value | Where |
|---|---|---|
| LoRA rank / scaling / dropout | 32 / 64 / 0.05, all attention and MLP matrices | `config/pipeline_config.yaml` |
| Learning rate | 2e-4, 3% warm-up, cosine decay | same, `train_traj.py` |
| Batch | 16 examples per step, computed one after the other | `ops/sft_run.sh` |
| Noise on the embeddings (NEFTune) | alpha 5 | `ops/sft_run.sh` |
| Epochs | 3, an adapter after each | `EPOCHS` |
| Length | no limit; at 32,768 tokens, the context of the data generation, the start is refused | `--max-seq-len` |
| Seed | LoRA start values, order, dropout | `SEED` |

These are the starting values of the thesis table; only the length limit differs (12,288 would have dropped examples and broken their pairs). They are the same for every condition.

**One example per micro-batch.** Without padding, PyTorch's own attention uses its flash kernel, so flash-attn is not needed. Logits are computed only where a token is trained, so Liger is not needed. Every token of a step has the same weight, whatever the split (tested).

**Speed.** Normally the activations of every layer are thrown away and computed a second time in the backward pass, to save memory. `--keep-layers K` keeps those of K layers for an example of 32,768 tokens and proportionally more for shorter ones, so free memory is used without exceeding what the longest example needs. The random state is restored, so the result is the same (tested on the CPU: identical adapters). `test` measures the value that fills 88% of the card, proves it with the longest examples, compares speed, GPU load and loss on the same 96 examples, and writes it to `/data/msc/sft/keep_layers`. If the memory still runs out in the real training, it goes on from the last saved state with K = 0.

`test` also measures two examples at a time, only as information. It is not used: padding changes the strength of the NEFTune noise, and batches of similar length change the order of the examples, so the training would no longer be the same.

## 3. Choice of the checkpoint

On dev, never on test. After the training every epoch runs once on all dev tasks with the frozen setup, without retries. Rule, decided by Marius on 26 Dec 2026, before the first run on dev: the epoch with the highest task success, the earlier one if two are equal, the same rule for every condition. The script prints task success, format validity, check score and reward of all epochs and links the chosen adapter as `run/selected`.

## 4. What was tested where

| Part | Tested |
|---|---|
| Prompt rendering of the training = prompt of vLLM 0.33 | token counts of 288 runs of the 4B on the H100 (22 Dec 2026), with the older prompt; the GPU test compares ids with the present one |
| Limits that raise an alarm | `tests/test_sft_stats.py` |
| Loss, split into micro-batches, restart, kept layers, refusal of long examples, merge | CPU, tiny random model (`tests/test_train_traj.py`) |
| `ops/sft_run.sh all`, `test` and `train` | CPU rehearsal with a simulated server and simulated memory values |
| Memory, speed, vLLM with the merged model, learning at all | **not yet**; this is what `test` is for (learning: only the real run shows it) |

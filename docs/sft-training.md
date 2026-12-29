# SFT training (WP6, first part)

LoRA training of the primary student (Qwen3-4B) on the demonstrations of `docs/training-data.md`. Code: `training_pipeline/train_traj.py`; the one command for the H100: `ops/sft_run.sh`. RL is not covered here.

## 1. Commands on the H100

| Step | Command | GPU |
|---|---|---|
| install and test the environment, check the data of the trial | `bash ops/sft_run.sh prep` | no |
| short test of the whole chain | `tmux new -d -s sfttest "bash ops/sft_run.sh test > /data/msc/sft_test.log 2>&1"` | yes |
| real training and all epochs on dev | `tmux new -d -s sft "SEED=42 bash ops/sft_run.sh train > /data/msc/sft_train.log 2>&1"` | yes |

- `test` and `train` take the lock `/data/msc/gpu.lock`, which `ops/fill_gaps.sh` respects too, wait for the end of `ops/night_run.sh`, and wait while another program uses the card.
- `train` refuses to start until `test` has passed with the same commit, or with an earlier one if the training and the way it is started are the same. It works on its own copy of the data.
- The same command continues after a stop (`tmux kill-session -t sft`) or a crash, at most 50 steps back.
- Results: `/data/msc/sft/summary_*.txt`; adapters of all epochs: `/data/msc/sft/full_s42/run/ep{1,2,3}`.

## 2. Settings

| Setting | Value | Where |
|---|---|---|
| LoRA rank / scaling / dropout | 32 / 64 / 0.05, all attention and MLP matrices | `config/pipeline_config.yaml` |
| Learning rate | 2e-4, 3% warm-up, cosine decay | same, `train_traj.py` |
| Batch | 16 examples per step, computed one after the other | `ops/sft_run.sh` |
| Optimizer | AdamW, no weight decay, gradient norm clipped at 1.0 | defaults of transformers 5.6.2 |
| Epochs | 3, an adapter after each | `EPOCHS` |
| Length | no limit; at 32,768 tokens, the context of the data generation, the start is refused | `--max-seq-len` |
| Seed | LoRA start values, order, dropout | `SEED` |

These are the starting values of the thesis table; only the length limit differs (12,288 would have dropped examples and broken their pairs). They are the same for every condition.

**Sources.** The values are not tuned here. They were compared with published recipes on 28 Dec 2026, after they had been set:

| Source | Model, data | LoRA | Learning rate, batch | Duration |
|---|---|---|---|---|
| 2609.17848, A.2 | Qwen3 0.6B-32B, tool calls, 9.7k-56k | 32 / 64 / 0.05, all linear layers | 1e-4, 64, cosine, 5% warm-up | 2 epochs |
| 2405.09673, App. A (code) | Llama-2-7B, 110k | 16 and 64, scaling 2x rank, 0.05, all matrices | 2e-4 (LionW, not AdamW), 192, cosine | 1-16 epochs |
| 2305.14314, B.2 and Table 9 | LLaMA 7B/13B, OASST1, 9,209 | 64 / 16 / 0.1, all linear layers | 2e-4, 16, constant | 1,875 steps, about 3.3 epochs |
| 2609.01244, sections 2, 3, 7 | Qwen3 and Llama, 5k-15k | 64 / 32 / 0, all linear layers | 1e-3 best, 8-64 tested, cosine | loss lowest near 2 epochs |

NEFTune (alpha 5) was removed on 28 Dec 2026, before the first real training: none of these recipes uses it, its evidence is chat quality on sequences of 512 tokens, and it made the answers longer (2310.05914).

**One example per micro-batch.** Without padding, PyTorch's own attention uses its flash kernel, so flash-attn is not needed. Logits are computed only where a token is trained, so Liger is not needed. Every token of a step has the same weight, whatever the split (tested).

**Speed.** Normally the activations of every layer are thrown away and computed a second time in the backward pass, to save memory. `--keep-layers K` keeps those of K layers for an example of 32,768 tokens and proportionally more for shorter ones, so free memory is used without exceeding what the longest example needs. The random state is restored, so the result is the same (tested on the CPU: identical adapters). `test` measures the value that fills 88% of the card, proves it with the longest examples, compares speed, GPU load and loss on the same 96 examples, and writes it to `/data/msc/sft/keep_layers`. If the memory still runs out in the real training, it goes on from the last saved state with K = 0.

`test` also measures two examples at a time, only as information. It is not used: batches of similar length change the order of the examples, so the training would no longer be the same.

## 3. Choice of the checkpoint

On dev, never on test. After the training every epoch runs once on all dev tasks with the frozen setup, without retries. Rule, decided by Marius on 26 Dec 2026, before the first run on dev: the epoch with the highest task success, the earlier one if two are equal, the same rule for every condition. The script prints task success, format validity, check score and reward of all epochs and links the chosen adapter as `run/selected`. **Changed by Marius on 29 Dec 2026:** epochs at most 1 point below the best count as equal, then the highest mean reward on dev decides; see `docs/rl-training.md`, section 3 (variants whose reward is the outcome alone: task success only).

## 4. What was tested where

| Part | Tested |
|---|---|
| Prompt rendering of the training = prompt of vLLM 0.33 | token counts of 288 runs of the 4B on the H100 (22 Dec 2026), with the older prompt; the GPU test compares ids with the present one |
| Loss, split into micro-batches, restart, kept layers, refusal of long examples, merge | CPU, tiny random model (`tests/test_train_traj.py`) |
| `ops/sft_run.sh test` and `train` | CPU rehearsal with a simulated server and simulated memory values |
| Memory, speed, vLLM with the merged model, learning at all | **not yet**; this is what `test` is for (learning: only the real run shows it) |

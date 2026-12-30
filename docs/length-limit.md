# The limit of tokens per message in the test

All runs so far allow 3,072 tokens per message (teacher, RL attempts, dev). Marius asked on 30 Dec 2026 whether the final test should give the models more room and show the cost as generated tokens instead of ending a message. Of the attempts of the SFT models that do not solve their dev ticket, 43 to 58% were cut off.

## The measurement

`ops/length_limit_check.sh`: the SFT model of seed 42 solves all dev tickets once with **16,384** tokens per message. Everything else is `dev_run` of `ops/sft_run.sh`. `evaluation/length_limit.py run` adds the tokens of every single message to the records; `rollout.py` is not changed, because the GPU test of the RL counts only while it stays the same.

**One run answers all limits.** The limit does not change how a message is sampled, it only ends it. With a lower limit, the same attempt would be identical up to the first message that is longer and would end there, unsolved. `report` applies this for 3,072 to 16,384 (`tests/test_length_limit.py` compares it with attempts really made with the lower limit).

- No second run with 3,072 is needed as a control. The stored one is only compared as a check that nothing else differs.
- The difference between two limits contains no noise between runs: if 6% of the attempts are longer than 3,072 and half of them get solved, the gain is 3.0 points with a 95% interval of about +/- 1.1. Two separate runs would give about +/- 3 at most.
- It is one training seed. The interval covers the choice of the tickets and not other seeds.

**The context stays at 32,768.** vLLM 0.33.0 shortens the limit of a message to what is left of the context and refuses nothing (`get_max_tokens`, read in the source). A higher limit therefore takes no room from the conversation. The report counts the attempts that filled the context.

## Rule for the value (proposed, fixed before the result is known, to be confirmed by Marius)

1. If 16,384 solves less than 1 point more than 3,072, the test stays at 3,072.
2. Otherwise the smallest of 3,072, 4,096, 6,144, 8,192, 12,288 and 16,384 that is at most 0.5 points below 16,384.
3. The same limit for every model, fixed before any test result. No test ticket is used here.

## What follows for the final evaluation

- **Report both limits.** The test runs should store the tokens per message as here. Then the result at 3,072, the limit of the training, comes from the same runs without more GPU time.
- **SFT against SFT + RL.** RL is trained and its checkpoint is chosen at 3,072, where a cut-off attempt is unsolved. Part of its gain can be that it learns to stay short. With a higher limit this part moves from task success to the tokens. Both numbers together separate "solves more" from "needs less".
- **Checkpoints** stay chosen at 3,072, the same for all conditions. The chain on the H100 is not changed.
- **Frozen setup.** `config/agent_setup.json` fixes prompt, aids and sampling, not the length; its fingerprints stay valid. The setup was selected at 3,072, which has to be stated.

# The limit of tokens per message in the test

All runs so far allow 3,072 tokens per message (teacher, RL attempts, dev). Marius asked on 30 Dec 2026 whether the final test should give the models more room and show the cost as generated tokens instead of ending a message. Of the attempts of the SFT models that do not solve their dev ticket, 43 to 58% were cut off.

## The measurement

`ops/length_limit_check.sh`: SFT and SFT + RL, both seed 42, solve all dev tickets once with **16,384** tokens per message. Everything else is the dev run of `ops/rl_run.sh`. The RL adapter is loaded next to the merged SFT model and never merged itself; both use the same server. `evaluation/length_limit.py run` adds the tokens of every single message to the records; `rollout.py` is not changed, because the GPU test of the RL counts only while it stays the same.

**When:** after the first RL run (decided by Marius, 30 Dec 2026). The script can be started at any time. It queues for the card while `sft_rl_s42` holds it, so it gets the gap right after that run. If that run stops without a result, it gives the card back and waits on.

**No ticket is lost through the connection.** In the stored dev runs, 4 to 18 of the 935 attempts ended with "Server disconnected without sending a response" and count as unsolved. vLLM closes a connection after 5 s without a request, and httpx still uses one of that age. Here such a request is repeated on a new connection, and an attempt that is lost all the same is made again, for both models alike. The report counts both. The comparison with the stored runs leaves the lost attempts out.

**One run answers all limits.** The limit does not change how a message is sampled, it only ends it. With a lower limit, the same attempt would be identical up to the first message that is longer and would end there, unsolved. `report` applies this for 3,072 to 16,384 (`tests/test_length_limit.py` compares it with attempts really made with the lower limit).

- No second run with 3,072 is needed as a control. The stored one is only compared as a check that nothing else differs.
- The difference between two limits contains no noise between runs: if 6% of the attempts are longer than 3,072 and half of them get solved, the gain is 3.0 points with a 95% interval of about +/- 1.1. Two separate runs would give about +/- 3 at most.
- SFT + RL against SFT at one limit are two separate runs, so that difference holds chance (about +/- 3 points at most). How much the difference **changes** with the limit is read off the same attempts and does not hold it.
- It is one training seed per model. The interval covers the choice of the tickets and not other seeds.

**The context stays at 32,768.** vLLM 0.33.0 shortens the limit of a message to what is left of the context and refuses nothing (`get_max_tokens`, read in the source). A higher limit therefore takes no room from the conversation. The report counts the attempts that filled the context.

## The same for the untrained model and RL only

`ops/length_limit_check.sh base` (prepared 1 Jan 2027, seed 42): the untrained Qwen3-4B and RL only solve the dev tickets in the same way, in `length_base/`. Both learned nothing from demonstrations, which hold no message over 3,072 tokens, so they may need more room than the two models above. In their stored dev runs, 129 and 87 of 935 attempts were cut off (SFT 52, SFT + RL 37). The RL adapter is loaded next to the untrained model. The step is fixed when the card is taken, and a continued run keeps it, also if the repair of the lost dev attempts chooses another one in between.

It queues for the card at once and gets it after the run that holds it. The trainings and the repair only look for the lock now and then, so they wait and go on by themselves.

## The value is not decided by this check

Marius, 30 Dec 2026: the check shows the effects, he decides afterwards. No automatic rule (an earlier draft of this file had one). Still fixed: the same limit for every model, decided before any test result, and no test ticket is used here.

## Suggestions for the final evaluation

- **Report both limits.** The test runs should store the tokens per message as here. Then the result at 3,072, the limit of the training, comes from the same runs without more GPU time.
- **SFT against SFT + RL.** RL is trained and its checkpoint is chosen at 3,072, where a cut-off attempt is unsolved. Part of its gain can be that it learns to stay short. With a higher limit this part moves from task success to the tokens. Both numbers together separate "solves more" from "needs less".
- **Checkpoints** stay chosen at 3,072, the same for all conditions. The chain on the H100 is not changed.
- **Frozen setup.** `config/agent_setup.json` fixes prompt, aids and sampling, not the length; its fingerprints stay valid. The setup was selected at 3,072, which has to be stated.

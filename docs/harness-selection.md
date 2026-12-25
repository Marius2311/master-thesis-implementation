# Selection of the harness and the test-time computation

Which aids the harness gives the model, and with which sampling it answers, is decided once, on the dev tickets, with untrained models, before the training data are generated. The result then holds for the teacher, the base models, every trained variant, the RL environment and the final tests (hard rule 2). Evidence and reasons for the choice of candidates: Experimental Setup, table "Harness and test-time compute".

Code: `agent_format/harness.py` (aids), `sdg_pipeline/db_bahn/rollout.py --harness AID[,AID] --seed N`, `evaluation/harness_selection.py` (rules, report), `ops/harness_selection.py` (runs), `ops/smoke/harness_selection.sh` (one command on the H100).

## 1. Settings

The **plain harness** is the agent loop, the prompt with the plan and check format, "Please continue." (once after a message with only a plan, once with only a revision) and nothing else. Sampling: top-p 0.95, top-k 20, 3,072 tokens per turn, 20 turns.

| Change | What it does |
|---|---|
| `no_thinking` | thinking mode off |
| `drop_thinking` | the reasoning of earlier turns is not sent again |
| `reminder` | short reminder of the format after the ticket and after the tool results of every turn |
| `plan_status` | the agent's own plan after every result: steps to check now, steps still open; no judgement |
| `format_fix` | a call without a plan or without its checks is not executed but returned as an error, once per kind |
| `final_check` | the first final answer is answered once with "is everything done?" |
| `examples` | two worked examples of the domain (training tickets) in the system prompt |

Reference runs, **never adopted**: `verifier` (the same model judges every result in a separate call; it would take over the self-reflection that is to be trained), `vote` (5 candidates per turn, the most frequent action is executed), `react` (no plan and check format).

What the harness adds to a tool result is stored apart (`harness_note`) and joined only in the request, so neither the verifier nor the metrics read it. A turn returned by `format_fix` is stored in `context`, not in the scored `messages`. Every request has a seed made from ticket, sample and turn, so two settings draw the same random numbers.

## 2. Procedure and rules (fixed before the first run)

A setting is judged once, after all dev tickets were run K times with it. K = 3 for the 4B, 2 for reference runs and the 27B. Differences are paired over tickets (cluster bootstrap, 95% interval).

1. **Sampling:** 0.6, 1.0, and 1.0 with presence penalty 1.5. 0.6 stays unless another one solves reliably more.
2. **Single changes** against the plain harness. Adopted if at least 3 points more are solved, the interval is above 0, false alarms on tickets without a deviation rise by at most 5 points, the detection of injected deviations is not reliably lower, and at most twice the tokens are generated.
3. **Combination:** all adopted changes together, then backward elimination: the change whose removal costs least goes while that costs less than 2 points (or a limit is broken). Number of extra runs for 2 / 3 / 4 / 5 / 7 adopted changes: 1 / 4 / 8 / 13 / 19 at most (7: `drop_thinking` goes at once, because it has no effect without thinking).
4. **Large model:** plain harness at 0.6 and 1.0, and the chosen setup. The lower end of its interval must be above -5 points; otherwise Marius decides. (First plan: -3. With two runs per ticket that would fail about half the time without any real loss.)

Also reported: the share of tickets solved in at least one of the K runs, the upper limit of every method that chooses among complete runs, and how many votes an adaptive number of candidates would save.

**Limits:** seven comparisons at 95% can adopt a change by chance; the 3 points and the elimination reduce this. The gain is measured on the tickets it was selected on, so its size is only reported from the final test. The false alarm limit can reject a change that makes the model write checks at all; the report shows both numbers.

## 3. Running it

    bash ops/smoke/harness_selection.sh      # in tmux; the same command continues after an interruption

Progress: `$WORK/progress.txt`. Result: `$WORK/harness_results.tgz` with the report, the compact rows of all runs (`python evaluation/harness_selection.py --work FOLDER` repeats every decision from them) and complete rollouts of 15 tickets per setting. All rollouts stay in `$WORK/runs`. `$WORK/chosen.json` holds the setup and the flags for `rollout.py`.

CPU test of the whole script with a simulated model, a server crash and a killed script (about 10 min): `HARNESS_E2E=1 pytest tests/test_harness_selection.py`.

## 4. Afterwards

- `config/agent_setup.json` holds sampling, aids and the fingerprints of the system prompt and of the note behind the ticket. `ops/generate_sft.sh` reads it and stops if the code has others; `config/pipeline_config.yaml` and the validation in `config/grpo_db_bahn.yaml` have the same sampling (tested), and the RL pool and its preflight send the ticket with the same note. `ops/lib/setup_flags.py config/agent_setup.json --react` gives the flags of the comparison models without plans. The benchmarks (WP7) still have to use the shared prompt. `agent_format/harness.py` is domain-neutral except for `EXAMPLES`.
- The conversion of the SFT data uses `wire_view()` and `training_views()` (docs/training-data.md §4). The GRPO loop has to add the same notes, and with `final_check` its loss has to respect that the template drops earlier reasoning.
- `--harness verifier` can be reused for a possible later comparison "base model with an external verifier" against the trained model (idea of Marius, 23 Dec 2026, not decided).
- Idea of Marius, 23 Dec 2026, not decided: repeat the harness checks with the fine-tuned 4B, to see whether an aid helps it that did not help the base model. All conditions must then get the same aids again (hard rule 2).

**Answer check.** The main run graded its runs with the literal answer check, which rejected some right answers
for their wording (docs/metrics.md §7). `ops/regrade_runs.py --work WORK` grades the stored runs again and prints solved shares,
comparisons and decisions, old and new. The rules stay the same; the regraded numbers are the ones that count.

## 5. Prompt round: new system prompts, crossed with two aids

No change was adopted in the main run, but the runs of the 4B showed failures that a clearer prompt may prevent, and `plan_status` (+1.5 points) and `final_check` (+2.2) looked helpful without reaching the bar. Decided by Marius, 23 Dec 2026: one round of new prompts, and both aids together with the old and the new prompt, so that the source of a gain can be told apart. Afterwards prompt, harness and sampling are frozen. It replaces the separate follow-up planned before, which never ran. Script and texts are at commit `8a9b99f` (`ops/smoke/prompt_round.sh`, `agent_format/prompt_variants.py`).

| Prompt | What changes |
|---|---|
| `prompt_A` | shorter working instructions, ordered by message; same format, same example |
| `prompt_B` | a section after the policy that explains how trains, vehicles, people and orders belong together |
| `prompt_C` | both |

Texts and rules were fixed before the first run:

1. **Choice:** each prompt with 3 runs per ticket and seeds of its own. One that breaks a limit of §2 against the old prompt is out; the one that solves most goes on. No text is changed afterwards.
2. **Two by two:** old and chosen prompt, each without and with both aids, 8 runs per ticket, the same fresh seeds in all four cells.
   a. The prompt is adopted under the rule of §2 (new against old, without aids).
   b. The two aids are judged within the prompt that a. leaves, under the same rule. If adopted, each also runs alone, and one whose removal costs less than 2 points goes; the one that is left must pass the rule alone, otherwise both stay.
   c. If neither a. nor b. adopts anything, prompt and aids together are judged once against the old prompt without aids.
3. **Large model:** the final setup under the check of §2.
4. **Reference, decides nothing:** `react` with 8 runs and the same seeds, with the environment section if the final prompt has it. It shows what planning and checking cost the untrained 4B. `REACT=0` leaves it out.

By simulation (365 tickets, assumed spread of the tickets), a prompt with a true gain of 4 points is adopted in about 90% of cases, 5 points in 99%, and nothing is adopted without a gain in all of 4,000 repetitions. The tickets are those the prompts were written from, so a small optimism remains, and the thesis must report this as a second round.

## 5a. Correction: the rules had no limit for plans

The prompt round chose `prompt_C`. `ops/round_numbers.py` then showed what the rules had not looked at: with `prompt_C` the untrained 4B acts without a plan in 99% of its runs (old prompt 73%), and the format validity of the 27B is reliably lower. A prompt under which the models do not plan cannot serve the thesis, whatever it solves: the untrained model could not be compared in planning, and RL without SFT would hardly ever see a plan. So `prompt_C` is not used.

`prompt_B` was the next candidate (old working instructions plus the section on the domain). Its stored runs show no plan in 85.8% of cases, more than the 5 points above the old prompt that were allowed beforehand (72.6%), so it is out as well.

**The last round (proposed by Marius on 24 Dec 2026).** In older raw runs of the 4B with the old prompt, every first message without a plan was empty: the model often plans in its reasoning and then calls the tool directly. One short rule, `PLAN_FIRST`, asks for exactly the missing part. `ops/smoke/plan_first.sh` at commit `95c941c` tested it, with rules fixed before the first run:

1. **First messages, 4B:** the rule is added to `prompt_C` and to `prompt_B`, each at the end of the system prompt and behind the ticket (the chat template puts the tools behind the system prompt, so its end is far from the ticket). 2 runs per ticket, only the first message. Per base the place with more visible plans goes on, the system prompt if it is at most 5 points behind; under 50% the base is out. In the version of `prompt_C` one sentence changes: "every message ends with a real tool call" now names the visible text first.
2. **Complete runs, 4B**, 8 per ticket, against the old prompt with the same seeds: runs without a plan at least 20 points less often, and reliably; the interval of the solved tickets above -3 points; the limits of §2; format validity not reliably lower. Of those that pass, the one that solves most tickets goes on.
3. **27B**, 2 runs per ticket: the check of §2, format validity not reliably lower, missing plans not reliably more frequent. If it fails and the other base passed step 2, that one is checked.

The first version that passes everything is the prompt. If none does, the old prompt stays, and there is no further round. A gain in solved tickets is not required, because the rule is to bring out the plan without costing success. The thesis must report that these rounds followed after the results of the prompt round were known, on the same dev tickets.

**Outcome (24 Dec 2026).** In the first messages both bases did better with the rule behind the ticket. In the complete runs `prompt_C` with the rule solved most, but its format validity was reliably lower than with the old prompt, so rule 2 put it out. `prompt_B` with the rule passed with the 4B and with the 27B and is the setup: far fewer runs without a plan, more detected deviations, and slightly more solved tickets with the 4B. One weakness was seen afterwards: the 4B now often writes a further plan after it has started, probably because the rule stays behind the ticket; the 27B does not.

**Frozen:** the section "How things belong together" stands at the end of `policy.md`; `FORMAT_BLOCK` is unchanged; the rule is the aid `plan_first`. The rendered prompts are byte-identical to those that were run, for the setup and for `react`. The LM judge gets `policy.md` as background and therefore also sees the new section. The isolated planning test (`evaluation/metrics/plan_test.py`) does not send the rule, because that test asks for a plan without a tool call. The prompt is longer than the RL limit was: `prompt_len` is now 7,168.

**Second look at `prompt_C` with the rule (24 Dec 2026, evening).** Marius questioned the format limit of rule 2: this version solves most tickets with the 4B, which RL needs, and the format validity of the untrained 4B is very low with every prompt. So the limit would have been set aside after its result was known, on one condition named before the run: the 27B, which writes the training data and had not been tested with this version, passes the check of rule 3 with unchanged limits (`ops/large_check.py` at `21c5784`). One run per ticket came first; it was unclear, so the second run per ticket followed, as fixed beforehand, and both decided.

It **failed**: the 27B solves as many tickets as with `prompt_B` and the rule, but its format validity is reliably lower than with the old prompt and than with `prompt_B` and the rule, and fewer of its runs are both solved and format-valid. Such runs are the raw material of the training data. So **`prompt_B` with the rule is final**. Its price is known: with the 4B, `prompt_C` with the rule solved reliably more tickets (about 5 points), while more of its runs lacked a plan (about 10 points). The thesis must report this second look and the condition.

## 6. The other models

Prompt and harness are chosen with the 4B and checked with the 27B. `ops/smoke/model_check.sh` tries the chosen setup on SmolLM3-3B, Qwen3-1.7B and, if it is on the machine and fits, Qwen3.5-122B-A10B (4 bit): 48 dev tickets, 2 runs each. It asks whether tool calls are read, the model reasons, earlier calls, results and reasoning reach it, and the runs fit the context. It is a check of the technique: no rule depends on it, and its solved shares are no results.

**SmolLM3-3B:** its published chat template renders only the text of an assistant message, so the model does not see its own earlier calls and reasoning, and it writes today's date into the system prompt. `agent_format/chat_template.py` adds the missing parts in the form the model writes them and sets the date of the policy. If the check confirms it, the patched template must be used for serving, SFT and RL alike.

**Does the prompt carry over to another family?** `ops/smoke/second_model.sh` at commit `36b385f` (asked by Marius on 24 Dec 2026) waited for the last round of §5a and for the download of SmolLM3-3B. It made the check above with this model and ran all dev tickets with 3 runs each, with the old and the new prompt and the same seeds. It decides nothing. **Outcome:** untrained, SmolLM3-3B solves almost nothing with either prompt, so it says nothing about the choice. It mostly describes its calls as text, in changing forms and with invented results, or plays through the whole task in one message; it does so more often with the new prompt. The template shows it the tools and the call format, and the call tags are ordinary tokens, so the parser is not the cause.

**Limitation:** the prompt was written and tuned with Qwen models. SmolLM3-3B copies the headings of the worked example ("[message 1, sent together with ...]") into its output, in a minority of its runs with the old prompt and in most with the new one, and then usually plays several messages in one. No complete run of the 4B or the 27B with either prompt shows such a line in its visible text. How much of SmolLM3's failure comes from the model and how much from the wording of the example cannot be separated. The prompt stays as it was tested, and the thesis must name this limitation wherever it reports SmolLM3-3B.

If no file can be sent from the machine, `ops/show_failures.py --work WORK overview` and `... part 1` (2, 3, ...) print the measures of all
finished settings, the counted causes of failure and a sample of failed runs picked by a fixed rule. It only reads.

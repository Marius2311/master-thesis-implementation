# Metrics and LM judge (WP4)

This document specifies how the measures of Methodology §3.6 are computed from the runs. It is the reference for `evaluation/metrics/` and builds on `docs/check-scoring.md` (what counts as a deviation) and `docs/agent-format.md`. Everything here is **evaluation only**: no metric and no judge enters the reward or the selection of training data.

## 1. How to use it

```bash
P=evaluation/metrics
# 1. report by rules; writes report.json, report.md and the open cases
python $P/report.py --data POOL --runs base=a.jsonl sft=b.jsonl --compare base:sft --items-out items.jsonl --out report.json
# 2. the judge answers the open cases (any OpenAI-compatible server), then the final report
python $P/judge.py --items items.jsonl --model JUDGE --api-base http://localhost:8000/v1 --out decisions.jsonl
python $P/report.py --data POOL --runs base=a.jsonl sft=b.jsonl --compare base:sft --judge decisions.jsonl --out report.json
# 3. validation of the judge
python $P/labels.py sample --items items.jsonl --n 120 --out label_page.html
python $P/labels.py agreement --labels labels.jsonl --judge decisions.jsonl
```

`ops/smoke/wp4_metrics.sh` runs all of it on the GPU machine, including the isolated planning test.

`POOL` must be the pool the runs were made with, because the answer keys belong to it. The step results are computed again from the messages, so old and new runs are graded by the same rules. Two guards: test tasks need `--final-eval`; rollouts with retries (`rollout.py --generation`) need `--training-data`, because the retries use the answer key and do not measure the model.

## 2. Metrics

Every metric is a sum of numerators divided by a sum of denominators over the runs of a group.

| Metric | Numerator / denominator | Source |
|---|---|---|
| Task success | solved runs / runs | verifier |
| Reliability | tasks solved in all K runs / tasks (only for K ≥ 2) | verifier |
| Tool calls, tokens | sum / runs | record |
| Plan quality | plans that would solve the task / runs, or plans in the planning test (§5) | rules, judge |
| Plan adherence | calls that execute the due step of the valid plan / calls the agent chose | rules, judge |
| Revision quality | revisions that lead to the goal and keep the unaffected steps / revisions that answer a real deviation | rules, judge |
| Checked steps | executed calls with a check / executed calls | WP3 |
| Detection rate | deviations reported in time / deviations reached; also for injected and self-caused ones | WP3 |
| Detection delay | calls between the first possible and the actual report / reported deviations | WP3 |
| False alarm rate | correct steps reported as a deviation / correct steps | WP3 |
| Revision success | solved runs / runs with a detected deviation | WP3 |
| Over-correction | failed runs with an unnecessary revision / runs of unmanipulated twins | WP3 |

- Also reported: format validity, late reports, injected deviations never reached, runs with a false alarm, whether the plan was revised before acting on a detection, and the accuracy of the named kind (diagnostic only, never scored).
- **Unreached deviations** are left out of the detection rate and reported separately. This differs on purpose from the reward (`docs/check-scoring.md` §4), where giving up early must not pay.
- **Groups:** domain, with and without a deviation, task family, kind of deviation, trained and held-out recipes. For a kind or recipe, the deviation metrics only count deviations of that kind.
- **Failure causes:** each failed run is assigned to the first point at which the behaviour broke down (no plan, wrong plan, missed deviation, failed revision, unnecessary revision, plan left, cut off, wrong answer, other). A second number counts the runs that contain this breakdown at all.
- **Uncertainty:** bootstrap with 10,000 draws over tasks. All runs of a task and both twins of a pair are drawn together. A comparison uses the same draws for both sides; it is reliable if the 95% interval excludes zero. No interval is given for fewer than 10 tasks, or where every task has the same value.

## 3. Rules for plans, revisions and adherence

A rule answers `yes`, `no` or `unclear`. It is only allowed to decide what the reference solution settles. Everything else goes to the judge, and without a judge the report shows it as "open".

- **Plan, yes:** each necessary call of a reference solution has its own step (a "for each" step covers many), no change comes before a read it depends on, and no other change is planned. Necessary are all changes and all distinct reads of a required tool, except re-reads that only confirm a change.
- **Plan, no:** there is no plan, it was written after the first call, or a required tool is not planned at all.
- **What a plan can know:** it is written before the first result. A manipulated task is therefore compared with the path of its unmanipulated twin. If the ticket holds a condition, a plan for either branch is accepted.
- **Values:** a placeholder ("id from step 1") fits every value. A stated value that differs is never `yes`.
- **Revision:** the same rules for the steps from `from` on, compared with what the reference solution still has to do from that state. Reads that already delivered their result need no step. If the deviation was the agent's own error, the reference does not know how to undo it, so the rules never say `no`.
- **Adherence:** the call is compared with the step that is due in the currently valid plan. A call that the harness altered counts as the agent intended it. A call without a plan, beyond the plan or with another tool is `no`; another value, or a step in free words, is `unclear`.

## 4. LM judge

- **Four questions, each yes or no:** does this plan solve the task; does this revision lead to the goal; does this call execute the due step; was this action really an error of the agent. The wording is in `items.py` (`QUESTIONS`).
- **Self-caused deviations** come from the comparison with one reference solution, although another way can be valid (D7). The judge confirms them; a rejected one is no longer counted.
- **Blind:** the judge sees request, domain rules with tools, reference solution and the part of the run in question. It sees neither the model, nor the condition, nor whether the task was solved.
- **Reproducible:** temperature 0, one answer per question. Answers are stored with reason, model and a hash of the instructions. Changed instructions need a new file.
- **Model (O7):** any open model that is neither the teacher nor compared. Default of the smoke script: gpt-oss-120b (provisional until its agreement is known).
- **Validation:** `labels.py` draws 120 questions, evenly over the four types, and writes an offline page that shows exactly what the judge sees. `agreement` reports the share of equal answers with a 95% interval, Cohen's kappa and the direction of the errors, overall and per type. **No number that used the judge is a thesis result before this is done.** The labelled questions must come from dev.

## 5. Isolated planning test

`plan_test.py` asks for the plan alone. System prompt, tools and decoding are those of a normal run; one neutral line is added to the request. Twins share their ticket, so each ticket is asked once.

The first plan of a normal run is also written before any result, so its quality is reported too. The two differ in what they show: the plan of a run is missing when a model acts without writing one, while the planning test shows whether it can plan when asked. The planning test is the measure defined in the Methodology.

## 6. Limits

- The rules know one reference solution per branch. How many plans stay open depends on the model, so compare plan or revision quality between models only with the judge's answers.
- The first cause of a failure can be undecided while a plan or revision is open; the report counts these runs.
- Domains without deviation labels (public benchmarks) get outcome metrics only until WP7 connects them.

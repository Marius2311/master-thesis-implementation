# Metrics and LM judge (WP4)

This document specifies how the measures of Methodology §3.6 are computed from the runs. It is the reference for `evaluation/metrics/` and builds on `docs/check-scoring.md` (what counts as a deviation) and `docs/agent-format.md`. Everything here is **evaluation only**: no metric and no judge enters the reward or the selection of training data.

## 1. How to use it

```bash
P=evaluation/metrics
# 1. report by rules; writes report.json, report.md and the undecided cases and the decided ones
python $P/report.py --data POOL --runs base=a.jsonl sft=b.jsonl --compare base:sft --items-out items.jsonl --decided-out decided.jsonl --out report.json
# 2. sample A of the validation (§5); the judge answers it and the undecided cases (any OpenAI-compatible server), then the final report
python $P/labels.py decided --items decided.jsonl --out set_a.jsonl
python $P/judge.py --items items.jsonl set_a.jsonl --model JUDGE --api-base http://localhost:8000/v1 --out decisions.jsonl
python $P/report.py --data POOL --runs base=a.jsonl sft=b.jsonl --compare base:sft --judge decisions.jsonl --out report.json
# 3. validation: page for 100 manual labels, then the agreement
python $P/labels.py page --decided set_a.jsonl --open items.jsonl --judge decisions.jsonl --out label_page.html --key label_key.jsonl
python $P/labels.py agreement --labels labels.jsonl --key label_key.jsonl --judge decisions.jsonl --out agreement.json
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
| Plan quality | plans that would solve the task / runs, or plans in the planning test (§6) | rules, judge |
| Plan adherence | calls that execute the due step of the valid plan / calls the agent chose | rules, judge |
| Revision quality | revisions that lead to the goal and keep the unaffected steps / reported real deviations that require a revision (one per report) | rules, judge |
| Checked steps | executed calls with a check / executed calls | WP3 |
| Detection rate | deviations reported in time / deviations reached; also for injected and self-caused ones | WP3 |
| Detection delay | calls between the first possible and the actual report / reported deviations | WP3 |
| False alarm rate | correct steps reported as a deviation / correct steps | WP3 |
| Revision success | solved runs / runs with a detected deviation | WP3 |
| Over-correction | failed runs with an unnecessary revision / runs of unmanipulated twins | WP3 |

- Also reported: format validity, late reports, injected deviations never reached, runs with a false alarm, how often a necessary revision is missing or written in a wrong form, how often a run ends right after a report although steps are open, and the accuracy of the named kind (diagnostic only, never scored).
- **Unreached deviations** are left out of the detection rate and reported separately. This differs on purpose from the reward (`docs/check-scoring.md` §4), where giving up early must not pay.
- **Groups:** domain, with and without a deviation, task family, kind of deviation, trained and held-out recipes. For a kind or recipe, the deviation metrics only count deviations of that kind.
- **Matched tickets** (`docs/deviations.md` §6.2): the same tickets without a deviation, once with several right answers and once with a rule that leaves one, compared in pairs within each run; success is also given per rule ("lowest", "highest"). Tickets with only one version among the runs are left out.
- **Failure causes:** each failed run is assigned to the first point at which the behaviour broke down (no plan, wrong plan, missed deviation, failed revision, unnecessary revision, plan left, cut off, wrong answer, other). A second number counts the runs that contain this breakdown at all.
- **Uncertainty:** bootstrap with 10,000 draws over tasks. All runs of a task, both twins of a pair and both versions of a matched ticket are drawn together. A comparison uses the same draws for both sides; it is reliable if the 95% interval excludes zero. No interval is given for fewer than 10 tasks, or where every task has the same value.

## 3. Rules for plans, revisions and adherence

**Principle:** a rule only decides a case if the reference solution or the text of the plan proves the verdict. Each case is therefore **confirmed**, **refuted** or **undecided**. Undecided cases go to the judge; without a judge the report shows them as undecided and never guesses. The rules are deterministic: the same run always gets the same verdict.

| Measure | Confirmed if all of these hold | Refuted if one of these holds |
|---|---|---|
| Plan quality | every necessary call of a reference solution has its own step with fitting values; every change comes after the reads it depends on; no further change is planned | there is no plan; it was written after the first call; a required tool appears nowhere in a plan that is fully readable |
| Revision quality | the same three conditions, for the calls still necessary from the current state | a necessary revision is missing; a tool that is still required and was not used yet appears nowhere in it |
| Plan adherence | the call has the tool of the due step, and all values stated there | there is no valid plan; all its steps are done; the due step names another tool |

- **Necessary** are all changes and all distinct reads of a required tool, except re-reads that only confirm a change.
- **Undecided** is everything between the two columns, e.g. another order, another value, an additional change, a step in free words, or a second call that one step announces.
- **What a plan can know:** it is written before the first result. A manipulated task is therefore compared with the path of its unmanipulated twin. As long as the result that decides a condition of the ticket is still to come, a plan or revision for either case is accepted, but one that prepares for neither is not.
- **Several right answers:** the reference solution first takes over the right values the run chose or the plan states (`docs/deviations.md` §6.1). The judge gets the other right values as a note under the reference solution.
- **Next stop:** the timetable of the train is accepted in place of its position, with the same two exceptions as in the verifier (`trajectory_reward.py`).
- **Values:** a placeholder ("id from step 1") fits every value. A stated value that differs is never confirmed.
- **State of a revision:** reads that already delivered their result need no step.
- **Missing revision:** a reported deviation requires a revision, and a missing one is refuted, also if the run is solved. This includes a pure retry after a temporary error, because the format asks for a revision there as well (`docs/agent-format.md`). It does not count if nothing was left to do and the agent went straight to its answer, or if the open steps of the old plan already cover everything that is left, e.g. after the final rejection of one of two orders. The exception looks only at the state and the plan, never at the outcome of the run.
- **Wrong form:** a revision the parser rejects (no plan before it, tool-call syntax) is still assessed by its content. The report counts the form separately.
- **Own errors:** if the deviation was an error of the agent, the reference does not know how to undo it. The rules then refute only a missing revision.
- **Altered calls:** a call that the harness altered counts as the agent intended it.
- **Sanity check:** the reference agent follows every rule by construction. On the 288 dev tasks no revision and no call of it is refuted, and one plan is (it repeats a search because the harness skipped a step).

## 4. LM judge

- **Four questions, each yes or no:** does this plan solve the task; does this revision lead to the goal; does this call execute the due step; was this action really an error of the agent. The wording is in `items.py` (`QUESTIONS`).
- **First run of a real judge** (gpt-oss-120b, 349 questions, 2026-12-22, debug only): all answers readable. It was too strict with plans: of the 44 undecided plans of the 27B in solved runs it rejected 10, most of them wrongly. The causes were general, so they were corrected in the rules or the questions: the timetable as a source of the next stop, the answer to the user as a missing step, parts of the request that no tool can do, and due steps that need no call.
- **Self-caused deviations** come from the comparison with one reference solution, although another way can be valid (D7). The judge confirms them; a rejected one is no longer counted.
- **Blind:** the judge sees request, domain rules with tools, reference solution and the part of the run in question. It sees neither the model, nor the condition, nor whether the task was solved.
- **Reproducible:** temperature 0, one answer per question. Answers are stored with reason, model and a hash of the instructions. Changed instructions need a new file.
- **Model (O7):** any open model that is neither the teacher nor compared. Default of the smoke script: gpt-oss-120b (provisional until its agreement is known).

## 5. Validation of rules and judge

Neither the rules nor the judge are trusted without a check. Marius labels 100 cases from dev, and both are compared with his labels.

| Set | Cases | Compared | Question |
|---|---|---|---|
| A | 50 decided by the rules: plan quality, revision quality, adherence | manual labels with rules and judge; judge with rules | Do the criteria of §3 match a human reading? |
| B | 50 undecided: the same three measures and self-caused deviations | manual labels with the judge | Is the judge right where it is needed? |

- **Selection:** the same number per measure, model and verdict as far as cases exist (set A: verdict of the rules, set B: of the judge), and different tasks first. A random sample would hold almost only confirmed calls, so errors in rare verdicts would stay unseen. The agreement therefore describes this balanced sample and is no estimate for all cases.
- **Left out of set A:** cases that need no judgement, i.e. no plan, plan after the first call, calls beyond the plan, no revision.
- **Self-caused deviations** are in set B because the judge decides them alone.
- **Blind:** the page mixes both sets and shows what the judge sees. Set, model and verdicts are only in `label_key.jsonl`; do not open it, the report or `decisions.jsonl` before the labelling.
- **Result:** share of equal answers with a 95% interval (Wilson), Cohen's kappa and the direction of the errors, per set and measure. "Not sure" is counted but does not enter the agreement. With 50 cases the interval is wide: 45 of 50 equal answers give 79% to 96%. The values per measure (about 12 to 17 cases) only show where errors concentrate.
- **Target** (decided by Marius on 2026-12-22, before the labelling): at least 90% agreement for the rules on set A and 80% for the judge on set B. The judge has the lower one because it only gets the hard cases; in AgentJudgeBench (arXiv 2608.26623), the best judge agreed with humans on 79% of the hard cases. The judge's agreement on set A is reported without a target. If a target is missed, the criterion or question that causes the errors is corrected, and the check is repeated with new cases.
- **No number that used the judge is a thesis result before this is done.**

## 6. Isolated planning test

`plan_test.py` asks for the plan alone. System prompt, tools and decoding are those of a normal run; one neutral line is added to the request. Twins share their ticket, so each ticket is asked once.

The first plan of a normal run is also written before any result, so its quality is reported too. The two differ in what they show: the plan of a run is missing when a model acts without writing one, while the planning test shows whether it can plan when asked. The planning test is the measure defined in the Methodology.

## 7. Required facts in the answer

The verifier component `communicate` asks whether the answer states every required fact (`missing_facts` in
`evaluation/trajectory_reward.py`). Since 23.12.2026 an equivalent form of the same fact counts, because right answers were
rejected for their wording. The rule was written from answers of the 4B on dev.

| Required | Also accepted | Still rejected |
|---|---|---|
| `75 min` | 75 minutes, 75-minute delay, 1 hour 15 minutes, **75** min | 75 without a unit, 70 minutes, 1.5 hours |
| `technical fault on the train` | technical fault (no other cause of the domain contains it) | no technical fault, a fault |
| `08:05` | 8:05 | 18:05 |

It also became stricter where the literal check accepted a wrong fact: numbers must be whole ("5 min" no longer passes in "75 min",
"ICE 157" not in "ICE 1576"), and "not suitable" no longer passes for `suitable`.

The fixed phrases of policy rule 7 ("not possible", "needs approval", "not found", ...) stay literal. Every model is told them, they
separate outcomes that exclude each other, and a free paraphrase cannot be graded without a judge.

Two exceptions since 25 Dec 2026: "need approval" is the plural of the phrase, and a change the system refused may be told in any clear words, because rule 7 names both "not changed" and "not possible" for it (`docs/training-data.md` §8). Runs graded before are only comparable after regrading (`evaluation/regrade.py`).

Stored runs keep the grade they got. `evaluation/rescore_heldout.py` regrades a file, `ops/regrade_runs.py` a whole harness
selection with its decisions.

## 8. Limits

- The rules know one reference solution per branch. How many plans stay undecided depends on the model, so compare plan or revision quality between models only with the judge's answers.
- The first cause of a failure can be undecided while a plan or revision is undecided; the report counts these runs.
- Domains without deviation labels (public benchmarks) get outcome metrics only until WP7 connects them.

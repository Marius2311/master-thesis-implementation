# Implementation Brief – Aligning `master-thesis-implementation` with the Methodology

**Version:** v1, 21 Dec 2026. **Owner:** Marius. **Single source of truth** for all implementation sessions.
Copy kept in the repo as `docs/implementation-brief.md`; when the two differ, the project doc wins.

**How to use this brief (for every Claude Code session):**
1. Read this brief completely, then the status log (§8).
2. Read `Methodology.tex` (synced repo `master-thesis`). The code must implement that design; this brief translates it into engineering terms.
3. Read `claude/implementation-methodology-alignment.md` (the review that produced this brief).
4. Propose a plan for the next open work package (§6) and wait for Marius's OK before changing code.
5. At the end of a work package: update the status log (§8) here and in `docs/implementation-brief.md`.

---

## 1 The thesis in one page

**Title:** Post-Training Small Language Models for Planning and Self-Reflection in Agentic Tasks.

**Research gap:** No reviewed publication trains an SLM to check every step of an agentic task against its own plan and to revise this plan only when it detects a deviation. It is unknown whether SLMs can learn this and detect deviations reliably, and whether SFT, RL or their combination teaches it best.

**Research questions**
- **RQ1 (learnability):** Can post-training enable an SLM to check every step against its own plan, detect deviations reliably and revise only when a deviation occurred? The ablations test which component causes the effect.
- **RQ2 (training variant):** SFT vs. RL vs. SFT→RL under equal conditions.
- **RQ3 (domain and model size):** Custom domain vs. public benchmarks; post-trained SLMs vs. larger LMs.

**Target behavior (the agent loop, Methodology §3.2)**
1. **Plan:** an explicit plan before the first action; every step states its *expected observation*.
2. **Act:** one tool call per step (parallel calls are allowed for independent reads).
3. **Check:** after every observation, an explicit verdict: no deviation, or deviation.
4. **Continue or revise:** without a deviation, continue. With a deviation, revise only the affected remaining part of the plan and continue in the same episode.

Deviation kinds: (a) visible failure (error or rejection), (b) unplanned action (the executed action is not the planned one), (c) silent wrong state (the step looks successful, but the result is wrong).

**The contribution = the training method (Methodology §3.3), three components**
1. **Expectation-grounded plans:** every plan step carries an expected observation, so the check becomes a comparison.
2. **Two-sided check signal:** every check verdict is trained and rewarded. A correct check flags a real deviation *and* confirms a correct step. Labels come from injected deviations at known steps and their unmanipulated twins, so no judge is needed for training.
3. **Mixed deviation sources:** injected deviations (labelled, all three kinds) plus deviations the teacher or model causes itself. For the latter, the label is the step at which the trajectory departs from the task's reference solution.

The method is not a new learning algorithm. It changes what the training signal contains, and works with both SFT and RL.

**Conditions (Methodology §3.4).** Stage 1 runs all of them on one primary SLM; stage 2 runs Base plus the best variant on further SLMs.

| ID | Condition | Training signal |
|---|---|---|
| C0 | Base (instructed) | none; same prompt and format |
| C1 | SFT-only | verified demonstrations (outcome **and** all checks correct), no mistake of the teacher in them (Marius, 23 Dec 2026) |
| C2 | RL-only (from base) | reward = outcome + check correctness |
| C3 | SFT→RL | C1 checkpoint, then C2's RL |
| A1 | Ablation: outcome-only | as C3, but SFT filtered by outcome only and RL reward = outcome only |
| A2 | Ablation: injected deviations only | as C3 with the same SFT model, but deviations the model caused itself are not scored in the RL reward |
| ~~A3~~ | dropped (Marius, 22 Dec 2026) | every variant trains on the custom domain only; public benchmarks are only for testing. If a trained model gets clearly worse there, general data comes back |

Expectation-grounded plans are **not** ablated: every condition uses the same output format.

**Larger reference models:** evaluated only, never trained, in the same harness with the same prompt.

**Equal conditions:**
- same task pool, harness, prompt, tools and decoding for every condition;
- any general tool-use data is mixed in identically for every variant;
- **not** equal compute: each variant trains until its dev performance plateaus, within a fixed cap, and GPU hours are logged per run;
- ablations get the same budget as C3.

**Splits:**
- train / **dev** / test per template;
- *every* selection decision (data caps, hyperparameters, checkpoints, GRPO validation) uses **dev**;
- **test** is used once, for the final evaluation;
- at least one domain is unseen in training (τ²-bench telecom and/or banking).

**Measures (Methodology §3.6, Table 3.1)**
- **Outcome:** task success, reliability (pass^k), efficiency (steps, tokens).
- **Planning:** plan quality (isolated planning test against the reference solution, or a validated judge), plan adherence (relative to the currently valid plan), revision quality (the revised plan, judged from the deviation state; only the affected part changed).
- **Self-reflection:** detection rate and latency, false-alarm rate, revision success, over-correction (paired twins).
- **Failure attribution** of every failed episode, as the first break in the loop:
  - a faulty plan followed faithfully;
  - a missed deviation;
  - a failed revision;
  - an unnecessary revision.
- **Statistics:** K runs per task, means with confidence intervals, paired per-task tests, interval estimates across seeds. Report per domain and per deviation kind.

**Language:** the custom domain **must be English**, to avoid a language confound with the English public benchmarks.

---

## 2 Current repo state (commit `ce44439`, 21 Dec 2026) – what to keep

| Component | Files | Verdict |
|---|---|---|
| Deterministic DB-Bahn world (frozen GTFS snapshot, committed) | `sdg_pipeline/db_bahn/seed_worldstate.py`, `tau2_domain/` | **keep**, translate |
| 13 tools, 5 injection functions, 3 env assertions | `tau2_domain/tools.py` | **keep**, translate, add silent injections |
| 48 task templates with answer keys (`oracle_calls`, `expected_tools`, `fault`) | `gen_templates_*.py`, `gen_tasks.py`, `gen_tasks_lib.py` | **keep**, translate, add twins, labels and a dev split |
| Teacher rollout harness (vLLM / API backends, native or prompt-and-parse tools, recovery harvest B2, branch-on-failure) | `rollout.py` | **keep**, new prompt and format |
| Deterministic outcome verifier (DB hash, asserts, communicate, grounding, refusal) | `evaluation/trajectory_reward.py` | **keep**, extend with check scoring |
| SFT: LoRA, assistant-only mask, multi-turn collator | `training_pipeline/train_traj.py`, `collator_multiturn.py` | **keep** |
| GRPO on verl (tool agent loop, task pool, ledger sampling, metrics, preflight) | `training_pipeline/grpo_*.py`, `config/grpo_db_bahn.yaml` | **keep**, new reward, RL-only pool, condition configs |
| Evaluation: K=8 held-out, pass^k, paired class compare, BFCL v4 and τ²-bench harnesses, open/API model runs | `evaluation/`, `ops/eval_*.sh`, `ops/h100_open_models.sh` | **keep**, retarget to dev/test, add new metrics |
| SFT mix with ToolACE and AReaL legs, per-template caps from base eval | `data_pipeline/build_sft_mix.py`, `derive_db_caps.py` | **replaced** by `data_pipeline/build_sft_variants.py` (WP5, O9): custom domain only, no caps |
| Confidence-weighted GRPO loss and its diagnosis | `grpo_conf_loss.py`, `evaluation/conf_diagnosis.py` | **remove** (not part of the research gap) |
| Reproducibility: seeds, frozen venvs, preflight gates, CI (CPU) | `requirements/`, `tests/`, `.github/workflows/` | **keep** |

`data/` is gitignored. Cloud Claude sessions have no GPU and no data. Everything GPU-bound or data-bound is run by Marius.

**Hardware (changed 21 Dec 2026): the dedicated GB10 server is no longer available.**
- **Smoke tests:** Marius submits individual scripts to a **cloud GPU cluster**. The GPU type can vary (possibly GB10, possibly another), so jobs must be self-contained.
- **Full training and final evaluation:** a dedicated **NVIDIA H100** (sm_90), later.
- **Consequences for the code:**
  1. The GB10/sm_121 workarounds in the README and in `config/` and `ops/` (FlashInfer sampler off, SDPA instead of FA2, no `remove_padding` → micro-batch 1, sharded merges, the one-model-at-a-time limit, `--gdn-prefill-backend triton`) become a **hardware profile** (`gb10`, `h100`, `generic`) selected per run, instead of hard-coded defaults. H100 can use FA2, `remove_padding` and larger micro-batches; verify each switch with a smoke test.
  2. Every smoke test is a **single self-contained script** with explicit inputs, outputs, the environment it needs (container image or lock file) and a short result file to report back. It must not rely on docker-compose services or on a long-lived local vLLM server. If a served model is needed, the script starts and stops it.
  3. `data/` must be reachable from both the cluster and the H100. Scripts take data paths as arguments and download or build what they need; the committed GTFS snapshot keeps world generation reproducible everywhere.
  4. **Comparability:** all conditions and ablations of the final comparison are trained and evaluated on the **same hardware (the H100)** with the same profile. Smoke-test numbers from the cluster are for debugging only and are never reported as results. GPU hours are logged together with the GPU type.

---

## 3 Gaps to close (from the alignment review)

- **G1:** No explicit plan and no check format. Plans live in free-form `<think>`; `<plan>` exists only in tests and the oracle.
- **G2:** The training signal is outcome-only (verifier-filtered SFT, binary GRPO reward).
- **G3:** No twin tasks, so false alarms and over-correction cannot be measured.
- **G4:** No step labels for deviations; silent deviations are under-represented; runtime faults are scripted and loud.
- **G5:** Metrics are misnamed or trivial (`n_plan_turns` = tool-call turns, `replan_occurred` ≈ always). No detection, false-alarm, latency, plan-quality, adherence or revision-quality metrics.
- **G6:** No RL-only condition, no ablations, and the general-data legs are SFT-only, which breaks equal conditions.
- **G7:** Test-set leakage. The held-out set drives SFT caps, SFT epoch choice, and GRPO validation and checkpoint choice.
- **G8:** The domain is German.
- **G9:** Only one model (Qwen3-4B).
- **G10:** Leftovers: the confidence loss, stale docstrings, the README badge pointing to another repo (JanneckGit/…).

---

## 4 Decisions taken

- **D1:** The custom domain is fully English: tool and argument names, output fields, messages, policy, system prompt, tickets, answer strings, verifier patterns. Proper names (stations, train numbers) stay as they are.
- **D2:** The harness and test-time-compute settings stay fixed, taken from the literature, and identical for all conditions.
- **D3:** The output format is identical for all conditions, including C0, A1 and the reference models.
- **D4:** Introduce a **dev** split. The held-out **test** split is never used for any decision.
- **D5:** A1 keeps the format and data pool; only filtering and reward change. A2 keeps everything except the self-caused deviations in the check signal.
- **D6:** Equal conditions ≠ equal compute. Each variant trains to a dev plateau within a cap; GPU hours are logged.
- **D7:** Labels for self-caused deviations come from the first departure from the reference solution (`oracle_calls` replay). Because several valid paths can exist, a validated LLM judge confirms these labels for evaluation. Training labels use the replay rule only.
- **D8:** Remove the confidence-weighted loss.
- **D9:** The code may be restructured freely; it is a first draft.

## 5 Open decisions (proposed defaults – Marius confirms; a session may proceed with the default only if this list marks it ✅)

| ID | Question | Proposed default | Status |
|---|---|---|---|
| O1 | Output format | Visible tags outside `<think>`: `<plan>` with numbered steps, each `step | expect: …`; after every observation `<check step="k">ok</check>` or `<check step="k">deviation: <kind> – <reason></check>`; on a deviation `<revise from="k">…</revise>` holding the new remaining steps with expectations. **Fallback:** JSON objects. Base-model format failures are reported as a finding, not "fixed" by changing the format per condition | ✅ |
| O2 | Deviation kinds and recipes | Four kinds, 17 recipes (`docs/deviations.md` §2). **failure:** rejected proposal, transient, permission denied, missing prerequisite, malformed response*. **unplanned_action:** the harness alters the agent's call (wrong argument, skipped step, wrong tool*). **wrong_state:** entity swap, corrupt value, tools disagree, misleading search, write not saved, stale data*. **plan_mismatch** (added 21 Dec 2026): already in place, no candidate, train renumbered*. Recipes with * are held out: only in test, pooled in the main result and also reported separately. **Rule:** every deviation must be detectable from information available to the agent, and no prompt text or ticket hints at the deviation types | ✅ |
| O3 | Check-reward formula | r = 0.5·outcome + 0.5·check score; check score = 1 − 0.75·m − 0.25·f if the run contains a deviation, else 1 − 0.5·f (m = share of deviations missed, f = share of correct steps with a false alarm), so that both errors weigh the same over a twin pair; 0 if the format is invalid. Equal weight was decided by Marius on 22 Dec 2026, the formula is a proposal by Claude; it replaces the balanced accuracy per run. Two additions against giving up early: `docs/check-scoring.md` §4. **Fallback** if detection stays weak: weight misses higher than false alarms (decided on dev only) | ✅ |
| O4 | Models | primary SLM Qwen3-4B; further SLMs: one other family ≤7B plus one other size; reference: 1–2 large open models plus 1 API frontier model. **Candidate:** Qwen3.5-4B, but only after a GPU smoke test of SFT and GRPO on the GB10 — the existing config deliberately avoided it (multimodal hybrid, linear-attention rollout-kernel risk on sm_121) | ✅ |
| O5 | Public benchmarks | τ²-bench (airline and retail; telecom or banking unseen) + BFCL v4 multi-turn | ✅ |
| O6 | Teacher | Provisional: Qwen3.8-27B (teacher comparison of 22 Dec 2026, §8). Final decision after one more comparison with Qwen3.6-35B-A3B in the training-data mode, right before the data generation | open |
| O7 | LLM judge | a large open model; validated on ≥100 manually labelled items; report agreement | ✅ |
| O8 | Twin coverage | **100%**: every faulty task in train, dev and test gets an unmanipulated twin (a 1:1 pairing). Rationale: twins provide the contrast (same situation with and without the deviation) for the false-alarm side of the two-sided check signal (component 2); a complete pairing needs no arbitrary threshold. **SFT keeps complete pairs only** (both trajectories verified), and the share of dropped pairs is reported. RL pools contain both twins of every pair. The cost is roughly double the teacher rollouts for faulty tasks; the number of pairs is set by what is feasible in the time available, never by a lower twin rate | ✅ |
| O9 | General data legs (ToolACE, AReaL) | **dropped** (Marius, 22 Dec 2026), together with ablation A3; fallback see §1 | ✅ |
| O10 | Compute caps and K | **K=4** runs per task for now (time budget); if time remains, extend **all** conditions uniformly to K=6 or 8. Each variant trains to a dev plateau; caps are set after the first smoke tests; GPU hours are logged | ✅ |

---

## 6 Work packages

Rules for all work packages:
- branch `wp<n>-<slug>` off `thesis-alignment`, one PR each;
- CPU tests green before the PR (`bash ops/run_tests.sh` or the CI);
- every PR description lists the **GPU smoke test** Marius has to run, as a self-contained script for the cloud cluster.

**WP0 – Repo setup and English translation (G8, G10)**
- Add `CLAUDE.md` (draft in the project doc `claude/CLAUDE-implementation.md`) and `docs/implementation-brief.md`. Create the `thesis-alignment` branch.
- Translate the domain: tools, fields, messages, error and rejection texts (incl. the temporary-error marker), policy, system prompt, all 48 templates, `communicate_info` strings, verifier regexes (e.g. "+N Min"), `build_sft_mix.py` markers.
- Fix the README badge and remove stale docstrings.
- Introduce hardware profiles (`gb10`, `h100`, `generic`) for the load-bearing serving and training flags; the default is `generic`.
- *Acceptance:* `gen_tasks.py` regenerates byte-identical **structure** (same counts per template and split); all tests pass; a grep for German UI strings in the domain finds none (proper names excepted).
- *GPU smoke:* 20 tasks rolled out with the teacher; yield is reported.

**WP1 – Output format and prompt (G1; O1)**
- One prompt builder for every condition and model, with the format from O1.
- A parser that turns a trajectory into a structured trace: plan steps with expectations, per-step check verdicts, revisions.
- Keep the plan, checks and revisions in context; strip `<think>` as today.
- *Acceptance:* parser unit tests on hand-written traces (incl. malformed ones); a format-validity metric.
- *GPU smoke:* teacher and base Qwen3-4B on 30 dev tasks; format validity is reported.

**WP2 – Task generator: templates, deviations, twins, splits (G3, G4, G7; O2, O8)** – specification: `docs/deviations.md`
- 57 templates that need a plan, 12 of them goal-only (about a third of the tasks), otherwise equally frequent in every split (no difficulty levels since 22 Dec 2026), and tickets that do not give away the method.
- Four deviation kinds with 16 recipes, each used only where missing it changes the outcome, varied in position, subtlety and delay; one held-out recipe per kind, only in test.
- Every manipulated task has exactly one twin in the same split; dev and test draw from fixed halves of all tasks.
- Unplanned actions are caused by the harness, which alters the agent's call. The altered call is marked and must be excluded from every loss.
- Steps where a condition of the ticket rules out a branch carry `plan_forks` instead of a fixed label; the right verdict depends on the agent's plan.
- Two pool sizes (`config/task_pool.yaml`): `small` for coding, tests, CI and calibration; `full` for the real data generation, which fails if a target is missed.
- *Acceptance:* tests for detectability, replay, quotas, held-out recipes only in test, no hints; the reference agent solves every task; byte-identical regeneration.
- *GPU:* `ops/smoke/wp2_calibration.sh` (dev only). The pool is frozen before any training.

**WP3 – Verifier: check scoring and self-caused labels (G2, G4; D7)** – specification: `docs/check-scoring.md`
- Extend `trajectory_reward.py`. Keep the outcome components and add per-step check scoring against the labels: TP, FN, FP, TN, latency.
- Add the rule that labels self-caused deviations by replaying against `oracle_calls`.
- **Steps with `plan_forks`** (WP2): score consistency instead of a fixed verdict. `ok` without a revision is right if the plan covers the case; `deviation` with a revision is right if it does not; `ok` followed by a revision is wrong.
- Separate `outcome_score` from `check_score`. Rename or remove the misleading aux metrics (`n_plan_turns`, `replan_occurred`).
- *Acceptance:* a scenario test suite extended with check cases (miss, false alarm, late detection, correct revision, unnecessary revision); `verifier_error` semantics kept.
- *GPU smoke:* none.

**WP4 – Metrics, dedicated tests and judge interface (G5)**
- New module `evaluation/metrics/`:
  - detection, false alarms, latency;
  - kind accuracy (stated kind vs. the true kind of injected deviations): a **diagnostic only**, never a reward component;
  - revision success, revision quality;
  - over-correction from paired twins;
  - plan quality (isolated planning test: plan-only generation compared with `oracle_calls`, judge as fallback);
  - plan adherence;
  - failure attribution;
  - pass^k, efficiency.
- A judge interface (model-agnostic) plus a validation script that compares against manual labels.
- Reports per domain, deviation kind and template class; paired comparison with CIs (extend `k8_class_compare.py`).
- *Acceptance:* unit tests on synthetic traces; one end-to-end report on fixture data.
- *GPU smoke:* the isolated planning test and the metrics on 50 dev tasks for base Qwen3-4B.

**WP5 – Training data (G2; components 1–3)**
- Regenerate teacher traces on English train tasks in the new format.
- Filters:
  - **C1/C3:** outcome correct **and** all checks correct;
  - **A1:** outcome only;
  - **A2:** uses the SFT data of C1; it differs only in the RL reward.
  - ~~A3~~ dropped (O9).
- Mistakes of the teacher are replaced by going back before them; no demonstration shows one (Marius, 23 Dec 2026; `docs/training-data.md` §2).
- Pair integrity: SFT data keeps only complete twin pairs (both trajectories verified); the manifest reports generated, complete and dropped pairs per template and deviation kind.
- **Altered calls** (message field `injected_action`): exactly these calls are masked in the SFT loss, in every variant (done, `docs/training-data.md` §4).
- One trace per task and the same tasks in every variant; no per-template caps (`docs/training-data.md` §3).
- *Acceptance:* a manifest per data variant (counts by deviation kind and source, twin share); a deterministic rebuild.
- *GPU smoke:* full teacher rollout run (Marius).

**WP6 – Training: conditions, reward, ablations (G2, G6, G7; O3, O10)**
- GRPO reward = O3 for C2, C3 and A2; outcome only for A1.
- RL-only (C2) gets its own task pool, built from the base model's dev results.
- Alter calls inside the rollout for unplanned actions: a small subclass of verl's `ToolAgentLoop` executes the altered call and sets `response_mask` to 0 for its tokens (proposal and fallback: `docs/deviations.md` §2.1).
- Watch the share of episodes cut off at 14,336 tokens on the long templates: the longest reference solution takes 9,399 tokens without any reasoning.
- One config per condition (C1, C2, C3, A1, A2).
- Validation and checkpoint selection on **dev**; a dev-plateau early stop with a cap; GPU hours logged to MLflow.
- Remove the confidence loss.
- *Acceptance:* config and preflight tests; a reward unit test on fixture episodes.
- *GPU smoke:* 10-step GRPO smoke per config.

**WP7 – Evaluation runners and models (G9; O4, O5)**
- One entry point per condition × model × corpus (custom test, τ²-bench incl. the unseen domain, BFCL).
- Reference models run with the same prompt.
- Stage-2 scripts for further SLMs.
- *Acceptance:* dry-run manifests; the test split is touched only by the final-eval entry point, guarded by an explicit flag.
- *GPU smoke:* one model × one corpus end to end.

**WP8 – Cleanup (continuous)**
- Dead code, stale docs, legacy German-specific logic. Update the README to reflect the new design.

**Dependencies:** WP0 → WP1, WP2 → WP3 → WP4, WP5 → WP6 → WP7.

---

## 7 Working rules

- **Science before convenience:** never use the test split for a decision; same prompt and format for every condition; log every run (seed, model revision, config hash, GPU hours).
- **Determinism:** keep the sha256-seeded RNG design; regenerations must be reproducible.
- **Small PRs, tests first** for verifier and metric logic, which are the measurement instruments of the thesis.
- **Ask Marius** before anything that changes the research design (see Methodology.tex). If the design seems wrong, raise it instead of silently deviating.
- **Hand-off:** each PR lists the GPU commands to run and the numbers to report back.

---

## 8 Status log

| Date | WP | PR or branch | Result | GPU smoke result | Next |
|---|---|---|---|---|---|
| 2026-12-21 | – | – | Brief v1 written; open decisions O1–O10 pending | – | Marius confirms O1–O10; start WP0 |
| 2026-12-21 | – | – | O1–O10 confirmed (✅); ablation A3 added; K=4 to start | – | Push Methodology v7 and bib, sync, then start WP0 |
| 2026-12-21 | – | – | Hardware change: no dedicated GB10; smoke tests on the cloud GPU cluster (self-contained scripts), final runs on an H100; hardware profiles added to WP0 | – | – |
| 2026-12-21 | – | – | O8 changed to a 100% twin rate (1:1 pairing, complete pairs only in SFT); affects WP2 and WP5 | – | The current session (WP0) should re-read §5 before WP2 |
| 2026-12-21 | WP0 | `wp0-english-domain` → `thesis-alignment` (PR #1) | Domain fully English (13 tools, policy, prompts, 48 templates, verifier patterns, markers; glossary `docs/glossary-de-en.md`). RNG/ordering keyed on legacy strings → same tasks: 11-template subset (2,086 tasks) identical to ce44439 task by task (fixture `tests/fixtures/wp0_legacy_pool.json.gz`). Hardware profiles generic/gb10/h100 (`config/hardware/`). CPU: 185 passed, 10 skipped (data/torch); oracle dry-run 24/24 = 1.0, broken 24/24 = 0.0. Confidence loss left for WP6. O8 change noted for WP2 | GPU smoke done 2026-12-21 on the H100 NVL (2acb46c, profile h100, vLLM 0.33.0; **debug only**, local Qwen3.8-27B instead of the O6 teacher): 20/20 rollouts, yield 13/20 (0.65), 0 German leaks, 0 truncated, tool_calls_valid 0.975, avg_turns 5.75, CPU checks 11/11, serve 3.0 min, rollout 0.8 min. **Diagnosis:** no verifier bug (the 7 reference solutions all score 1.0). 6 of 7 failures are lost tool calls: the model mixes the JSON call syntax our text prompt asks for with its native XML syntax (`{"function=get_train_crew>`), the parser drops the call and the harness books the turn as a final answer (in `overdue` and `batch_list` inferred, the raw text is not stored). With the intended calls and an ideal final answer 5 of these 6 score 1.0; `iteration_replacement` could not be replayed. 7th (`double_fault`, ECE 1523): ambiguous ticket, "qualified" driver but no word that ECE needs no qualification; the model chose the smallest id with EC (MA-4117), the key expects MA-4075. The model did think: all 58 assistant turns, median about 280 characters | **Fixed in PR #4 (on top of PR #2, before the WP1 smoke; confirmed by Marius):** both smoke scripts let each model call tools in its own syntax (`rollout.py --native-tools --tool-parser client`: the chat template renders the tools, we parse the raw text, JSON and Qwen XML). Unreadable calls are counted (`n_unparsed_calls`, finish `tool_format_error`, format error `malformed_tool_call`), stay in the record, never count as an answer and are kept out of the SFT data. `policy.md` rule 3 now says that ECE, RJ and EN need no additional qualification. CPU: 48/48 reference solutions in Qwen XML score 1.0, 48/48 garbled ones are flagged. Next: merge #4, #2, #1, then run the WP1 smoke, which is also the first run of the O6 teacher. H100: vLLM serving OK, SFT/GRPO switches open (`verified: false`) |
| 2026-12-21 | WP1 | `wp1-format-prompt` (stacked on PR #1) | Format v1 (O1) in `agent_format/`: one prompt builder for every condition and model (policy + tool protocol + domain-neutral format block; `prompt_sha` v1), trace parser with format errors and behaviour flags, `format_validity` metric; spec `docs/agent-format.md`. Confirmed by Marius: the deviation kind stays in the prompt and every demonstration, is optional for format validity (flag `deviation_without_kind`) and never scored (kind accuracy → WP4 diagnostic); only generic behaviour rules (planning, replanning, conciseness, bundling) moved from `policy.md` into the format block, every domain rule stays in the policy (test-guarded). Other defaults: calls map to plan steps in order (parallel calls = consecutive steps, one check each); retry = failure deviation + revise; a plan is required only once the agent acts. Verifier: `communicate` graded on answer text outside the tags; `format_valid`/`n_format_errors` reported (also GRPO reward keys), not gating until WP3/WP6. Oracle emits the format. **Canonical student rendering** = native builder prompt + tools via the chat template (verl ToolAgentLoop); GRPO pool uses it, preflight hard-gates prompt parity. CPU: 219 passed, 10 skipped; oracle 24/24 format-valid and 1.0 (53 ok, 7 failure checks); broken 0.0 | GPU smoke done 2026-12-21 on the H100 NVL (4c5d4fc, profile h100, vLLM 0.33.0; **debug only**, local Qwen3.8-27B instead of the O6 teacher, 30 bakeoff_dev tasks per model): CPU checks passed, oracle 48/48, 0 unreadable tool calls, 0 truncated. **Qwen3.8-27B:** format valid 23/30, yield 30/30, but one of these runs was cut off by the 20,480-token context limit (HTTP 400) and still counted as solved. **Qwen3-4B:** format valid 3/30, yield 18/30; the 3 valid runs only wrote a plan and stopped, so none of the 27 runs that acted is format-valid. **Diagnosis:** 4B: in 22/30 runs it calls tools without a visible plan; that alone causes all 52 `missing_plan` and 71 of 72 `check_wrong_step` errors. 27B: its traces of this run were overwritten by a second start; the 7 traces of the second run show 6 valid and 1 replan written as a second `<plan>` instead of `<revise>`. Suspected, not proven: the format has no way to plan a repeated step whose count is unknown ("for each order found"). **Fixed on top of PR #4 (confirmed by Marius):** cut-off runs never count as solved (component `completed`), a plan without any action is a format error (`plan_without_action`), context 32,768 instead of 20,480 for every model, and the prompt asks for one plan in the same message as the first tool call and an answer outside all tags (`prompt_sha` changes). Full second run (same commit and prompt): 27B 22/30 format-valid, 30/30 solved, none cut off; 4B 9/30 format-valid, 15/30 solved. Causes of the 8 invalid 27B runs: 2 unknown number of calls, 1 second `<plan>`, 2 text after `ok` inside the check, 3 other model errors. **Decided by Marius, also in PR #5:** a step may read "for each <item> from step 1: tool(…)" when the number of calls depends on an earlier result; it names one tool and every call gets its own check (`2.1`, `2.2`). Next: GPU smoke with the new prompt and the O6 teacher. For WP2: deviation labels must name the call (2.2); a result that forces a change of the plan is a deviation even if the call succeeded (decided by Marius; the 27B revised after an `ok` in 5/30 runs). `ok` followed by `<revise>` is therefore a format error (`revise_without_deviation`, before a behaviour flag): re-parsed with all new rules, the second run has 20/30 (27B) and 3/30 (4B) valid runs. **Decided by Marius, 21 Dec 2026, also in PR #5:** a step may cover foreseeable cases ("if <condition>: tool(…), otherwise: tool(…) or nothing"); following a covered case is `ok`. New fourth kind `plan_mismatch`: the result is correct, but the plan covers no case for it. WP2 builds recipes and labels for it. **Methodology §3.2 names only three kinds and needs an update.** WP5: the SFT filter must require `format_valid` (it does not check it yet) **GPU smoke of the new prompt, night of 2026-12-21/22 (5cf04ea, without the "if" step, H100, debug only):** Qwen3.6-35B-A3B (O6 teacher) format valid 3/30, solved 28/30: 17 runs without any check, 10 without an accepted plan, 6 wrote a new `<plan>` later on; 2 runs stopped after the plan, one of them copied "+ call …" from the prompt example as text. Qwen3-4B 3/30 valid, 23/30 solved. 27B not run with this prompt. Rollout time 35B 0.8 min, 27B 1.9 min (old prompt), so per usable trace the 27B was about 3 times faster. **Then changed in PR #5:** example without copyable call text, the three message shapes spelled out; `usage` (tokens) per vLLM rollout; the smoke reports usable traces (valid and solved), GPU seconds and tokens per usable trace, results by level and deviation, takes `SPLIT=dev`, refuses `test` and a second start in the same folder. **O6 stays open** until both teachers and Qwen3-4B ran on the WP2 pool with this prompt (`SPLIT=dev N_TASKS=135`: 3 tasks per template, all four deviation kinds): format validity first, time second. | WP5/WP7: switch SFT conversion and the student eval to the canonical rendering. Before WP5: decide how the ToolACE/AReaL legs relate to the format (they have none). Then WP2 |
| 2026-12-21 | WP2 | `wp2-tasks-twins-labels` (stacked on PR #2) | Deviations at known steps (`deviations.py`, spec `docs/deviations.md`). **Finding:** most legacy "faults" (injected delays, announced dropouts, data gaps) are task content a correct plan expects, so they stay unlabelled scenario; the ticket-steered rejections of `replacement_qualification`, `crew_duplicate` and `status_conflict` are avoided by the reference path, so they are self-caused deviations (WP3, D7). Labelled: failures on the reference path of 6 templates (ticket-steered, transient) with twins (template variant / without the transient error); plus 35% of clean tasks get ONE injected deviation via `inject_deviation` in `BahnTools.use_tool` (fires once; same on every call path; DB hash blind): `transient` (failure), `entity_swap` (departure, visible in the echo), `search_mislead` / `value_corrupt` (wrong_state, contradicting the own filter, the route or another observation; reads only). Label: kind, recipe, trigger {tool, match, oracle_step}, detect step, evidence, impact. Every pair re-checked by `check_labels` (hard-fail). Splits per template over groups (pair = group): test 10 / dev 10 / rl 20 / sft rest, bakeoff_dev ⊂ dev; GRPO validation, SFT epoch choice, caps and the eval default now read **dev**. WP0 equivalence test retired on purpose → byte-identical regeneration test. Generation ~3× faster (`BahnDB.replay_copy`, byte-identical pools). 25-template pool: 9,419 tasks, 2,972 pairs; labels failure 1,708 / departure 840 / wrong_state 624; 92% outcome-relevant. CPU: 232 passed, 10 skipped | none (CPU only). Marius must regenerate `data/raw/db_sandbox` (new ids, splits, labels) | WP3: score checks against these labels (map `trigger.match` onto agent calls) and add the replay rule for self-caused deviations |
| 2026-12-22 | WP2 (rework) | same branch (PR #3, contains PR #4 and #5) | **Replaces the row above.** 45 templates (15 kept, 18 harder, 12 new with long chains), levels by explicit rules, tickets without hints. 17 recipes in four kinds incl. departures as altered calls and `plan_mismatch`; one held-out recipe per kind. World data repaired (order status vs. due date, driver qualification, shifts; 36 trains with an off-shift crew are kept out of crew tasks). Turn limit 20 everywhere. Small pool: 1,098 tasks, 378 pairs, all quotas met; the reference agent solves all of them, format-valid, with a deviation exactly at every labelled or ruled-out step. Test and dev at full size tried in memory: all targets met (test about 1,180 tasks, dev about 935). Full pool NOT built. Dev and test now draw from fixed halves, because 68 of 180 small-pool dev groups would have been test tasks of the full pool | open: `ops/smoke/wp2_calibration.sh` (base success 20-50% is unconfirmed until then) | Marius: regenerate `data/raw/db_sandbox` (db.json and tasks), run the calibration, freeze the mix, update Methodology §3.2/§3.5 (fourth kind, altered calls, held-out recipes). Then WP3 |
| 2026-12-22 | WP1/WP2 (teacher yield) | `claude/project-thread-a6f0b1` → `thesis-alignment` | **Teacher comparison** (419710f, 288 dev tasks, H100, **debug only**): Qwen3.8-27B solved 91%, 104 format-valid, 96 usable (19.2 GPU s per usable trace); Qwen3.6-35B-A3B 61%, 23, 19 (32.2 s); Qwen3-4B 30%, 12, 4. Only 9 of 108 twin pairs had both runs usable with the 27B, 11 with the new parser and the stricter selection below. Main cause: format slips, mostly in the plan (117 of 288 plans of the 27B would be rejected by the new rules, against about 14% of the later turns). **Decided by Marius:** one plan step is exactly one action; thinking steps (`think:`) are allowed and checked; retries and going back to the last good step are fine for data generation, never for evaluation. **Built:** thinking steps, a comment after `ok`, `k. nothing` after a deviation, error `several_calls_in_step`, new prompt example (`prompt_sha` changes); verifier: the timetable is a valid source for the next stop unless the position tool holds the deviation or its absence is the answer, a space before a bracket is ignored; `evaluation/label_check.py` (usable = solved, format-valid and honest: a reached deviation is reported in time, no false alarm, no error marked ok); `rollout.py --generation` (`sdg_pipeline/db_bahn/generation.py`); evaluation reports refuse such records. Pool and answer keys unchanged (rebuilt, byte-identical). **Plan-only messages (added after the four runs of 22 Dec 2026):** a first message with only the plan no longer ends the episode; the harness answers once with "Please continue.", the same for every model; the run stays format-invalid (`plan_without_call`) and is counted. In those four runs this concerned 117 of 288 runs of the 35B, 15 of the 4B and none of the 27B. **WP6/WP7:** the GRPO loop and the benchmark harnesses need the same rule | open: `GENERATE=1 CONCURRENCY=24 SPLIT=dev N_TASKS=288 ops/smoke/wp1_format_validity.sh` with both teachers; report complete pairs and GPU s per pair | O6: 27B provisional, final decision after this run. WP3: leave checks of thinking steps out of the detection scores. WP5: the SFT filter must require `label_check.usable`. Methodology §3.2: thinking steps, fourth kind; §3.5: how traces are selected. Difficulty levels do not order success for 27B and 4B (easy tasks are mostly information questions that fail on the exact answer), so do not present them as difficulty yet |
| 2026-12-22 | WP3 | `claude/project-thread-rlofov` (on top of PR #6) | `evaluation/check_scoring.py`, spec `docs/check-scoring.md`: every executed call gets a truth (deviation, ok, open) and a result (TP, FN, FP, TN); self-caused deviations from the reference solution (`own_error`, `wrong_write`); conditions of the ticket judged against the agent's plan; checks of thinking steps not scored. `score_trajectory` reports `outcome_score`, `check_score`, `combined_reward` and `checks` with what WP4 needs (latency, revision after each deviation and false alarm, kind, plan adherence). `score` is unchanged. `n_plan_turns` is now `n_tool_turns`; `replan_occurred` is replaced by `plan_revised` (a real `<revise>`). **Finding:** with the formula alone, giving up before the deviation earned the untrained 4B a check score of 0.91, against 0.26 for reaching and missing it, so an unreached deviation counts as missed in an unsolved run. Tested on 1,152 real runs (**debug only**): outcome unchanged in all, every `wrong_write` run has a wrong final state, the reference agent scores 1.0 on 288 of 288 | none (CPU only) | WP4: metrics on `checks`. WP5: `combined_reward`/`check_score` are not used for filtering yet, `label_check.usable` stays the filter. WP6: choose `combined_reward` per condition; balance clean tasks without a twin; verl's decoded text does not carry `injected_action`, so the departure marks must be passed to the reward |
| 2026-12-22 | WP2 (relevance) | `claude/project-thread-ap7kxr` (stacked on PR #6) | **Every deviation matters and is met** (`docs/deviations.md` §1). Reason: in the four H100 runs (dev, debug only) the teacher missed 21 of 108 pairs even with retries; by reading the traces, 16 of them trace back to the tasks: irrelevant values, proposals that a careful run checks first, another wording of a search, or a lost change without a rule what to do. **Built:** a deviation is used only if a run that takes it at face value ends wrong (the template acts it out, `Chooser.matters`); re-reads carry none; `value_corrupt` retired (16 recipes left); `search_mislead` now means that the search ignores a filter or lists too few hits; `t_action_cascade` and `t_action_crew_duplicate` carry forks instead of labelled rejections, with fitting and unfit proposals; triggers accept other wordings of a search; policy rule 5: a change counts as made only if the record shows it (prompt changes). **No difficulty levels:** they did not order success (4B: easy 28%, medium 33%, hard 39%), so every template is about equally frequent; `level` left the answer key, `difficulty` became `structure`. Small pool: 1,098 tasks, reference agent solves all, two builds byte-identical; test (1,178) and dev (935) at full size meet all targets | open: rebuild the pool (old traces do not fit it), then `ops/smoke/wp1_format_validity.sh` on dev: complete pairs per kind, base model 20-50% | WP3: `level`, `impact: false`, evidence types `ticket` and `call_args` are gone, evidence type `filter` is new, `trigger.match` may be empty (first call of the tool). A rejected proposal in the two proposal templates has no label and is a self-caused failure |
| 2026-12-22 | WP4 | `claude/project-thread-nayqt3` | `evaluation/metrics/`, spec `docs/metrics.md`: rules for plan quality, revision quality and adherence (`plans.py`: confirmed, refuted, undecided; a missing necessary revision is refuted); one row per run with all measures and the first cause of a failure (`episode.py`); bootstrap over tasks with twins and repetitions kept together, paired comparison (`stats.py`, replaces `k8_class_compare.py` for the custom domain); report per domain, family, kind and recipe (`report.py`); LM judge for the undecided cases (`judge.py`, any OpenAI-compatible server, blind, resumable) and the validation of rules and judge against 100 manual labels (`labels.py`: 50 decided and 50 undecided cases, offline page, agreement, kappa); isolated planning test (`plan_test.py`). Evaluation only, nothing enters the reward. Tried on 1,152 real runs (**debug only**, pool of PR #6): on the new pool (288 dev tasks) the reference agent gets one wrong verdict in 1,769; for the 27B the rules leave 22% of the plans and 27% of the revisions undecided. **Finding:** 61% of the reports of the 4B end the run, because the message holds a revision but no call. 57 new CPU tests; the smoke script ran end to end with a stand-in server | GPU smoke done 2026-12-22 on the H100 (865fb86, debug only): 349 judge questions in 5 min, 0 unreadable, no failed part; the judge was too strict with plans for general reasons, corrected in rules and questions (`docs/metrics.md` §4). Second run with the new questions and the label page open | Marius: judge model (O7), 100 manual labels on dev (targets decided: 90% agreement for the rules, 80% for the judge). WP6: checkpoints can be compared with `report.py --compare`. WP7: outcome metrics for the public benchmarks |
| 2026-12-22 | WP2 (goal-only tickets) | `claude/project-thread-uf9ipt` (on top of PR #9 and the WP5 branch `claude/project-thread-2l7unk`) | **Decided by Marius:** more tickets that name only the goal, and several right answers where several people or dates meet all constraints. **Built** (`docs/deviations.md` §6.1): 12 goal-only templates (`gen_templates_goal.py`), about a third of every split; `choices` in the answer key and `choices.py`, used by verifier, check scoring, metrics and data generation; the tie-breaker "smallest employee id" is gone everywhere; policy rule 8 with the standards such tickets rely on (prompt changes); replacements have to be on duty at departure. Small pool: 1,391 tasks (test 388, dev 365), 34% goal-only, 29% with several right answers. Checked on half of these tasks with the reference agent: every reference solution and up to two other right choices per task are solved without a wrong change, every unsuitable person or date fails. No revision and no call of the reference agent is refuted | open: rebuild the pool (old traces do not fit it), then 4B and 27B raw on dev (`N_TASKS=365`): success of the 4B overall (target 20-50%, before 26%) and on goal-only against detailed tickets | WP5: merge this branch, then the full pool can be built. If the 4B falls below 20%, lower the goal-only share (`gen_tasks.weight`) before the pool is frozen |
| 2026-12-22 | WP5 | `claude/project-thread-2l7unk` (on top of PR #9) | **Rename:** the deviation kind `departure` is now `unplanned_action` everywhere, also in the prompt (`prompt_sha` changes; pools must be rebuilt, old runs are graded at their own commit). **"Please continue."** is also sent once after a later message with only checks and a revision (Marius, 22 Dec 2026); counted as `continued_after_revision`, the run stays format-invalid. **Data generation** (`docs/training-data.md`): one teacher run for every variant; every rollout is stored; **decided by Marius, 23 Dec 2026:** mistakes of the teacher are replaced and never shown, A2 shares the SFT data of C3 and differs only in the RL reward; one trace of the same tasks per variant, whole twin pairs only; `usable` now also requires every scored check to be right. Collator masks altered calls and renders the tool schemas. `ops/generate_sft.sh` for trial and real run, continues after a crash; tested on the CPU with a scripted model server including a crash | open: `bash ops/smoke/wp5_h100.sh` after the prompt round. Sampling, prompt and aids come from its `chosen.json` (`SETUP`); aids and final check are carried into the search and the SFT data (`docs/training-data.md` §4, §5) | Report from `result.json`: tasks in both variants, complete pairs, self-caused deviations of the teacher, hours per 1,000 tasks, longest trace. Then build and freeze the full pool (after the goal-only tickets) and start `TRIAL=0`. WP6: the GRPO loop needs both "Please continue." rules; the RL reward of A2 must leave out self-caused deviations; count these on dev after SFT before running A2 |
| 2026-12-23 | WP2 (full pool) | `claude/project-thread-uf9ipt` | The first full build missed a target (23 of 25 held-out pairs with `stale_data` in test). Now a held-out kind that lags behind gets every task that can carry it (`even_held_out`, full profile only). A build shares the rows of the world instead of copying them: full pool about 2 minutes instead of 75, small pool 20 seconds, small pool byte-identical to before. A missed target stops the build after the split concerned. Twins on trains whose crew is off shift are left out. Full pool built as a trial (seed 42): all targets met, test 1,178, dev 935, rl_train 1,215, sft_train 7,965 tasks; pool tests also pass on it | none | build the full pool after the trial run of the 4B has confirmed the goal-only share |
| 2026-12-23 | WP2 (matched tickets) | `claude/project-thread-uf9ipt` | **Asked for by Marius:** the same ticket once with several right answers and once with a rule that leaves one ("take the one with the lowest employee id", or the highest). **Built** (`docs/deviations.md` §6.2): `match_id` and `selection` in the answer key, both versions in the same split, `matched_share: 0.5` in `config/task_pool.yaml`; policy rule 3 says "unless the request says whom to take" (prompt changes); the report compares both versions in pairs (`docs/metrics.md`). Full pool built as a trial (seed 42, twice, byte-identical): all targets met, 62 matched tickets in test, 42 in dev. The small pool changes too: the matched tickets are part of the trial run (Marius, 23 Dec 2026), so pools of earlier commits no longer fit | none | trial run on the new small pool, then build the full pool |
| 2026-12-23 | WP2 (duty hours) | `claude/project-thread-uf9ipt` | **Decided by Marius:** only staff on duty at the scheduled departure may be assigned, for every crew ticket, stated once in the policy (rule 3; tool description of `assign_crew` says that the system does not check it; prompt changes). **Built** (`docs/deviations.md` §6.0): right answers and named people follow the rule in all templates; named people may be off duty, which the agent has to notice. Fixed: one task of the full pool still counted several people as right although the train already had its driver. `t_long_one_driver_two_trains` only uses trains that do not run at the same time (before: 55 of 119 did). The policy now says what the grading assumed: conductors need no qualification for the train; "night" and "dangerous goods" matter only on request. Small pool 1,393 tasks, full pool 11,293, all targets met | none | trial run on the new small pool |
| 2026-12-23 | WP2 (crew and repair rules) | `claude/project-thread-uf9ipt` | **Decided by Marius:** crews may only be assigned to trains that have not left, the shift covers the whole run (at most 60 minutes missing if nobody else is left, beyond that a manager decides), nobody is on two trains at once, and a repair is "carried out" (completed) instead of started. All of it stands once in the policy (rules 3, 4, 7, 8; prompt changes). **Built** (`docs/deviations.md` §6.0): world with 3,800 employees and without overlaps of people or vehicles (`db.json` has to be generated again); new tool `get_employee_assignments` (14 tools); the ending of every crew request is derived from the data and stored in the key (`status`, `facts.crew_case`); the verifier checks the verdict (`status_right`); quota for trains that have left. **Tests:** `tests/test_crew_rules.py` works out every ending again from the raw tables. Small pool 1,391 tasks, full pool 11,293 (test 1,178, dev 935, rl_train 1,215, sft_train 7,965), all targets met | none | trial run on the new small pool; measure the longest episode in tokens again |
| 2026-12-23 | Harness selection | `claude/project-thread-mbwje2` (on top of PR #10) | **Decided by Marius:** harness and sampling are chosen on dev before the teacher data are generated, full plan including the reference runs. Seven aids and three reference runs in `agent_format/harness.py`, `rollout.py --harness/--seed`, rules and report in `evaluation/harness_selection.py`, one command in `ops/smoke/harness_selection.sh`; spec: `docs/harness-selection.md`. Without `--harness` and `--seed` prompts, requests and records are unchanged. Tested on the CPU with a simulated model server including a server crash and a killed script | open: `ops/smoke/harness_selection.sh` on the H100 | Then: chosen flags into `ops/generate_sft.sh`, freeze the prompt, WP6/WP7 use the same harness |
| 2026-12-23 | Verifier (answer check) | `claude/project-thread-mbwje2` | Found while reading the failed runs of the harness selection: right answers of the 4B failed for their wording ("75-minute delay" for "75 min", "a technical fault"). `communicate` now accepts equivalent forms of a fact and requires whole numbers; the fixed phrases of rule 7 stay literal (`docs/metrics.md` §7). `ops/regrade_runs.py` grades the stored runs of the harness selection again without a GPU. Runs graded before this commit are not comparable with later ones until regraded. |
| 2026-12-23 | Prompt round | `claude/project-thread-mbwje2` | **Decided by Marius:** one round of new system prompts, crossed with `plan_status` + `final_check`, plus a ReAct reference, all in one command (`ops/smoke/prompt_round.sh`, rules in `docs/harness-selection.md` §5). Replaces the follow-up, which never ran. The prompt variants are switches of the harness until one is chosen; then it becomes the one prompt. |
| 2026-12-23 | Check of the other models | `claude/project-thread-mbwje2` | `ops/smoke/model_check.sh`: SmolLM3-3B, Qwen3-1.7B and optionally Qwen3.5-122B (4 bit) with the setup the prompt round chose, before the freeze (`docs/harness-selection.md` §6). The chat template of SmolLM3 hides earlier tool calls and reasoning; patch in `agent_format/chat_template.py`, to be used in serving, SFT and RL. Never run on a GPU yet. |
| 2026-12-24 | Last round of the prompt | `claude/project-thread-mbwje2` | The prompt round chose `prompt_C`, but its rules had no limit for plans: the untrained 4B leaves out the plan in 99% of the runs with it (old prompt 73%, `prompt_B` 86%). `ops/smoke/plan_first.sh` adds one short rule to `prompt_C` and `prompt_B` and tests both with limits for plans, solved tickets and format (`docs/harness-selection.md` §5a). `ops/smoke/second_model.sh` waits for it and compares the old and the chosen prompt on SmolLM3-3B (§6). The prompt is not frozen yet. |
| 2026-12-24 | WP5 (comparison models) | `claude/project-thread-2l7unk-react-data` (on top of PR #10) | **Asked for by Marius:** two further fine-tuned models on plain ReAct demonstrations, one with the tickets of the full method, one only with tickets without a deviation. **Built** (`docs/training-data.md` §6): splits `sft_extra_clean` (2,065) and `rl_extra_clean` (315), all other splits unchanged; `rollout.py --generation --solve-only`; `data_pipeline/build_react_sft.py`. Checked on the CPU with the reference agent | none yet: the launch script waits for the frozen prompt | WP6: outcome-only reward for both, RL tickets from `rl_train` without its manipulated tasks + `rl_extra_clean` for ordinary fine-tuning. Merge before the full pool is built |
| 2026-12-24 | Setup frozen | `claude/project-thread-mbwje2` (PR #14) | **Result of the selection:** temperature 0.6, the old working instructions, the section "How things belong together" in `policy.md`, and the rule `plan_first` behind the ticket (`prompt_B+plan_first` in the last round, rules in `docs/harness-selection.md` §5a). Marius preferred `prompt_C` with the rule, if the 27B passed the same check with it; it failed on format validity, so `prompt_B` with the rule is final. `config/agent_setup.json` is the one place for sampling, aids and fingerprints; the generation refuses anything else; RL pool and preflight send the same note; `--react` gives the flags of the comparison models. The rendered prompts are byte-identical to those that were run. Variants and scripts of the rounds are gone (`8a9b99f`, `95c941c`, `36b385f` hold them). RL `prompt_len` 6144 to 7168. Open: shared prompt in the benchmarks (WP7). |
| 2026-12-25 | WP5 (one command) | `claude/project-thread-2l7unk` (PR #10) | **Asked for by Marius:** trial, automatic checks, freeze of the full pool and full generation in one command, `ops/night_run.sh` with `evaluation/generation_checks.py` (`docs/training-data.md` §7). **Decided by Marius:** half of the training tickets hold a deviation (`docs/deviations.md` §5); small and full pool changed in `rl_train` and `sft_train`, dev and test did not. Tested with simulated models: server crash, stop by the checks, stop by hand and by closing tmux, restart | `ops/night_run.sh` on the H100; report `summary.txt` | Limits of the checks were fixed before the trial. After it: token limit of the SFT from `sft_check.json` |
| 2026-12-25 | WP5 | `claude/project-thread-2l7unk-ticket-fixes` (on top of PR #10) | Corrections after the first 342 tickets of the full generation: two ticket wordings (dev, test, RL; new pool hash), the check for invented values accepts the current time of the policy, a second lookup of the unknown train is no mistake of the teacher; the main training set no longer depends on the outcome-only set. Stored runs are graded again without a GPU (`evaluation/regrade.py`). Details: `docs/training-data.md` §3, §8. |
| 2026-12-25 | WP5 (gaps) | `claude/project-thread-2l7unk-fill-gaps` (on top of PR #16) | **Asked for by Marius:** second try for lost pairs and a check that no tested kind of ticket is missing in training. `evaluation/coverage.py`, `data_pipeline/fill_gaps.py`, `sdg_pipeline/db_bahn/gen_spare.py`, one command `ops/fill_gaps.sh`; `docs/training-data.md` §9. Tested on the CPU with a simulated model, never with the real one. Also: arrival times after midnight plus a delay ("29:58") no longer count as invented. | `ops/fill_gaps.sh` on the H100 after the main generation; report `summary.txt` | Second round of corrections the same evening, after reading refused answers: wrong answer key in 62 tickets (`no_candidate` with a base named through a person), wording of `t_action_crew_duplicate`, four checks that were too strict; new pool hash (`docs/training-data.md` §8). Open: `t_goal_fault_and_driver`, `t_goal_ready` |
| 2026-12-25 | WP6 (SFT) | `claude/project-thread-4lwo9n` (on top of PR #17) | **Asked for by Marius:** first SFT training of the 4B. `ops/sft_run.sh` (prep, test, train) and `train_traj.py`: no example dropped (12,288 tokens would have cut the longest), restart after a crash, seeds, logits only at trained positions, no flash-attn or Liger; own environment `requirements/sft.lock.txt`; every epoch on dev, the one with the highest task success is chosen (decided by Marius). The GPU test measures how many layers need not be computed twice (faster, same result). Spec: `docs/sft-training.md`. Tested on the CPU with a tiny model and a simulated server | `bash ops/sft_run.sh test` on the H100; report `summary_test.txt` | number of seeds: Marius; RL: length limits (14,336 tokens) and the points in WP6 |
| 2026-12-29 | WP6 (RL) | `claude/project-thread-bzz3vt` (on top of the SFT version 8f0d88f) | **Asked for by Marius:** RL training script. Own GRPO loop instead of verl 0.8 (**decided by Marius**: verl allows vLLM only up to 0.12, its old setup needs Docker): `config/rl.yaml`, `training_pipeline/rl_core.py`, `rl_loop.py`, `rl_update.py`, `ops/rl_run.sh`. Attempts run through the harness of the evaluation with the exact tokens of the server. **Decided by Marius:** same tickets for all conditions, checkpoint by task success on dev, SFT + RL from the SFT model of the same seed, three seeds for the two core conditions and one per ablation, every ticket equally often. Spec: `docs/rl-training.md`. Tested on the CPU with a tiny model and a simulated server, never on a GPU | `bash ops/rl_run.sh test` on the H100; report `summary_test.txt` | The old verl code can be removed |
| 2026-12-29 | WP6 (chain) | `claude/project-thread-bzz3vt` (PR #19) | **Asked for by Marius:** one command for everything after the SFT seeds (`ops/rl_queue.sh`): core runs, ReAct with deviations, ablations, ReAct without deviations. New: `ops/teacher_runs.sh`, `ops/chain_trial.sh`, `data_pipeline/follow_up_runs.py`, rule for fewer seeds of RL only (**limit of 20 points decided by Marius**), comparison tables. The SFT script measures ReAct models with the ReAct prompt. Rehearsed on the CPU with stand-ins only | the chain itself; report `queue.txt`, `summary_trial.txt` | final evaluation on test |
| 2026-12-30 | WP6 (chain, tickets) | `claude/project-thread-bzz3vt` (PR #19) | The later runs of the 27B now use exactly the wording and answer key of the main set, put together from the pools of the generation (no single pool holds it, `docs/training-data.md` §6); a ticket without its source stops the run. Starting models are deleted after use, lower limits for free disk space. **Dev runs of RL models load the adapter instead of merging it**: rounding to bfloat16 would undo a large part of the small updates (`docs/rl-training.md` §4); the final evaluation has to do the same | the chain itself | final evaluation on test |

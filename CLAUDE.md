# CLAUDE.md – master-thesis-implementation

## What this repo is
The experimental code of Marius's MSc thesis *"Post-Training Small Language Models for Planning and Self-Reflection in Agentic Tasks"*. It trains small LMs (≤7B, primary Qwen3-4B) to:
- write an explicit plan whose steps state their expected observations;
- check every step against that plan;
- revise the plan only when a deviation occurred.

It compares SFT, RL and SFT→RL plus two ablations under equal conditions, in a custom tool-use domain (railway operations, built on τ²-bench) and on public benchmarks.

**Before any work, read `docs/implementation-brief.md`.** It defines the conditions, the open decisions, the work packages and the status log. The scientific design is the thesis chapter `Methodology.tex` (repo `Marius2311/master-thesis`). If code and design disagree, the design wins: raise the conflict, don't silently deviate.

## Layout
- `sdg_pipeline/db_bahn/`: world seeding, task templates (`gen_templates*.py`, acted out through `gen_case.py`), deviations and twins (`deviations.py`, `action_injection.py`), pool building and splits (`gen_tasks.py`, sizes in `config/task_pool.yaml`: `--profile small` while coding, `full` only for the real data generation), teacher rollout harness. Spec: `docs/deviations.md`. `gen_templates_new.py`, `gen_new_test.py`: the test-only group of new templates, spec `docs/new-templates.md`.
- `sdg_pipeline/db_bahn/tau2_domain/`: the τ² domain (tools, injections, assertions, policy).
- `agent_format/`: the output format of the target behaviour (O1): spec, the one system-prompt builder for every condition and model, the trace parser. Spec: `docs/agent-format.md`. `harness.py`: optional aids around the loop and their selection, spec `docs/harness-selection.md`.
- `evaluation/`: the check on dev that the task pool is neither too easy nor too hard (`calibration.py`), the deterministic verifier (`trajectory_reward.py`), the step-by-step scoring of the checks (`check_scoring.py`, spec: `docs/check-scoring.md`), the metrics, the LM judge and the report (`metrics/`, spec: `docs/metrics.md`), the GRPO reward seam, eval reports, benchmark harnesses (`benchmarks/bfcl`, `benchmarks/tau2`).
- `data_pipeline/`: training data; `build_sft_variants.py` selects the SFT data of every variant from one teacher run (spec: `docs/training-data.md`).
- `training_pipeline/`: SFT (LoRA, multi-turn collator) and RL (own GRPO loop, spec: `docs/rl-training.md`; the `grpo_*` files are the unused older verl version).
- `ops/`: the scripts that launch generation, training and evaluation; they are the source of truth for how runs were started.
- `config/`: pipeline and GRPO configs. `tests/`: pytest suite, CPU only. `docker/`: images (originally built for the GB10) plus a CPU override.
- `data/`: gitignored, except the committed frozen GTFS snapshot. It lives on Marius's GPU machines (cloud cluster, H100); scripts take data paths as arguments.

## Hard rules
1. **Never use the test split for any decision.** Data caps, hyperparameters, checkpoints and GRPO validation use **dev**. Test runs only through the final-eval entry point.
2. **Same prompt, output format, harness, tools and decoding for every condition and model**, including the base model and the larger reference models.
3. **Determinism:** all randomness goes through the sha256-seeded `rng(...)` helpers; regenerations must be byte-reproducible.
4. **The verifier and the metrics are measurement instruments:** add tests first, and never weaken a check to raise a number.
5. **English only** in the custom domain (tools, fields, messages, prompts, tickets).
6. **Hardware:**
   - Smoke tests run on a **cloud GPU cluster** (the GPU type can vary); final training and evaluation run on an **H100**.
   - Hardware-specific flags (the former GB10/sm_121 workarounds) live in **hardware profiles** (`gb10`, `h100`, `generic`), never as hard-coded defaults. Any profile change needs a GPU smoke test.
   - All conditions of the final comparison run on the same hardware and profile.
7. **Cloud sessions have no GPU and no `data/`.** Anything GPU- or data-bound is delivered as a **single self-contained smoke-test script** (explicit inputs and outputs, environment, starts and stops any served model itself, writes a short result file to report back). Cluster numbers are for debugging only, never thesis results.

## Workflow
- One branch per work package, `wp<n>-<slug>`, off `thesis-alignment`; one PR each, with a description containing what changed, the tests, and the **GPU smoke test** commands plus the numbers to report.
- CPU tests: `bash ops/run_tests.sh` (tau2 venv), or the CI workflow `.github/workflows/tests.yml`.
- Propose a plan and wait for Marius's OK before larger changes. Small fixes inside an agreed work package need no extra OK.
- At the end of each work package, append a row to the status log in `docs/implementation-brief.md`.

## Conventions
- Python ≥3.11, type hints, module docstrings stating purpose and usage.
- Keep `ensure_ascii=False`, JSONL helpers from `data_pipeline/common.py`.
- Comments explain *why*. Thesis-relevant design choices get a short pointer to the Methodology section.

"""The automatic checks between trial, pool and full generation (evaluation/generation_checks.py, ops/night_run.sh)."""
import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("tau2")

from agent_format.harness import NOTE  # noqa: E402
from evaluation import generation_checks as G  # noqa: E402
from evaluation.generation_report import report  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def _run(data_dir, *cmd, check=True):
    env = {**os.environ, "DB_BAHN_DATA": str(data_dir), "PYTHONPATH": str(REPO), "LOGURU_LEVEL": "ERROR"}
    return subprocess.run([sys.executable, *map(str, cmd)], cwd=REPO, env=env, capture_output=True, text=True, check=check)


@pytest.fixture(scope="module")
def trial(data_dir, keys, tasks, tmp_path_factory):
    """A small run of the reference agent through generation and conversion, with the sampling a real run would record."""
    d, setup = tmp_path_factory.mktemp("trial"), json.loads((REPO / "config/agent_setup.json").read_text())
    _run(data_dir, "sdg_pipeline/db_bahn/rollout.py", "--generation", "--split", "sft_train", "--order", "mixed", "--n-tasks", 16, "--dry-run",
         "--native-tools", "--max-regen", 0, *setup["rollout_flags"], "--output", d / "t.jsonl")
    _run(data_dir, "data_pipeline/build_sft_variants.py", "--input", d / "t.jsonl", "--data", data_dir, "--out", d / "sft")
    records = [json.loads(x) for x in open(d / "t.jsonl", encoding="utf-8")]
    for r in records:
        r["gen_params"] = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0}
    rows = {v: [json.loads(x) for p in ("train", "val") for x in open(d / "sft" / f"{v}_{p}.jsonl", encoding="utf-8")]
            for v in ("full", "outcome_only")}
    for r in rows["full"]:
        for m in r["messages"]:
            if m["role"] == "assistant":
                m["content"] = "<think>\nbecause\n</think>\n\n" + m["content"]
    result = {**report(records, keys, 60), "training_sets": json.loads((d / "sft/manifest.json").read_text()),
              "token_check": {"full_train": {"traces": 16, "over_limit": {"16384": 0}, "length_max": 9000}}}
    return {"records": records, "keys": keys, "tasks": tasks, "rows": rows, "result": result, "setup": setup,
            "full_tasks": 7965, "slots": 48, "bytes_written": 10**6, "bytes_free": 10**12}


def _levels(t, **change):
    out = G.check_generation(**{**t, **change})
    return {name: level for level, name, _ in out}, out


def test_a_good_trial_passes(trial):
    levels, out = _levels(trial)
    assert not out.stopped, list(out)
    assert levels["setup"] == levels["demonstrations"] == levels["usable_share"] == "ok"


def test_another_prompt_rule_or_sampling_stops(trial):
    def prompt(r): r["messages"][0]["content"] += "x"
    def rule(r): r["messages"][1].pop(NOTE)
    def sampling(r): r["gen_params"]["temperature"] = 1.0
    def aid(r): r["harness"] = ["reminder"]
    for spoil in (prompt, rule, sampling, aid):
        records = copy.deepcopy(trial["records"])
        spoil(records[3])
        assert _levels(trial, records=records)[0]["setup"] == "STOP", spoil.__name__


def test_the_demonstrations_are_graded_again(trial):
    # the record still says usable, but the trace has lost its first check
    records = copy.deepcopy(trial["records"])
    chosen = trial["rows"]["full"][0]["_meta"]
    attempt = next(r for r in records if r["task_id"] == chosen["task_id"])["attempts"][chosen["attempt"]]
    msg = next(m for m in attempt["messages"] if m["role"] == "assistant" and "<check" in m["content"])
    msg["content"] = msg["content"].replace("<check", "<chk")
    levels, out = _levels(trial, records=records)
    assert levels["demonstrations"] == "STOP" and "format_invalid" in str(list(out))
    # the outcome-only set may lack tasks of the main set, but never hold others
    fewer = {**trial["rows"], "outcome_only": [r for r in trial["rows"]["outcome_only"] if r["_meta"]["task_id"] != chosen["task_id"]]}
    assert _levels(trial, rows=fewer)[0]["demonstrations"] == "ok"
    fewer = {**trial["rows"], "full": [r for r in trial["rows"]["full"] if r["_meta"]["task_id"] != chosen["task_id"]]}
    assert _levels(trial, rows=fewer)[0]["demonstrations"] == "STOP"
    assert _levels(trial, rows={"full": [], "outcome_only": []})[0]["demonstrations"] == "STOP"


def test_missing_reasoning_stops(trial):
    rows = copy.deepcopy(trial["rows"])
    for r in rows["full"]:
        for m in r["messages"]:
            m["content"] = m["content"].replace("because", "")
    assert _levels(trial, rows=rows)[0]["thinking"] == "STOP"


def test_the_limits_of_the_yield(trial, monkeypatch):
    monkeypatch.setattr(G, "check_demonstrations", lambda *a: [])      # tested above, and slow
    def usable(n):
        records = copy.deepcopy(trial["records"])
        for i, r in enumerate(records):
            r["generation"]["usable"] = i < round(n * len(records))
        return _levels(trial, records=records)[0]["usable_share"]
    assert (usable(0.5), usable(0.75), usable(0.95)) == ("STOP", "WARN", "ok")

    def result(**kw): return _levels(trial, result={**trial["result"], **kw})[1]
    sets = trial["result"]["training_sets"]
    assert ("STOP", "pairs_kept") in [c[:2] for c in result(training_sets={**sets, "pairs_in": 30, "pairs_kept": 10})]
    assert ("WARN", "pairs_kept") in [c[:2] for c in result(training_sets={**sets, "pairs_in": 30, "pairs_kept": 15})]
    assert ("STOP", "first_run_solved") in [c[:2] for c in result(first_free_run={"n": 100, "solved": 40})]
    # few tasks of one kind say little: a warning, no stop
    kinds = [c[0] for c in result(usable_by_kind={"failure": "1/8", "wrong_state": "0/4", "plan_mismatch": "2/8"}) if c[1] == "kind_usable"]
    assert kinds == ["STOP", "WARN", "WARN"]


def test_errors_time_and_disk(trial, monkeypatch):
    monkeypatch.setattr(G, "check_demonstrations", lambda *a: [])
    records = copy.deepcopy(trial["records"])
    del records[0]["attempts"]
    records[0]["finish_reason"] = "error:KeyError: x"
    assert _levels(trial, records=records)[0]["harness_errors"] == "STOP"
    records = copy.deepcopy(trial["records"])
    records[0]["attempts"][0]["finish_reason"] = "teacher_error:HTTP 400"
    assert _levels(trial, records=records)[0]["context_full"] == "STOP"
    slow = [{**r, "wall_s": 1200.0} for r in trial["records"]]     # 55 h
    assert _levels(trial, records=slow)[0]["hours"] == "WARN"
    slow = [{**r, "wall_s": 3600.0} for r in trial["records"]]
    assert _levels(trial, records=slow)[0]["hours"] == "STOP"
    assert _levels(trial, bytes_free=10**9)[0]["disk"] == "STOP"


def test_an_unreadable_result_stops(data_dir, tmp_path):
    done = _run(data_dir, "evaluation/generation_checks.py", "trial", "--data", data_dir, "--work", tmp_path, "--setup",
                REPO / "config/agent_setup.json", "--out", tmp_path / "c.json", check=False)
    assert done.returncode == 1 and json.loads((tmp_path / "c.json").read_text())[0]["level"] == "STOP"


def test_pool_checks(data_dir, tmp_path):
    for n in G.POOL_FILES:
        (tmp_path / n).write_bytes((data_dir / n).read_bytes())
    splits = json.loads((data_dir / "split_tasks.json").read_text())
    frozen = {"sha256": G.pool_sha(data_dir), "sizes": {s: len(v) for s, v in splits.items() if s != "bakeoff_dev"}}
    good = G.check_pool(tmp_path, frozen)
    assert all(level == "ok" for level, _, _ in good), list(good)
    leak = {**splits, "sft_train": [*splits["sft_train"][1:], splits["dev"][0]]}
    (tmp_path / "split_tasks.json").write_text(json.dumps(leak))
    levels = {n: level for level, n, _ in G.check_pool(tmp_path, frozen)}
    assert levels["pool_overlap"] == "STOP" and levels["pool_hash"] == "WARN" and levels["pool_sizes"] == "ok"
    (tmp_path / "split_tasks.json").write_text(json.dumps({**splits, "sft_train": splits["sft_train"][1:]}))
    assert G.check_pool(tmp_path, frozen).stopped


def test_a_collapsed_generation_stops_with_its_own_exit_code(data_dir, tmp_path):
    cmd = ["sdg_pipeline/db_bahn/rollout.py", "--generation", "--split", "sft_train", "--order", "mixed", "--n-tasks", 14, "--max-regen", 0,
           "--concurrency", 1, "--stop-window", 6, "--stop-below", 0.5]
    done = _run(data_dir, *cmd, "--dry-run-broken", "--output", tmp_path / "b.jsonl", check=False)
    assert done.returncode == 4 and "0 of the last 6 tasks" in done.stdout
    assert sum(1 for _ in open(tmp_path / "b.jsonl")) == 6                       # what ran is kept, nothing more is started
    assert _run(data_dir, *cmd, "--dry-run", "--output", tmp_path / "g.jsonl", check=False).returncode == 0

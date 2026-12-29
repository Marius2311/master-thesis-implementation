"""
tests/test_rl_loop.py
=====================
The RL training on the CPU (docs/rl-training.md): tickets, reward per condition, token sequences, and the whole loop with a simulated model server.
The update itself is replaced by a stand-in, or is the real one with a tiny model if RL_TRAIN_PYTHON names a python with torch; its mathematics
is tested in tests/test_rl_update.py.
"""
import json
import os
import socket
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import pytest

from training_pipeline import rl_core
from training_pipeline.rl_core import advantages, learning_rate, load, sequences, ticket_plan

REPO = Path(__file__).resolve().parents[1]


# --- tickets, learning rate, advantages ---------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def splits(data_dir):
    return json.loads((data_dir / "split_tasks.json").read_text(encoding="utf-8"))


def test_twins_share_a_step_and_no_ticket_repeats_early(splits, keys):
    plan = ticket_plan(splits, keys, 40, 16, 42)
    assert len(plan) == 40 and all(len(p) == len(set(p)) == 16 for p in plan)
    for p in plan:
        pairs = Counter(keys[t].get("pair_id") for t in p)
        assert all(n == 2 for g, n in pairs.items() if g)
        assert sum(bool(keys[t].get("deviations")) for t in p) == sum(g is not None for g in pairs.elements()) // 2
    per_round = len(splits["rl_train"]) // 16
    first = [t for p in plan[:per_round] for t in p]
    assert len(first) == len(set(first)) and set(first) <= set(splits["rl_train"])


def test_every_part_of_a_run_covers_the_templates_in_proportion(splits, keys):
    total = Counter(keys[t]["template"] for t in splits["rl_train"])
    n = sum(total.values())
    for seed in (42, 43, 44):
        plan = ticket_plan(splits, keys, n // 16, 16, seed)
        for steps in (n // 64, n // 32, n // 16):
            used = Counter(keys[t]["template"] for p in plan[:steps] for t in p)
            assert all(abs(used[k] - total[k] * steps * 16 / n) <= 4 for k in total)      # two pairs
        half = {keys[t]["template"] for p in plan[:n // 32] for t in p}
        assert {k for k in total if total[k] >= 6} <= half


def test_plan_depends_on_the_seed_and_not_on_the_length(splits, keys):
    a = ticket_plan(splits, keys, 40, 16, 42)
    assert a[:8] == ticket_plan(splits, keys, 8, 16, 42) and a != ticket_plan(splits, keys, 40, 16, 43)


def test_ordinary_react_training_sees_no_deviation_and_the_same_clean_tickets(splits, keys):
    a, b = (ticket_plan(splits, keys, 21, 16, 42, clean_tickets=c) for c in (False, True))
    assert not any(keys[t].get("deviations") for p in b for t in p)
    for x, y in zip((t for p in a for t in p), (t for p in b for t in p)):
        assert (y in splits["rl_extra_clean"]) if keys[x].get("deviations") else x == y
    used = [t for p in b for t in p]
    assert len(used) == len(set(used))


def test_learning_rate():
    s, _ = load("sft_rl")
    assert learning_rate(s, 1) == s["learning_rate"] / 4 and learning_rate(s, 4) == s["learning_rate"]
    assert learning_rate(s, s["steps"]) == pytest.approx(0.1 * s["learning_rate"])
    rates = [learning_rate(s, i) for i in range(4, s["steps"] + 1)]
    assert rates == sorted(rates, reverse=True)


def test_the_conditions_differ_only_where_the_thesis_says_so():
    c = {n: load(n)[1] for n in ("rl_only", "sft_rl", "outcome_only", "no_self_caused", "react_twins", "react_clean")}
    assert (c["rl_only"]["reward"], c["sft_rl"]["reward"]) == ("combined", "combined") and c["rl_only"]["start"] == "base"
    assert c["no_self_caused"]["start"] == c["sft_rl"]["start"] == "full" and c["no_self_caused"]["reward"] == "combined_injected"
    assert {c[n]["reward"] for n in ("outcome_only", "react_twins", "react_clean")} == {"outcome"}


def test_advantages():
    assert advantages([0.3] * 3) == [0.0] * 3
    assert advantages([1.0, 0.0, 0.5, 0.5]) == [0.5, -0.5, 0.0, 0.0]


# --- reward -------------------------------------------------------------------------------------------------------------
def test_reward_of_each_condition(tasks, keys, splits):
    from evaluation.trajectory_reward import score_trajectory
    from sdg_pipeline.db_bahn.rollout import make_oracle, run_rollout
    tid = next(t for t in splits["rl_train"] if keys[t].get("deviations"))
    res = run_rollout(tasks[tid], keys[tid], make_oracle(tasks[tid], keys[tid]), 20, 60, native=True)
    r = lambda kind, m, s: rl_core.reward(kind, s, m, keys[tid])      # noqa: E731
    assert [r(k, res["messages"], res["score"]) for k in rl_core.REWARDS] == [1.0, 1.0, 1.0]
    # a failed call of the agent itself, called ok: counts for the full method, not for the ablation; the outcome alone is the same for both
    from evaluation.check_scoring import score_checks
    truth = score_checks(res["messages"], keys[tid], True)["steps"]
    n = next(i for i, x in enumerate(truth) if x["truth"] == "ok" and x["verdict"] == "ok")
    msgs = [dict(m) for m in res["messages"]]
    tools = [i for i, m in enumerate(msgs) if m["role"] == "tool"]
    msgs[tools[n]]["content"] = json.dumps({"error": "unknown train"})
    s = score_trajectory(tasks[tid], msgs, keys[tid])
    full, without = (score_checks(msgs, keys[tid], True, self_caused=x)["check_score"] for x in (True, False))
    assert full < without
    valid = {**s, "format_valid": 1.0, "outcome_score": 1.0, "error": None}
    assert r("combined_injected", msgs, valid) == pytest.approx(0.5 + 0.5 * without)
    assert r("combined_injected", msgs, {**valid, "format_valid": 0.0}) == 0.0 and r("outcome", msgs, {**valid, "format_valid": 0.0}) == 1.0


# --- token sequences ----------------------------------------------------------------------------------------------------
def turn(prompt, output):
    return {"prompt": list(prompt), "output": list(output), "logprobs": [-float(x) for x in output]}


def trained(seqs):
    return [[t for t, x in zip(s["ids"], s["logprobs"]) if x is not None] for s in seqs]


def test_an_ordinary_episode_is_one_sequence():
    s = sequences([turn([1, 2], [3, 4]), turn([1, 2, 3, 4, 9, 9], [5]), turn([1, 2, 3, 4, 9, 9, 5, 8], [6, 7])], set())
    assert len(s) == 1 and s[0]["ids"] == [1, 2, 3, 4, 9, 9, 5, 8, 6, 7] and trained(s) == [[3, 4, 5, 6, 7]]
    assert all(x is None or x == -t for t, x in zip(s[0]["ids"], s[0]["logprobs"]))


def test_an_altered_call_gives_no_loss_and_the_sequence_goes_on():
    # the model wrote 3 [4 5], the harness executed [4 6]
    s = sequences([turn([1, 2], [3, 4, 5]), turn([1, 2, 3, 4, 6, 9], [7])], {0})
    assert len(s) == 1 and s[0]["ids"] == [1, 2, 3, 4, 6, 9, 7] and trained(s) == [[3, 4, 7]]


def test_a_prompt_that_shows_the_past_differently_starts_a_new_sequence():
    # "Please continue." drops the reasoning 3 of the first turn
    s = sequences([turn([1, 2], [3, 4]), turn([1, 2, 4, 9], [5, 6]), turn([1, 2, 4, 9, 5, 6, 8], [7])], set())
    assert [x["ids"] for x in s] == [[1, 2, 3, 4], [1, 2, 4, 9, 5, 6, 8, 7]] and trained(s) == [[3, 4], [5, 6, 7]]


def test_every_token_needs_its_probability():
    with pytest.raises(ValueError):
        sequences([{"prompt": [1], "output": [2, 3], "logprobs": [-1.0]}], set())


# --- the whole loop -----------------------------------------------------------------------------------------------------
STAND_IN = """#!{python}
import json, sys
from pathlib import Path
d = Path(sys.argv[sys.argv.index("--step-dir") + 1])
b = json.loads((d / "batch.json").read_text())
step = b["step"]
assert ("--previous" in sys.argv) == (step > 1)
if "--previous" in sys.argv:
    assert (Path(sys.argv[sys.argv.index("--previous") + 1]) / "optimizer.pt").exists()
oom = Path({oom!r})
if oom.exists():
    oom.unlink(); sys.exit("torch.OutOfMemoryError: simulated")
(d / "adapter").mkdir(exist_ok=True)
(d / "adapter/adapter_config.json").write_text("{{}}")
(d / "optimizer.pt").touch()
(d / "seen.json").write_text(json.dumps({{"n": len(b["sequences"]), "adv": sum(s["advantage"] for s in b["sequences"]), "lr": b["lr"]}}))
(d / "update.json").write_text(json.dumps({{"gap": 0.0}}))
"""


@pytest.fixture
def run(tmp_path, data_dir):
    vllm, py = tmp_path / "vllm", tmp_path / "train-python"
    vllm.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{REPO}/tests/fake_vllm_rl.py" "$@"\n')
    py.write_text(STAND_IN.format(python=sys.executable, oom=str(tmp_path / "oom")))
    for f in (vllm, py):
        f.chmod(0o755)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    cmd = [sys.executable, "training_pipeline/rl_loop.py", "--condition", "sft_rl", "--seed", "42", "--model", "start-model", "--out", str(tmp_path / "run"),
           "--vllm", str(vllm), "--train-python", str(py), "--port", str(port), "--poll", "0.2", "--concurrency", "8", "--steps", "3", "--save-every", "3",
           "--tickets-per-step", "2"]

    def go(*flags, python=str(py), model="start-model", ok=True, **env):
        r = subprocess.run([*cmd, "--model", str(model), "--train-python", python, *flags], cwd=REPO, capture_output=True, text=True, timeout=300,
                           env={**os.environ, "PYTHONPATH": str(REPO), "DB_BAHN_DATA": str(data_dir), "FAKE_EVENTS": str(tmp_path / "events"), **env})
        assert (r.returncode == 0) == ok, r.stdout + r.stderr
        return r.stdout + r.stderr
    go.dir, go.events = tmp_path / "run", lambda: (tmp_path / "events").read_text().split("\n")[:-1]
    go.cmd, go.port = cmd, port
    go.oom = tmp_path / "oom"
    return go


def test_loop_stop_and_restart(run):
    run("--stop-after", "1")
    assert not (run.dir / "done").exists() and (run.dir / "steps/0001/stats.json").exists()
    first = (run.dir / "steps/0001/episodes.jsonl").read_bytes()
    run()
    assert (run.dir / "done").exists() and (run.dir / "steps/0001/episodes.jsonl").read_bytes() == first
    stats = [json.loads(x) for x in (run.dir / "stats.jsonl").read_text().splitlines()]
    assert [s["step"] for s in stats] == [1, 2, 3]
    assert all(0 < s["zero_reward"] < 1 and 0 < s["reward"] < 1 and s["verifier_errors"] == 0 and s["informative_groups"] > 0 for s in stats)
    seen = json.loads((run.dir / "steps/0002/seen.json").read_text())
    assert seen["n"] > 0
    # the server sleeps in every update and serves exactly one adapter afterwards
    assert run.events() == ["start", "/sleep?level=1", "start", "/v1/load_lora_adapter step2", "/sleep?level=1", "/wake_up", "/v1/unload_lora_adapter step2",
                            "/v1/load_lora_adapter step3", "/sleep?level=1"]
    # another setting must not continue this run
    assert "other settings" in run("--learning-rate", "0.5", ok=False)


def test_a_crash_of_the_server_repeats_only_the_lost_attempts(run, tmp_path):
    out = run(FAKE_CRASH_AFTER="25", FAKE_CRASH_FLAG=str(tmp_path / "crashed"))
    assert "repeated after a failure of the server" in out and (run.dir / "done").exists()
    for i in (1, 2, 3):
        eps = [json.loads(x) for x in (run.dir / f"steps/000{i}/episodes.jsonl").read_text().splitlines()]
        assert len(eps) == 16 and not any(e["finish"].startswith("teacher_error") for e in eps)


def test_a_stop_from_outside_takes_effect_at_once_and_loses_nothing(run, data_dir, tmp_path):
    env = {**os.environ, "PYTHONPATH": str(REPO), "DB_BAHN_DATA": str(data_dir), "FAKE_EVENTS": str(tmp_path / "events")}
    p = subprocess.Popen([*run.cmd, "--concurrency", "2"], cwd=REPO, env=env)
    raw = run.dir / "steps/0001/attempts.jsonl"
    while not (raw.exists() and raw.stat().st_size) and p.poll() is None:
        time.sleep(0.1)
    t0 = time.time()
    p.terminate()
    assert p.wait(30) == 143 and time.time() - t0 < 5
    first = raw.read_text().splitlines()[0]
    with socket.socket() as s:
        assert s.connect_ex(("127.0.0.1", run.port)) != 0      # the server is gone too
    run("--stop-after", "1")
    e = json.loads(first)
    e.pop("turns")
    assert e in [json.loads(x) for x in (run.dir / "steps/0001/episodes.jsonl").read_text().splitlines()]


def test_without_sleeping_and_after_out_of_memory_the_server_is_restarted(run):
    run.oom.touch()
    out = run()
    assert "ran out of memory next to the sleeping server" in out and run.events().count("start") == 3


def test_a_server_that_cannot_sleep(run):
    run(FAKE_NO_SLEEP="1")
    assert run.events().count("start") == 3 and (run.dir / "done").exists()


def test_a_wrong_probability_stops_the_run(run, tmp_path):
    py = tmp_path / "train-python"
    py.write_text(py.read_text().replace('"gap": 0.0', '"gap": 0.9'))
    assert "disagree about the probabilities" in run(ok=False)


@pytest.mark.skipif(not os.environ.get("RL_TRAIN_PYTHON"), reason="RL_TRAIN_PYTHON names no python with torch")
def test_loop_with_the_real_update_and_a_tiny_model(run, tmp_path):
    make = ("import torch, sys; from transformers import Qwen3Config, Qwen3ForCausalLM; torch.manual_seed(0); Qwen3ForCausalLM(Qwen3Config(vocab_size=300, "
            "hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, head_dim=8, "
            "max_position_embeddings=65536)).save_pretrained(sys.argv[1])")
    subprocess.run([os.environ["RL_TRAIN_PYTHON"], "-c", make, str(tmp_path / "tiny")], check=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    run("--cpu", "--max-gap", "99", "--learning-rate", "0.01", "--steps", "2", "--save-every", "2", python=os.environ["RL_TRAIN_PYTHON"], model=tmp_path / "tiny", OMP_NUM_THREADS="2")
    stats = [json.loads(x) for x in (run.dir / "stats.jsonl").read_text().splitlines()]
    assert len(stats) == 2 and all(s["grad_norm"] > 0 for s in stats) and stats[0]["kl"] == 0 < stats[1]["kl"]
    assert (run.dir / "steps/0002/adapter/adapter_model.safetensors").exists()

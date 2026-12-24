"""
The selection of the harness: the rules (evaluation/harness_selection.py) on invented rows, and the whole script
(ops/harness_selection.py) against a simulated model server that crashes once and a script that is killed once.
"""
import json
import os
import random
import signal
import socket
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import pytest

from evaluation import harness_selection as S

REPO = Path(__file__).resolve().parents[1]


def rows(solved=0.5, k=3, n=200, alarm=0.0, detected=0.8, tokens=1000, salt=""):
    """n tickets, every second one with a deviation; `solved` etc. are exact shares over the tickets."""
    out = []
    for t in range(n):
        for s in range(k):
            r = random.Random(f"{t}-{s}")      # the same draw for every setting, like the paired seeds
            clean, u = t % 2 == 0, r.random()
            out.append({"task_id": f"t{t}", "sample": s, "cluster": f"c{t // 2}", "clean": clean, "solved": u < solved,
                        "finish": "final_answer", "fixes": 0, "final_check": False, "votes": [], "verdicts": {},
                        "m": {"task_success": [u < solved, 1], "format_valid": [1, 1], "revision_success": [0, 0],
                              "detection_injected": [0, 0] if clean else [r.random() < detected, 1],
                              "tokens": [tokens, 1], "runs_with_false_alarm": [r.random() < alarm, 1]}})
    return out


BASE = rows()


@pytest.mark.parametrize("cand, ok, why", [
    (rows(0.6), True, "all limits kept"),
    (rows(0.51), False, "gain"),
    (rows(0.5), False, "contains 0"),
    (rows(0.4), False, "reliably worse"),
    (rows(0.6, alarm=0.2), False, "false alarms"),
    (rows(0.6, detected=0.5), False, "detection"),
    (rows(0.6, tokens=2100), False, "tokens"),
    (rows(0.6, tokens=2000), True, ""),
])
def test_adopt(cand, ok, why):
    got = S.adopt(S.compare(BASE, cand, 500))
    assert got[0] is ok and why in got[1]


def test_compare_uses_the_same_runs_only():
    c = S.compare(BASE, rows(0.6, k=2), 200)
    two = S.first_samples(BASE, 2)
    assert c["k"] == 2 and c["task_success"]["base"] == pytest.approx(sum(r["solved"] for r in two) / len(two))
    with pytest.raises(ValueError):
        S.compare(BASE, rows(n=198), 200)


def test_sampling_stays_unless_reliably_better():
    same, better, best = (S.compare(BASE, rows(p), 500) for p in (0.5, 0.6, 0.7))
    assert S.choose_sampling({"t1.0": same, "t1.0p1.5": same})[0] == "t0.6"
    assert S.choose_sampling({"t1.0": better, "t1.0p1.5": best})[0] == "t1.0p1.5"


def world(gain, **limits):
    """run() of an invented world in which every change adds a fixed gain."""
    calls = []

    def run(changes):
        calls.append(changes)
        return rows(0.4 + sum(gain[c] for c in changes), **{k: v for c in changes for k, v in limits.get(c, {}).items()})
    return run, calls


def test_combine_drops_what_costs_too_little():
    run, calls = world({"reminder": 0.1, "plan_status": 0.0, "examples": 0.1})
    final, steps = S.combine(["examples", "plan_status", "reminder"], run, rows(0.4), 200)
    assert final == ("reminder", "examples") and steps[0]["dropped"] == "plan_status" and steps[-1]["dropped"] is None
    assert len(set(calls)) == 6      # 3 together, 3 pairs, and the singles of the last pair


def test_combine_repairs_a_broken_limit_first():
    run, _ = world({"reminder": 0.1, "examples": 0.05, "final_check": 0.2}, final_check={"alarm": 0.3})
    final, steps = S.combine(["reminder", "examples", "final_check"], run, rows(0.4), 200)
    assert final == ("reminder", "examples") and steps[0]["dropped"] == "final_check"


def test_combine_edge_cases():
    run, calls = world({"no_thinking": 0.1, "drop_thinking": 0.1})
    assert S.combine([], run, BASE, 200)[0] == () and S.combine(["reminder"], run, BASE, 200)[0] == ("reminder",)
    assert S.combine(["no_thinking", "drop_thinking"], run, BASE, 200)[0] == ("no_thinking",) and not calls


def test_teacher_check():
    big = rows(0.9, k=2)
    assert S.teacher_check(S.compare(big, big, 200))[0]
    assert not S.teacher_check(S.compare(big, rows(0.8, k=2), 500))[0]


def test_upper_limits_and_vote_cost():
    u = S.upper_limits(BASE)
    assert u["all"] < u["mean"] < u["any"] and u["k"] == 3
    votes = [{"keys": list("aaabb"), "chosen": 0}, {"keys": list("ababa"), "chosen": 0}, {"keys": list("abcde"), "chosen": 0}]
    got = S.vote_cost([{"votes": votes}])
    assert got["needed_on_average"] == pytest.approx((3 + 5 + 5) / 3) and got["unanimous"] == 0


def test_flags():
    assert S.rollout_flags("t0.6", ("no_thinking", "reminder", "examples"))[-3:] == ["--no-enable-thinking", "--harness", "reminder,examples"]
    from agent_format.harness import AIDS
    assert set(S.CANDIDATES + S.REFERENCES) - {"no_thinking"} == set(AIDS) - {"plan_first"}      # tried later, ops/plan_first.py


# --- the prompt round (ops/prompt_round.py) ------------------------------------------------------------------------
class FakeLab:
    """Answers run() from invented gains and remembers what was asked for."""
    def __init__(self, work, gain, teacher=0.9):
        import argparse
        self.a, self.work, self.gain = argparse.Namespace(student="s", teacher="t", n_boot=300), work, gain
        self.stage, self.seed, self.runs, self.teacher = "", 0, [], teacher

    def say(self, text):
        pass

    def name(self, model, sampling, changes):
        return f"{model}_{sampling}_{'+'.join(changes) or 'plain'}"

    def run(self, model, sampling, changes, k):
        self.runs.append((model, changes, k, self.seed))
        return rows(self.teacher if model == "t" else 0.4 + sum(self.gain.get(c, 0) for c in changes), k=k)


@pytest.mark.parametrize("gain, chosen, n_small", [
    ({}, [], 7),                                                                                   # nothing helps
    ({"prompt_A": 0.05, "prompt_B": 0.08}, ["prompt_B"], 7),
    ({"prompt_C": 0.08, "plan_status": 0.05, "final_check": 0.05}, ["prompt_C", "plan_status", "final_check"], 9),
    ({"plan_status": 0.0, "final_check": 0.08}, ["final_check"], 9),                                # the old prompt stays
    ({"prompt_A": 0.02, "plan_status": 0.01, "final_check": 0.01}, ["prompt_A", "plan_status", "final_check"], 7),    # only together
])
def test_prompt_round(tmp_path, gain, chosen, n_small):
    from ops.harness_selection import SEED
    from ops.prompt_round import CELL_SEED, CHOICE_SEED, prompt_round
    lab = FakeLab(tmp_path, gain)
    lab.choosing = False
    res = prompt_round(lab, {"sampling": "t0.6", "changes": []}, rows(0.4), rows(0.9, k=2), 8)
    assert res["chosen"]["changes"] == chosen == json.loads((tmp_path / "chosen.json").read_text())["changes"]
    assert {(k, seed) for m, _, k, seed in lab.runs if m == "s"} == {(3, CHOICE_SEED), (8, CELL_SEED)}
    assert len({r for r in lab.runs if r[0] == "s"}) == n_small and len({SEED, CHOICE_SEED, CELL_SEED}) == 3
    assert (res["large_model"] is not None) == bool(chosen) and abs(res["interaction"]["diff"]) < 0.02      # the invented gains add up


def test_aid_that_is_left_alone_must_pass_alone_and_the_large_model_is_made_if_missing(tmp_path):
    from ops.prompt_round import prompt_round
    lab = FakeLab(tmp_path, {"plan_status": 0.015, "final_check": 0.028})      # together above the bar, neither alone
    lab.choosing = False
    res = prompt_round(lab, {"sampling": "t0.6", "changes": []}, rows(0.4), None, 8)
    assert res["chosen"]["changes"] == ["plan_status", "final_check"] and "both stay" in res["pair"]["combination"][-1]["why"]
    assert ("t", (), 2, 42) in lab.runs and res["large_model"]["passed"]


def test_prompt_round_waits_for_the_main_run(tmp_path):
    import fcntl

    from ops.prompt_round import ready
    assert not ready(tmp_path)
    (tmp_path / "chosen.json").write_text("{}")
    with open(tmp_path / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert not ready(tmp_path)
    assert ready(tmp_path)          # also if it stopped before the large model was finished


def test_choice_of_the_prompt_respects_the_limits_and_interaction_is_the_difference_of_gains():
    from ops.prompt_round import choose, interaction, react_changes
    good = {"prompt_A": rows(0.55), "prompt_B": rows(0.7, alarm=0.3), "prompt_C": rows(0.6)}
    assert choose(BASE, good, 200)[0] == "prompt_C"
    assert choose(BASE, {v: rows(0.5) for v in good}, 200)[0] == "prompt_A"
    d = interaction({"old": rows(0.4), "old+aids": rows(0.45), "new": rows(0.5), "new+aids": rows(0.65)}, 200)
    share = {x: sum(r["solved"] for r in rows(x)) / 600 for x in (0.4, 0.45, 0.5, 0.65)}
    assert d["diff"] == pytest.approx((share[0.65] - share[0.5]) - (share[0.45] - share[0.4]))
    assert react_changes(["prompt_A"]) == react_changes([]) == ("react",) and react_changes(["prompt_C"]) == ("prompt_B", "react")


# --- the whole script ----------------------------------------------------------------------------------------------------


@pytest.mark.skipif(not os.environ.get("HARNESS_E2E"), reason="takes 10 minutes; HARNESS_E2E=1 runs it")
def test_whole_script_survives_a_crash_and_a_kill(data_dir, tmp_path):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {**os.environ, "PYTHONPATH": str(REPO), "DB_BAHN_DATA": str(data_dir), "LOGURU_LEVEL": "ERROR", "HW_GDN_ARGS": "",
           "FAKE_GAINS": json.dumps({"reminder": 0.6}), "FAKE_CRASH_AFTER": "150", "FAKE_CRASH_FLAG": str(tmp_path / "crashed"),
           "PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}"}
    work = tmp_path / "work"
    cmd = [sys.executable, str(REPO / "ops/harness_selection.py"), "--work", str(work), "--data", str(data_dir), "--student", "fake-4B",
           "--teacher", "fake-27B", "--vllm", str(REPO / "tests/fake_vllm.py"), "--port", str(port), "--n-tasks", "24",
           "--shards", "2", "--concurrency", "8", "--concurrency-teacher", "8", "--n-boot", "300", "--poll", "0.3"]
    first = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    deadline = time.time() + 600
    while time.time() < deadline and not list((work / "rows").glob("*.json")):   # killed in the middle of the second run
        assert first.poll() is None, first.communicate()[0]
        time.sleep(0.3)
    first.send_signal(signal.SIGTERM)
    assert first.wait(90) != 0
    first_run = next((work / "runs").glob("4B_*[!t][!0-9].jsonl"))
    before = first_run.read_bytes()

    done = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1500)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    assert (tmp_path / "crashed").exists() and "pass 2" in (work / "selection.log").read_text()
    assert first_run.read_bytes() == before, "a finished run must not be made again"
    assert "ALL DONE" in done.stdout

    result = json.loads((work / "result.json").read_text())
    assert result["chosen"]["changes"] == ["reminder"] and result["chosen"]["sampling"] == "t0.6" and result["teacher"]["passed"]
    assert result["votes"]["candidates"] == 5 and result["aid_use"]["4B_t0.6_verifier"]["verdicts"]["ok"] > 0
    for f in (work / "runs").glob("*.jsonl"):
        rs = [json.loads(line) for line in f.read_text().splitlines()]
        k = 2 if f.name.startswith("27B") or any(r in f.name for r in S.REFERENCES) else 3
        assert len(rs) == len({(r["task_id"], r["sample_idx"]) for r in rs}) >= 24 * k
        assert not any("error" in r["finish_reason"] for r in rs) and {r["split"] for r in rs} == {"dev"}
    with tarfile.open(work / "harness_results.tgz") as t:
        t.extractall(tmp_path / "sent", filter="data")
    # the rules can be repeated from the file that is sent back
    again = subprocess.run([sys.executable, str(REPO / "evaluation/harness_selection.py"), "--work", str(tmp_path / "sent")], env=env,
                           capture_output=True, text=True, timeout=300)
    assert again.returncode == 0, again.stderr[-2000:]
    assert (tmp_path / "sent/report.md").read_text() == (work / "report.md").read_text()
    # another version in the same folder is refused, and no server is left behind
    other = subprocess.run([*cmd[:-6], "--n-tasks", "30"], env=env, capture_output=True, text=True, timeout=100)
    assert other.returncode == 1 and "another version" in other.stdout
    with socket.socket() as s:
        assert s.connect_ex(("127.0.0.1", port)) != 0

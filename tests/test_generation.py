"""Training-data mode of the rollouts (sdg_pipeline/db_bahn/generation.py) with scripted teachers."""
import json
import os
import subprocess
import sys
from argparse import Namespace

import pytest

pytest.importorskip("tau2")

from agent_format.parser import parse_trace  # noqa: E402
from evaluation.label_check import usable  # noqa: E402
from sdg_pipeline.db_bahn.generation import solve_generation  # noqa: E402
from sdg_pipeline.db_bahn.rollout import make_oracle  # noqa: E402

ARGS = Namespace(turn_resamples=2, gen_segments=6, max_turns=20, rollout_timeout_s=120, native_tools=False)


@pytest.fixture(scope="module")
def pair(tasks, keys):
    """Both twins of a labelled wrong_state with a write after it."""
    for tid, k in sorted(keys.items()):
        labs = k.get("deviations") or []
        if k.get("twin_role") == "manipulated" and len(labs) == 1 and labs[0]["kind"] == "wrong_state" \
                and not labs[0].get("delay") and not k["plan_forks"] and len(k["oracle_calls"]) >= 3 \
                and labs[0]["detect_oracle_step"] < len(k["oracle_calls"]):
            twin = next(i for i, x in keys.items() if x.get("pair_id") == k["pair_id"] and i != tid)
            return tid, twin
    pytest.skip("no labelled pair in this pool")


class Teacher:
    """The scripted oracle, spoiled by `spoil(turn, n_th_sample_of_that_turn, text)`. It reads its position from the
    history, so it can be sampled again and continued from any prefix."""

    def __init__(self, task, key, spoil):
        self.task, self.key, self.spoil = task, key, spoil
        self.seen, self.prompts, self.segments = {}, [], 0

    def make_call(self, temp_bump=0.0):
        self.segments += 1

        def call(messages, tools):
            turn = sum(m["role"] == "assistant" for m in messages)
            self.prompts.append(json.dumps(messages))
            oracle = make_oracle(self.task, self.key)
            for _ in range(turn):
                oracle(messages, tools)
            text, calls, fr = oracle(messages, tools)
            self.seen[turn] = self.seen.get(turn, 0) + 1
            return self.spoil(turn, self.seen[turn], text), calls, fr
        return call


def _solve(tasks, keys, tid, spoil, **over):
    t = Teacher(tasks[tid], keys[tid], spoil)
    return t, solve_generation(tasks[tid], keys[tid], t.make_call, Namespace(**{**vars(ARGS), **over}), {})


def _last(keys, tid):
    return len(keys[tid]["oracle_calls"])


def test_a_good_run_is_kept_as_it_is(tasks, keys, pair):
    for tid in pair:
        t, res = _solve(tasks, keys, tid, lambda turn, n, text: text)
        assert res["generation"] == {"segments": 1, "continued": 0, "restarts": 0, "turns_rejected": {},
                                     "usable": True, "why_not": []}
        assert res["recovery_mode"] == "direct"


def test_a_broken_turn_is_sampled_again_without_a_hint(tasks, keys, pair):
    def spoil(turn, n, text):
        if turn == 0 and n == 1:
            return text.replace("| expect:", "|")         # plan without expectations
        if turn == 1 and n == 1:
            return text.replace("<check", "<chk")          # no readable check
        return text
    t, res = _solve(tasks, keys, pair[1], spoil)
    assert res["generation"]["usable"] and res["generation"]["segments"] == 1
    assert sum(res["generation"]["turns_rejected"].values()) >= 2
    assert t.prompts[0] == t.prompts[1] and t.prompts[2] == t.prompts[3]     # same history, nothing about the error
    assert "<chk" not in json.dumps(res["messages"])


def test_a_hidden_deviation_is_sampled_again(tasks, keys, pair):
    tid = pair[0]
    at = keys[tid]["deviations"][0]["detect_oracle_step"]

    def spoil(turn, n, text):
        if turn == at and n == 1:
            return f'<check step="{at}">ok</check>\n' + text[text.index("<tool_call>"):]
        return text
    t, res = _solve(tasks, keys, tid, spoil)
    assert res["generation"]["usable"] and res["generation"]["turns_rejected"].get("deviation_not_reported") == 1


def test_a_wrong_answer_continues_from_the_last_good_step(tasks, keys, pair):
    tid = pair[1]
    end = _last(keys, tid)
    t, res = _solve(tasks, keys, tid, lambda turn, n, text:
                    text.split("Result:")[0] + "Max Muster (MA-99999) did it." if turn == end and n == 1 else text)
    assert res["generation"]["usable"] and res["recovery_mode"] == "generation"
    assert (res["generation"]["segments"], res["generation"]["continued"], res["generation"]["restarts"]) == (2, 1, 0)
    assert t.seen[0] == 1 and t.seen[end] == 2             # only the answer was written again
    assert "MA-99999" not in json.dumps(res["messages"])


def test_a_stuck_turn_goes_back_step_by_step_and_then_starts_anew(tasks, keys, pair):
    tid = pair[1]
    # turn 2 stays broken until the search has written turn 1 anew
    t = Teacher(tasks[tid], keys[tid], None)
    t.spoil = lambda turn, n, text: text.replace("<check", "<chk") if turn == 2 and t.seen.get(1, 0) < 3 else text
    res = solve_generation(tasks[tid], keys[tid], t.make_call, ARGS, {})
    assert res["generation"]["usable"]
    assert res["generation"]["continued"] >= 1 and res["generation"]["segments"] == t.segments


def test_the_limit_holds_and_the_failure_is_named(tasks, keys, pair):
    t, res = _solve(tasks, keys, pair[1], lambda turn, n, text: text.replace("| expect:", "|"), gen_segments=3)
    g = res["generation"]
    assert not g["usable"] and g["segments"] == t.segments == 3 and g["restarts"] == 2
    assert res["recovery_mode"] == "failed" and res["finish_reason"] == "turn_rejected"
    assert len(t.prompts) == 3 * (1 + ARGS.turn_resamples)
    assert "not_solved" in g["why_not"]


def test_every_oracle_trace_passes_the_gate(tasks, keys):
    """The gate must never reject what the reference agent does: one task per template and one per recipe."""
    seen = set()
    for tid, k in sorted(keys.items()):
        kinds = {x["recipe"] for x in k.get("deviations") or []} or {k["template"]}
        if kinds <= seen:
            continue
        seen |= kinds
        t, res = _solve(tasks, keys, tid, lambda turn, n, text: text)
        assert res["generation"]["usable"] and not res["generation"]["turns_rejected"], (tid, res["generation"])
        assert parse_trace(res["messages"]).format_valid and not usable(res, k)


def test_generation_refuses_the_test_split_and_evaluations(tmp_path):
    r = subprocess.run([sys.executable, "sdg_pipeline/db_bahn/rollout.py", "--generation", "--split", "test",
                        "--output", str(tmp_path / "x.jsonl")], capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": "."})
    assert r.returncode != 0 and "never touch the test split" in r.stderr
    from evaluation import eval_report
    f = tmp_path / "gen.jsonl"
    f.write_text(json.dumps({"task_id": "t", "sample_idx": 0, "generation": {}}) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="not an evaluation"):
        eval_report.load(str(f))


# --- a message with only the plan (every rollout, not only the training-data mode) ------------------
def _plan_first(t, times=1):
    """The oracle, but its first `times` messages hold only the plan."""
    def call(messages, tools):
        n = sum(m["role"] == "assistant" for m in messages)
        oracle = make_oracle(t.task, t.key)
        for _ in range(max(0, n - times)):
            oracle(messages, tools)
        text, calls, fr = oracle(messages, tools)
        if n < times:
            return text.split("<tool_call>")[0], calls, fr
        return text[text.index("</plan>") + 7:] if n == times else text, calls, fr
    return call


def test_a_run_goes_on_once_after_a_message_with_only_the_plan(tasks, keys, pair):
    from agent_format.spec import CONTINUE_MESSAGE
    from evaluation.trajectory_reward import score_trajectory
    from sdg_pipeline.db_bahn.rollout import run_rollout
    for tid in pair:
        t = Teacher(tasks[tid], keys[tid], None)
        res = run_rollout(tasks[tid], keys[tid], _plan_first(t), 20, 120)
        assert res["continued_after_plan"] and res["finish_reason"] == "final_answer"
        assert [m["content"] for m in res["messages"] if m["role"] == "user"][1:] == [CONTINUE_MESSAGE]
        assert res["score"]["score"] == 1.0 == score_trajectory(tasks[tid], res["messages"], keys[tid])["score"]
        tr = parse_trace(res["messages"])      # solved, but never training data
        assert [e.code for e in tr.format_errors] == ["plan_without_call"] and not tr.behavior_flags
        assert usable(res, keys[tid]) == ["format_invalid"]
    # a second time it ends
    res = run_rollout(tasks[tid], keys[tid], _plan_first(t, times=9), 20, 120)
    assert sum(m["role"] == "assistant" for m in res["messages"]) == 2 and res["score"]["score"] == 0.0
    assert {"plan_without_call", "plan_without_action"} <= {e.code for e in parse_trace(res["messages"]).format_errors}


def test_only_a_bare_plan_continues(tasks, keys, pair):
    from sdg_pipeline.db_bahn.rollout import run_rollout
    plan = "<plan>\n1. get_delay(train_number=\"ICE 1\") | expect: the delay\n</plan>"
    for text in (plan + "\nThe train is on time.", "The train is on time.", plan.replace("</plan>", "")):
        res = run_rollout(tasks[pair[1]], keys[pair[1]], lambda m, t: (text, [], "stop"), 20, 120)
        assert "continued_after_plan" not in res and sum(m["role"] == "user" for m in res["messages"]) == 1


def test_the_training_data_mode_samples_a_bare_plan_again(tasks, keys, pair):
    t, res = _solve(tasks, keys, pair[1], lambda turn, n, text:
                    text.split("<tool_call>")[0] if turn == 0 and n == 1 else text)
    assert res["generation"]["usable"] and res["generation"]["turns_rejected"] == {"plan_without_action": 1}
    assert "continued_after_plan" not in res

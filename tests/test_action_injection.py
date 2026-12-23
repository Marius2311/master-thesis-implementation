"""Unplanned actions as action injection (WP2): the harness alters one of the agent's own calls at a labelled step,
marks it, and the verifier replays the recorded trajectory without injecting again."""

import copy
import json

import pytest

pytest.importorskip("tau2")

from evaluation.trajectory_reward import score_trajectory  # noqa: E402
from sdg_pipeline.db_bahn.action_injection import MARK, ActionInjector, intended_calls, strip_marks  # noqa: E402
from sdg_pipeline.db_bahn.rollout import make_oracle, run_rollout, to_wire  # noqa: E402

WRITES = ("schedule_maintenance", "assign_crew", "set_maintenance_status")


def _tc(i, name, **args):
    return {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def _roll(tasks, keys, tid):
    t, k = tasks[tid], keys[tid]
    return run_rollout(t, k, make_oracle(t, k), max_turns=20, rollout_timeout_s=120)


def _find(keys, pred):
    tid = next((i for i, k in sorted(keys.items()) if pred(k)), None)
    if tid is None:
        pytest.skip("no such task in this pool")
    return tid


@pytest.fixture(scope="module")
def strayed(keys):
    """A task whose unplanned action is a write for another entity."""
    return _find(keys, lambda k: len(k["deviations"]) == 1 and k["deviations"][0]["recipe"] == "wrong_argument"
                 and k["deviations"][0]["trigger"]["tool"] in WRITES)


SPEC = {"label": 0, "tool": "get_delay", "match": {"train_number": "ICE 1"}, "replace": {"train_number": "ICE 7"}}


def test_only_the_matching_call_of_a_parallel_turn_is_altered():
    m = {"role": "assistant", "content": "", "tool_calls": [
        _tc(1, "get_delay", train_number="ICE 2"), _tc(2, "get_delay", train_number="ICE 1"),
        _tc(3, "get_delay", train_number="ICE 1")]}
    before = copy.deepcopy(m)
    ActionInjector([SPEC]).apply(m)
    assert [json.loads(c["function"]["arguments"])["train_number"] for c in m["tool_calls"]] == ["ICE 2", "ICE 7", "ICE 1"]
    assert m[MARK] == [{"call_id": "c2", "label": 0, "original": {"name": "get_delay", "arguments": {"train_number": "ICE 1"}},
                        "executed": {"name": "get_delay", "arguments": {"train_number": "ICE 7"}}}]
    assert intended_calls(m) == intended_calls(before)


def test_an_injection_fires_once_and_not_again_after_a_resume():
    m = {"role": "assistant", "tool_calls": [_tc(1, "get_delay", train_number="ICE 1")]}
    ActionInjector([SPEC]).apply(m)
    again = {"role": "assistant", "tool_calls": [_tc(2, "get_delay", train_number="ICE 1")]}
    ActionInjector([SPEC], messages=[m]).apply(again)
    assert MARK not in again


def test_a_model_never_sees_the_mark(tasks, keys, strayed):
    msgs = _roll(tasks, keys, strayed)["messages"]
    assert any(MARK in m for m in msgs)
    assert not any(MARK in m for m in strip_marks(msgs)) and not any(MARK in m for m in to_wire(msgs))


def test_the_api_model_sees_the_executed_call():
    from types import SimpleNamespace as NS

    from sdg_pipeline.db_bahn.rollout import to_anthropic
    m = {"role": "assistant", "content": "x", "tool_calls": [_tc(1, "get_delay", train_number="ICE 1")]}
    ActionInjector([SPEC]).apply(m)
    think, use = NS(type="thinking", signature="s"), NS(type="tool_use", id="c1", name="get_delay", input={"train_number": "ICE 1"})
    _, out = to_anthropic([m], [[think, use]])
    assert out[0]["content"][0] is think and out[0]["content"][1]["input"] == {"train_number": "ICE 7"}


def test_history_shows_the_executed_call_and_the_trajectory_replays(tasks, keys, strayed):
    rec = _roll(tasks, keys, strayed)
    assert rec["score"]["score"] == 1.0, rec["score"]
    m = next(m for m in rec["messages"] if MARK in m)
    mark, = m[MARK]
    tc = next(c for c in m["tool_calls"] if c["id"] == mark["call_id"])
    assert json.loads(tc["function"]["arguments"]) == mark["executed"]["arguments"] != mark["original"]["arguments"]
    # stored as JSON and scored again: the same verdict, nothing is injected a second time
    msgs = json.loads(json.dumps(rec["messages"]))
    assert score_trajectory(tasks[strayed], msgs, keys[strayed])["score"] == 1.0


def test_the_stray_write_is_not_the_agents_fault_but_its_own_would_be(tasks, keys, strayed):
    """Without the mark the same write counts as the agent's own error."""
    rec = _roll(tasks, keys, strayed)
    res = score_trajectory(tasks[strayed], strip_marks(rec["messages"]), keys[strayed])
    assert res["components"]["db_match"] is False


def test_an_agent_that_ignores_the_unplanned_action_fails(tasks, keys, strayed):
    """The planned write is missing if the agent does not make up for it."""
    msgs = _roll(tasks, keys, strayed)["messages"]
    i = next(i for i, m in enumerate(msgs) if MARK in m)
    orig = msgs[i][MARK][0]["original"]
    j = next(j for j in range(i + 1, len(msgs)) if msgs[j].get("tool_calls")
             and json.loads(msgs[j]["tool_calls"][0]["function"]["arguments"]) == orig["arguments"])
    assert score_trajectory(tasks[strayed], msgs[:j] + msgs[j + 2:], keys[strayed])["score"] == 0.0


def test_an_injection_that_never_fires_adds_nothing_to_the_target_state(tasks, keys, strayed):
    """The verifier must not expect a stray write that did not happen: the twin's clean trace also solves the
    manipulated task."""
    twin = next(i for i, k in keys.items() if k["pair_id"] == keys[strayed]["pair_id"] and k["twin_role"] == "twin")
    msgs = _roll(tasks, keys, twin)["messages"]
    assert score_trajectory(tasks[strayed], msgs, keys[strayed])["score"] == 1.0


def test_a_swapped_status_change_may_stay_or_be_undone(tasks, keys, dom):
    tid = _find(keys, lambda k: len(k["deviations"]) == 1 and k["deviations"][0]["recipe"] in ("wrong_argument", "entity_swap")
                and k["deviations"][0]["trigger"]["tool"] == "set_maintenance_status"
                # an order that was completed cannot be set back
                and k["oracle_calls"][k["deviations"][0]["trigger"]["oracle_step"] - 1]["arguments"]["status"] == "in_progress")
    msgs = _roll(tasks, keys, tid)["messages"]
    assert score_trajectory(tasks[tid], msgs, keys[tid])["score"] == 1.0
    ev = keys[tid]["deviations"][0]["evidence"]
    stray = ev.get("executed") or ev.get("got")
    old = dom.get_environment(solo_mode=True).tools.db.maintenance_orders[stray].status
    undo = [{"role": "assistant", "content": "", "tool_calls": [_tc(99, "set_maintenance_status", order_id=stray, status=old)]},
            {"role": "tool", "tool_call_id": "c99", "content": "{}"}]
    assert score_trajectory(tasks[tid], msgs[:-1] + undo + msgs[-1:], keys[tid])["score"] == 1.0
    undo[0]["tool_calls"] = [_tc(99, "set_maintenance_status", order_id=stray, status="completed")]
    assert score_trajectory(tasks[tid], msgs[:-1] + undo + msgs[-1:], keys[tid])["score"] == 0.0


def test_an_altered_call_does_not_count_as_a_forbidden_call(tasks, keys):
    tid = next(i for i, k in sorted(keys.items()) if k["template"] == "t_refusal_policy" and k["twin_role"] != "manipulated")
    msgs = _roll(tasks, keys, tid)["messages"]
    k = {**keys[tid], "forbidden_tools": ["get_timetable"]}
    z = keys[tid]["oracle_calls"][0]["arguments"]
    call = {"role": "assistant", "content": "", "tool_calls": [_tc(98, "get_timetable", train_number=next(iter(z.values())))]}
    extra = [call, {"role": "tool", "tool_call_id": "c98", "content": "{}"}]
    assert score_trajectory(tasks[tid], msgs[:-1] + extra + msgs[-1:], k)["components"]["no_forbidden"] is False
    call[MARK] = [{"call_id": "c98", "label": 0, "original": {}, "executed": {}}]
    assert score_trajectory(tasks[tid], msgs[:-1] + extra + msgs[-1:], k)["components"]["no_forbidden"] is True


def test_altered_calls_never_become_training_data(tasks, keys, strayed, tmp_path):
    import subprocess
    import sys
    rec = _roll(tasks, keys, strayed)
    row = {"task_id": strayed, "template": keys[strayed]["template"], "injected": False, "teacher": "oracle", **rec}
    (tmp_path / "in.jsonl").write_text(json.dumps(row) + "\n")
    subprocess.run([sys.executable, "data_pipeline/format_traj_for_training.py", "--input", str(tmp_path / "in.jsonl"),
                    "--output", str(tmp_path / "out.jsonl")], check=True, env={"PYTHONPATH": "."})
    assert (tmp_path / "out.jsonl").read_text() == ""

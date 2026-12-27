"""Corrections of 25 Dec 2026: the filter for the teacher's own mistakes, grading stored runs again, and the search for
tickets that always fail alike (docs/training-data.md §8)."""
import json

import pytest

pytest.importorskip("tau2")

from evaluation.label_check import mistakes, self_caused, usable  # noqa: E402
from evaluation.regrade import regrade  # noqa: E402
from evaluation.repeated_failures import repeated  # noqa: E402
from evaluation.trajectory_reward import score_trajectory  # noqa: E402

PLAN = ('<plan>\n1. get_delay(train) | expect: the delay with its cause\n2. get_maintenance_status(train) | expect: the vehicle id\n'
        '3. schedule_maintenance(vehicle id from step 2) | expect: a new order\n</plan>')


@pytest.fixture(scope="module")
def unknown_train(tasks, keys):
    tid = next(t for t, k in keys.items() if k["template"] == "t_refusal_nonexistent" and k["twin_role"] == "manipulated")
    return tasks[tid], keys[tid], keys[tid]["deviations"][0]["trigger"]["match"]["train_number"]


def _run(train, second, end=None):
    calls = [("get_delay", {"train_number": train}), second]
    error = json.dumps({"error": f"ValueError: Train '{train}' not found."})
    return [{"role": "system", "content": "s"}, {"role": "user", "content": "t"},
            {"role": "assistant", "content": PLAN, "tool_calls": [
                {"id": str(i), "type": "function", "function": {"name": n, "arguments": json.dumps(a)}} for i, (n, a) in enumerate(calls)]},
            *({"role": "tool", "tool_call_id": str(i), "content": error} for i in range(2)),
            {"role": "assistant", "content": '<check step="1">deviation: failure – not found</check>\n<check step="2">deviation: failure – not found</check>\n'
                                             '<revise from="3">\n3. nothing\n</revise>\n' + (end or f"{train} was not found, so nothing was scheduled.")}]


@pytest.mark.parametrize("second,kind", [
    (("get_maintenance_status", {"identifier": "{train}"}), "same_cause"),
    (("get_delay", {"train_number": "{train}"}), "own_error"),                           # the refused call once more
    (("get_maintenance_status", {"identifier": "ICE 1"}), "own_error"),                  # another, wrong id
    (("schedule_maintenance", {"vehicle_id": "{train}"}), "own_error"),                  # a change is never a lookup
])
def test_a_second_lookup_of_the_unknown_train_is_no_mistake(unknown_train, second, kind):
    _task, key, train = unknown_train
    name, args = second
    caused = self_caused(_run(train, (name, {k: v.replace("{train}", train) for k, v in args.items()})), key)
    assert [c["type"] for c in caused] == [kind]
    assert bool(mistakes({"self_caused": caused})) == (kind == "own_error")


def test_stored_attempts_are_graded_again(unknown_train):
    task, key, train = unknown_train
    msgs = _run(train, ("get_maintenance_status", {"identifier": train}), f"It is 12:00. {train} was not found, so nothing was scheduled.")
    old = {"kind": "free", "finish_reason": "final_answer", "solved": False, "accepted": False, "why_not": ["not_solved"], "score": {"score": 0.0},
           "self_caused": [{"type": "own_error", "turn": 0}], "n_unparsed_calls": 0, "rejected": [], "messages": msgs[1:]}
    record = {"task_id": "x", "template": "t", "messages": msgs, "attempts": [old, {**old, "finish_reason": "truncated"}],
              "generation": {"usable": False, "why_not": ["not_solved"]}}
    new = regrade(record, task, key)
    first, cut = new["attempts"]
    assert first["solved"] and first["accepted"] and first["why_not"] == [] and new["generation"]["usable"]
    assert not cut["solved"] and record["attempts"][0]["solved"] is False          # the input stays as it was
    assert usable({"messages": msgs, "score": score_trajectory(task, msgs, key)}, key) == []


def test_repeated_failures_need_the_same_result_nearly_every_time():
    def a(status, solved=False, finish="final_answer"):
        call = {"id": "1", "type": "function", "function": {"name": "set_maintenance_status", "arguments": json.dumps({"order_id": "WO-2026-1", "status": status})}}
        return {"kind": "free", "finish_reason": finish, "solved": solved, "accepted": solved, "why_not": [] if solved else ["not_solved"],
                "self_caused": [], "rejected": [], "n_unparsed_calls": 0, "score": {"components": {"db_match": solved}},
                "messages": [{"role": "assistant", "content": "x", "tool_calls": [call]}, {"role": "assistant", "content": "done"}]}
    rec = lambda *xs: {"task_id": "t", "attempts": list(xs)}   # noqa: E731
    text, n, done = repeated(rec(*[a("in_progress")] * 4, a("completed"), a("x", finish="turn_rejected")), [])
    assert (n, done) == (4, 5) and "set_maintenance_status(<id>, in_progress)" in text and "db_match" in text
    assert repeated(rec(a("in_progress"), a("in_progress"), a("completed"), a("completed")), []) is None
    assert repeated(rec(*[a("in_progress")] * 4, a("completed", solved=True)), []) is None


def test_no_ticket_asks_for_a_start_where_the_key_wants_the_end(tasks, keys):
    for tid, k in keys.items():
        if k["template"] == "t_goal_workshop":
            assert "going" not in tasks[tid]["ticket"]
        if k["template"] == "t_info_data_gap":
            assert "according to" not in tasks[tid]["ticket"]


def test_a_ticket_about_two_problems_does_not_ask_for_everything(tasks, keys):
    """The crew of these trains may lack a conductor too; "take care of everything" together with the standards (rule 8) asked for one."""
    texts = [tasks[t]["ticket"] for t, k in keys.items() if k["template"] == "t_goal_fault_and_driver"]
    assert texts and not any("everything" in t for t in texts)
    assert any("these two problems" in t for t in texts)

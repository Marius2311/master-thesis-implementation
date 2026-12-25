"""The text on lost training tickets (evaluation/lost_tickets.py)."""
import json

import pytest

pytest.importorskip("tau2")

from evaluation.lost_tickets import outcome, reasons, show  # noqa: E402


def _attempt(status, why=("not_solved",), caused=()):
    call = {"id": "1", "type": "function", "function": {"name": "set_maintenance_status", "arguments": json.dumps({"order_id": "WO-1", "status": status})}}
    return {"kind": "free", "why_not": list(why), "self_caused": [{"type": t, "turn": 0} for t in caused], "solved": not why, "rejected": [],
            "finish_reason": "final_answer", "score": {"components": {"asserts_pass": not why, "communicate": True}},
            "messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "", "tool_calls": [call]},
                         {"role": "tool", "tool_call_id": "1", "content": "Error: order WO-1 rejected"},
                         {"role": "assistant", "content": "WO-1 is done."}]}


KEY = {"oracle_calls": [{"name": "set_maintenance_status", "arguments": {"order_id": "WO-1", "status": "completed"}}]}
TASK = {"ticket": "Please get WO-1 going.", "evaluation_criteria": {"communicate_info": ["WO-1", "completed"]}}


def _record(*attempts):
    return {"task_id": "t", "template": "t", "messages": [{"role": "system", "content": "s"}], "attempts": list(attempts)}


def test_shows_expected_and_actual_change():
    text = "\n".join(show(_record(*[_attempt("in_progress")] * 3), KEY, TASK))
    assert "expected changes: set_maintenance_status(WO-1, completed)" in text
    assert "3x final_answer, failed: asserts_pass, changes: set_maintenance_status(WO-1, in_progress)" in text
    assert "missing words: completed" in text and "Error: order WO-1 rejected" in text and "answer: WO-1 is done." in text


def test_outcomes():
    assert outcome(_record(_attempt("x"))) == "never solved"
    assert outcome(_record(_attempt("x", why=()))) == "ok"
    assert outcome(_record(_attempt("x", why=(), caused=["own_error"]))) == "only with a mistake"


def test_reasons_of_an_attempt():
    a = _attempt("in_progress", caused=["own_error"])
    a["score"]["components"]["communicate"] = False
    assert reasons(a, ["WO-1", "WO-2026-77", "completed"]) == {"asserts_pass", "without <value>", "without completed", "own mistake: own_error"}
    assert reasons({**a, "finish_reason": "truncated"}, []) == {"truncated"}

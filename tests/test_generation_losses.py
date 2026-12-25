"""The report on lost training tickets (evaluation/generation_losses.py)."""
import pytest

pytest.importorskip("tau2")

from evaluation.generation_losses import REASONS, losses, outcome, slim  # noqa: E402


def _a(kind="free", why=(), caused=(), solved=None, unparsed=0, finish="final_answer"):
    solved = "not_solved" not in why if solved is None else solved
    return {"kind": kind, "why_not": list(why), "self_caused": [{"type": t, "turn": 1} for t in caused], "solved": solved,
            "accepted": solved, "n_unparsed_calls": unparsed, "finish_reason": finish, "rejected": []}


CASES = {
    "ok": [_a()],
    "no_free_run": [_a(why=["not_solved"]), _a("gated")],
    "own_mistake": [_a(caused=["own_error"])],
    "bad_checks": [_a(why=["format_invalid"]), _a("gated", why=["check_missed"])],
    "bad_format": [_a(why=["format_invalid"]), _a("gated", why=["not_solved"])],
    "never_solved": [_a(why=["not_solved"]), _a("gated", why=["not_solved"], finish="turn_rejected")],
    "error": [],
}


def _key(pair, deviation):
    return {"template": "t", "pair_id": pair, "goal_only": False, "expected_calls": 4,
            "deviations": [{"kind": "failure", "recipe": "r"}] if deviation else []}


@pytest.mark.parametrize("name", REASONS)
def test_every_task_gets_one_reason(name):
    assert outcome({"attempts": CASES[name]}) == name


def test_a_plan_gap_is_no_mistake():
    assert outcome({"attempts": [_a(caused=["plan_gap"])]}) == "ok"


def test_pairs_are_counted_like_in_the_training_sets():
    def pair(name, normal, deviation):
        return [slim({"task_id": name + s, "attempts": CASES[w], "wall_s": 60}, _key(name, s == "d"))
                for s, w in (("n", normal), ("d", deviation))]
    rows = pair("a", "ok", "ok") + pair("b", "ok", "never_solved") + pair("c", "no_free_run", "ok") + pair("d", "bad_format", "bad_checks")
    rows += pair("e", "ok", "ok")[:1]                 # its partner is still running
    text = losses(rows, window=4)
    assert "pairs: 2 of 4 complete in the main training set, 1 of them also" in text
    assert "1  lost: only the side with deviation failed" in text
    assert "1  lost: only the run for the outcome-only set is missing" in text
    assert "1  lost: both sides failed" in text
    assert "in 4 tasks in a row so far: 50%" in text      # e.g. both sides of pair d and the pair before


def test_nothing_finished():
    assert losses([]) == "no finished task yet"

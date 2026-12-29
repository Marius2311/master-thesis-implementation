"""Further teacher runs on the tickets of the main set (data_pipeline/follow_up_runs.py)."""
import json

import pytest

from data_pipeline.build_sft_variants import build
from data_pipeline.follow_up_runs import find_pool, tickets, with_extra
from tests.test_sft_variants import KEYS, _attempt, _record


def _pool(folder, texts, **splits):
    folder.mkdir()
    (folder / "tasks.json").write_text(json.dumps([{"id": t, "ticket": x} for t, x in texts.items()]))
    (folder / "split_tasks.json").write_text(json.dumps(splits))


def test_the_pool_must_hold_every_ticket_with_the_text_the_model_saw(tmp_path):
    seen = {"a": "Ticket A\n\n[Note]", "new": "Ticket N"}
    _pool(tmp_path / "pool_0", {"a": "Ticket A"}, dev=["d"])
    with pytest.raises(SystemExit, match="1 tickets are missing"):
        find_pool(seen, tmp_path)
    _pool(tmp_path / "pool_1", {"a": "Ticket A changed", "new": "Ticket N"})
    with pytest.raises(SystemExit, match="another text"):
        find_pool(seen, tmp_path)
    _pool(tmp_path / "pool_2", {"a": "Ticket A", "new": "Ticket N"}, dev=["a"])
    with pytest.raises(SystemExit, match="belong to dev"):
        find_pool(seen, tmp_path)
    _pool(tmp_path / "pool_10", {"a": "Ticket A", "new": "Ticket N"}, dev=["d"], sft_spare=["new"])
    _pool(tmp_path / "pool_10.part", {})
    assert find_pool(seen, tmp_path).name == "pool_10"


def test_further_free_runs_fill_the_outcome_only_set_and_leave_the_main_set_alone(tmp_path):
    good, lost = _attempt(), _attempt(why_not=["not_solved"], accepted=False)
    recs = [_record("a", good), _record("b", lost, _attempt("gated"))]
    before, man = build(recs, KEYS, [], 0.0)
    assert man["outcome_only_missing"] == ["b"] and before["outcome_only"]["train"] == []
    after, man = build(with_extra(recs, [_record("b", lost, _attempt(text="LATER"))]), KEYS, [], 0.0)
    assert after["full"] == before["full"] and man["outcome_only_missing"] == []
    b = [r for r in after["outcome_only"]["train"] if r["_meta"]["task_id"] == "b"]
    assert len(after["outcome_only"]["train"]) == 2 and b[0]["messages"][-1]["content"] == "LATER"
    for extra, why in (([_record("b", _attempt("gated"))], "steered"), ([_record("zz", good)], "not in the main"), ([_record("b", good)] * 2, "twice")):
        with pytest.raises(SystemExit, match=why):
            with_extra(recs, extra)
    for part in ("train", "val"):
        (tmp_path / f"full_{part}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in before["full"][part]))
    assert tickets(tmp_path) == {"a": "TASK", "b": "TASK"}

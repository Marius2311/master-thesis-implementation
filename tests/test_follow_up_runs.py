"""Further teacher runs on the tickets of the main set (data_pipeline/follow_up_runs.py)."""
import json

import pytest

from data_pipeline.build_sft_variants import build
from data_pipeline.follow_up_runs import check_texts, main_pool, numbered, tickets, with_extra
from tests.test_sft_variants import KEYS, _attempt, _record


def _pool(folder, texts, key="k", world="w", **splits):
    folder.mkdir(parents=True)
    (folder / "db.json").write_text(world)
    (folder / "tasks.json").write_text(json.dumps([{"id": t, "ticket": x, "evaluation_criteria": t} for t, x in texts.items()]))
    (folder / "answer_keys.json").write_text(json.dumps({t: {"template": "t_x", "key": key} for t in texts}))
    (folder / "split_tasks.json").write_text(json.dumps(splits))
    return folder


def test_every_ticket_gets_the_text_the_main_model_saw_and_nothing_is_dropped(tmp_path):
    # a: never changed. b: wording corrected later, the good pair was kept. c: corrected and run again. new: replacement ticket
    seen = {"a": "Ticket A\n\n[Note of the system, not part of the text above]\nx", "b": "Ticket B old", "c": "Ticket C new", "new": "Ticket N"}
    old = _pool(tmp_path / "night", {"a": "Ticket A", "b": "Ticket B old", "c": "Ticket C old"})
    texts = {"a": "Ticket A", "b": "Ticket B new", "c": "Ticket C new"}
    fill = tmp_path / "fill"
    _pool(fill / "pool_2", texts)
    _pool(fill / "pool_10", {**texts, "new": "Ticket N", "x": "Extra"}, dev=["d"], sft_extra_clean=["x"])
    (fill / "pool_11.part").mkdir()
    pools = [old, *numbered(fill)]
    assert [p.name for p in pools] == ["night", "pool_2", "pool_10"]
    said = main_pool(seen, pools, tmp_path / "out")
    now = {t["id"]: t["ticket"] for t in json.loads((tmp_path / "out/tasks.json").read_text())}
    assert now == {"a": "Ticket A", "b": "Ticket B old", "c": "Ticket C new", "new": "Ticket N", "x": "Extra"}
    assert "4 tickets" in said and "3 as in" in said and "1 in their earlier wording" in said and "t_x 1" in said
    before = (tmp_path / "out/tasks.json").read_bytes()
    main_pool(seen, pools, tmp_path / "out")
    assert (tmp_path / "out/tasks.json").read_bytes() == before


def test_a_ticket_without_its_exact_source_stops_everything(tmp_path):
    new = _pool(tmp_path / "pool_1", {"a": "A new"}, dev=["d"])
    out = tmp_path / "out"
    for name, seen, old, why in (
            ("n1", {"a": "A old", "z": "Z"}, {}, "1 tickets of the main set are missing"),
            ("n2", {"a": "A older"}, {}, "wording that no pool holds"),
            ("n3", {"a": "A old"}, {"key": "another"}, "1 of them only with another key"),
            ("n4", {"a": "A old"}, {"world": "another"}, "wording that no pool holds")):
        with pytest.raises(SystemExit, match=why):
            main_pool(seen, [_pool(tmp_path / name, {"a": "A old"}, **old), new], out)
    with pytest.raises(SystemExit, match="belong to dev"):
        main_pool({"a": "A new"}, [_pool(tmp_path / "pool_2", {"a": "A new"}, dev=["a"])], out)
    assert not out.exists()


def test_an_example_with_another_text_is_refused():
    row = lambda t, x: {"_meta": {"task_id": t}, "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": x}]}      # noqa: E731
    check_texts({"a": "A old"}, [row("a", "A old"), row("extra", "X")])
    with pytest.raises(SystemExit, match="another text"):
        check_texts({"a": "A old"}, [row("a", "A new")])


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

"""The SFT data of the two comparison models without plans and checks (data_pipeline/build_react_sft.py)."""
import json

import pytest

from data_pipeline.build_react_sft import build, replacements

KEYS = {"a__dev": {"template": "t1", "pair_id": "a", "twin_role": "manipulated", "deviations": [{"kind": "failure"}], "goal_only": False},
        "a": {"template": "t1", "pair_id": "a", "twin_role": "twin", "deviations": [], "goal_only": False},
        "b__dev": {"template": "t2", "pair_id": "b", "twin_role": "manipulated", "deviations": [{"kind": "failure"}], "goal_only": True},
        "b": {"template": "t2", "pair_id": "b", "twin_role": "twin", "deviations": [], "goal_only": True},
        "s": {"template": "t1", "pair_id": None, "twin_role": "none", "deviations": [], "goal_only": False},
        **{x: {"template": t, "pair_id": None, "twin_role": "none", "deviations": [], "goal_only": g}
           for x, t, g in (("x1", "t1", False), ("x2", "t3", True), ("x3", "t9", False))}}
MAIN, EXTRA = {"a__dev", "a", "b__dev", "b", "s"}, {"x1", "x2", "x3"}


def _record(tid, solved=True, **over):
    a = {"kind": "free", "accepted": solved, "n_unparsed_calls": 0,
         "messages": [{"role": "user", "content": tid}, {"role": "assistant", "content": f"DONE {tid}"}]}
    return {"task_id": tid, "teacher": "T", "harness": ["react"], "messages": [{"role": "system", "content": "REACT"}],
            "attempts": [{**a, "accepted": False}, a], **over}


def _ids(parts):
    return sorted(r["_meta"]["task_id"] for rows in parts.values() for r in rows)


def test_both_models_differ_only_in_the_tickets_with_a_deviation():
    out, man = build(MAIN, [_record(t) for t in MAIN | EXTRA], KEYS, EXTRA, [], 0.0)
    twins, clean = _ids(out["react_twins"]), _ids(out["react_clean"])
    assert twins == sorted(MAIN) and len(clean) == len(twins)
    # the same template where there is one, else the same class
    assert set(clean) - set(twins) == {"x1", "x2"} and set(twins) - set(clean) == {"a__dev", "b__dev"}
    rows = {v: {r["_meta"]["task_id"]: r["messages"] for r in out[v]["train"]} for v in out}
    assert all(rows["react_clean"][t] == rows["react_twins"][t] for t in ("a", "b", "s"))
    assert man["replaced_by_the_same_template"] == 1 and man["traces_per_variant"] == 5


def test_a_ticket_the_teacher_did_not_solve_takes_its_twin_along():
    out, man = build(MAIN, [_record(t, solved=t != "b__dev") for t in MAIN | EXTRA], KEYS, EXTRA, [], 0.0)
    assert _ids(out["react_twins"]) == ["a", "a__dev", "s"] and _ids(out["react_clean"]) == ["a", "s", "x1"]
    assert man["lost_with_deviation"] == 1


def test_the_model_with_deviations_alone_needs_no_extra_tickets():
    out, man = build(MAIN, [_record(t) for t in MAIN], KEYS, EXTRA, [], 0.0, ("react_twins",))
    both, _ = build(MAIN, [_record(t) for t in MAIN | EXTRA], KEYS, EXTRA, [], 0.0)
    assert list(out) == ["react_twins"] and man["traces_per_variant"] == 5
    assert out["react_twins"]["train"] == both["react_twins"]["train"]
    # trial: tickets that were not run yet are left out, and half a pair with them
    out, _ = build(MAIN, [_record(t) for t in ("a", "a__dev", "b")], KEYS, EXTRA, [], 0.0, ("react_twins",), partial=True)
    assert _ids(out["react_twins"]) == ["a", "a__dev"]


def test_a_few_missing_replacements_are_accepted_only_on_request_and_counted():
    recs = [_record(t) for t in MAIN | {"x1"}]
    with pytest.raises(SystemExit, match="1 clean tickets are missing"):
        build(MAIN, recs, KEYS, EXTRA, [], 0.0, ("react_clean",), may_miss=0.4)
    out, man = build(MAIN, recs, KEYS, EXTRA, [], 0.0, ("react_clean",), may_miss=0.5)
    assert _ids(out["react_clean"]) == ["a", "b", "s", "x1"] and man["not_replaced"] == 1


def test_gaps_are_named_and_never_filled_silently():
    with pytest.raises(SystemExit, match="clean tickets are missing"):
        replacements(["a__dev", "b__dev"], ["x1"], KEYS)
    with pytest.raises(SystemExit, match="were not run"):
        build(MAIN, [_record("a")], KEYS, EXTRA, [], 0.0)
    with pytest.raises(SystemExit, match="harness react"):
        build(MAIN, [_record(t, harness=[]) for t in MAIN], KEYS, EXTRA, [], 0.0)


def test_extra_clean_tickets_of_the_pool(data_dir):
    pytest.importorskip("tau2")
    from sdg_pipeline.db_bahn.gen_tasks import EXTRA as LISTS, SPLITS
    splits, keys, tasks = (json.loads((data_dir / f"{n}.json").read_text(encoding="utf-8")) for n in ("split_tasks", "answer_keys", "tasks"))
    ticket = {t["id"]: t["ticket"] for t in tasks}
    main = {i for s in SPLITS for i in splits[s]}
    for extra, base in LISTS.items():
        gone = [i for i in splits[base] if keys[i]["twin_role"] == "manipulated"]
        assert len(splits[extra]) == len(gone) and not set(splits[extra]) & main
        assert not any(keys[i]["deviations"] or keys[i]["pair_id"] for i in splits[extra])
        assert sum(keys[i]["goal_only"] for i in splits[extra]) == sum(keys[i]["goal_only"] for i in gone)
        assert not {ticket[i] for i in splits[extra]} & {ticket[i] for i in main}
    assert not set(splits["rl_extra_clean"]) & set(splits["sft_extra_clean"])

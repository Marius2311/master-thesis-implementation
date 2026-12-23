"""The SFT data of all variants from one generation run (data_pipeline/build_sft_variants.py), on hand-written records."""
import copy
import json

import pytest

from data_pipeline.build_sft_variants import build, select, to_messages

SYS = {"role": "system", "content": "SYS"}


def _call(i, **args):
    return {"id": f"c{i}", "type": "function", "function": {"name": "close_order", "arguments": json.dumps(args)}}


def _attempt(kind="free", why_not=(), self_caused=(), accepted=True, text="DONE", altered=False, unparsed=0):
    first = {"role": "assistant", "content": "<plan>P</plan>", "tool_calls": [_call(0, order="A"), _call(1, order="B")]}
    if altered:
        first["injected_action"] = [{"call_id": "c1", "label": 0, "original": {}, "executed": {}}]
    return {"kind": kind, "why_not": list(why_not), "accepted": accepted, "solved": accepted, "n_unparsed_calls": unparsed,
            "self_caused": [{"turn": t, "type": ty, "reported": True, "revised": True} for t, ty in self_caused],
            "messages": [{"role": "user", "content": "TASK"}, first,
                         {"role": "tool", "tool_call_id": "c0", "content": "{}"},
                         {"role": "tool", "tool_call_id": "c1", "content": "{}"},
                         {"role": "assistant", "content": text}]}


def _record(tid, *attempts):
    return {"task_id": tid, "template": "t_x", "teacher": "T", "messages": [SYS], "attempts": list(attempts)}


KEYS = {"a": {"pair_id": "p", "twin_role": "manipulated", "deviations": [{"kind": "failure"}]},
        "b": {"pair_id": "p", "twin_role": "twin", "deviations": []},
        "s": {"twin_role": "none", "deviations": []}}


def test_each_variant_selects_its_own_trace():
    gap, own = [(0, "plan_gap")], [(0, "own_error")]
    att = [_attempt(accepted=False, why_not=["not_solved"]),
           _attempt(why_not=["format_invalid"], self_caused=own),       # solved, but the checks are wrong
           _attempt("gated", self_caused=gap), _attempt("recovery", self_caused=own), _attempt("clean")]
    # without the share of mistakes, the full method trains on exactly the trace of injected_only
    assert [select(att, v) for v in ("outcome_only", "full", "injected_only", "mistake")] == [1, 4, 4, 3]
    assert select(att[:3], "full") is None and select(att[:3], "mistake") is None
    # a gated run was steered by the checks, so the outcome-only variant never takes it
    assert select([_attempt("gated")], "outcome_only") is None
    assert select([_attempt(unparsed=1), _attempt()], "outcome_only") == 1
    assert select([_attempt(self_caused=[(0, "unknown_tool")]), _attempt("clean")], "full") == 1


def test_only_a_reported_and_revised_mistake_is_an_example():
    a = _attempt("student_mistake", self_caused=[(0, "own_error")])
    assert select([a], "mistake") == 0
    a["self_caused"][0]["revised"] = False
    assert select([a], "mistake") is None
    assert select([_attempt(self_caused=[(0, "own_error"), (0, "unknown_tool")])], "mistake") is None
    assert select([_attempt(self_caused=[(0, "plan_gap")])], "mistake") is None


def _pool(n_single, n_pairs, own=True):
    keys, recs = {}, []
    for i in range(n_single):
        keys[f"s{i:03}"] = {"twin_role": "none", "deviations": []}
    for i in range(n_pairs):
        keys[f"m{i:03}"] = {"pair_id": f"p{i}", "twin_role": "manipulated", "deviations": [{"kind": "failure"}]}
        keys[f"t{i:03}"] = {"pair_id": f"p{i}", "twin_role": "twin", "deviations": []}
    mistake = _attempt("recovery", self_caused=[(0, "own_error")])
    return keys, [_record(t, _attempt(), *([mistake] if own else [])) for t in keys]


def test_mistakes_reach_their_share_and_never_enter_a_twin_pair():
    keys, recs = _pool(60, 20)                       # every task has a repaired mistake, the twins too
    out, man = build(recs, keys, [], 0.1, 0.2)
    assert man["mistakes"] == {"target_share": 0.2, "share": 0.2, "examples": 20, "available": 60,
                               "by_source": {"teacher": 20}}
    rows = {v: {r["_meta"]["task_id"]: r for part in p.values() for r in part} for v, p in out.items()}
    differ = {t for t in rows["full"] if rows["full"][t]["messages"] != rows["injected_only"][t]["messages"]}
    shown = {t for t, r in rows["full"].items() if r["_meta"]["self_caused"]}
    assert differ == shown and len(shown) == 20 and all(t.startswith("s") for t in shown)
    assert not any(r["_meta"]["self_caused"] for r in rows["injected_only"].values())
    assert rows["full"].keys() == rows["injected_only"].keys() == rows["outcome_only"].keys()
    assert build(recs[::-1], keys, [], 0.1, 0.2)[0] == out


def test_mistakes_of_the_student_come_from_their_own_file():
    keys, recs = _pool(8, 1, own=False)
    extra = [{"task_id": t, "attempts": [_attempt("student_mistake", why_not=["not_solved"], accepted=False),
                                         _attempt("student_mistake", self_caused=[(0, "own_error")])]}
             for t in ("s001", "t000", "unknown")]
    out, man = build(recs, keys, [], 0.0, 0.2, extra)
    # two examples are wanted, one task without a twin has one: the manifest shows the gap
    assert man["mistakes"]["examples"] == 1 and man["mistakes"]["share"] == 0.1
    assert man["mistakes"]["by_source"] == {"student": 1} and man["tasks_kept"] == 10
    assert [r["_meta"]["task_id"] for r in out["full"]["train"] if r["_meta"]["self_caused"]] == ["s001"]
    assert build(recs, keys, [], 0.0, 0.0, extra)[1]["mistakes"]["examples"] == 0


def test_masks():
    m = to_messages(SYS, _attempt(altered=True), "full")
    assert m[2]["mask"] == {"calls": [1]} and "injected_action" not in m[2]
    assert m[2]["tool_calls"][0]["function"]["arguments"] == {"order": "A"}
    assert to_messages(SYS, _attempt(altered=True), "outcome_only")[2]["mask"] == {"calls": [1]}
    wrong = _attempt(self_caused=[(0, "own_error")], altered=True)
    assert to_messages(SYS, wrong, "full")[2]["mask"] == {"all_but_checks": True}
    assert to_messages(SYS, wrong, "outcome_only")[2]["mask"] == {"calls": [1]}
    assert not any("mask" in x for x in to_messages(SYS, _attempt(self_caused=[(0, "plan_gap")]), "full"))


def test_same_tasks_in_every_variant_and_only_whole_pairs():
    good = _attempt()
    recs = [_record("s", good), _record("a", good), _record("b", good)]
    out, man = build(recs, KEYS, [], 0.0)
    assert {v: [r["_meta"]["task_id"] for r in p["train"]] for v, p in out.items()} == dict.fromkeys(out, ["a", "b", "s"])
    assert man["pairs_kept"] == 1 and man["not_in_a_pair"] == 1 and man["variants"]["full"]["traces"] == 3
    # one variant has no trace of one twin: the pair leaves every variant
    recs[2] = _record("b", _attempt(self_caused=[(0, "plan_gap")]))
    out, man = build(recs, KEYS, [], 0.0)
    assert all([r["_meta"]["task_id"] for r in p["train"]] == ["s"] for p in out.values())
    assert man["dropped_no_trace"] == {"full": 1, "injected_only": 1} and man["dropped_partner_missing"] == 1
    # a pair of which only one twin was generated yet
    assert build(recs[:2], KEYS, [], 0.0)[1]["tasks_kept"] == 1


def test_validation_share_keeps_pairs_together_and_is_deterministic():
    keys, recs = {}, []
    for i in range(200):
        for role in ("manipulated", "twin"):
            keys[f"{i}{role}"] = {"pair_id": f"p{i}", "twin_role": role, "deviations": []}
            recs.append(_record(f"{i}{role}", _attempt()))
    out, _ = build(copy.deepcopy(recs), keys, [], 0.1)
    val = {v: [r["_meta"]["pair_id"] for r in p["val"]] for v, p in out.items()}
    assert val["full"] == val["injected_only"] == val["outcome_only"] and 10 < len(val["full"]) < 80
    assert all(val["full"].count(p) == 2 for p in val["full"])
    assert build(recs[::-1], keys, [], 0.1)[0] == out


def test_input_without_attempts_is_refused():
    with pytest.raises(SystemExit, match="--generation"):
        build([{"task_id": "s", "messages": []}], KEYS, [], 0.0)


def test_generation_report_counts_mistakes_and_a_harness_error():
    from evaluation.generation_report import report
    keys = {**KEYS, "x": {"deviations": []}}
    good = {**_record("a", _attempt(why_not=["not_solved"], accepted=False, self_caused=[(0, "own_error")]),
                      _attempt("recovery", self_caused=[(0, "own_error")])), "usage": {"completion_tokens": 100},
            "generation": {"usable": True, "why_not": []}}
    for a in good["attempts"]:
        a["rejected"] = [{"turn": 1, "reasons": ["missing_check"]}]
    broken = {"task_id": "x", "template": "t", "messages": [], "finish_reason": "error:KeyError: x"}
    rep = report([good, broken], keys, 50)
    assert rep["usable"] == 1 and rep["usable_with_deviation"] == "1/1" and rep["usable_by_kind"] == {"failure": "1/1"}
    assert rep["why_not_usable"] == {"harness_error": 1} and rep["turns_rejected"] == {"missing_check": 2}
    assert rep["tasks_with_self_caused"]["own_error"] == {"seen": 1, "in_a_usable_trace": 1}
    assert rep["tokens_per_second"] == 2
    # the builder counts the broken record as a task without a trace
    _, man = build([broken], {"x": {"twin_role": "none"}}, [], 0.0)
    assert man["tasks_in"] == 1 and man["tasks_kept"] == 0

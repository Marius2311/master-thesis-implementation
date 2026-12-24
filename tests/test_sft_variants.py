"""The SFT data of all variants from one generation run (data_pipeline/build_sft_variants.py), on hand-written records."""
import copy
import json

import pytest

from agent_format.harness import FINAL_CHECK, NOTE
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
    own, slip = [(0, "own_error")], [(0, "unknown_tool")]
    att = [_attempt(accepted=False, why_not=["not_solved"]),
           _attempt(why_not=["format_invalid"]),                        # solved, but the checks are wrong
           _attempt("gated", self_caused=slip), _attempt(self_caused=own), _attempt("clean")]
    assert [select(att, v) for v in ("outcome_only", "full")] == [1, 4]
    # a mistake of the teacher never enters the full data, not even a repaired one
    assert select(att[:4], "full") is None
    # a plan that had to be revised after a correct result is no mistake
    assert select([_attempt(self_caused=[(0, "plan_gap")])], "full") == 0
    # a gated run was steered by the checks, so the outcome-only variant never takes it
    assert select([_attempt("gated")], "outcome_only") is None
    assert select([_attempt(unparsed=1), _attempt()], "outcome_only") == 1


def test_only_an_altered_call_is_masked():
    m = to_messages(SYS, _attempt(altered=True))
    assert m[2]["mask"] == {"calls": [1]} and "injected_action" not in m[2]
    assert m[2]["tool_calls"][0]["function"]["arguments"] == {"order": "A"}
    # outcome only: a mistake of the teacher gives loss, because this variant does not know which step was wrong
    assert not any("mask" in x for x in to_messages(SYS, _attempt(self_caused=[(0, "own_error")])))


def test_same_tasks_in_every_variant_and_only_whole_pairs():
    good = _attempt()
    recs = [_record("s", good), _record("a", good), _record("b", good)]
    out, man = build(recs, KEYS, [], 0.0)
    assert {v: [r["_meta"]["task_id"] for r in p["train"]] for v, p in out.items()} == dict.fromkeys(out, ["a", "b", "s"])
    assert man["pairs_kept"] == 1 and man["not_in_a_pair"] == 1 and man["variants"]["full"]["traces"] == 3
    # one variant has no trace of one twin: the pair leaves every variant
    recs[2] = _record("b", _attempt(self_caused=[(0, "own_error")]))
    out, man = build(recs, KEYS, [], 0.0)
    assert all([r["_meta"]["task_id"] for r in p["train"]] == ["s"] for p in out.values())
    assert man["dropped_no_trace"] == {"full": 1} and man["dropped_partner_missing"] == 1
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
    assert val["full"] == val["outcome_only"] and 10 < len(val["full"]) < 80
    assert all(val["full"].count(p) == 2 for p in val["full"])
    assert build(recs[::-1], keys, [], 0.1)[0] == out


def test_notes_and_the_final_check_reach_the_data_as_the_model_saw_them():
    a = _attempt()
    a["messages"][2][NOTE] = "STATUS"
    a["messages"] += [{"role": "user", "content": FINAL_CHECK}, {"role": "assistant", "content": "AGAIN"}]
    out, man = build([{**_record("s", a), "harness": ["plan_status", "final_check"]}], KEYS, [], 0.0)
    first, second = out["full"]["train"]
    # two stretches: the template drops the reasoning before the last user message, so each is trained where it was written
    assert first["messages"][-1]["content"] == "DONE" and second["messages"][-1]["content"] == "AGAIN"
    assert second["messages"][:len(first["messages"])] == first["messages"]
    assert [r["_meta"]["part"] for r in (first, second)] == [1, 2] and first["_meta"]["parts"] == 2
    assert first["messages"][3]["content"] == "{}\n\n[Note of the system, not part of the text above]\nSTATUS"
    assert first["messages"][4]["content"] == "{}" and not any(NOTE in m for m in second["messages"])
    assert man["variants"]["full"]["traces"] == 1 and man["variants"]["full"]["rows"] == 2
    assert man["harness"] == ["final_check", "plan_status"]
    with pytest.raises(SystemExit, match="different harness"):
        build([{**_record("a", a), "harness": ["plan_status"]}, _record("b", _attempt())], KEYS, [], 0.0)
    with pytest.raises(SystemExit, match="drop_thinking"):
        build([{**_record("s", a), "harness": ["drop_thinking"]}], KEYS, [], 0.0)


def test_the_setup_of_the_prompt_round_becomes_flags():
    from evaluation.harness_selection import rollout_flags
    from ops.lib.setup_flags import setup_flags
    for changes in ([], ["prompt_A", "plan_status", "final_check"]):
        setup = {"sampling": "t0.6", "changes": changes, "rollout_flags": rollout_flags("t0.6", changes)}
        flags = setup_flags(setup)
        assert flags[:2] == ["--temperature", "0.6"] and ("--harness" in flags) == bool(changes)
    with pytest.raises(ValueError, match="this version of the code"):
        setup_flags({**setup, "sampling": "t1.0"})
    with pytest.raises(ValueError, match="format_fix"):
        setup_flags({**setup, "changes": ["format_fix"]})


def test_a_setup_that_may_harm_the_teacher_needs_a_decision(tmp_path, monkeypatch):
    from ops.lib.setup_flags import check_large_model
    monkeypatch.delenv("SETUP_DECIDED", raising=False)
    result = tmp_path / "result.json"
    for large in (None, {"passed": True, "why": ""}):
        result.write_text(json.dumps({"large_model": large}))
        check_large_model(tmp_path / "chosen.json")
    result.write_text(json.dumps({"large_model": {"passed": False, "why": "-8 points"}}))
    with pytest.raises(ValueError, match="Marius decides"):
        check_large_model(tmp_path / "chosen.json")
    monkeypatch.setenv("SETUP_DECIDED", "1")
    check_large_model(tmp_path / "chosen.json")


def test_input_without_attempts_is_refused():
    with pytest.raises(SystemExit, match="--generation"):
        build([{"task_id": "s", "messages": []}], KEYS, [], 0.0)


def test_generation_report_counts_mistakes_and_a_harness_error():
    from evaluation.generation_report import report
    keys = {**KEYS, "x": {"deviations": []}}
    good = {**_record("a", _attempt(why_not=["not_solved"], accepted=False, self_caused=[(0, "own_error")]),
                      _attempt("clean")), "usage": {"completion_tokens": 100},
            "generation": {"usable": True, "why_not": []}}
    for a in good["attempts"]:
        a["rejected"] = [{"turn": 1, "reasons": ["missing_check"]}]
    broken = {"task_id": "x", "template": "t", "messages": [], "finish_reason": "error:KeyError: x"}
    rep = report([good, broken], keys, 50)
    assert rep["usable"] == 1 and rep["usable_with_deviation"] == "1/1" and rep["usable_by_kind"] == {"failure": "1/1"}
    assert rep["why_not_usable"] == {"harness_error": 1} and rep["turns_rejected"] == {"missing_check": 2}
    assert rep["tasks_with_self_caused"]["own_error"] == {"seen": 1, "demonstration": 1}
    assert rep["tokens_per_second"] == 2
    # the builder counts the broken record as a task without a trace
    _, man = build([broken], {"x": {"twin_role": "none"}}, [], 0.0)
    assert man["tasks_in"] == 1 and man["tasks_kept"] == 0

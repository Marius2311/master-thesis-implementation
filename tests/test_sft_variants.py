"""The SFT data of all variants from one generation run (data_pipeline/build_sft_variants.py), on hand-written records."""
import copy
import json
import re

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


def test_only_whole_pairs_and_the_main_set_does_not_depend_on_the_ablation():
    good = _attempt()
    recs = [_record("s", good), _record("a", good), _record("b", good)]
    out, man = build(recs, KEYS, [], 0.0)
    assert {v: [r["_meta"]["task_id"] for r in p["train"]] for v, p in out.items()} == dict.fromkeys(out, ["a", "b", "s"])
    assert man["pairs_kept"] == 1 and man["not_in_a_pair"] == 1 and man["variants"]["full"]["traces"] == 3
    assert man["outcome_only_missing"] == []
    # no free run solved one twin: the main set keeps the pair, only the outcome-only set waits for further runs
    recs[2] = _record("b", _attempt(why_not=["not_solved"], accepted=False), _attempt("gated"))
    out, man = build(recs, KEYS, [], 0.0)
    assert {v: [r["_meta"]["task_id"] for r in p["train"]] for v, p in out.items()} == {"full": ["a", "b", "s"], "outcome_only": ["s"]}
    assert man["pairs_kept"] == 1 and man["outcome_only_missing"] == ["b"]
    # one twin has no demonstration: the pair leaves both
    recs[2] = _record("b", _attempt(self_caused=[(0, "own_error")]))
    out, man = build(recs, KEYS, [], 0.0)
    assert all([r["_meta"]["task_id"] for r in p["train"]] == ["s"] for p in out.values())
    assert man["dropped_no_trace"] == 1 and man["dropped_partner_missing"] == 1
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


def test_the_frozen_setup_becomes_flags_and_another_prompt_or_setup_is_refused():
    from evaluation.harness_selection import rollout_flags
    from agent_format.prompt import prompt_sha
    from ops.lib.setup_flags import FROZEN, setup_flags
    setup = json.loads(FROZEN.read_text(encoding="utf-8"))
    assert setup_flags(setup) == rollout_flags("t0.6", ["plan_first"])       # also checks both fingerprints
    aids = ["plan_status", "final_check"]
    assert setup_flags({**setup, "changes": aids, "rollout_flags": rollout_flags("t0.6", aids),
                        "ticket_note_sha": prompt_sha("")})[-2:] == ["--harness", ",".join(aids)]
    for change, why in (({"sampling": "t1.0"}, "this version of the code"), ({"changes": ["format_fix"]}, "format_fix"),
                        ({"prompt_sha": "v1-0"}, "system prompt"), ({"ticket_note_sha": "v1-0"}, "behind the ticket")):
        with pytest.raises(ValueError, match=why):
            setup_flags({**setup, **change})


def test_react_keeps_the_sampling_and_the_domain_and_loses_everything_about_plans():
    """The comparison models of docs/training-data.md, §6: only the plan and check format may differ from the method."""
    from agent_format.harness import PLAN_FIRST, REACT_BLOCK, parse_aids, ticket_message
    from agent_format.prompt import FORMAT_BLOCK
    from ops.lib.setup_flags import FROZEN, setup_flags
    from sdg_pipeline.db_bahn.rollout import system_prompt
    from sdg_pipeline.db_bahn.tau2_domain import get_environment
    setup = json.loads(FROZEN.read_text(encoding="utf-8"))
    ours, react = setup_flags(setup), setup_flags(setup, react=True)
    assert react[-2:] == ["--harness", "react"] and react[:-2] == ours[:-2]
    env, (own, plain) = get_environment(solo_mode=True), (parse_aids(f[-1]) for f in (ours, react))
    full, prompt = system_prompt(env, True, own), system_prompt(env, True, plain)
    assert prompt == full.replace(FORMAT_BLOCK, REACT_BLOCK) and "## How things belong together" in prompt
    assert ticket_message("ticket", plain) == {"role": "user", "content": "ticket"}
    assert ticket_message("ticket", own)["content"].endswith(PLAN_FIRST)
    assert not re.search(r"</?(plan|check|revise)\b|expect:|\bplan_mismatch\b", prompt)
    with pytest.raises(ValueError, match="react"):
        parse_aids("plan_first,react")


def test_the_rl_pool_shows_the_ticket_as_every_rollout_does():
    pytest.importorskip("pandas")
    from agent_format.harness import NOTE, opening_note, wire_view
    from ops.lib.setup_flags import frozen_aids
    from training_pipeline.build_grpo_pool import _row
    row = _row({"id": "a", "ticket": "Do it."}, {}, 0, "SYSTEM", [], {})
    aids = frozen_aids()
    assert row["prompt"][1:] == wire_view([{"role": "user", "content": "Do it.", NOTE: opening_note(aids)}], aids)
    assert json.loads(row["extra_info"]["task"])["ticket"] == "Do it."


def test_the_configs_sample_like_the_frozen_setup():
    import yaml

    from ops.lib.setup_flags import FROZEN
    flags = json.loads(FROZEN.read_text(encoding="utf-8"))["rollout_flags"]
    chosen = {k.lstrip("-").replace("-", "_"): float(v) for k, v in zip(flags[::2], flags[1::2], strict=True) if k != "--harness"}
    config = FROZEN.parent
    generation = yaml.safe_load((config / "pipeline_config.yaml").read_text(encoding="utf-8"))["trajectory"]
    val = yaml.safe_load((config / "grpo_db_bahn.yaml").read_text(encoding="utf-8"))["base"]["val"]
    assert {k: generation[k] for k in chosen} == chosen
    assert {k: val[k] for k in ("temperature", "top_p", "top_k")} == {k: chosen[k] for k in ("temperature", "top_p", "top_k")}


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

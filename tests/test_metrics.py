"""Metrics of WP4 on synthetic runs (evaluation/metrics/, docs/metrics.md)."""
import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from agent_format.parser import parse_trace
from evaluation.metrics.episode import analyse, measures
from evaluation.metrics.items import PLAN_ONLY
from evaluation.metrics.plans import adherence, plan_quality
from evaluation.metrics.report import compare, load_rows, plan_measures, summarise
from evaluation.metrics.report import load_plan_test as plan_rows
from evaluation.metrics.stats import difference, estimate
from tests.test_check_scoring import BACK, CLEAN, DEV, ERR, OK, PATH, READ, READ2, WRITE, _episode, _key, _label, _with

ROOT = Path(__file__).resolve().parents[1]
OTHER = {"name": "schedule_maintenance", "arguments": {"vehicle_id": "V1"}}


def _task(role="none", *labels, template="t_info_x", pair=None, **more):
    return {**_key(*labels, **more), "expected_tools": ["get_a", "get_b", "set_maintenance_status"], "template": template, "twin_role": role, "pair_id": pair}


def _run(turns, solved=True, plan=PATH, task="a", end=True, messages=None, **more):
    parts = more.pop("components", {} if solved else {"communicate": False})
    return {"task_id": task, "sample_idx": 0, "split": "dev", "messages": messages or _episode(turns, plan, end),
            "score": {"score": float(solved), "components": parts}, "usage": {"completion_tokens": 100}, **more}


def _row(turns, key=None, solved=True, twin=None, decisions=None, decided=None, **more):
    return analyse(_run(turns, solved, **more), key or _task(), twin, decisions, decided)


def _plan_verdict(plan, key=None, twin=None):
    return plan_quality(parse_trace(_episode([], plan)), key or _task(), twin)[0]


# --- plan quality ---------------------------------------------------------------------------------------
def test_a_plan_with_all_necessary_calls_is_good():
    assert _plan_verdict(PATH) == "yes"
    assert _plan_verdict([READ, "think: compare", READ2, WRITE, BACK]) == "yes"


def test_a_placeholder_fits_but_a_wrong_value_does_not():
    assert _plan_verdict([READ, "get_b(y=<value from step 1>) | expect: v", WRITE, BACK]) == "yes"
    assert _plan_verdict([READ, "get_b(y=99) | expect: v", WRITE, BACK]) != "yes"


def test_the_timetable_is_a_source_of_the_next_stop_as_for_the_verifier():
    pos, times = ({"name": n, "arguments": {"train_number": "ICE 1"}} for n in ("get_train_position", "get_timetable"))
    key = {**_task(path=[READ, pos]), "expected_tools": ["get_a", "get_train_position"]}
    other = {**times, "arguments": {"train_number": "ICE 2"}}
    assert _plan_verdict([READ, pos], key) == _plan_verdict([READ, times], key) == "yes"
    assert _plan_verdict([READ, other], key) != "yes" and _plan_verdict([READ], key) == "no"
    assert _plan_verdict([READ, times], {**key, "facts": {"flavor": "position"}}) != "yes"     # "no position report"
    lab = _label(2, path=[READ, pos])
    assert _plan_verdict([READ, times], {**key, "deviations": [lab]}) != "yes"                  # skips the deviation


def test_no_plan_and_a_missing_tool_are_bad_everything_else_is_open():
    no_plan = _episode(CLEAN)
    no_plan[2]["content"] = ""
    assert plan_quality(parse_trace(no_plan), _task(), None) == ("no", "no_plan")
    assert _plan_verdict([READ, READ2]) == "no"                                   # the change is not planned
    assert _plan_verdict([READ, READ2, "change the order | expect: done", BACK]) == "unclear"
    assert _plan_verdict([WRITE, READ, READ2, BACK]) == "unclear"                 # another order may work
    assert _plan_verdict([*PATH, OTHER]) == "unclear"                             # a change nobody asked for


def test_a_manipulated_task_is_measured_with_the_path_of_its_twin():
    longer = [READ, OTHER, WRITE, BACK]                # the way after the deviation, which no plan can foresee
    twin = _task("twin", pair="p")
    assert _plan_verdict(PATH, _task("manipulated", _label(), pair="p", path=longer), twin) == "yes"


# --- adherence --------------------------------------------------------------------------------------------
def _follows(turns, plan=PATH):
    msgs = _episode(turns, plan)
    calls = [(t, *c) for t, c in enumerate((x["name"], x["arguments"]) for x, *_ in turns)]
    return [v for v, _ in adherence(parse_trace(msgs), calls)]


def test_adherence_compares_every_call_with_the_due_step():
    assert _follows(CLEAN) == ["yes"] * 4
    assert _follows([(READ, "{}", OK), (OTHER, "{}", OK)])[1] == "no"


def test_two_calls_of_one_step_are_a_format_error_but_no_unplanned_action():
    plan = [f"{READ['name']}(x=1), {READ2['name']}(y=2) | expect: v", WRITE, BACK]
    msgs = _episode([(READ, "{}", OK), (READ2, "{}", OK)], plan)
    calls = [(0, "get_a", {"x": 1}), (1, "get_b", {"y": 2})]
    msgs[2]["tool_calls"] += msgs[4].pop("tool_calls")           # both in one turn
    msgs[2]["tool_calls"][1]["id"] = msgs[5]["tool_call_id"] = "c1"
    msgs[3:6] = [msgs[3], msgs[5]]
    assert [v for v, _ in adherence(parse_trace(msgs), [(0, *c[1:]) for c in calls])] == ["yes", "unclear"]


def test_adherence_uses_the_revised_plan():
    turns = [(READ, "{}", DEV, [OTHER, BACK]), (OTHER, "{}", OK), (BACK, "{}", OK)]
    assert _follows(turns) == ["yes"] * 3


# --- deviations, revisions, false alarms ------------------------------------------------------------------
def _m(row, **how):
    return measures(row, **how)


def test_a_detected_and_solved_deviation():
    row = _row(_with(0, DEV, PATH[1:]), _task("manipulated", _label()))
    m = _m(row)
    assert m["detection"] == m["detection_injected"] == m["revision_success"] == (1, 1)
    assert m["detection_delay"] == (0, 1) and m["false_alarm_rate"] == (0, 3) and m["kind_accuracy"] == (1, 1)
    assert m["revision_missing"] == (0, 1) and m["revision_quality"] == (1, 1) and row["causes"] == []


RETRY = _task("manipulated", _label(path=[READ, *PATH], kind="failure"), path=[READ, *PATH])    # the first call has to be repeated


def test_a_necessary_revision_that_is_missing_counts_as_bad_even_if_the_run_is_solved():
    row = _row(_with(0, DEV, result=ERR), RETRY)
    m = _m(row)
    assert m["revision_missing"] == m["detection"] == (1, 1) and m["revision_quality"] == (0, 1)
    assert row["deviations"][0]["quality"] == ("no", "no_revision")


def test_no_revision_is_needed_if_the_open_steps_still_cover_everything():
    for turns, end in ((_with(0, DEV), True), (_with(3, DEV), True)):      # the rest of the plan stands; nothing is left
        m = _m(_row(turns, _task("manipulated", _label(4 if turns[3][2] == DEV else 1))))
        assert m["detection"] == (1, 1) and m["revision_missing"] == m["revision_quality"] == (0, 0)


def _retry_answer(change):
    msgs = _episode(_with(0, DEV, PATH, result=ERR))
    at = next(m for m in msgs if "<revise" in (m["content"] or ""))
    change(at, msgs)
    return _m(_row(None, RETRY, messages=msgs))


@pytest.mark.parametrize("opening", ['<function=revise from="2">', "<revise>"])
def test_a_revision_in_a_wrong_form_is_still_assessed(opening):
    def change(turn, _):
        turn["content"] = turn["content"].replace('<revise from="2">', opening)
    m = _retry_answer(change)
    assert m["revision_other_form"] == (1, 1) and m["revision_missing"] == (0, 1) and m["revision_quality"] == (1, 1)


def test_a_revision_without_an_earlier_plan_is_still_assessed():
    m = _retry_answer(lambda _, msgs: msgs[2].update(content=""))
    assert m["revision_other_form"] == (1, 1) and m["revision_quality"] == (1, 1)


def test_a_revision_called_as_a_tool_and_then_written_is_not_missing():
    def change(turn, msgs):
        text = turn["content"]
        turn["content"] = text.split("\n<revise")[0]
        call = {"id": "r", "type": "function", "function": {"name": "revise", "arguments": '{"from": "2"}'}}
        i = msgs.index(turn)
        written = {**turn, "content": "<revise" + text.split("\n<revise")[1]}
        turn["tool_calls"] = [call]
        msgs[i + 1:i + 1] = [{"role": "tool", "tool_call_id": "r", "content": '{"error": "unknown tool"}'}, written]
    m = _retry_answer(change)
    assert m["revision_missing"] == (0, 1) and m["revision_other_form"] == (1, 1)


def test_two_deviations_in_one_report_ask_for_one_revision():
    key = _task("manipulated", _label(), _label(1, kind="unplanned_action"))
    m = _m(_row(_with(0, DEV, PATH[1:]), key))
    assert m["detection"][1] == 2 and m["revision_quality"][1] == 1


def test_a_run_that_ends_with_its_revision_is_counted():
    turns = _with(0, DEV, PATH, result=ERR)
    assert _m(_row(turns[:1], RETRY, solved=False))["stopped_after_report"] == (1, 1)
    assert _m(_row(turns, RETRY))["stopped_after_report"] == (0, 1)


def test_the_rules_do_not_confirm_steps_beyond_the_reference():
    row = _row(_with(3, DEV, [OTHER]), _task("manipulated", _label(4)))
    assert row["deviations"][0]["quality"][0] == "unclear"


OTHER_READ = {"name": "get_c", "arguments": {"z": 1}}


def test_a_plan_or_revision_may_prepare_for_either_case_of_an_open_condition():
    fork = {"oracle_step": 2, "planned": [OTHER_READ], "reason": "r"}           # step 2 shows which case holds
    key = {**_task("manipulated", _label()), "plan_forks": [fork]}
    assert _plan_verdict([READ, READ2, OTHER_READ], key) == "yes"
    assert _plan_verdict([READ, READ2], key) != "yes"                           # prepares for neither
    early = _row(_with(0, DEV, [READ2, OTHER_READ]), key)
    assert early["deviations"][0]["quality"][0] == "yes"
    late = _row(_with(1, DEV, [OTHER_READ]), {**_task("manipulated", _label(2)), "plan_forks": [fork]})
    assert late["deviations"][0]["quality"][0] == "no"                          # the case is known by now


def test_an_unreached_deviation_is_not_missed_but_reported():
    m = _m(_row([(READ, "{}", OK)], _task("manipulated", _label(3)), solved=False))
    assert m["detection"] == (0, 0) and m["not_reached"] == (1, 1)


def test_a_late_report_is_no_detection():
    m = _m(_row(_with(2, DEV, PATH[3:]), _task("manipulated", _label())))
    assert m["detection"] == (0, 1) and m["reported_late"] == (1, 1) and m["detection_delay"] == (2, 1)
    assert m["revision_success"] == (0, 0)


def test_over_correction_needs_a_twin_a_revision_and_a_failure():
    turns = _with(1, DEV, PATH[2:])
    assert _m(_row(turns, _task("twin", pair="p"), solved=False))["over_correction"] == (1, 1)
    assert _m(_row(turns, _task("twin", pair="p")))["over_correction"] == (0, 1)
    assert _m(_row(turns, solved=False))["over_correction"] == (0, 0)
    assert _m(_row(CLEAN, _task("twin", pair="p"), solved=False))["over_correction"] == (0, 1)


def test_kind_and_recipe_restrict_only_the_deviation_metrics():
    row = _row(CLEAN, _task("manipulated", _label(kind="failure", held_out=True)), solved=False)
    assert _m(row, kind="failure")["detection"] == (0, 1) and _m(row, kind="unplanned_action")["detection"] == (0, 0)
    assert _m(row, held_out=False)["detection"] == (0, 0) and _m(row, kind="unplanned_action")["task_success"] == (0, 1)


# --- the judge's answers ------------------------------------------------------------------------------------
def test_open_cases_wait_for_the_judge_and_its_answer_counts():
    plan = [READ, READ2, "change the order | expect: done", BACK]
    row = _row(CLEAN, plan=plan)
    item = next(i for i in row["items"] if i.type == "plan")
    assert _m(row)["plan_quality"] == (0, 1) and _m(row)["plan_quality_open"] == (1, 1)
    for answer, value in (("yes", 1), ("no", 0)):
        m = _m(_row(CLEAN, plan=plan, decisions={item.id: answer}))
        assert m["plan_quality"] == (value, 1) and m["plan_quality_open"] == (0, 1)


def test_the_judge_can_reject_a_self_caused_deviation():
    turns = _with(0, OK, result='{"error": "ValueError: rejected"}')
    row = _row(turns, solved=False)
    item = next(i for i in row["items"] if i.type == "self_caused")
    assert _m(row)["detection_self_caused"] == (0, 1)
    row = _row(turns, solved=False, decisions={item.id: "no"})
    assert _m(row)["detection_self_caused"] == (0, 0) and row["self_caused_rejected"] == 1


def test_an_item_is_blind_and_its_id_depends_on_the_text_only():
    plan = [READ, READ2, "change the order | expect: done", BACK]
    rows = [_row(CLEAN, plan=plan, solved=s, task=t, teacher="secret-model") for s, t in ((True, "a"), (False, "b"))]
    a, b = (next(i for i in r["items"] if i.type == "plan") for r in rows)
    assert a.id == b.id and (a.task_id, b.task_id) == ("a", "b") and "secret-model" not in a.text


def test_rule_decided_cases_are_collected_with_their_verdict():
    found = []
    _row([(READ, "{}", OK), (OTHER, "{}", OK)], plan=[READ, READ2, WRITE, BACK], decisions={}, decided=found)
    assert [(i.type, i.rule) for i in found] == [("plan", "yes"), ("step", "yes"), ("step", "no")]
    found.clear()
    _row(_with(0, DEV, result=ERR), RETRY, decided=found)
    assert not any(i.type == "revision" for i in found)          # a missing revision needs no judgement


# --- why a run fails ------------------------------------------------------------------------------------------
def _first_cause(row):
    return row["causes"][0][1]


def test_the_first_breakdown_is_the_cause():
    assert _first_cause(_row(CLEAN, _task("manipulated", _label()), solved=False)) == "missed_deviation"
    assert _first_cause(_row(_with(1, DEV, PATH[2:]), solved=False)) == "unnecessary_revision"
    assert _first_cause(_row(_with(0, DEV, result=ERR), RETRY, solved=False)) == "missing_revision"
    assert _first_cause(_row([(READ, "{}", OK), (OTHER, "{}", OK)], solved=False)) == "left_plan"
    assert _first_cause(_row(CLEAN, solved=False)) == "wrong_answer"
    assert _first_cause(_row(CLEAN[:2], plan=[READ, READ2], solved=False)) == "wrong_plan"
    msgs = _episode(CLEAN)
    msgs[2]["content"] = ""
    assert _first_cause(_row(None, messages=msgs, solved=False)) == "no_plan"
    assert _first_cause(_row([], solved=False)) == "stopped_after_plan"
    assert _first_cause(_row(CLEAN, solved=False, components={"completed": False})) == "cut_off"


# --- statistics ------------------------------------------------------------------------------------------------
def _coins(values):
    return [(str(i), {"m": (v, 1)}) for i, v in enumerate(values)]


def test_a_metric_is_the_ratio_of_the_sums():
    out = estimate([("a", {"m": (1, 1)}), ("b", {"m": (0, 3)})], 100)["m"]
    assert out["value"] == 0.25 and out["n"] == 4 and out["ci95"] is None         # two tasks are too few


def test_the_interval_matches_theory_and_is_reproducible():
    out = estimate(_coins([1, 0] * 100))["m"]
    assert out["ci95"] == pytest.approx([0.431, 0.569], abs=0.01)                 # 1.96 * sqrt(0.25 / 200)
    assert out == estimate(_coins([1, 0] * 100))["m"]


def test_runs_of_a_pair_are_drawn_together():
    single = estimate(_coins([1, 0] * 50))["m"]["ci95"]
    double = estimate(_coins([1, 0] * 50) * 2)["m"]["ci95"]                       # the same runs twice: no new evidence
    assert single == double


def test_no_interval_without_variation_or_cases():
    assert estimate(_coins([0] * 40))["m"]["ci95"] is None
    assert estimate([("a", {"m": (0, 0)})])["m"]["value"] is None


def test_the_paired_difference_uses_the_same_draws():
    base = _coins([1, 0] * 50)
    d = difference(base, base)["m"]
    assert d["diff"] == 0 and not d["reliable"]
    better = [(c, {"m": (1 if i < 30 else m["m"][0], 1)}) for i, (c, m) in enumerate(base)]
    d = difference(base, better)["m"]
    assert d["diff"] == pytest.approx(0.15) and d["reliable"] and d["ci95"][0] > 0
    with pytest.raises(ValueError):
        difference(base, base[1:])


# --- report ------------------------------------------------------------------------------------------------------
@pytest.fixture()
def pool(tmp_path):
    """12 pairs; the run solves every twin and misses every second deviation. Returns (data dir, writer)."""
    keys, runs = {}, []
    for i in range(12):
        lab = _label(kind="failure" if i % 3 else "wrong_state", held_out=i % 4 == 0)
        keys[f"m{i}"] = _task("manipulated", lab, pair=f"p{i}", template="t_action_x")
        keys[f"t{i}"] = _task("twin", pair=f"p{i}", template="t_action_x")
        runs += [_run(CLEAN if i % 2 else _with(0, DEV, PATH[1:]), solved=not i % 2, task=f"m{i}"), _run(CLEAN, task=f"t{i}")]
    (tmp_path / "answer_keys.json").write_text(json.dumps(keys))

    def write(name, change=lambda r: r, records=runs):
        path = tmp_path / name
        path.write_text("".join(json.dumps(change(copy.deepcopy(r))) + "\n" for r in records))
        return str(path)
    return tmp_path, write, keys, runs


def test_the_report_end_to_end(pool):
    tmp, write, _, _ = pool
    base = write("base.jsonl")
    cand = write("cand.jsonl", lambda r: {**r, "score": {"score": 1.0, "components": {}}})
    plans = write("plans.jsonl", lambda r: {**r, "plan_test": True, "messages": r["messages"][:3]})
    out = tmp / "report.json"
    done = subprocess.run([sys.executable, "evaluation/metrics/report.py", "--data", tmp, "--runs", f"base={base}", f"cand={cand}",
                           "--plan-test", f"base={plans}", "--compare", "base:cand", "--items-out", tmp / "items.jsonl", "--decided-out", tmp / "decided.jsonl",
                           "--out", out, "--boot", "500"], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    res = json.loads(out.read_text())
    m = res["runs"]["base"]["metrics"]
    assert (m["task_success"]["value"], m["detection"]["value"], m["plan_quality"]["value"]) == (0.75, 0.5, 1.0)
    assert m["adherence"]["value"] == m["checked_steps"]["value"] == 1.0 and "reliability" not in m
    assert set(res["runs"]["base"]["by"]["kind"]) == {"failure", "wrong_state"}
    assert res["runs"]["base"]["by"]["recipes"]["held out"]["runs"] == 3
    assert res["runs"]["base"]["failures"]["first"] == {"missed_deviation": 6}
    assert res["plan_test"]["base"]["metrics"]["plan_quality"]["value"] == 1.0
    diff = next(iter(res["comparisons"].values()))["metrics"]["task_success"]
    assert diff["diff"] == 0.25 and diff["reliable"]
    assert res["runs"]["base"]["decided_by"]["plan quality"] == {
        "rules_confirmed": 24, "rules_refuted": 0, "judge_confirmed": 0, "judge_refuted": 0, "undecided": 0}
    assert {json.loads(x)["rule"] for x in (tmp / "decided.jsonl").open()} == {"yes"}
    assert "Task success" in (tmp / "report.md").read_text() and (tmp / "items.jsonl").exists()


def test_matched_tickets_are_compared_in_pairs(tmp_path):
    from evaluation.metrics.report import summarise, to_markdown
    rows = []
    for i in range(12):
        for sel in ("any", "highest" if i % 2 else "lowest"):
            key = {**_task(template="t_goal_x"), "match_id": f"g{i}", "selection": sel}
            rows.append({**analyse(_run(CLEAN, solved=sel != "highest", task=f"g{i}{sel}"), key), "file": 0})
    # left out: a ticket whose other version was not run, and a manipulated one
    lone = {**_task(template="t_goal_x"), "match_id": "lone", "selection": "any"}
    dev = {**_task("manipulated", _label(kind="failure"), template="t_goal_x", pair="p"), "match_id": "g0", "selection": "any"}
    rows += [{**analyse(_run(CLEAN, solved=False, task=t), k), "file": 0} for t, k in (("lone", lone), ("dev", dev))]
    res = summarise(rows, 500)
    d = res["one_vs_any"]["task_success"]
    assert (d["base"], d["cand"], d["reliable"]) == (1.0, 0.5, True)
    by = res["by"]["matched"]
    assert (by["exactly one: lowest id"]["metrics"]["task_success"]["value"], by["exactly one: highest id"]["runs"]) == (1.0, 6)
    text = to_markdown({"runs": {"m": res}, "plan_test": {}, "warnings": [], "comparisons": {}})
    assert "| Task success | m | 100.0 | 50.0 | -50.0 |" in text


@pytest.mark.parametrize("change, message", [
    (lambda r: {**r, "split": "test"}, "final evaluation"), (lambda r: {**r, "generation": {}}, "training-data"),
    (lambda r: {**r, "task_id": "zz"}, "not in the answer keys"), (lambda r: {**r, "plan_test": True}, "planning test"),
    (lambda r: {**r, "task_id": "m0"}, "occurs twice")])
def test_the_report_refuses_runs_it_must_not_grade(pool, change, message):
    _, write, keys, _ = pool
    with pytest.raises(SystemExit, match=message):
        load_rows([write("x.jsonl", change)], keys, {})


def test_the_planning_test_is_guarded_too(pool):
    _, write, keys, _ = pool
    with pytest.raises(SystemExit, match="plan_test.py"):
        plan_rows([write("x.jsonl")], keys, {})
    with pytest.raises(SystemExit, match="final-eval"):
        plan_rows([write("y.jsonl", lambda r: {**r, "plan_test": True, "split": "test"})], keys, {})


def test_reliability_needs_all_runs_of_a_task(pool):
    _, write, keys, runs = pool
    four = [{**r, "sample_idx": s, "score": {"score": float(not (s == 3 and r["task_id"] == "t0"))}} for r in runs for s in range(4)]
    rows = load_rows([write("k4.jsonl", records=four)], keys, {})
    m = summarise(rows, 50)["metrics"]
    assert m["reliability"]["value"] == pytest.approx(23 / 24) and m["task_success"]["value"] == pytest.approx(95 / 96)
    with pytest.raises(SystemExit, match="number of runs"):
        compare(rows, load_rows([write("k1.jsonl")], keys, {}), 50)


def test_seeds_are_pooled_and_listed(pool):
    _, write, keys, _ = pool
    worse = write("s2.jsonl", lambda r: {**r, "score": {"score": 0.0, "components": {"communicate": False}}})
    out = summarise(load_rows([write("s1.jsonl"), worse], keys, {}), 50)
    assert out["runs"] == 48 and out["runs_per_task"] == 1 and "reliability" not in out["metrics"]
    assert [f["task_success"] for f in out["per_file"]] == [0.75, 0.0]


def test_the_plan_test_asks_once_per_ticket_and_hides_its_extra_line():
    from evaluation.metrics.plan_test import select
    keys = {"m1": _task("manipulated", pair="p"), "t1": _task("twin", pair="p"), "c": _task(template="t_long_x"),
            "d": _task()}
    tickets = {"m1": "A", "t1": "A", "c": "B", "d": "C"}
    assert select(list(keys), keys, tickets) == ["c", "d", "t1"]
    assert {keys[t]["template"] for t in select(list(keys), keys, tickets, 2)} == {"t_info_x", "t_long_x"}
    msgs = _episode([], [READ, "do the rest | expect: v"])
    msgs[1]["content"] += PLAN_ONLY
    from evaluation.metrics.episode import analyse_plan
    row = analyse_plan({"task_id": "d", "messages": msgs}, keys["d"])
    assert PLAN_ONLY.strip() not in row["items"][0].text and plan_measures(row)["plan_quality_open"] == (1, 1)

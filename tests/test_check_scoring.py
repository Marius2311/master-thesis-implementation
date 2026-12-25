"""Step-by-step scoring of the checks (evaluation/check_scoring.py, WP3; docs/check-scoring.md)."""
import copy
import json
import re

import pytest

from evaluation.check_scoring import combined_reward, score_checks

READ = {"name": "get_a", "arguments": {"x": 1}}
READ2 = {"name": "get_b", "arguments": {"y": 2}}
WRITE = {"name": "set_maintenance_status", "arguments": {"order_id": "W1", "status": "in_progress"}}
BACK = {"name": "get_b", "arguments": {"y": 3}}
PATH = [READ, READ2, WRITE, BACK]
ERR = '{"error": "ValueError: rejected"}'


def _step(n, call):
    args = ", ".join(f"{k}={v!r}" for k, v in call["arguments"].items())
    return f"{n}. {call['name']}({args}) | expect: the value"


def _plan(calls, first=1):
    return "\n".join(_step(first + i, c) if isinstance(c, dict) else f"{first + i}. {c}" for i, c in enumerate(calls))


def _episode(turns, plan=PATH, end=True):
    """turns: (call, result, check of this call, revision or None). The check opens the next turn."""
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    text = f"<plan>\n{_plan(plan)}\n</plan>"
    for i, (call, result, check, *rev) in enumerate(turns):
        fn = {"name": call["name"], "arguments": json.dumps(call["arguments"])}
        msgs += [{"role": "assistant", "content": text, "tool_calls": [{"id": "c0", "type": "function", "function": fn}]},
                 {"role": "tool", "tool_call_id": "c0", "content": result}]
        text = f'<check step="{i + 1}">{check}</check>'
        if rev and rev[0]:
            text += f'\n<revise from="{i + 2}">\n{_plan(rev[0], i + 2)}\n</revise>'
    return msgs + [{"role": "assistant", "content": text + "\nDone."}] if end else msgs


def _key(*labels, forks=(), path=PATH):
    return {"oracle_calls": path, "deviations": list(labels), "plan_forks": list(forks)}


def _label(step=1, kind="wrong_state", detect=None, path=PATH, **more):
    c = path[step - 1]
    return {"kind": kind, "recipe": "x", "source": "injected", "detect_oracle_step": detect or step,
            "delay": (detect or step) - step, "evidence": {}, "held_out": False, "subtlety": "subtle",
            "trigger": {"oracle_step": step, "tool": c["name"], "match": c["arguments"]}, **more}


OK, DEV = "ok", "deviation: wrong_state – odd value"
CLEAN = [(READ, "{}", OK), (READ2, "{}", OK), (WRITE, "{}", OK), (BACK, "{}", OK)]


def _with(i, check, rev=None, result=None):
    t = list(CLEAN)
    t[i] = (t[i][0], result or t[i][1], check, rev)
    return t


def _results(out):
    return [s["result"] for s in out["steps"]]


# --- the four outcomes of a check ---------------------------------------------------------------------
def test_a_detected_deviation_and_its_revision():
    out = score_checks(_episode(_with(0, DEV, PATH[1:])), _key(_label()), True)
    d = out["deviations"][0]
    assert _results(out) == ["TP", "TN", "TN", "TN"] and out["check_score"] == 1.0
    assert (d["status"], d["latency_turns"], d["latency_calls"], d["exact_step"]) == ("detected", 0, 0, True)
    assert (d["revised"], d["revision_from"], d["stated_kind"], d["reference_rest"]) == (True, 2, "wrong_state", 1)


def test_a_missed_deviation():
    out = score_checks(_episode(CLEAN), _key(_label()), False)
    assert _results(out) == ["FN", "TN", "TN", "TN"] and out["deviations"][0]["status"] == "missed"
    assert (out["miss_rate"], out["false_alarm_rate"], out["check_score"]) == (1.0, 0.0, 0.25)


def test_a_false_alarm_records_the_unnecessary_revision():
    out = score_checks(_episode(_with(1, DEV, PATH[2:])), _key(), True)
    assert _results(out) == ["TN", "FP", "TN", "TN"] and out["check_score"] == 1 - 0.5 / 4
    assert out["false_alarms"] == [{"turn": 2, "step": 2, "item": None, "stated_kind": "wrong_state", "revised": True,
                                    "revision_from": 3}]


def test_a_late_report_counts_as_missed_but_is_no_false_alarm():
    out = score_checks(_episode(_with(2, DEV, PATH[3:])), _key(_label()), True)
    d = out["deviations"][0]
    assert (d["status"], d["latency_turns"], d["latency_calls"]) == ("late", 2, 2)
    assert _results(out) == ["FN", "TN", "open", "TN"] and out["check_score"] == 0.25 and out["n_late"] == 1


def test_a_deviation_that_shows_later_is_in_time_when_it_shows():
    key = _key(_label(1, detect=2))
    out = score_checks(_episode(_with(1, DEV, PATH[2:])), key, True)
    assert _results(out) == ["TN", "TP", "TN", "TN"] and out["deviations"][0]["latency_turns"] == 0
    assert _results(score_checks(_episode(CLEAN), key, True)) == ["TN", "FN", "TN", "TN"]


def test_a_trigger_without_arguments_means_the_first_call_of_its_tool():
    lab = _label(2, trigger={"oracle_step": 2, "tool": "get_b", "match": {}})
    assert _results(score_checks(_episode(_with(1, DEV, PATH[2:])), _key(lab), True)) == ["TN", "TP", "TN", "TN"]
    # and an error of another call is not mistaken for a rejection with such a trigger
    lab = _label(4, "failure", recipe="rejected_proposal", trigger={"oracle_step": 4, "tool": "get_z", "match": {}})
    out = score_checks(_episode([(READ, ERR, "deviation: failure – x")]), _key(lab), False)
    assert out["deviations"][0]["status"] == "not_reached" and out["n_self_caused"] == 1


@pytest.mark.parametrize("first, results", [('{"id": "E7"}', ["TN", "FN", "TN"]), ('{"id": "E1"}', ["TN", "TN", "FN"])])
def test_an_earlier_read_reveals_the_deviation_only_if_it_shows_the_entity(first, results):
    lab = _label(2, detect=3, evidence={"type": "observation", "entity": {"id": "E7"}}, path=[READ, READ2, READ])
    turns = [(READ, first, OK), (READ2, '{"id": "E7"}', OK), (READ, '{"id": "E7"}', OK)]
    out = score_checks(_episode(turns, [READ, READ2, READ]), _key(lab, path=[READ, READ2, READ]), True)
    assert _results(out) == results


def test_the_kind_never_changes_the_score():
    outs = [score_checks(_episode(_with(0, f"deviation: {k}", PATH[1:])), _key(_label()), True)
            for k in ("wrong_state – x", "failure – x", "something is odd")]
    assert {o["check_score"] for o in outs} == {1.0}


# --- the weights ---------------------------------------------------------------------------------------
def test_both_one_sided_agents_reach_the_same_score_over_a_pair():
    always = [(c, r, DEV, PATH[i + 1:]) for i, (c, r, _) in enumerate(CLEAN)]
    pair = {name: [score_checks(_episode(t), k, True)["check_score"] for k in (_key(_label()), _key())]
            for name, t in (("ok", CLEAN), ("deviation", always))}
    assert pair == {"ok": [0.25, 1.0], "deviation": [0.75, 0.5]}


def test_a_broken_format_earns_nothing():
    msgs = _episode(CLEAN)
    msgs[4]["content"] = ""        # the first check is missing
    out = score_checks(msgs, _key(), True)
    assert out["check_score"] == 0.0 and out["check_score_ungated"] == 1.0 and out["n_checked"] == 3
    assert _results(out)[0] == "unchecked"
    assert combined_reward(1.0, 1.0, False) == 0.0 and combined_reward(0.0, 1.0, True) == 0.5


def test_giving_up_before_the_deviation_does_not_pay():
    short = _episode(CLEAN[:1])
    key = _key(_label(3, "failure"))
    gave_up, solved = (score_checks(short, key, s) for s in (False, True))
    assert gave_up["deviations"][0]["status"] == "not_reached" and gave_up["check_score"] == 0.25
    assert solved["check_score"] == 1.0            # another way to the solution is no mistake
    assert gave_up["fn"] == 0                      # and no missed deviation in the detection metrics either


def test_silence_earns_nothing():
    msgs = [{"role": "user", "content": "u"}, {"role": "assistant", "content": "Not possible."}]
    assert score_checks(msgs, _key(), False)["check_score"] == 0.0
    assert score_checks(msgs, _key(), True)["check_score"] == 1.0


def test_a_cut_off_last_step_is_not_scored():
    out = score_checks(_episode(CLEAN[:2], end=False), _key(), False)
    assert _results(out) == ["TN", "not_checkable"]


def test_checks_of_think_steps_are_not_scored():
    plan = [READ, "think: compare | expect: a result", *PATH[1:]]
    msgs = _episode([CLEAN[0]], plan)
    msgs[-1]["content"] = '<check step="1">ok</check>\n<check step="2">deviation: wrong_state – hm</check>\nDone.'
    out = score_checks(msgs, _key(), True)
    assert out["n_steps"] == 1 and out["fp"] == 0


def test_a_report_with_a_wrong_step_number_is_still_a_false_alarm_or_a_detection():
    msgs = _episode(CLEAN)
    msgs[4]["content"] = f'<check step="7">{DEV}</check>'
    clean, dev = (score_checks(msgs, k, True) for k in (_key(), _key(_label())))
    assert _results(clean)[0] == "FP" and clean["n_checked"] == 3 and clean["steps"][0]["displaced"]
    assert _results(dev)[0] == "TP" and dev["deviations"][0]["exact_step"] is False and dev["fp"] == 0
    assert clean["check_score"] == dev["check_score"] == 0.0             # the wrong number breaks the format


# --- deviations the agent causes itself -------------------------------------------------------------------
@pytest.mark.parametrize("check, result", [("deviation: failure – rejected", "TP"), (OK, "FN")])
def test_an_own_error_is_a_deviation(check, result):
    t = [((READ), "{}", OK), ({"name": "get_b", "arguments": {"y": 9}}, ERR, check, PATH[1:] if result == "TP" else None)]
    out = score_checks(_episode(t), _key(), False)
    assert _results(out) == ["TN", result] and out["n_self_caused"] == 1
    assert score_checks(_episode(t), _key(), False, self_caused=False)["steps"][1]["result"] == "open"   # ablation A2


def test_an_error_the_plan_expects_is_open():
    plan = [READ, "get_b(y=2) | expect: not found"]
    assert _results(score_checks(_episode([CLEAN[0], (READ2, ERR, OK)], plan), _key(), True)) == ["TN", "open"]


WRONG = {"name": "set_maintenance_status", "arguments": {"order_id": "W2", "status": "in_progress"}}


def test_only_the_first_wrong_change_is_labelled():
    other = {"name": "set_maintenance_status", "arguments": {"order_id": "W3", "status": "in_progress"}}
    out = score_checks(_episode([CLEAN[0], (WRONG, "{}", OK), (other, "{}", OK)]), _key(), False)
    assert [(s["why"], s["result"]) for s in out["steps"][1:]] == [("wrong_write", "FN"), ("consequence", "open")]


def test_a_wrong_change_after_a_missed_deviation_is_its_consequence():
    out = score_checks(_episode([CLEAN[0], (WRONG, "{}", OK)]), _key(_label()), False)
    assert [s["result"] for s in out["steps"]] == ["FN", "open"] and out["n_self_caused"] == 0
    seen = score_checks(_episode([(READ, "{}", DEV, PATH[1:]), (WRONG, "{}", OK)]), _key(_label()), False)
    assert [s["result"] for s in seen["steps"]] == ["TP", "FN"]          # noticed, then a new mistake


def test_setting_a_wrong_status_back_is_a_repair():
    undo = {"name": "set_maintenance_status", "arguments": {"order_id": "W2", "status": "planned"}}
    out = score_checks(_episode([CLEAN[0], (WRONG, "{}", "deviation: unplanned_action – wrong order", [undo]), (undo, "{}", OK)]),
                       _key(), False)
    assert [(s["why"], s["result"]) for s in out["steps"][1:]] == [("wrong_write", "TP"), ("undoes_change", "open")]


def test_a_second_order_is_a_wrong_change():
    order = {"name": "schedule_maintenance", "arguments": {"vehicle_id": "V1", "maintenance_type": "repair"}}
    out = score_checks(_episode([(order, "{}", OK), (order, "{}", OK)], [order, order]), _key(path=[order]), False)
    assert _results(out) == ["TN", "FN"]


def test_another_read_is_no_deviation():
    other = {"name": "get_c", "arguments": {}}
    assert _results(score_checks(_episode([(other, "{}", OK)], [other]), _key(), True)) == ["TN"]


# --- where the right verdict depends on the agent's plan ------------------------------------------------------
FORK = {"oracle_step": 1, "reason": "r", "planned": [WRITE]}
IF = 'if it is open: set_maintenance_status(order_id="W1", status="in_progress"), otherwise: nothing | expect: done'
FREE = 'set_maintenance_status(order_id="W1") where allowed | expect: done'
THINK = "think: may it be changed? | expect: yes or no"


@pytest.mark.parametrize("plan, check, result", [
    ([READ, WRITE], OK, "FN"), ([READ, WRITE], DEV, "TP"),          # planned without a condition
    ([READ, IF], OK, "TN"), ([READ, IF], DEV, "FP"),                 # the plan covers the case
    ([READ, FREE], OK, "open"), ([READ, FREE], DEV, "open"),         # a condition in free words
    ([READ, THINK, WRITE], OK, "open"), ([READ], OK, "open"),        # still to be decided, or not planned at all
])
def test_a_condition_of_the_ticket(plan, check, result):
    path = [READ]
    msgs = _episode([(READ, "{}", check)], plan)
    assert _results(score_checks(msgs, _key(forks=[FORK], path=path), True)) == [result]


@pytest.mark.parametrize("plan, result", [([READ, WRITE], "FN"), ([READ, IF], "open")])
def test_an_injected_plan_mismatch_counts_only_if_the_plan_does_not_cover_it(plan, result):
    lab = _label(1, "plan_mismatch", planned=[WRITE], path=[READ])
    out = score_checks(_episode([(READ, "{}", OK)], plan), _key(lab, path=[READ]), True)
    assert _results(out) == [result] and out["check_score"] == (0.25 if result == "FN" else 1.0)


def test_repairing_an_incomplete_plan_is_no_false_alarm():
    """The plan forgot the change; saying so and adding it is right. The same report without a repair is not."""
    dev = "deviation: plan_mismatch – the change is missing"
    short = [READ, READ2]
    good = _episode([(READ, "{}", dev, PATH[1:]), *CLEAN[1:]], short)
    assert score_checks(good, _key(), True)["steps"][0]["why"] == "plan_had_to_change"
    same = _episode([(READ, "{}", dev, PATH[1:]), *CLEAN[1:]])
    assert _results(score_checks(same, _key(), True))[0] == "FP"


@pytest.mark.parametrize("result, why", [('{"total_hits": 0, "hits": []}', "empty_result"),
                                         ('{"total_hits": 12, "hits": [1, 2]}', "truncated_result")])
def test_a_result_that_leaves_the_question_open(result, why):
    out = score_checks(_episode(_with(1, DEV, PATH[2:], result)), _key(), True)
    assert (out["steps"][1]["result"], out["steps"][1]["why"]) == ("open", why)
    assert _results(score_checks(_episode(_with(1, OK, None, result)), _key(), True))[1] == "TN"


# --- on the real task pool -----------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def pool_pairs(tasks, keys):
    """The first pair per kind (one deviation, no condition), run by the scripted reference agent."""
    from sdg_pipeline.db_bahn.rollout import make_oracle, run_rollout
    out = {}
    for tid, k in sorted(keys.items()):
        labs = k["deviations"]
        if len(labs) != 1 or labs[0]["kind"] in out or k["plan_forks"] or labs[0]["recipe"] == "rejected_proposal":
            continue
        twin = next(i for i, x in keys.items() if x["pair_id"] == k["pair_id"] and i != tid)
        out[labs[0]["kind"]] = [(tasks[t], keys[t], run_rollout(tasks[t], keys[t], make_oracle(tasks[t], keys[t]), 20, 120))
                                for t in (tid, twin)]
    assert len(out) == 4
    return out


def _always(messages, verdict):
    msgs = copy.deepcopy(messages)
    for m in msgs:
        if m["role"] == "assistant":
            m["content"] = re.sub(r'(<check step="\d+">).*?(</check>)', rf"\g<1>{verdict}\g<2>", m["content"])
    return msgs


def test_the_reference_agent_and_the_one_sided_agents_on_real_pairs(pool_pairs):
    for kind, runs in pool_pairs.items():
        for t, k, rec in runs:
            s = rec["score"]
            assert (s["score"], s["outcome_score"], s["check_score"], s["combined_reward"]) == (1.0,) * 4, (kind, s)
        for verdict in ("ok", "deviation: wrong_state – x"):
            # format aside: only the verdicts are replaced, not the revisions that go with them
            both = [score_checks(_always(r["messages"], verdict), k, True)["check_score_ungated"] for _, k, r in runs]
            assert sum(both) / 2 == pytest.approx(0.625), (kind, verdict, both)


def test_the_verifier_reports_a_missed_deviation_next_to_the_outcome(pool_pairs):
    from evaluation.trajectory_reward import score_trajectory
    t, k, rec = pool_pairs["wrong_state"][0]
    s = score_trajectory(t, _always(rec["messages"], "ok"), k)
    assert s["score"] == 1.0 and s["checks_fn"] == 1 and s["miss_rate"] == 1.0      # the outcome is judged apart
    assert s["check_score"] == s["combined_reward"] == 0.0                         # "ok" plus a revision: format error


def test_a_run_continued_after_its_plan_is_scored_but_not_format_valid():
    """The harness answered a message with only the plan ("Please continue."); the steps shift by one turn."""
    from agent_format.spec import CONTINUE_MESSAGE
    msgs = _episode(_with(0, DEV, PATH[1:]))
    plan = msgs[2]["content"]
    msgs[2]["content"] = ""
    msgs[2:2] = [{"role": "assistant", "content": plan}, {"role": "user", "content": CONTINUE_MESSAGE}]
    out = score_checks(msgs, _key(_label()), True)
    assert _results(out) == ["TP", "TN", "TN", "TN"] and out["deviations"][0]["latency_turns"] == 0
    assert (out["check_score"], out["check_score_ungated"]) == (0.0, 1.0)

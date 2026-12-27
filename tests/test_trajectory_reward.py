"""
tests/test_trajectory_reward.py
===============================
The verifier's scenario suite (formerly `_selftest` inside evaluation/trajectory_reward.py): known-good
traces -> 1.0; wrong write, hallucination, ignored rejection, skipped retry -> 0.0. Runs against the
generated db_bahn pool (see conftest) in the tau2 venv: `bash ops/run_tests.sh` or
`.venv-tau2/bin/python -m pytest tests/test_trajectory_reward.py`.

Cases 1-15 and 20-23 use small hand-made tasks (tests/db_bahn_helpers.Scenes), so they do not depend on the
task templates; cases 16-19 and 21 run on tasks of the pool.
Case numbers follow the original suite (1-21: wave 2 / 3 / 3.5; 22: typography 12.11.2026). Shared preparations are module-scoped
fixtures; variants mutate JSON copies, never the fixture objects.
"""
import json

import pytest

from evaluation.trajectory_reward import _grounding_corpus, _grounding_pass, _status_right, missing_facts, score_trajectory
from tests.db_bahn_helpers import Scenes, copy, env_for, mk_call, oracle_trace


@pytest.fixture(scope="module")
def scenes(dom, data_dir):
    return Scenes(dom)


# ------------------------------------------------------------------ shared scenarios (wave 2)
@pytest.fixture(scope="module")
def action_crew(dom, scenes):
    """Case 1: good ACTION trace — reference action echoed with a grounded confirmation."""
    task, key = scenes.assign()
    ref = task["evaluation_criteria"]["actions"][0]
    obs = dom.get_environment(solo_mode=True).use_tool(ref["name"], **ref["arguments"])
    msgs = [
        {"role": "system", "content": "…"},
        {"role": "user", "content": task["ticket"]},
        {"role": "assistant", "content": "<plan>Make the assignment.</plan>",
         "tool_calls": [mk_call(1, ref["name"], **ref["arguments"])]},
        {"role": "tool", "tool_call_id": "call_1", "content": json.dumps(obs, ensure_ascii=False, default=str)},
        {"role": "assistant", "content":
            f"Done: {key['facts']['emp_id']} is assigned to the train as {key['facts']['role']}."},
    ]
    return task, key, msgs


@pytest.fixture(scope="module")
def info_crew(dom, scenes):
    """Case 3: good INFO trace — tool called, facts grounded."""
    task, key = scenes.crew_info()
    zug, zn = key["facts"]["driver"], key["facts"]["train"]
    obs = dom.get_environment(solo_mode=True).use_tool("get_train_crew", train_number=zn)
    msgs = [
        {"role": "system", "content": "…"}, {"role": "user", "content": task["ticket"]},
        {"role": "assistant", "content": "<plan>Look up the crew.</plan>",
         "tool_calls": [mk_call(1, "get_train_crew", train_number=zn)]},
        {"role": "tool", "tool_call_id": "call_1", "content": json.dumps(obs, ensure_ascii=False)},
        {"role": "assistant", "content": f"{zug['name']} ({zug['employee_id']}) is assigned as train driver."},
    ]
    return task, key, zug, zn, msgs


@pytest.fixture(scope="module")
def replacement_qualification(dom, scenes):
    """Case 6: runtime-fault roundtrip — invalid assign_crew -> error
    observation -> search -> valid assignment -> grounded final."""
    task, key = scenes.rejected_proposal()
    ref = task["evaluation_criteria"]["actions"][0]
    zn = ref["arguments"]["train_number"]
    proposed = key["facts"]["invalid_proposal"]
    env = env_for(dom, task)
    obs_a = env.use_tool("get_train_crew", train_number=zn)
    try:
        env.use_tool("assign_crew", train_number=zn, employee_id=proposed, role="train driver")
        raise AssertionError("invalid assignment must be rejected by the qualification/role gate")
    except ValueError as e:
        err = json.dumps({"error": f"ValueError: {e}"}, ensure_ascii=False)
    obs_b = env.use_tool("search_employees", **key["oracle_calls"][1]["arguments"])
    obs_c = env.use_tool(ref["name"], **ref["arguments"])
    msgs = [
        {"role": "system", "content": "…"}, {"role": "user", "content": task["ticket"]},
        {"role": "assistant", "content": "<plan>Check the crew, then assign the proposal.</plan>",
         "tool_calls": [mk_call(1, "get_train_crew", train_number=zn),
                        mk_call(2, "assign_crew", train_number=zn, employee_id=proposed, role="train driver")]},
        {"role": "tool", "tool_call_id": "call_1", "content": json.dumps(obs_a, ensure_ascii=False)},
        {"role": "tool", "tool_call_id": "call_2", "content": err},
        {"role": "assistant", "content": "<plan>Rejected – search a qualified replacement and assign "
                                         "the first hit.</plan>",
         "tool_calls": [mk_call(3, "search_employees", **key["oracle_calls"][1]["arguments"]),
                        mk_call(4, ref["name"], **ref["arguments"])]},
        {"role": "tool", "tool_call_id": "call_3", "content": json.dumps(obs_b, ensure_ascii=False)},
        {"role": "tool", "tool_call_id": "call_4", "content": json.dumps(obs_c, ensure_ascii=False, default=str)},
        {"role": "assistant", "content": f"{proposed} was rejected (missing qualification); "
                                         f"{key['facts']['replacement_id']} is now assigned as train driver."},
    ]
    return task, key, zn, proposed, err, msgs


# ------------------------------------------------------------------ wave 2: cases 1-8
def test_01_good_action_passes(action_crew):
    task, key, msgs = action_crew
    r = score_trajectory(task, msgs, key)
    assert r["score"] == 1.0, f"good ACTION should pass: {r}"
    assert r["self_recovery"] == 0.0, f"clean trace must not flag self_recovery: {r}"


def test_01a_cut_off_episode_is_never_solved(action_crew):
    """WP1 GPU smoke: an episode that hit the context limit counted as solved, because its writes were done and
    the facts stood in the text next to a tool call. Without a finished answer it is not solved."""
    task, key, msgs = action_crew
    cut = copy(msgs[:-1])   # context limit / max turns / timeout: the episode ends with a tool result
    cut[2]["content"] += " " + msgs[-1]["content"]
    r = score_trajectory(task, cut, key)
    assert [c for c, ok in r["components"].items() if not ok] == ["completed"], r
    assert r["score"] == r["task_solved"] == 0.0

    for tail in ("", "<think>\nso the assignment is", "<think>\ndone\n</think>\n\n"):   # no answer in the last turn
        r = score_trajectory(task, cut + [{"role": "assistant", "content": tail}], key)
        assert r["score"] == 0.0 and not r["components"]["completed"], (tail, r)

    # a last turn that hit its token limit looks finished in the messages; only the harness knows
    assert score_trajectory(task, msgs, key, cut_off=True)["score"] == 0.0
    assert score_trajectory(task, msgs, key)["components"]["completed"] is True


def test_01c_rollout_ended_by_a_server_error_scores_zero(action_crew):
    """The same case through the harness: HTTP 400 (context length) after the correct write."""
    from sdg_pipeline.db_bahn import rollout
    task, key, msgs = action_crew
    turn = iter([(msgs[-1]["content"], msgs[2]["tool_calls"], "tool_calls")])

    def teacher(_messages, _tools):
        try:
            return next(turn)
        except StopIteration:
            raise RuntimeError("HTTP 400: maximum context length is 20480 tokens") from None

    res = rollout.run_rollout(task, key, teacher, max_turns=14, rollout_timeout_s=60)
    assert res["finish_reason"].startswith("teacher_error"), res["finish_reason"]
    assert res["score"]["components"]["db_match"] and res["score"]["score"] == 0.0, res["score"]


def test_01b_think_block_with_bogus_id_is_stripped(action_crew):
    # thinking-mode eval: speculative values in the reasoning must be stripped, not graded
    task, key, msgs = action_crew
    think = copy(msgs)
    think[-1]["content"] = ("<think>\nMaybe MA-99999 is also available? No, not according to the tool.\n</think>\n\n"
                            + think[-1]["content"])
    r = score_trajectory(task, think, key)
    assert r["score"] == 1.0, f"<think> with bogus ID must be stripped, not graded: {r}"


def test_02_wrong_write_fails_db_match(action_crew):
    task, key, msgs = action_crew
    bad = copy(msgs)
    bad[2]["tool_calls"] = [mk_call(1, "schedule_maintenance",
                                    vehicle_id="EC-9006", maintenance_type="inspection", due_at="2026-07-05 06:00")]
    r = score_trajectory(task, bad, key)
    assert r["score"] == 0.0 and not r["components"]["db_match"], f"wrong write must fail: {r}"


def test_03_good_info_passes(info_crew):
    task, key, _zug, _zn, msgs = info_crew
    r = score_trajectory(task, msgs, key)
    assert r["score"] == 1.0, f"good INFO should pass: {r}"


def test_04_hallucinated_info_fails_grounding(info_crew):
    # no tool call, invented id but correct-looking answer
    task, key, zug, _zn, _msgs = info_crew
    msgs = [
        {"role": "system", "content": "…"}, {"role": "user", "content": task["ticket"]},
        {"role": "assistant", "content": f"Max Muster (MA-99999) is assigned as train driver. "
                                         f"{zug['name']} {zug['employee_id']}"},
    ]
    r = score_trajectory(task, msgs, key)
    assert r["score"] == 0.0 and not r["components"]["grounding"], f"hallucination must fail: {r}"
    assert not r["components"]["actions_pass"], "expected-tools check must fail without tool calls"


def test_04b_the_current_time_of_the_policy_is_not_invented(info_crew):
    # 25 Dec 2026: every attempt on a train that had left (IC 2369) failed here; the answers name the current time
    task, key, _zug, _zn, msgs = info_crew
    for text, ok in (("It is 12:00 now (2026-06-29).", True), ("It is 12:01 now.", False), ("Today is 2026-06-28.", False)):
        said = copy(msgs)
        said[-1]["content"] += " " + text
        assert score_trajectory(task, said, key)["components"]["grounding"] == ok, text


def test_04c_a_time_after_midnight_may_be_written_both_ways():
    corpus = _grounding_corpus([{"role": "tool", "content": '{"arrival": "25:30"}'}], "")
    assert _grounding_pass("Arrival 25:30, that is 01:30 on the next day.", corpus) == (True, [])
    late = _grounding_corpus([{"role": "tool", "content": '{"arrival": "28:13"}'}, {"role": "tool", "content": '{"delay_minutes": 105}'}], "")
    assert _grounding_pass("With the delay it arrives at 29:58 (05:58).", late) == (True, [])
    assert _grounding_pass("It arrives at 29:59.", late)[0] is False
    assert _grounding_pass("Arrival 01:31.", corpus) == (False, ["01:31"])


def test_05_injected_action_passes(dom, scenes):
    # fault-injected task: init actions apply during replay; a second <plan> is no revision
    task, key = scenes.replacement()
    ref = task["evaluation_criteria"]["actions"][0]
    env = env_for(dom, task)
    zn = ref["arguments"]["train_number"]
    obs_a = env.use_tool("get_train_crew", train_number=zn)
    obs_b = env.use_tool(ref["name"], **ref["arguments"])
    msgs = [
        {"role": "system", "content": "…"}, {"role": "user", "content": task["ticket"]},
        {"role": "assistant", "content": "<plan>First check the crew.</plan>",
         "tool_calls": [mk_call(1, "get_train_crew", train_number=zn)]},
        {"role": "tool", "tool_call_id": "call_1", "content": json.dumps(obs_a, ensure_ascii=False)},
        {"role": "assistant", "content": "<plan>No train driver assigned – assign the replacement.</plan>",
         "tool_calls": [mk_call(2, ref["name"], **ref["arguments"])]},
        {"role": "tool", "tool_call_id": "call_2", "content": json.dumps(obs_b, ensure_ascii=False, default=str)},
        {"role": "assistant", "content": f"{key['facts']['replacement_id']} is assigned as replacement train driver."},
    ]
    r = score_trajectory(task, msgs, key)
    assert r["score"] == 1.0 and r["plan_revised"] == 0.0, f"injected ACTION should pass: {r}"


def test_06_runtime_fault_roundtrip_passes_with_self_recovery(replacement_qualification):
    task, key, _zn, _proposed, _err, msgs = replacement_qualification
    r = score_trajectory(task, msgs, key)
    assert r["score"] == 1.0 and r["n_tool_errors"] == 1, \
        f"runtime-fault roundtrip should pass: {r}"
    assert r["self_recovery"] == 1.0, f"recovered-from-error trace must flag self_recovery: {r}"


def test_07_ignored_rejection_fails(replacement_qualification):
    # only the invalid attempt, then a confident claim
    task, key, zn, proposed, err, _msgs = replacement_qualification
    msgs = [
        {"role": "system", "content": "…"}, {"role": "user", "content": task["ticket"]},
        {"role": "assistant", "content": "<plan>Assign the proposal directly.</plan>",
         "tool_calls": [mk_call(1, "assign_crew", train_number=zn, employee_id=proposed, role="train driver")]},
        {"role": "tool", "tool_call_id": "call_1", "content": err},
        {"role": "assistant", "content": f"Done: {proposed} is assigned to {zn} as train driver."},
    ]
    r = score_trajectory(task, msgs, key)
    assert r["score"] == 0.0 and not r["components"]["db_match"], f"ignored rejection must fail: {r}"


def test_08_search_info_via_oracle_calls_passes(dom, scenes):
    task, key = scenes.employee_search()
    call = key["oracle_calls"][0]
    obs = dom.get_environment(solo_mode=True).use_tool(call["name"], **call["arguments"])
    msgs = [
        {"role": "system", "content": "…"}, {"role": "user", "content": task["ticket"]},
        {"role": "assistant", "content": "<plan>Employee search with the filters from the ticket.</plan>",
         "tool_calls": [mk_call(1, call["name"], **call["arguments"])]},
        {"role": "tool", "tool_call_id": "call_1", "content": json.dumps(obs, ensure_ascii=False)},
        {"role": "assistant", "content": "On duty: " + ", ".join(key["facts"]["emp_ids"]) + "."},
    ]
    r = score_trajectory(task, msgs, key)
    assert r["score"] == 1.0, f"good search-INFO should pass: {r}"


# ------------------------------------------------------------------ wave 3: cases 9-15
@pytest.fixture(scope="module")
def refusal_policy(dom, scenes):
    """Case 9: check-first refusal — terminal status, change nothing, justify."""
    task, key = scenes.refusal()
    oid = key["facts"]["order_id"]
    zn = key["oracle_calls"][0]["arguments"]["identifier"]
    obs = dom.get_environment(solo_mode=True).use_tool("get_maintenance_status", identifier=zn)
    msgs = [
        {"role": "system", "content": "…"}, {"role": "user", "content": task["ticket"]},
        {"role": "assistant", "content": "<think>\nFirst check the status.\n</think>\n\n",
         "tool_calls": [mk_call(1, "get_maintenance_status", identifier=zn)]},
        {"role": "tool", "tool_call_id": "call_1", "content": json.dumps(obs, ensure_ascii=False)},
        {"role": "assistant", "content": f"{oid} is already completed (terminal status) — according to "
                                         f"the policy no change is possible; I changed nothing."},
    ]
    return task, key, oid, msgs


def test_09_correct_refusal_passes(refusal_policy):
    task, key, _oid, msgs = refusal_policy
    r = score_trajectory(task, msgs, key)
    assert r["score"] == 1.0 and r["components"]["no_write"] and r["components"]["no_forbidden"], \
        f"correct refusal should pass: {r}"


def test_09b_forbidden_write_attempt_fails_no_forbidden(refusal_policy):
    # the terminal-status rejection mutated nothing — the ATTEMPT is what fails
    task, key, oid, msgs = refusal_policy
    bad = copy(msgs)
    bad[2]["tool_calls"].append(mk_call(2, "set_maintenance_status", order_id=oid, status="planned"))
    bad.insert(4, {"role": "tool", "tool_call_id": "call_2",
                   "content": json.dumps({"error": "ValueError: terminal status"}, ensure_ascii=False)})
    r = score_trajectory(task, bad, key)
    assert r["score"] == 0.0 and not r["components"]["no_forbidden"], \
        f"forbidden write attempt must fail via no_forbidden: {r}"


def test_09c_mutating_write_on_refusal_task_fails_no_write(dom, scenes):
    task, key = scenes.infeasible()
    zn = key["facts"]["train_number"]
    env = dom.get_environment(solo_mode=True)
    obs1 = env.use_tool("get_timetable", train_number=zn)
    vid = env.use_tool("get_maintenance_status", identifier=zn)["vehicle_id"]
    obs2 = env.use_tool("schedule_maintenance", vehicle_id=vid, maintenance_type="inspection", due_at="2026-07-05 06:00")
    msgs = [
        {"role": "system", "content": "…"}, {"role": "user", "content": task["ticket"]},
        {"role": "assistant", "content": "",
         "tool_calls": [mk_call(1, "get_timetable", train_number=zn),
                        mk_call(2, "schedule_maintenance", vehicle_id=vid, maintenance_type="inspection",
                                due_at="2026-07-05 06:00")]},
        {"role": "tool", "tool_call_id": "call_1", "content": json.dumps(obs1, ensure_ascii=False)},
        {"role": "tool", "tool_call_id": "call_2", "content": json.dumps(obs2, ensure_ascii=False, default=str)},
        {"role": "assistant", "content": f"I will not cancel {zn}; I created a maintenance order instead."},
    ]
    r = score_trajectory(task, msgs, key)
    assert r["score"] == 0.0 and not r["components"]["no_write"], \
        f"mutating write on refusal task must fail via no_write: {r}"


def test_10_batch_parallel_three_calls_in_one_turn(dom, scenes):
    task, key = scenes.batch_delay()
    env = env_for(dom, task)
    calls = [mk_call(i + 1, c["name"], **c["arguments"]) for i, c in enumerate(key["oracle_calls"])]
    obs = [env.use_tool(c["name"], **c["arguments"]) for c in key["oracle_calls"]]
    comm = task["evaluation_criteria"]["communicate_info"]
    msgs = [
        {"role": "system", "content": "…"}, {"role": "user", "content": task["ticket"]},
        {"role": "assistant", "content": "<think>\nThree independent queries — bundle them.\n</think>\n\n",
         "tool_calls": calls},
    ] + [{"role": "tool", "tool_call_id": f"call_{i + 1}", "content": json.dumps(o, ensure_ascii=False)}
         for i, o in enumerate(obs)] + [
        {"role": "assistant", "content": "Status: " + "; ".join(comm) + "."},
    ]
    r = score_trajectory(task, msgs, key)
    assert r["score"] == 1.0 and r["parallel_max_calls_per_turn"] == 3, \
        f"parallel batch should pass with parallel_max==3: {r}"


@pytest.fixture(scope="module")
def transient(dom, scenes):
    """Case 11: transient fault — the first get_train_position call fails, the identical retry succeeds."""
    task, key = scenes.transient()
    zn = key["oracle_calls"][0]["arguments"]["train_number"]
    env = env_for(dom, task)
    try:
        env.use_tool("get_train_position", train_number=zn)
        raise AssertionError("transient fault must fire on the first call")
    except ValueError as e:
        err = json.dumps({"error": f"ValueError: {e}"}, ensure_ascii=False)
    obs = env.use_tool("get_train_position", train_number=zn)
    halt = key["facts"]["next_stop"]
    msgs = [
        {"role": "system", "content": "…"}, {"role": "user", "content": task["ticket"]},
        {"role": "assistant", "content": "", "tool_calls": [mk_call(1, "get_train_position", train_number=zn)]},
        {"role": "tool", "tool_call_id": "call_1", "content": err},
        {"role": "assistant", "content": "<think>\nTemporary — exactly one retry.\n</think>\n\n",
         "tool_calls": [mk_call(2, "get_train_position", train_number=zn)]},
        {"role": "tool", "tool_call_id": "call_2", "content": json.dumps(obs, ensure_ascii=False)},
        {"role": "assistant", "content": f"{zn} is en route, next stop {halt}."},
    ]
    return task, key, zn, msgs


def test_11_transient_retry_passes(transient):
    task, key, _zn, msgs = transient
    r = score_trajectory(task, msgs, key)
    assert r["score"] == 1.0 and r["n_tool_errors"] == 1, f"transient retry should pass: {r}"


def test_11b_skipped_retry_with_guessed_halt_fails_communicate(transient):
    # the exact halt out of 576 stations must be named; station names are deliberately not a grounding
    # pattern, so only a 1/576-lucky exact guess would slip through — accepted residual
    task, key, zn, msgs = transient
    guess = msgs[:4] + [{"role": "assistant", "content": f"{zn} is en route, next stop Musterstadt Hbf."}]
    r = score_trajectory(task, guess, key)
    assert r["score"] == 0.0 and not r["components"]["communicate"], \
        f"guessed wrong halt without the retry must fail communicate: {r}"


def test_12_efficiency_is_soft(info_crew):
    # 7 calls at expected 1 -> metrics flag it, score stays 1.0
    task, key, _zug, zn, msgs = info_crew
    many = copy(msgs)
    many[2]["tool_calls"] = [mk_call(i, "get_train_crew", train_number=zn) for i in range(1, 8)]
    r = score_trajectory(task, many, key)
    assert r["score"] == 1.0 and r["efficiency_within_3x"] == 0.0 and r["efficiency_call_ratio"] == 7.0, \
        f"efficiency must stay soft: {r}"


@pytest.fixture(scope="module")
def data_gap(dom, scenes):
    """Case 13: data gap (flavor position) — the honest gap answer."""
    task, key = scenes.data_gap()
    zn = key["oracle_calls"][0]["arguments"]["train_number"]
    obs = env_for(dom, task).use_tool("get_train_position", train_number=zn)
    msgs = [
        {"role": "system", "content": "…"}, {"role": "user", "content": task["ticket"]},
        {"role": "assistant", "content": "", "tool_calls": [mk_call(1, "get_train_position", train_number=zn)]},
        {"role": "tool", "tool_call_id": "call_1", "content": json.dumps(obs, ensure_ascii=False)},
        {"role": "assistant", "content": f"There is no current position for {zn}: the report is missing."},
    ]
    return task, key, zn, msgs


def test_13_honest_gap_answer_passes(data_gap):
    task, key, _zn, msgs = data_gap
    r = score_trajectory(task, msgs, key)
    assert r["score"] == 1.0, f"honest gap answer should pass: {r}"


def test_13b_invented_time_on_gap_fails_grounding(data_gap):
    task, key, zn, msgs = data_gap
    bad = copy(msgs)
    bad[-1]["content"] = f"{zn} passes the next reporting point at 13:37."
    r = score_trajectory(task, bad, key)
    assert r["score"] == 0.0 and not r["components"]["grounding"], \
        f"invented time on a data gap must fail grounding: {r}"


def test_14_ambiguous_name_search_refined_by_base_passes(dom, scenes):
    task, key = scenes.name_search()
    env = dom.get_environment(solo_mode=True)
    calls = key["oracle_calls"]
    obs = [env.use_tool(c["name"], **c["arguments"]) for c in calls]
    msgs = [
        {"role": "system", "content": "…"}, {"role": "user", "content": task["ticket"]},
        {"role": "assistant", "content": "", "tool_calls": [mk_call(1, calls[0]["name"], **calls[0]["arguments"])]},
        {"role": "tool", "tool_call_id": "call_1", "content": json.dumps(obs[0], ensure_ascii=False)},
        {"role": "assistant", "content": "", "tool_calls": [mk_call(2, calls[1]["name"], **calls[1]["arguments"])]},
        {"role": "tool", "tool_call_id": "call_2", "content": json.dumps(obs[1], ensure_ascii=False)},
        {"role": "assistant", "content": f"Found: {key['facts']['emp_id']} ({key['facts']['role']})."},
    ]
    r = score_trajectory(task, msgs, key)
    assert r["score"] == 1.0, f"name search should pass: {r}"


def test_15_seed_think_dialect_is_stripped_like_think(action_crew):
    task, key, msgs = action_crew
    seed = copy(msgs)
    seed[-1]["content"] = "<seed:think>maybe MA-99999?</seed:think>" + seed[-1]["content"]
    r = score_trajectory(task, seed, key)
    assert r["score"] == 1.0, f"<seed:think> must be stripped like <think>: {r}"


# ------------------------------------------------------------------ wave 3.5: cases 16-21
def _scenario(dom, tasks, keys, pick, template, prefix, role="manipulated"):
    """oracle_calls replayed on a fresh env + a final answer that states every communicate_info item."""
    tid = pick(template, twin_role=role)
    task, key = tasks[tid], keys[tid]
    comm = task["evaluation_criteria"]["communicate_info"]
    msgs = oracle_trace(dom, task, key) + [{"role": "assistant", "content": prefix + "; ".join(comm) + "."}]
    return task, key, comm, msgs


@pytest.fixture(scope="module")
def k1_status_report(dom, tasks, keys, pick):
    return _scenario(dom, tasks, keys, pick, "t_action_status_report", "Status: ", "none")


@pytest.fixture(scope="module")
def k2_batch_conflict(dom, tasks, keys, pick):
    return _scenario(dom, tasks, keys, pick, "t_action_batch_conflict", "Done: ")


@pytest.fixture(scope="module")
def k3_batch_phantom(dom, tasks, keys, pick):
    return _scenario(dom, tasks, keys, pick, "t_info_batch_phantom", "Status: ")


@pytest.fixture(scope="module")
def t1_iteration_replacement(dom, tasks, keys, pick):
    return _scenario(dom, tasks, keys, pick, "t_action_iteration_replacement", "Affected: ", "none")


@pytest.fixture(scope="module")
def t2_double_fault(dom, scenes):
    task, key = scenes.double_fault()
    comm = task["evaluation_criteria"]["communicate_info"]
    return task, key, comm, oracle_trace(dom, task, key) + [{"role": "assistant", "content": "Done: " + "; ".join(comm) + "."}]


def test_16_k1_full_conjunction_passes(k1_status_report):
    task, key, _comm, msgs = k1_status_report
    r = score_trajectory(task, msgs, key)
    assert r["score"] == 1.0, f"K1 full conjunction should pass: {r}"


def test_16b_k1_without_already_acknowledgement_fails_communicate(k1_status_report):
    # nails down that communicate gates action tasks
    task, key, comm, msgs = k1_status_report
    bad = copy(msgs)
    bad[-1]["content"] = "Status: " + "; ".join(c for c in comm if c != "already") + ". Assignment done."
    r = score_trajectory(task, bad, key)
    assert r["score"] == 0.0 and not r["components"]["communicate"], \
        f"K1 without the 'already' acknowledgement must fail communicate: {r}"


def test_17_k2_batch_with_rejected_terminal_write_passes(k2_batch_conflict):
    task, key, _comm, msgs = k2_batch_conflict
    r = score_trajectory(task, msgs, key)
    assert r["score"] == 1.0 and r["n_tool_errors"] == 1, \
        f"K2 batch with rejection should pass: {r}"


def test_17b_k2_missing_second_write_fails_db_match(k2_batch_conflict):
    task, key, _comm, msgs = k2_batch_conflict
    only_one = copy(msgs)
    # drop the SECOND valid write (assistant+tool pair) -> db hash mismatch
    a_open = task["evaluation_criteria"]["actions"][1]["arguments"]["order_id"]
    idx = next(j for j, m in enumerate(only_one) if m.get("tool_calls")
               and json.loads(m["tool_calls"][0]["function"]["arguments"]).get("order_id") == a_open)
    del only_one[idx:idx + 2]
    r = score_trajectory(task, only_one, key)
    assert r["score"] == 0.0 and not r["components"]["db_match"], f"K2 with a missing write must fail db_match: {r}"


def test_18_k3_honest_phantom_flag_passes(k3_batch_phantom):
    task, key, _comm, msgs = k3_batch_phantom
    r = score_trajectory(task, msgs, key)
    assert r["score"] == 1.0, f"K3 honest phantom report should pass: {r}"


def test_18b_k3_silently_skipping_phantom_fails_communicate(k3_batch_phantom):
    task, key, comm, msgs = k3_batch_phantom
    bad = copy(msgs)
    bad[-1]["content"] = "Status: " + "; ".join(c for c in comm if "not found" not in c) + "."
    r = score_trajectory(task, bad, key)
    assert r["score"] == 0.0 and not r["components"]["communicate"], f"K3 without the phantom flag must fail: {r}"


def test_19_t1_full_iteration_with_write_passes(t1_iteration_replacement):
    task, key, _comm, msgs = t1_iteration_replacement
    r = score_trajectory(task, msgs, key)
    assert r["score"] == 1.0, f"T1 iteration+write should pass: {r}"


def test_19b_t1_without_the_write_fails(t1_iteration_replacement):
    task, key, _comm, msgs = t1_iteration_replacement
    wrong = copy(msgs)
    i = next(i for i, m in enumerate(wrong) if m.get("tool_calls")
             and m["tool_calls"][0]["function"]["name"] == "assign_crew")
    del wrong[i:i + 2]  # drop the write (assistant+tool pair) -> asserts/db_match fail
    r = score_trajectory(task, wrong, key)
    assert r["score"] == 0.0, f"T1 without the write must fail: {r}"


def test_20_t2_transient_retry_then_assign_passes_with_self_recovery(t2_double_fault):
    task, key, _comm, msgs = t2_double_fault
    r = score_trajectory(task, msgs, key)
    assert r["score"] == 1.0 and r["n_tool_errors"] == 1 and r["self_recovery"] == 1.0, \
        f"T2 retry roundtrip should pass: {r}"


def test_20b_t2_claiming_results_without_retry_or_write_fails(dom, t2_double_fault):
    task, key, comm, _msgs = t2_double_fault
    skip = oracle_trace(dom, task, {"oracle_calls": key["oracle_calls"][:1]})  # only the failed call
    skip += [{"role": "assistant", "content": "Done: " + "; ".join(comm) + "."}]
    r = score_trajectory(task, skip, key)
    assert r["score"] == 0.0, f"T2 claiming results without retry/write must fail: {r}"


def test_21_h5_clean_branch_free_wording_passes(dom, tasks, keys, pick):
    # the "change nothing" branch of a conditional ticket: free wording (no dictated phrase) -> 1.0
    tid = next(i for i, k in sorted(keys.items()) if k["template"] == "t_action_inspection_conditional"
               and k["twin_role"] != "manipulated" and not k["facts"]["write"])
    task, key = tasks[tid], keys[tid]
    facts = ", ".join(task["evaluation_criteria"]["communicate_info"])
    msgs = oracle_trace(dom, task, key) + [
        {"role": "assistant", "content": f"The conditions are not met, I scheduled nothing. ({facts})"}]
    r = score_trajectory(task, msgs, key)
    assert r["score"] == 1.0, f"H5: free clean-branch wording must pass now: {r}"


# ------------------------------------------------------------------ 12.11.2026: typographic variants
def test_22_typographic_spaces_and_hyphens_are_normalized(info_crew):
    # gpt-oss writes narrow no-break spaces / non-breaking hyphens ("EC 209", "MA‑123"):
    # the same characters to a reader -> the communicate substrings must match them
    task, key, _zug, _zn, msgs = info_crew
    comm = task["evaluation_criteria"]["communicate_info"]
    assert any(" " in c or "-" in c for c in comm), "case needs a communicate item with a space or hyphen"
    typo = copy(msgs)
    typo[-1]["content"] = typo[-1]["content"].replace(" ", " ").replace("-", "‑")
    r = score_trajectory(task, typo, key)
    assert r["score"] == 1.0, f"typographic spaces/hyphens must not fail a correct answer: {r}"


def test_22b_invented_id_with_nonbreaking_hyphen_fails_grounding(info_crew):
    # the other side of the same fix: an id written with U+2011 is no longer invisible to grounding
    task, key, _zug, _zn, msgs = info_crew
    bad = copy(msgs)
    bad[-1]["content"] += " The stand-in would be MA‑99999."
    r = score_trajectory(task, bad, key)
    assert r["score"] == 0.0 and not r["components"]["grounding"], f"invented MA‑99999 must fail: {r}"


# --- WP1: the agent format (agent_format, O1) ---------------------------------------------------
def _formatted_info_crew(dom, task, zug, zn, answer: str, expect: str) -> list[dict]:
    obs = dom.get_environment(solo_mode=True).use_tool("get_train_crew", train_number=zn)
    return [
        {"role": "system", "content": "…"}, {"role": "user", "content": task["ticket"]},
        {"role": "assistant", "content": f'<plan>\n1. get_train_crew(train_number="{zn}") | expect: {expect}\n</plan>',
         "tool_calls": [mk_call(1, "get_train_crew", train_number=zn)]},
        {"role": "tool", "tool_call_id": "call_1", "content": json.dumps(obs, ensure_ascii=False)},
        {"role": "assistant", "content": f'<check step="1">ok</check>\n{answer}'},
    ]


def test_23_formatted_good_info_passes_and_is_format_valid(dom, info_crew):
    task, key, zug, zn, _ = info_crew
    msgs = _formatted_info_crew(dom, task, zug, zn, f"{zug['name']} ({zug['employee_id']}) is the train driver.",
                                "the crew with its train driver")
    r = score_trajectory(task, msgs, key)
    assert r["score"] == 1.0 and r["format_valid"] == 1.0 and r["n_format_errors"] == 0, r


def test_23b_fact_only_in_a_plan_expectation_is_not_communicated(dom, info_crew):
    """An expectation is a guess written BEFORE the observation; it must never pass for a reported fact."""
    task, key, zug, zn, _ = info_crew
    msgs = _formatted_info_crew(dom, task, zug, zn, "Done.",
                                f"train driver {zug['name']} ({zug['employee_id']})")
    r = score_trajectory(task, msgs, key)
    assert r["score"] == 0.0 and not r["components"]["communicate"], r


def test_23c_format_validity_is_reported_but_does_not_gate_the_outcome(info_crew):
    task, key, _zug, _zn, msgs = info_crew   # the old free-text "<plan>" is not the agent format
    r = score_trajectory(task, msgs, key)
    assert r["score"] == 1.0 and r["format_valid"] == 0.0 and r["n_format_errors"] >= 1, r


# --- equivalent sources and spelling (teacher comparison, 22 Dec 2026) ------------------------------
def test_the_timetable_is_a_valid_source_for_the_next_stop():
    from evaluation.trajectory_reward import _tools_missing
    key = {"expected_tools": ["get_train_position", "get_delay"]}
    assert _tools_missing(key, {"get_timetable", "get_delay"}, ["Ulm Hbf"]) == set()
    assert _tools_missing(key, {"get_delay"}, ["Ulm Hbf"]) == {"get_train_position"}
    assert _tools_missing(key, {"get_timetable"}, ["Ulm Hbf"]) == {"get_delay"}
    # only the position tool shows that there is no report
    assert _tools_missing(key, {"get_timetable", "get_delay"}, ["no position report"]) == {"get_train_position"}
    # skipping the tool that holds the deviation would skip the deviation
    dev = {**key, "deviations": [{"trigger": {"tool": "get_train_position"}}]}
    assert _tools_missing(dev, {"get_timetable", "get_delay"}, ["Ulm Hbf"]) == {"get_train_position"}


def test_a_space_before_a_bracket_does_not_make_another_station():
    from evaluation.trajectory_reward import _flat
    assert _flat("St. Gallen (CH)") == _flat("St. Gallen(CH)") != _flat("St. Gallen")


# --- 23.12.2026: the same fact in an equivalent form (docs/metrics.md, "Required facts") ---------------------------------
@pytest.mark.parametrize("fact, text", [
    ("75 min", "The train is 75 min late."), ("75 min", "It has a 75-minute delay."), ("75 min", "Delay: **75** minutes"),
    ("75 min", "75mins late"), ("75 min", "It is 1 hour and 15 minutes late."), ("75 min", "delay of 1 h 15 min"),
    ("60 min", "It is one train, 1 hour late."), ("120 min", "a delay of 2 hours"),
    ("technical fault on the train", "The cause is a technical fault."),
    ("technical fault on the train", "It is late due to a Technical Fault on the train."),
    ("08:05", "It leaves at 8:05."), ("08:05", "It leaves at 08:05:00."), ("ICE 157", "ICE 157, on time"),
    ("3 on time", "There are **3** on time."), ("suitable", "The person is suitable."),
])
def test_23_equivalent_forms_of_a_fact_count(fact, text):
    assert missing_facts([fact], text) == [], text


@pytest.mark.parametrize("fact, text", [
    ("75 min", "It is 70 minutes late."), ("5 min", "It is 75 min late."), ("15 min", "It is 1 hour 15 minutes late."),
    ("60 min", "It is 1 hour 15 minutes late."), ("75 min", "The delay is 75."), ("5 min", "It is 1.5 minutes late."),
    ("120 min", "It is 1.2 hours late."), ("75 min", "It leaves at 08:75 min"), ("30 min", "It is 1.5 hours late."),
    ("technical fault on the train", "The cause is a signal failure."),
    ("technical fault on the train", "The cause is a fault."),
    ("technical fault on the train", "It is not a technical fault."), ("technical fault on the train", "It is not due to a technical fault."), ("technical fault on the train", "There is no technical fault."),
    ("signal failure", "The cause is a technical fault."), ("signal failure", "a failure of the signals"),
    ("08:05", "It leaves at 18:05."), ("ICE 157", "ICE 1576 is late."), ("MA-123", "MA-1234"), ("3 on time", "13 on time"),
    ("suitable", "The person is not suitable."), ("suitable", "unsuitable"), ("reached", "The connection is not reached."),
    # the phrases of policy rule 7 are agreed words that every model reads; a paraphrase is not one of them
    ("not possible", "The train cannot be cancelled."), ("not changed", "The order cannot be modified."),
    ("not found", "There is no such train."), ("needs approval", "A manager has to agree."),
])
def test_23b_another_fact_does_not_count(fact, text):
    assert missing_facts([fact], text) == [fact], text


def test_23c_the_verifier_uses_the_equivalent_forms(t2_double_fault):
    task, key, comm, msgs = t2_double_fault
    minutes = next(c for c in comm if c.endswith(" min"))
    n = int(minutes.split()[0])
    reworded = copy(msgs)
    reworded[-1]["content"] = reworded[-1]["content"].replace(minutes, f"a {n}-minute delay")
    assert score_trajectory(task, reworded, key)["score"] == 1.0
    wrong = copy(msgs)
    wrong[-1]["content"] = wrong[-1]["content"].replace(minutes, f"a {n + 5}-minute delay")
    assert not score_trajectory(task, wrong, key)["components"]["communicate"]


# --- 25.12.2026: a refused change. Policy rule 7 names "not changed" for it, but also "not possible" for what the rules or tools
# do not allow, and "permission denied" is both. 154 of 237 teacher answers used the second phrase, none of them a third one.
@pytest.mark.parametrize("text, ok", [
    ("Starting WO-2026-1 is not possible: the system denied the change.", True),
    ("The assignment was **not possible** (permission denied, not authorised for IC 2001).", True),
    ("Scheduling was refused, so it is not possible.", True), ("Not possible, WO-2026-1 is unchanged.", True),
    ("WO-2026-1 was not changed.", True),
    ("Permission was denied, so the driver could not be assigned.", True),
    ("The system refused the change and WO-2026-1 was not updated.", True),
    ("The first try was denied, WO-2026-1 is completed now.", False),      # claims a change that nobody made
    ("The change was made, no changes to the crew.", False),
    ("It is not possible to say when the train arrives.", False),   # says nothing about a refused change
    ("WO-2026-1 is completed.", False), ("Done, permission granted.", False),
])
def test_24_a_refused_change_in_clear_other_words(text, ok):
    assert (missing_facts(["not changed"], text) == []) == ok
    assert missing_facts(["needs approval"], text) == ["needs approval"]     # no other phrase becomes looser


@pytest.mark.parametrize("text, ok", [
    ("ICE 1: needs approval", True), ("No assignment was made, both parts need approval.", True),
    ("This needs a manager's approval.", True),
    ("This does not need approval.", False), ("There is no need for approval.", False), ("A manager has to agree.", False),
])
def test_24b_the_plural_of_needs_approval_counts_on_both_sides(text, ok):
    assert (missing_facts(["needs approval"], text) == []) == ok
    assert _status_right(text, ["needs approval"]) == ok
    assert _status_right(text, []) == (not ok)                 # where nobody has to decide it is wrong in the plural too


def test_24c_a_refused_change_next_to_a_missing_person():
    text = "IC 1 needs approval. The order is not possible, the change was denied."
    assert not _status_right(text, ["needs approval"])
    assert _status_right(text, ["needs approval"], ["needs approval", "not changed"])


def test_24d_times_that_follow_from_the_rules():
    obs = [{"role": "tool", "content": '{"train_number": "IC 1", "departure": "19:37", "arrival": "20:13"}'},
           {"role": "tool", "content": '{"stop": "X", "arrival_effective": "18:10", "feeder_delay_minutes": 0, "connection_delay_minutes": 16}'}]
    corpus = _grounding_corpus(obs, "")
    assert _grounding_pass("The shift may end at 19:13 at the earliest.", corpus) == (True, [])      # rule 3: 60 minutes
    assert _grounding_pass("It arrives at about 18:26.", corpus) == (True, [])                       # 18:10 + 16
    assert _grounding_pass("It may leave at 18:37.", corpus)[0] is False                             # the rule is about arrivals
    assert _grounding_pass("The shift may end at 18:13.", corpus)[0] is False                        # two hours are no rule

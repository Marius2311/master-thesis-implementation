"""Goal-only tickets and tasks with several right answers (docs/deviations.md §6.1, sdg_pipeline/db_bahn/choices.py)."""
import re
from collections import Counter

import pytest

from sdg_pipeline.db_bahn.choices import alternatives, is_valid, resolve, with_values

EMPLOYEE = {"value": "MA-1", "arg": "employee_id", "tool": "assign_crew",
            "match": {"train_number": "IC 2022", "role": "train driver"}, "valid": ["MA-1", "MA-2", "MA-3"]}
DUE = {"value": "2026-07-01 08:00", "arg": "due_at", "tool": "schedule_maintenance",
       "match": {"vehicle_id": "V-1", "maintenance_type": "repair"}, "range": ["2026-06-29 12:00", "2026-07-02 23:59"]}


# --- which value the agent chose (no world needed) ---------------------------------------------------
def _key(*choices):
    return {"choices": [dict(c) for c in choices], "oracle_calls": [
        {"name": "assign_crew", "arguments": {"train_number": "IC 2022", "employee_id": "MA-1", "role": "train driver"}}]}


def _trace(*steps, answer="Done."):
    """steps: (tool, arguments, result as JSON text)."""
    from tests.db_bahn_helpers import mk_call
    ms = [{"role": "user", "content": "…"}]
    for i, (name, args, result) in enumerate(steps):
        ms += [{"role": "assistant", "content": "", "tool_calls": [mk_call(i, name, **args)]},
               {"role": "tool", "tool_call_id": f"call_{i}", "content": result}]
    return ms + [{"role": "assistant", "content": answer}]


def _assign(emp, result='{"ok": true}', train="IC 2022", role="train driver"):
    return "assign_crew", {"train_number": train, "employee_id": emp, "role": role}, result


def _crew(*emps):
    ids = ", ".join(f'{{"employee_id": "{e}"}}' for e in emps)
    return "get_train_crew", {"train_number": "IC 2022"}, f'{{"train_number": "IC 2022", "crew": [{ids}]}}'


ERROR = '{"error": "ValueError: not possible"}'


@pytest.mark.parametrize("steps, chosen", [
    ([_assign("MA-2"), _crew("MA-2")], "MA-2"),
    ([_assign("MA-9"), _crew("MA-9")], "MA-1"),                                 # nobody suitable: the example stays
    ([_assign("MA-2", train="IC 7")], "MA-1"),                                  # another train
    ([_assign("MA-2", role="conductor")], "MA-1"),                              # another role
    ([_assign("MA-2"), _crew(), _assign("MA-3"), _crew("MA-3")], "MA-3"),       # the first change was lost
    ([_assign("MA-2"), _crew("MA-2"), _assign("MA-3"), _crew("MA-2", "MA-3")], "MA-2"),     # two drivers: the 2nd is wrong
    ([_assign("MA-2", ERROR), _assign("MA-3"), _crew("MA-3")], "MA-3"),
    ([_assign("MA-2", ERROR)], "MA-2"),                                         # refused, still what it wanted
    ([], "MA-1"),
])
def test_the_first_right_choice_that_was_not_lost_counts(steps, chosen):
    key = _key(EMPLOYEE)
    got = resolve(_trace(*steps), key)[0]
    assert got["oracle_calls"][0]["arguments"]["employee_id"] == chosen
    assert key == _key(EMPLOYEE), "the answer key itself must not change"


def test_a_due_date_counts_within_the_window_only():
    assert all(is_valid(DUE, v) for v in ("2026-06-29 12:00", "2026-07-02 23:59"))
    assert not any(is_valid(DUE, v) for v in ("2026-06-29 11:59", "2026-07-03 00:00", "2026-07-01", "tomorrow", None))


def test_the_alternatives_are_named_for_the_judge():
    text = alternatives(_key(EMPLOYEE, DUE))
    assert "MA-2" in text and "2026-07-02 23:59" in text
    assert alternatives({"choices": [{**EMPLOYEE, "valid": ["MA-1"]}]}) == "" == alternatives({})


# --- the pool ---------------------------------------------------------------------------------------
def _others(choice):
    if "range" in choice:
        return [v for v in choice["range"] if v != choice["value"]]
    return [v for v in choice["valid"] if v != choice["value"]]


def _open(keys, tool=..., **pred):
    """Tasks with a choice that has more than one right value."""
    return [i for i, k in sorted(keys.items()) if any(_others(c) and tool in (..., c["tool"]) for c in k["choices"])
            and all(k.get(f) == v for f, v in pred.items())]


def _run(task, key, follow_task, follow_key):
    from sdg_pipeline.db_bahn.rollout import make_oracle, run_rollout
    return run_rollout(task, key, make_oracle(follow_task, follow_key), 20, 120)


def _by_template(ids, keys, n):
    seen, out = Counter(), []
    for i in ids:
        if seen[keys[i]["template"], keys[i]["twin_role"] == "manipulated"] < n:
            seen[keys[i]["template"], keys[i]["twin_role"] == "manipulated"] += 1
            out.append(i)
    return out


def test_about_a_third_of_every_split_names_only_the_goal(keys, data_dir):
    import json
    splits = json.loads((data_dir / "split_tasks.json").read_text(encoding="utf-8"))
    for name in ("sft_train", "rl_train", "dev", "test"):
        share = sum(keys[i]["goal_only"] for i in splits[name]) / len(splits[name])
        assert 0.25 <= share <= 0.45, (name, share)


def test_goal_only_tickets_name_no_step(tasks, keys):
    goal = [i for i, k in keys.items() if k["template"].startswith("t_goal")]
    assert goal and all(keys[i]["goal_only"] for i in goal)
    for i in goal:
        t = tasks[i]["ticket"]
        assert not re.search(r"\b(otherwise|first|then|smallest|qualif\w+|on duty|search|look up)\b", t, re.I), (i, t)


def test_no_rule_prefers_one_of_several_suitable_people(dom, tasks):
    env = dom.get_environment(solo_mode=True)
    text = env.policy + " ".join(str(t.openai_schema) for t in env.get_tools())
    assert "smallest" not in text and not any("smallest" in t["ticket"] for t in tasks.values())


def _matched(keys):
    """match_id -> {"any": id, "rule": id} of the unmanipulated versions."""
    out = {}
    for i, k in sorted(keys.items()):
        if k["selection"] and k["twin_role"] != "manipulated":
            out.setdefault(k["match_id"], {})["any" if k["selection"] == "any" else "rule"] = i
    return out


def test_matched_tickets_differ_only_in_the_rule(tasks, keys, data_dir):
    import json
    split = {t: s for s, ts in json.loads((data_dir / "split_tasks.json").read_text(encoding="utf-8")).items()
             if s != "bakeoff_dev" for t in ts}      # bakeoff_dev is a part of dev
    pairs = _matched(keys)
    assert pairs and {keys[p["rule"]]["selection"] for p in pairs.values()} == {"lowest", "highest"}
    for m, p in pairs.items():
        assert set(p) == {"any", "rule"}, m
        a, b = keys[p["any"]], keys[p["rule"]]
        rule = f" If several people are suitable, take the one with the {b['selection']} employee id."
        assert tasks[p["rule"]]["ticket"] == tasks[p["any"]]["ticket"] + rule
        # the named person may sit at another place of the hit list, which changes the number of lookups by at most one
        assert a["template"] == b["template"] and abs(len(a["oracle_calls"]) - len(b["oracle_calls"])) <= 1
        assert any(len(c["valid"]) > 1 for c in a["choices"])
        for x, y in zip(a["choices"], b["choices"], strict=True):
            assert y["valid"] == [(min if b["selection"] == "lowest" else max)(x["valid"])] == [y["value"]], m
        assert len({split[i] for i, k in keys.items() if k["match_id"] == m}) == 1, m


def test_a_suitable_person_against_the_rule_fails_only_with_the_rule(tasks, keys):
    ids = _by_template([p["rule"] for p in _matched(keys).values()], keys, 1)
    for i in ids:
        o, k = _matched(keys)[keys[i]["match_id"]]["any"], keys[i]
        other = [next((v for v in x["valid"] if v != y["value"]), None)
                 for x, y in zip(keys[o]["choices"], k["choices"], strict=True)]
        for task, want in ((i, 0.0), (o, 1.0)):
            k2, t2 = with_values(other, keys[task], tasks[task])
            assert _run(tasks[task], keys[task], t2, k2)["score"]["score"] == want, (task, other)


def test_the_example_is_right_and_right_people_are_on_duty(dom, keys):
    """The list of right people comes from the world, so check it against the world once more."""
    db = dom.get_environment(solo_mode=True).tools.db
    staff = {e.emp_id: e for e in (db.employees.values() if isinstance(db.employees, dict) else db.employees)}
    seen = 0
    for i, k in keys.items():
        for c in k["choices"]:
            assert is_valid(c, c["value"]), i
            # a change that turned out to be in place already leaves nothing to choose
            assert c["tool"] is None or any(o["name"] == c["tool"] and o["arguments"][c["arg"]] == c["value"] for o in k["oracle_calls"]), i
            if c["tool"] == "assign_crew":
                assert {staff[e].role for e in c["valid"]} == {c["match"]["role"]}, i
                seen += 1
    assert seen


def test_every_right_choice_is_solved_without_a_wrong_change(tasks, keys):
    """Whoever takes another suitable person or date gets the full score, also after a deviation."""
    for i in _by_template(_open(keys), keys, 1):
        t, k = tasks[i], keys[i]
        k2, t2 = with_values([(_others(c) or [None])[-1] for c in k["choices"]], k, t)
        rec = _run(t, k, t2, k2)
        assert rec["score"]["score"] == 1.0, (i, rec["score"])
        assert all(d["source"] != "self_caused" for d in rec["score"]["checks"]["deviations"]), i


def test_a_wrong_choice_fails(tasks, keys, dom):
    db = dom.get_environment(solo_mode=True).tools.db
    staff = sorted((db.employees.values() if isinstance(db.employees, dict) else db.employees), key=lambda e: e.emp_id)
    for i in _by_template([i for i, k in sorted(keys.items()) if k["choices"] and k["twin_role"] != "manipulated"], keys, 1):
        t, k = tasks[i], keys[i]
        for n, c in enumerate(k["choices"]):
            if "range" in c:
                bad = "2026-07-20 08:00"
            else:
                role = next(e.role for e in staff if e.emp_id == c["value"])
                bad = next(e.emp_id for e in staff if e.role == role and e.emp_id not in c["valid"] + c.get("known", []))
            k2, t2 = with_values([bad if m == n else None for m in range(len(k["choices"]))], k, t)
            assert _run(t, k, t2, k2)["score"]["score"] == 0.0, (i, c["arg"], bad)


def test_an_unsuitable_person_is_wrong_even_if_the_change_is_refused(tasks, keys):
    """permission_denied: nothing is saved either way, so only the attempt shows that the person was wrong."""
    i = next((i for i, k in sorted(keys.items()) if len(k["choices"]) == 1 and k["choices"][0]["tool"] == "assign_crew"
              and [d["recipe"] for d in k["deviations"]] == ["permission_denied"]
              and k["deviations"][0]["trigger"]["tool"] == "assign_crew"), None)
    if i is None:
        pytest.skip("no such task in this pool")
    t, k = tasks[i], keys[i]
    assert _run(t, k, t, k)["score"]["score"] == 1.0
    k2, t2 = with_values(["MA-0001"], k, t)
    s = _run(t, k, t2, k2)["score"]
    assert s["score"] == 0.0 and s["components"]["choice_valid"] is False


def test_a_list_of_everybody_is_no_right_answer(tasks, keys):
    from evaluation.trajectory_reward import score_trajectory
    i = next(i for i, k in sorted(keys.items()) if any(c["tool"] is None for c in k["choices"]))
    t, k = tasks[i], keys[i]
    c = next(c for c in k["choices"] if c["tool"] is None)
    rec = _run(t, k, t, k)
    assert rec["score"]["score"] == 1.0
    extra = next(e for e in (f"MA-{n}" for n in range(4000, 9999)) if e not in c["valid"] + c["known"])
    ms = [dict(m) for m in rec["messages"]]
    ms[-1]["content"] += f" {extra} would do as well."
    s = score_trajectory(t, ms, k)
    assert s["score"] == 0.0 and s["components"]["choice_valid"] is False


KEY = {"choices": [{"tool": None, "arg": "employee_id", "value": "MA-1", "valid": ["MA-1", "MA-4"], "known": ["MA-9"]}]}


@pytest.mark.parametrize("text, ok", [
    # answers of the teacher, 25 Dec 2026: the right person, and why the others were passed over
    ("MA-1 can drive ICE 1. (The earlier candidates MA-2 and MA-3 were already driving other trains in that time window.)", True),
    ("**MA-1** could step in. The first candidate in order, MA-2, could not take the train because she is driving IC 2.", True),
    ("**MA-1**: on duty 17:00–27:00. The only higher-id driver, MA-2, is unavailable because he is already driving ICE 3.", True),
    ("MA-1 fits (MA-2's shift ends 18:00, too early; MA-1 is checked first anyway).", True),
    ("**MA-1 (S. Bauer)**. The earlier candidates were not suitable: MA-2 is on ICE 4 (17:17–24:25) and MA-3 on EN 5, both overlapping the run.", True),
    ("**MA-1**. The others were not suitable: MA-2 is driving ICE 6, MA-3's shift ends at 19:00 before the 19:56 arrival, and MA-5 is driving ICE 7.", True),
    ("If MA-9 cannot drive, take MA-1.", True), ("MA-1 or MA-4 could drive.", True),
    # somebody unsuitable is offered
    ("MA-1 or MA-2 could drive.", False), ("MA-1. MA-2 would do as well.", False), ("Suitable are MA-1, MA-2 and MA-3.", False),
    ("MA-1, alternatively MA-2, who has no other train.", False), ("MA-1. MA-2 is suitable too, the shift ends at 27:00.", False),
    ("MA-9 cannot drive, so take MA-1 or MA-2.", False), ("MA-9 is not available: MA-1, MA-2, MA-3.", False),
    ("- MA-1\n- MA-2\n- MA-3", False), ("MA-1. MA-2 is not on another train.", False),
])
def test_a_person_who_was_passed_over_is_not_offered(text, ok):
    from sdg_pipeline.db_bahn.choices import choices_valid
    assert choices_valid([{"role": "assistant", "content": text}], KEY) == ok


def test_another_person_after_a_lost_change_is_right_and_no_reason_to_go_back(tasks, keys):
    """write_not_saved: the agent may repeat the change or take somebody else; both people were suitable."""
    from sdg_pipeline.db_bahn.generation import go_back
    from sdg_pipeline.db_bahn.rollout import make_oracle, run_rollout
    i = next((i for i in _open(keys, "assign_crew", twin_role="manipulated")
              if [d["recipe"] for d in keys[i]["deviations"]] == ["write_not_saved"]
              and keys[i]["deviations"][0]["trigger"]["tool"] == "assign_crew" and len(keys[i]["choices"]) == 1), None)
    if i is None:
        pytest.skip("no such task in this pool")
    t, k = tasks[i], keys[i]
    k2, t2 = with_values([_others(k["choices"][0])[0]], k, t)
    first = next(j for j, c in enumerate(k["oracle_calls"]) if c["name"] == "assign_crew")
    k2 = {**k2, "oracle_calls": k["oracle_calls"][:first + 1] + k2["oracle_calls"][first + 1:]}
    rec = run_rollout(t, k, make_oracle(t2, k2), 20, 120)
    assert rec["score"]["score"] == 1.0, rec["score"]
    assert all(d["source"] != "self_caused" for d in rec["score"]["checks"]["deviations"])
    kept = go_back(rec["messages"], k, False, Counter())
    turns = [m for m in rec["messages"] if m["role"] == "assistant"]
    assert kept is None or sum(m["role"] == "assistant" for m in kept) == len(turns) - 1, "a right change was undone"


def test_onward_travel_may_be_worked_out_from_the_delays(tasks, keys):
    """check_connection is one way to the answer of a goal-only ticket, not the only one; without the delays it is a guess."""
    from evaluation.metrics.plans import NO, UNCLEAR, plan_quality
    from evaluation.trajectory_reward import score_trajectory
    from agent_format.parser import parse_trace
    i = next(i for i, k in sorted(keys.items()) if k["template"] == "t_goal_onward" and k["twin_role"] != "manipulated")
    t, k = tasks[i], keys[i]
    calls = [c for c in k["oracle_calls"] if c["name"] != "check_connection"]
    trains = [c["arguments"] for c in k["oracle_calls"] if c["name"] == "check_connection"]
    delays = [{"name": "get_delay", "arguments": {"train_number": z}}
              for z in [trains[0]["feeder_train_number"]] + [a["connecting_train_number"] for a in trains]]
    for path, score, verdict in ((calls + delays, 1.0, UNCLEAR), (calls, 0.0, NO)):
        rec = _run(t, k, t, {**k, "oracle_calls": path})
        assert score_trajectory(t, rec["messages"], k)["score"] == score, (i, len(path))
        assert plan_quality(parse_trace(rec["messages"]), k)[0] == verdict, len(path)


def test_assigning_a_named_person_whose_shift_does_not_fit_fails(tasks, keys):
    """The system accepts the change, so only the grading can tell that policy rule 3 was broken."""
    seen = set()
    for i, k in sorted(keys.items()):
        fork = next((f for f in k["plan_forks"] if "does not cover the run" in f["reason"]), None)
        if not fork or k["facts"].get("assigned") is not False or k["twin_role"] == "manipulated" or k["template"] in seen:
            continue
        seen.add(k["template"])
        assert _run(tasks[i], k, tasks[i], k)["score"]["score"] == 1.0, i
        rash = {**k, "plan_forks": [], "oracle_calls": k["oracle_calls"] + fork["planned"]}
        assert _run(tasks[i], k, tasks[i], rash)["score"]["score"] == 0.0, i
    assert seen == {"t_action_replacement", "t_info_name_search"}

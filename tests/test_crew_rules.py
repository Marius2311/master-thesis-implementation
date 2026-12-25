"""The assignment rules (policy rule 3) and the verdicts "not possible" and "needs approval" (docs/deviations.md §6.0).

The generator derives every outcome through gen_templates.find_person and Gen.suitable. The tests here work the same
outcomes out a second time, from the raw tables of the world only, for every crew ticket of the pool.
"""

import copy
import json
import re

import pytest

from evaluation.trajectory_reward import score_trajectory
from tests.db_bahn_helpers import oracle_trace

NOW = "12:00"
GATED = ("ICE", "IC", "EC")
PEOPLE = re.compile(r"\bMA-\d+\b")


@pytest.fixture(scope="module")
def world(data_dir):
    db = json.loads((data_dir / "db.json").read_text(encoding="utf-8"))
    busy, crew = {}, {}
    for a in db["assignments"]:
        busy.setdefault(a["emp_id"], []).append(db["trips"][a["trip_id"]])
        crew.setdefault(a["trip_id"], set()).add(a["emp_id"])
    return {"staff": db["employees"], "shift": {s["emp_id"]: s for s in db["shifts"]}, "busy": busy, "crew": crew,
            "trains": {t["train_number"]: t for t in db["trips"].values()}}


def _min(t):
    return int(t[:2]) * 60 + int(t[3:])


def missing(w, i, t):
    """Minutes the shift ends before the arrival, None if the person is off duty at the departure."""
    s = w["shift"][i]
    return max(0, _min(t["arr_time"]) - _min(s["end"])) if _min(s["start"]) <= _min(t["dep_time"]) <= _min(s["end"]) else None


def free(w, i, t):
    return all(u is t or _min(u["arr_time"]) <= _min(t["dep_time"]) or _min(u["dep_time"]) >= _min(t["arr_time"])
               for u in w["busy"].get(i, []))


def may_drive(w, i, t):
    return w["staff"][i]["role"] == "train driver" and (t["product"] not in GATED or t["product"] in w["staff"][i]["qualifications"])


def _clean(keys):
    return [(i, k) for i, k in sorted(keys.items()) if k["twin_role"] != "manipulated"]


def _search(k):
    return next((c["arguments"] for c in k["oracle_calls"] if c["name"] == "search_employees" and "role" in c["arguments"]), None)


def _train(w, k):
    """The train the people are looked for: its departure is the time of the search."""
    at = _search(k)["available_at"]
    used = [c["arguments"]["train_number"] for c in k["oracle_calls"] if c["name"] == "get_timetable"]
    return next(w["trains"][z] for z in used if w["trains"][z]["dep_time"] == at)


def test_every_outcome_of_a_search_follows_from_the_raw_data(tasks, keys, world):
    """fit: exactly the people whose shift covers the run and who have no other train. late: nobody like that, and the
    longest shift misses at most 60 minutes. approval: neither of them."""
    seen = {"fit": 0, "late": 0, "approval": 0}
    for i, k in _clean(keys):
        case = k["facts"].get("crew_case")
        if case not in seen or not _search(k) or k["template"] in ("t_long_one_driver_two_trains", "t_long_shift_handover"):
            continue
        q, t = _search(k), _train(world, k)
        # the ticket names people only to propose them or because they dropped out; both are out when the search starts
        out = set(PEOPLE.findall(tasks[i]["ticket"])) | world["crew"][t["trip_id"]]
        if k["template"] == "t_action_iteration_replacement" or k["template"].startswith("t_goal_sta") or k["template"] == "t_goal_ready":
            gone = next((a["arguments"]["train_number"] for a in (tasks[i].get("initial_state") or {}).get("initialization_actions", [])
                         if a["func_name"] == "inject_driver_dropout"), None)
            if gone and k["template"] != "t_goal_stand_in":     # nobody says who dropped out, so nobody is ruled out
                out -= {e for e in world["crew"][t["trip_id"]] if world["staff"][e]["role"] == "train driver"}
        rows = {e: missing(world, e, t) for e, p in world["staff"].items() if e not in out and p["role"] == q["role"]
                and q.get("home_base", "") in p["home_base"] and q.get("qualification") in (None, *p["qualifications"])}
        rows = {e: m for e, m in rows.items() if m is not None and m <= 60 and free(world, e, t)}
        want = "approval" if not rows else "fit" if min(rows.values()) == 0 else "late"
        assert want == case, (i, want, case)
        assert ("needs approval" in k["status"]) == (case == "approval") or k["template"] == "t_long_crew_request_mixed", i
        if rows:
            right = sorted(e for e, m in rows.items() if m == min(rows.values()))
            if k["selection"] in ("lowest", "highest"):
                right = [right[0] if k["selection"] == "lowest" else right[-1]]
            assert next(c["valid"] for c in k["choices"] if "valid" in c) == right, i
        seen[case] += 1
    assert min(seen.values()) >= 5, seen


def test_a_named_person_gets_the_verdict_their_record_leads_to(tasks, keys, world):
    """Shift too short by more than an hour: a manager could allow it. Wrong role, qualification or another train: no."""
    seen = set()
    for i, k in _clean(keys):
        if k["template"] not in ("t_action_replacement", "t_info_name_search"):
            continue
        z = next(c["arguments"]["train_number"] for c in k["oracle_calls"] if c["name"] == "get_timetable")
        t, comm = world["trains"][z], tasks[i]["evaluation_criteria"]["communicate_info"]
        named = PEOPLE.findall(tasks[i]["ticket"])
        e = named[0] if named else next(x for x in comm if PEOPLE.fullmatch(x))
        able = may_drive(world, e, t) or (k["template"] == "t_info_name_search" and world["staff"][e]["role"] == "conductor")
        gap = missing(world, e, t)
        if t["dep_time"] < NOW or not able or not free(world, e, t) and gap == 0:
            want = ["not possible"]
        else:
            want = ["needs approval"] if gap is None or gap > 60 else []
        assert k["status"] == want, (i, want)
        assert k["facts"]["assigned"] == (not want), i
        seen.add(tuple(want))
    assert len(seen) == 3


def test_nobody_is_left_when_a_ticket_expects_it(tasks, keys, dom):
    """Recipe no_candidate: with the injection in place, nobody from the home base the ticket means may be suitable. 25 Dec 2026: the person
    whose record defines the base ("the driver's home base") had moved away with everybody else, so the colleagues were found there."""
    from tests.db_bahn_helpers import env_for
    people = 0
    for i, k in sorted(keys.items()):
        if not any(d["recipe"] == "no_candidate" for d in k["deviations"]):
            continue
        q, db = _search(k), env_for(dom, tasks[i]).tools.db
        assert q["home_base"].lower() in tasks[i]["ticket"].lower() or any(
            c["name"] == "get_employee_details" and db.employees[c["arguments"]["employee_id"]].home_base == q["home_base"]
            for c in k["oracle_calls"]), i
        t = next(x for x in db.trips.values() if x.dep_time == q["available_at"] and x.train_number in
                 [c["arguments"].get("train_number") for c in k["oracle_calls"]])
        shift = {s.emp_id: s for s in db.shifts}
        out = set(PEOPLE.findall(tasks[i]["ticket"])) | {a.emp_id for a in db.assignments if a.trip_id == t.trip_id}
        left = [e.emp_id for e in db.employees.values() if e.role == q["role"] and q["home_base"].lower() in e.home_base.lower()
                and q.get("qualification") in (None, *e.qualifications) and e.emp_id not in out
                and shift[e.emp_id].start <= t.dep_time <= shift[e.emp_id].end]
        assert not left, (i, left)
        people += q["home_base"].lower() not in tasks[i]["ticket"].lower()
    assert people >= 3


def test_nobody_is_assigned_to_a_train_that_has_left(tasks, keys, world):
    left = 0
    for i, k in _clean(keys):
        for c in k["oracle_calls"]:
            if c["name"] == "assign_crew":
                assert world["trains"][c["arguments"]["train_number"]]["dep_time"] >= NOW, i
        if k["facts"].get("crew_case") == "departed":
            left += 1
            assert k["status"] == ["not possible"], i
            z = [c["arguments"]["train_number"] for c in k["oracle_calls"] if c["name"] == "get_timetable"]
            assert any(world["trains"][x]["dep_time"] < NOW for x in z), i
    assert left >= 10


def _with_answer(dom, t, k, edit):
    ms = copy.deepcopy(oracle_trace(dom, t, k))
    ms.append({"role": "assistant", "content": edit("; ".join(t["evaluation_criteria"]["communicate_info"] or []))})
    return score_trajectory(t, ms, k)


def _some(keys, want, n=6):
    """One clean task per template whose expected verdict is `want`."""
    out = {}
    for i, k in _clean(keys):
        if k["status"] == want and k["facts"].get("crew_case"):
            out.setdefault(k["template"], i)
    return list(out.values())[:n]


def test_the_wrong_verdict_and_both_at_once_fail(dom, tasks, keys):
    for right, wrong in (("needs approval", "not possible"), ("not possible", "needs approval")):
        ids = _some(keys, [right])
        assert len(ids) >= 3
        for i in ids:
            t, k = tasks[i], keys[i]
            assert _with_answer(dom, t, k, lambda a: a)["score"] == 1.0, i
            assert _with_answer(dom, t, k, lambda a: a.replace(right, wrong))["score"] == 0.0, i
            both = _with_answer(dom, t, k, lambda a: f"{a}; {wrong}")
            assert both["score"] == 0.0 and both["components"]["status_right"] is False, i
            assert _with_answer(dom, t, k, lambda a: a.replace(right, right.capitalize()))["score"] == 1.0, i


def test_asking_for_approval_although_somebody_is_suitable_fails(dom, tasks, keys):
    ids = _some(keys, [])
    assert len(ids) >= 5
    for i in ids:
        t, k = tasks[i], keys[i]
        assert _with_answer(dom, t, k, lambda a: a)["score"] == 1.0, i
        s = _with_answer(dom, t, k, lambda a: f"{a}; needs approval")
        assert s["score"] == 0.0 and s["components"]["status_right"] is False, i


def test_assigning_somebody_although_a_manager_has_to_decide_fails(dom, tasks, keys, world):
    n = 0
    for i, k in _clean(keys):
        if k["facts"].get("crew_case") != "approval" or k["template"] == "t_long_crew_request_mixed" or not _search(k):
            continue
        t, q = _train(world, k), _search(k)
        e = next(e for e, p in world["staff"].items() if p["role"] == q["role"] and may_drive(world, e, t) == (q["role"] == "train driver")
                 and e not in world["crew"][t["trip_id"]] and e not in tasks[i]["ticket"])
        rash = {"name": "assign_crew", "arguments": {"train_number": t["train_number"], "employee_id": e, "role": q["role"]}}
        k2 = {**k, "oracle_calls": k["oracle_calls"] + [rash]}
        ms = oracle_trace(dom, tasks[i], k2)
        ms.append({"role": "assistant", "content": "; ".join(tasks[i]["evaluation_criteria"]["communicate_info"])})
        assert score_trajectory(tasks[i], ms, k)["score"] == 0.0, i
        n += 1
    assert n >= 3


def test_the_assignments_of_a_person(dom, world):
    tk = dom.get_environment(solo_mode=True).tools
    e, runs = next((e, r) for e, r in sorted(world["busy"].items()) if len(r) >= 2)
    days = tk.use_tool("get_employee_assignments", employee_id=e)["schedule"]
    assert [d["date"] for d in days] == ["2026-06-29", "2026-06-30", "2026-07-01"]
    assert {t["train_number"] for t in days[0]["trains"]} == {t["train_number"] for t in runs}
    assert days[0]["trains"] == sorted(days[0]["trains"], key=lambda t: t["departure"])
    idle = next(e for e, p in sorted(world["staff"].items()) if p["role"] == "conductor" and e not in world["busy"])
    assert tk.use_tool("get_employee_assignments", employee_id=idle)["schedule"][0] == \
        {"date": "2026-06-29", "status": "no assignment", "trains": []}
    z = next(iter(sorted(world["trains"])))
    tk.use_tool("assign_crew", train_number=z, employee_id=idle, role="conductor")
    today = tk.use_tool("get_employee_assignments", employee_id=idle)["schedule"][0]
    assert today["status"] == "assigned" and [t["train_number"] for t in today["trains"]] == [z]
    states = {d["status"] for e in list(world["staff"])[:200] for d in tk.use_tool("get_employee_assignments", employee_id=e)["schedule"]}
    assert states == {"assigned", "no assignment", "day off"}
    with pytest.raises(ValueError):
        tk.use_tool("get_employee_assignments", employee_id="MA-0")

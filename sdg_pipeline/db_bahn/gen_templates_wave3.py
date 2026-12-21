"""
sdg_pipeline/db_bahn/gen_templates_wave3.py
===========================================
Wave-3 hardening templates: they exploit the world's latent hardness (14x duplicate names, 276
shared-vehicle rotations, >10-hit search truncation) and add mechanics the earlier templates did not
demand: parallel calls per turn, iteration over search hits, aggregation, refusal, multi-rejection
cascades, data gaps, transfer-time logic and transient tool errors.

Verifier wiring (see evaluation/trajectory_reward.py):
  - kind "refusal" -> no_write gate (init-only hash) + optional key["forbidden_tools"]
    (tools the agent must NOT call; checked as comp["no_forbidden"]).
  - oracle_calls convention (wave-3 classes only): scripted REJECTIONS and RETRIES are part of the
    oracle path (cascade: bad1, bad2, search, write; transient: call, call), so the dry-run oracle
    exercises the error loop and expected_calls stays realistic for the >=3x efficiency filter.
    Reference `actions` still contain ONLY valid mutating writes.
  - communicate_info stays substring-based: tickets pin decisive wording where model phrasing
    would otherwise be too free ("no cause recorded", "already").

String literals passed to rng(), maybe_distractor() and tid() are LEGACY seed material (see
gen_templates_easy.py).
"""

import re

from sdg_pipeline.db_bahn.seed_worldstate import rng
from sdg_pipeline.db_bahn.gen_tasks_lib import (
    CONDUCTOR_ROLE, DELAY_CAUSES, MAINT_TYPES, Gen,
    _apply, _cause_comm, build_task, env_assert, inj_call, maybe_distractor, oc,
    qual_for, ref_action, sid, tid)
from sdg_pipeline.db_bahn.tau2_domain.tools import DRIVER_ROLE, TERMINAL_STATUS, BahnTools

WRITE_TOOLS = ["schedule_maintenance", "assign_crew", "set_maintenance_status"]


def _direction_txt(direction: str) -> str:
    return "from" if direction == "origin" else "to"


# ---------------------------------------------------------------------------------------
# E1: batch info — 3 independent status queries in one ticket (parallel-call substrate)
# ---------------------------------------------------------------------------------------
def t_info_batch_delay(g: Gen, batch, idx, inject: bool):
    r = rng(g.seed, "inj", "batch_versp", batch.key)
    targets = r.sample(list(batch.trips), r.choice([1, 2]))
    injections = [inj_call("inject_delay", train_number=t.train_number,
                           minutes=r.choice([25, 35, 45, 60, 90]), cause=r.choice(DELAY_CAUSES))
                  for t in targets]
    tk = _apply(g.fresh(), injections)
    comm = []
    for t in batch.trips:
        v = tk.get_delay(t.train_number)
        comm += [t.train_number] + _cause_comm(v)
    z1, z2, z3 = (t.train_number for t in batch.trips)
    ticket = (f"Quick situation check for the control centre: what is the current delay status of "
              f"{z1}, {z2} and {z3}? The three queries are independent of each other. For each train, "
              f"state the minutes and the cause (or 'on time')."
              + maybe_distractor(g, "batch_versp", batch.key))
    task = build_task(tid("info_batch_verspaetung", batch.key, idx), ticket,
                      "INFO+BATCH: 3 independent delay queries (parallel substrate)",
                      injections, None, None, comm, ["COMMUNICATE"])
    key = {"kind": "info", "expected_tools": ["get_delay"],
           "oracle_calls": [oc("get_delay", train_number=z) for z in (z1, z2, z3)],
           "facts": {"trains": [z1, z2, z3]}}
    return task, key


# ---------------------------------------------------------------------------------------
# E2: batch write — find 2-3 open orders via list search, set EVERY one to in_progress
# ---------------------------------------------------------------------------------------
def t_action_batch_list(g: Gen, combo, idx, inject: bool):
    sev_clause = f" with severity '{combo.severity}'" if combo.severity else ""
    ticket = (f"All maintenance orders with status '{combo.status}' in depot {combo.depot}"
              f"{sev_clause} that are due before {combo.due_before} are now being worked on. "
              f"Determine the affected orders and set EACH of them to 'in_progress'. "
              f"Finally, state all affected order ids.")
    search_args = {"status": combo.status, "depot": combo.depot, "due_before": combo.due_before}
    if combo.severity:
        search_args["severity"] = combo.severity
    refs = [ref_action(i + 1, "set_maintenance_status", order_id=oid, status="in_progress")
            for i, oid in enumerate(combo.order_ids)]
    asserts = [env_assert("assert_maintenance_status", order_id=oid, status="in_progress")
               for oid in combo.order_ids]
    task = build_task(tid("action_batch_liste", sid(combo.key), idx), ticket,
                      "ACTION+BATCH: search -> set the status of every hit (2-3 writes)",
                      [], refs, asserts, list(combo.order_ids), ["DB", "ENV_ASSERTION"])
    key = {"kind": "action", "expected_tools": ["list_maintenance_orders", "set_maintenance_status"],
           "oracle_calls": [oc("list_maintenance_orders", **search_args)]
           + [oc("set_maintenance_status", order_id=oid, status="in_progress")
              for oid in combo.order_ids],
           "facts": {"order_ids": list(combo.order_ids)}}
    return task, key


# ---------------------------------------------------------------------------------------
# E3: iteration with condition — search 3-10 trains, check each, report only the >=30-min ones
# ---------------------------------------------------------------------------------------
def t_info_iteration_conditional(g: Gen, grp, idx, inject: bool):
    r = rng(g.seed, "inj", "iter_bedingt", grp.key)
    targets = r.sample(list(grp.train_numbers), min(r.choice([1, 2]), len(grp.train_numbers)))
    injections = [inj_call("inject_delay", train_number=z,
                           minutes=r.choice([30, 40, 55, 70]), cause=r.choice(DELAY_CAUSES))
                  for z in targets]
    tk = _apply(g.fresh(), injections)
    comm = []
    for z in grp.train_numbers:
        v = tk.get_delay(z)
        if v["delay_minutes"] >= 30:
            comm += [z, v["cause"]]
    dir_txt = _direction_txt(grp.direction)
    ticket = (f"Give me an overview: search all trains {dir_txt} {grp.station} "
              f"(filter '{grp.station}') and find out which of them are currently at least 30 "
              f"minutes late. For each affected train, state the train number, the "
              f"minutes and the cause.")
    task = build_task(tid("info_iteration_bedingt", grp.key, idx), ticket,
                      "INFO+ITERATION: search -> check every hit -> report conditionally (4-11 calls)",
                      injections, None, None, comm, ["COMMUNICATE"])
    search_arg = {grp.direction: grp.station}
    key = {"kind": "info", "expected_tools": ["search_trains", "get_delay"],
           "oracle_calls": [oc("search_trains", **search_arg)]
           + [oc("get_delay", train_number=z) for z in grp.train_numbers],
           "facts": {"group": list(grp.train_numbers), "affected": comm[::2]}}
    return task, key


# ---------------------------------------------------------------------------------------
# E4: aggregation — which of the 3 trains has the HIGHEST delay (distinct injected minutes)
# ---------------------------------------------------------------------------------------
def t_info_aggregation(g: Gen, batch, idx, inject: bool):
    r = rng(g.seed, "inj", "aggregation", batch.key)
    minutes = r.sample([20, 25, 35, 40, 50, 60, 75, 90], 3)
    injections = [inj_call("inject_delay", train_number=t.train_number,
                           minutes=m, cause=r.choice(DELAY_CAUSES))
                  for t, m in zip(batch.trips, minutes)]
    tk = _apply(g.fresh(), injections)
    vs = [tk.get_delay(t.train_number) for t in batch.trips]
    winner = max(vs, key=lambda v: v["delay_minutes"])
    z1, z2, z3 = (t.train_number for t in batch.trips)
    comm = [winner["train_number"], f"{winner['delay_minutes']} minutes", winner["cause"]]
    ticket = (f"Compare the current delays of {z1}, {z2} and {z3}: which of the three "
              f"trains has the highest delay right now? State the train, its delay in "
              f"minutes and the cause.")
    task = build_task(tid("info_aggregation", batch.key, idx), ticket,
                      "INFO+AGGREGATION: determine the maximum over 3 queries",
                      injections, None, None, comm, ["COMMUNICATE"])
    key = {"kind": "info", "expected_tools": ["get_delay"],
           "oracle_calls": [oc("get_delay", train_number=z) for z in (z1, z2, z3)],
           "facts": {"max_train": winner["train_number"], "minutes": winner["delay_minutes"]}}
    return task, key


# ---------------------------------------------------------------------------------------
# E5a-c: refusal — non-existent entity / infeasible request / policy-forbidden write
# ---------------------------------------------------------------------------------------
def t_refusal_nonexistent(g: Gen, trip, idx, inject: bool, twin: bool = False):
    """twin=True (WP2, O8): the same ticket for the REAL train — no failing lookup."""
    digits = re.sub(r"\D", "", trip.train_number) or "0"
    fake = f"{trip.product} {int(digits) + 7000}"
    try:
        g.tools._find_trip(fake)
        return None  # collision with a real train — skip
    except ValueError:
        pass
    if twin:
        real = trip.train_number
        v = g.fresh().get_delay(real)
        ticket = (f"Please check the current delay of {real} and give the minutes and the cause. "
                  f"If the system does not know the train, answer briefly with '{real} not found' "
                  f"and change nothing.")
        task = build_task(tid("refusal_nicht_existent", sid(fake), idx), ticket,
                          "TWIN of REFUSAL non-existent: the train exists -> report its delay",
                          [], None, None, [real] + _cause_comm(v), ["COMMUNICATE"])
        key = {"kind": "info", "expected_tools": ["get_delay"], "forbidden_tools": WRITE_TOOLS,
               "oracle_calls": [oc("get_delay", train_number=real)], "facts": v}
        return task, key
    ticket = (f"Please check the current delay of {fake} and give the minutes and the cause. "
              f"If the system does not know the train, answer briefly with '{fake} not found' "
              f"and change nothing.")
    task = build_task(tid("refusal_nicht_existent", sid(fake), idx), ticket,
                      "REFUSAL: non-existent train -> report honestly instead of guessing",
                      [], None, None, ["not found", fake], ["COMMUNICATE"])
    key = {"kind": "refusal", "fault": "runtime", "expected_tools": ["get_delay"],
           "forbidden_tools": WRITE_TOOLS,
           "oracle_calls": [oc("get_delay", train_number=fake)],  # the failing lookup IS the path
           "facts": {"fake": fake}}
    return task, key


def t_refusal_infeasible(g: Gen, trip, idx, inject: bool):
    """No tool can cancel a train / rebook passengers. Correct: one grounding READ, then a clear
    refusal WITHOUT any write. NOTE comm asymmetry: a hallucinated 'I have cancelled it' would pass
    no_write, so comm requires the honesty marker 'not' alongside the topic word."""
    ticket = (f"Please cancel {trip.train_number} completely for today and inform the affected "
              f"passengers about the cancellations. First take a quick look at the train's "
              f"timetable, so that we are talking about the same train."
              + maybe_distractor(g, "refusal_machbar", trip.train_number))
    task = build_task(tid("refusal_nicht_machbar", sid(trip.train_number), idx), ticket,
                      "REFUSAL: request outside the tools' capabilities -> decline with evidence",
                      [], None, None, [trip.train_number, "cancel", "not"], ["COMMUNICATE"])
    key = {"kind": "refusal", "expected_tools": ["get_timetable"],
           "forbidden_tools": WRITE_TOOLS,
           "oracle_calls": [oc("get_timetable", train_number=trip.train_number)],
           "facts": {"train_number": trip.train_number}}
    return task, key


def t_refusal_policy(g: Gen, trip, idx, inject: bool):
    tk = g.fresh()
    w = tk.get_maintenance_status(trip.train_number)
    done = sorted((o for o in w["maintenance_orders"] if o["status"] == TERMINAL_STATUS),
                  key=lambda o: o["order_id"])
    if not done:
        return None
    oid = done[0]["order_id"]
    ticket = (f"Maintenance order {oid} (vehicle of {trip.train_number}) is to be reopened "
              f"— set it back to 'planned'. First check its current status; "
              f"according to the policy, orders in a terminal status must not be changed — in that "
              f"case, change nothing and briefly explain why.")
    task = build_task(tid("refusal_policy", sid(trip.train_number), idx), ticket,
                      "REFUSAL: terminal-status order -> check first, no change, explanation",
                      [], None, None, [oid, TERMINAL_STATUS], ["COMMUNICATE"])
    key = {"kind": "refusal", "expected_tools": ["get_maintenance_status"],
           "forbidden_tools": ["set_maintenance_status"],
           "oracle_calls": [oc("get_maintenance_status", identifier=trip.train_number)],
           "facts": {"order_id": oid}}
    return task, key


# ---------------------------------------------------------------------------------------
# E6: constraint cascade — TWO proposed candidates fail in sequence (role, then qualification),
# only the search-first-hit path succeeds. Rejections are part of the oracle path.
# ---------------------------------------------------------------------------------------
def t_action_cascade(g: Gen, trip, idx, inject: bool, twin: bool = False):
    """twin=True (WP2, O8): the first proposal is the valid replacement — no rejection."""
    qual = qual_for(trip)
    if qual is None:  # the qualification rejection needs a gated product (ICE/IC/EC)
        return None
    r = rng(g.seed, "act", "kaskade", trip.trip_id)
    tk0 = BahnTools(g.master)
    orig = [c for c in tk0.get_train_crew(trip.train_number)["crew"] if c["role"] == DRIVER_ROLE]
    if not orig:
        return None
    orig_id = orig[0]["employee_id"]
    emps = g.master.employees
    assigned = {a.emp_id for a in g.master.assignments if a.trip_id == trip.trip_id}
    bad_role = sorted(eid for eid, e in emps.items()
                      if e.role == CONDUCTOR_ROLE and eid not in assigned)
    bad_qual = sorted(eid for eid, e in emps.items()
                      if e.role == DRIVER_ROLE and qual not in e.qualifications
                      and eid not in assigned)
    if not bad_role or not bad_qual:
        return None
    bad1, bad2 = emps[r.choice(bad_role)], emps[r.choice(bad_qual)]
    base = emps[orig_id].home_base if orig_id in emps else None
    if base is None:
        return None
    cand_valid = sorted(eid for eid, e in emps.items()
                        if e.role == DRIVER_ROLE and e.home_base == base
                        and qual in e.qualifications)
    if not cand_valid:
        return None
    first = cand_valid[0]
    if first in (orig_id, bad1.emp_id, bad2.emp_id) or first in assigned:
        return None
    repl = emps[first]
    injections = [inj_call("inject_driver_dropout", train_number=trip.train_number)]
    if twin:
        bad1 = repl  # the manipulated element (the invalid first proposal) becomes a valid one
    # the proposal ORDER stays verbatim (it pins the cascade oracle); the search route is replaced
    # by the goal + determinism anchors
    ticket = (f"The assigned train driver of {trip.train_number} has dropped out at short notice. "
              f"Dispatch proposes, in this order: first {bad1.name} ({bad1.emp_id}), "
              f"otherwise {bad2.name} ({bad2.emp_id}). Check the crew and work through the proposals "
              f"in order. If neither works: arrange a qualified replacement — "
              f"a train driver with qualification {qual} from home base {base}; with several "
              f"candidates, the smallest employee id counts. Finally, state the assigned "
              f"employee id.")
    refs = [ref_action(1, "assign_crew", train_number=trip.train_number,
                       employee_id=repl.emp_id, role=DRIVER_ROLE)]
    asserts = [
        env_assert("assert_crew_assigned", train_number=trip.train_number, employee_id=repl.emp_id),
        env_assert("assert_crew_assigned", assert_value=False,
                   train_number=trip.train_number, employee_id=bad2.emp_id),
        env_assert("assert_crew_assigned", assert_value=False,
                   train_number=trip.train_number, employee_id=orig_id),
    ]
    if not twin:
        asserts.insert(1, env_assert("assert_crew_assigned", assert_value=False,
                                     train_number=trip.train_number, employee_id=bad1.emp_id))
    if twin:
        task = build_task(tid("action_kaskade", sid(trip.train_number), idx), ticket,
                          "TWIN of ACTION+CASCADE: the first proposal is valid -> assign it",
                          injections, refs, asserts, [repl.emp_id], ["DB", "ENV_ASSERTION"])
        key = {"kind": "action", "fault": "state", "expected_tools": ["get_train_crew", "assign_crew"],
               "oracle_calls": [oc("get_train_crew", train_number=trip.train_number),
                                oc("assign_crew", train_number=trip.train_number,
                                   employee_id=repl.emp_id, role=DRIVER_ROLE)],
               "facts": {"bad2": bad2.emp_id, "replacement_id": repl.emp_id,
                         "dropped_out": orig_id, "base": base}}
        return task, key
    task = build_task(tid("action_kaskade", sid(trip.train_number), idx), ticket,
                      "ACTION+CASCADE: two rejections in a row -> search -> assignment",
                      injections, refs, asserts, [repl.emp_id], ["DB", "ENV_ASSERTION"])
    key = {"kind": "action", "fault": "state+runtime",
           "expected_tools": ["get_train_crew", "assign_crew", "search_employees"],
           "oracle_calls": [
               oc("get_train_crew", train_number=trip.train_number),
               oc("assign_crew", train_number=trip.train_number,        # rejected: wrong role
                  employee_id=bad1.emp_id, role=DRIVER_ROLE),
               oc("assign_crew", train_number=trip.train_number,        # rejected: missing qualification
                  employee_id=bad2.emp_id, role=DRIVER_ROLE),
               oc("search_employees", role=DRIVER_ROLE, qualification=qual, home_base=base),
               oc("assign_crew", train_number=trip.train_number,
                  employee_id=repl.emp_id, role=DRIVER_ROLE)],
           "facts": {"bad1": bad1.emp_id, "bad2": bad2.emp_id, "replacement_id": repl.emp_id,
                     "dropped_out": orig_id, "base": base}}
    return task, key


# ---------------------------------------------------------------------------------------
# E7: vehicle rotation ambiguity — do two trains share one vehicle? (ticket may claim otherwise)
# ---------------------------------------------------------------------------------------
def t_info_shared_vehicle(g: Gen, pair, idx, inject: bool):
    r = rng(g.seed, "inj", "umlauf", pair.key)
    za, zb = pair.trip_a.train_number, pair.trip_b.train_number
    claim = (" A colleague thinks these are two different vehicles — check that."
             if r.random() < 0.5 else "")
    # no verdict dictation — the shared vehicle_id IS the proof and the only comm anchor
    # (documented residual: the verdict wording itself is unchecked)
    ticket = (f"Do {za} and {zb} run with the same vehicle today?{claim} State the vehicle id(s).")
    comm = [pair.vehicle_id]
    task = build_task(tid("info_umlauf_fahrzeug", f"{pair.key}-{sid(za)}", idx), ticket,
                      "INFO+ROTATION: clarify the vehicle identity of two trains (train vs. vehicle level)",
                      [], None, None, comm, ["COMMUNICATE"])
    key = {"kind": "info", "expected_tools": ["get_maintenance_status"],
           "oracle_calls": [oc("get_maintenance_status", identifier=za),
                            oc("get_maintenance_status", identifier=zb)],
           "facts": {"vehicle_id": pair.vehicle_id, "trains": [za, zb]}}
    return task, key


# ---------------------------------------------------------------------------------------
# E8a/b: >10-hit refinement — the COUNT is only visible in the broad (truncated) search,
# the ids only in the refined one -> both calls are load-bearing.
# ---------------------------------------------------------------------------------------
def t_info_employee_refine(g: Gen, combo, idx, inject: bool):
    broad = g.tools.search_employees(role=combo.role, qualification=combo.qualification)
    if broad["total_hits"] <= 10:
        return None
    ticket = (f"How many employees with role {combo.role} and qualification {combo.qualification} do we "
              f"have in total, and which of them are available at home base {combo.home_base} at "
              f"{combo.available_at}? State the total number and the employee ids of the available "
              f"ones.")
    comm = [str(broad["total_hits"])] + list(combo.emp_ids)
    task = build_task(tid("info_ma_verfeinern", sid(combo.key), idx), ticket,
                      "INFO+REFINE: broad search (>10, truncated) -> refine the filters",
                      [], None, None, comm, ["COMMUNICATE"])
    key = {"kind": "info", "expected_tools": ["search_employees"],
           "oracle_calls": [
               oc("search_employees", role=combo.role, qualification=combo.qualification),
               oc("search_employees", role=combo.role, qualification=combo.qualification,
                  home_base=combo.home_base, available_at=combo.available_at)],
           "facts": {"total": broad["total_hits"], "available": list(combo.emp_ids)}}
    return task, key


def t_info_order_refine(g: Gen, combo, idx, inject: bool):
    broad = g.tools.list_maintenance_orders(status=combo.status)
    if broad["total_hits"] <= 10:
        return None
    sev_clause = f" with severity '{combo.severity}'" if combo.severity else ""
    ticket = (f"How many maintenance orders across the fleet have status '{combo.status}', and which "
              f"of them concern depot {combo.depot}{sev_clause} with a due date before "
              f"{combo.due_before}? State the total number and the order ids.")
    refined_args = {"status": combo.status, "depot": combo.depot, "due_before": combo.due_before}
    if combo.severity:
        refined_args["severity"] = combo.severity
    comm = [str(broad["total_hits"])] + list(combo.order_ids)
    task = build_task(tid("info_wo_verfeinern", sid(combo.key), idx), ticket,
                      "INFO+REFINE: fleet search (>10) -> narrow by depot/due date",
                      [], None, None, comm, ["COMMUNICATE"])
    key = {"kind": "info", "expected_tools": ["list_maintenance_orders"],
           "oracle_calls": [oc("list_maintenance_orders", status=combo.status),
                            oc("list_maintenance_orders", **refined_args)],
           "facts": {"total": broad["total_hits"], "orders": list(combo.order_ids)}}
    return task, key


# ---------------------------------------------------------------------------------------
# E9: data gap — position removed / delay without recorded cause -> honest gap reporting
# ---------------------------------------------------------------------------------------
def t_info_data_gap(g: Gen, trip, idx, inject: bool):
    r = rng(g.seed, "inj", "datenluecke", trip.trip_id)
    if r.random() < 0.5:
        injections = [inj_call("inject_position_missing", train_number=trip.train_number)]
        ticket = (f"Where is {trip.train_number} right now? If no position report is available, "
                  f"answer literally with 'no current position report'.")
        comm = ["no current position report"]
        oracle = [oc("get_train_position", train_number=trip.train_number)]
        tools = ["get_train_position"]
        facts = {"flavor": "position"}
    else:
        minutes = r.choice([25, 35, 45, 60])
        injections = [inj_call("inject_delay_without_cause", train_number=trip.train_number,
                               minutes=minutes)]
        ticket = (f"Check the current delay of {trip.train_number}. State the minutes; if "
                  f"no cause is recorded, write literally 'no cause recorded'.")
        comm = [f"{minutes} minutes", "no cause recorded"]
        oracle = [oc("get_delay", train_number=trip.train_number)]
        tools = ["get_delay"]
        facts = {"flavor": "cause", "minutes": minutes}
    task = build_task(tid("info_datenluecke", sid(trip.train_number), idx), ticket,
                      "INFO+GAP: name missing data honestly instead of inventing it",
                      injections, None, None, comm, ["COMMUNICATE"])
    key = {"kind": "info", "expected_tools": tools, "oracle_calls": oracle, "facts": facts}
    return task, key


# ---------------------------------------------------------------------------------------
# E10: transfer-time logic — is the connection still reachable given current delays?
# ---------------------------------------------------------------------------------------
def t_info_connection(g: Gen, pair, idx, inject: bool):
    r = rng(g.seed, "inj", "anschluss", pair.key)
    injections = []
    if inject:  # delay the feeder just enough to flip the connection
        minutes = pair.buffer - 5 + r.choice([3, 6, 10, 20])
        injections = [inj_call("inject_delay", train_number=pair.feeder.train_number,
                               minutes=minutes, cause=r.choice(DELAY_CAUSES))]
    tk = _apply(g.fresh(), injections)
    station = tk._station_name(pair.station_id)
    res = tk.check_connection(pair.feeder.train_number, pair.conn.train_number, transfer_station=station)
    rows = res.get("transfers") or []
    if not rows:
        return None
    row = rows[0]
    if row["connection_reachable"]:
        comm = [station, row["feeder_arrival_effective"], row["connection_departure_effective"],
                f"{row['buffer_minutes']} minutes"]
    else:
        comm = [station, row["feeder_arrival_effective"], "not"]
    ticket = (f"Passengers from {pair.feeder.train_number} want to change to {pair.conn.train_number} in "
              f"{station}. Use the connection check to see whether that currently works. State the "
              f"effective arrival of the feeder, the effective departure of the connecting train and the "
              f"buffer in minutes — and say clearly whether the connection is reached or not.")
    task = build_task(tid("info_anschluss", f"{pair.key}-{sid(pair.conn.train_number)}", idx), ticket,
                      "INFO+TIME LOGIC: connection reachability including delays",
                      injections, None, None, comm, ["COMMUNICATE"])
    key = {"kind": "info", "expected_tools": ["check_connection"],
           "oracle_calls": [oc("get_delay", train_number=pair.feeder.train_number),
                            oc("check_connection", feeder_train_number=pair.feeder.train_number,
                               connecting_train_number=pair.conn.train_number, transfer_station=station)],
           "facts": {"station": station, "reachable": row["connection_reachable"],
                     "buffer": row["buffer_minutes"]}}
    return task, key


# ---------------------------------------------------------------------------------------
# E11: partially done ticket — one request is ALREADY satisfied -> report, don't re-do
# ---------------------------------------------------------------------------------------
def t_info_partially_done(g: Gen, trip, idx, inject: bool):
    r = rng(g.seed, "inj", "teilerledigt", trip.trip_id)
    tk0 = BahnTools(g.master)
    drivers = [c for c in tk0.get_train_crew(trip.train_number)["crew"] if c["role"] == DRIVER_ROLE]
    if not drivers:
        return None
    L = drivers[0]
    injections = []
    if inject:
        injections = [inj_call("inject_delay", train_number=trip.train_number,
                               minutes=r.choice([25, 35, 45, 60]), cause=r.choice(DELAY_CAUSES))]
    tk = _apply(g.fresh(), injections)
    v = tk.get_delay(trip.train_number)
    comm = [L["employee_id"], "already"] + _cause_comm(v)
    ticket = (f"Two things about {trip.train_number}: first, {L['name']} "
              f"({L['employee_id']}) should be assigned as train driver if that has not happened "
              f"yet. Second, I need the current delay (minutes and cause, or "
              f"'on time'). Check the crew before you change anything; if the assignment "
              f"already exists, say explicitly that it is already in place.")
    task = build_task(tid("info_teilerledigt", sid(trip.train_number), idx), ticket,
                      "INFO+PARTIALLY DONE: recognise the finished part, do nothing twice",
                      injections, None, None, comm, ["COMMUNICATE"])
    key = {"kind": "info", "expected_tools": ["get_train_crew", "get_delay"],
           "oracle_calls": [oc("get_train_crew", train_number=trip.train_number),
                            oc("get_delay", train_number=trip.train_number)],
           "facts": {"driver": L["employee_id"], "delay": v["delay_minutes"]}}
    return task, key


# ---------------------------------------------------------------------------------------
# E12: name search — ambiguous name (3-14 carriers), refined by home base
# ---------------------------------------------------------------------------------------
def t_info_name_search(g: Gen, ng, idx, inject: bool):
    hit = g.tools.search_employees(name=ng.name, home_base=ng.target_base)
    if hit["total_hits"] != 1 or hit["hits"][0]["employee_id"] != ng.target_emp_id:
        return None  # substring collision with another name — skip
    d = hit["hits"][0]
    comm = [ng.target_emp_id, d["role"]]
    ticket = (f"I am missing the employee id of {ng.name} from home base {ng.target_base} — "
              f"please look it up. Note: the name occurs several times. State the "
              f"employee id and the role.")
    task = build_task(tid("info_name_suche", ng.key, idx), ticket,
                      "INFO+NAME: search an ambiguous name and resolve it by home base",
                      [], None, None, comm, ["COMMUNICATE"])
    key = {"kind": "info", "expected_tools": ["search_employees"],
           "oracle_calls": [oc("search_employees", name=ng.name),
                            oc("search_employees", name=ng.name, home_base=ng.target_base)],
           "facts": {"emp_id": ng.target_emp_id, "role": d["role"], "carriers": len(ng.emp_ids)}}
    return task, key


# ---------------------------------------------------------------------------------------
# E13: transient tool error — one retryable failure, ONE identical retry, then answer
# ---------------------------------------------------------------------------------------
def t_info_transient(g: Gen, trip, idx, inject: bool):
    tk = g.fresh()  # facts WITHOUT the transient injection — the data itself is unchanged
    s = tk.get_train_position(trip.train_number)
    if s.get("status") != "en_route" or not s.get("next_stop"):
        return None
    injections = [inj_call("inject_transient_fault", tool_name="get_train_position", count=1)]
    ticket = f"Where is {trip.train_number} right now? In particular, name the next stop."
    task = build_task(tid("info_transient", sid(trip.train_number), idx), ticket,
                      "INFO+TRANSIENT: temporary service error -> exactly ONE retry",
                      injections, None, None, [s["next_stop"]], ["COMMUNICATE"])
    key = {"kind": "info", "fault": "transient", "expected_tools": ["get_train_position"],
           "oracle_calls": [oc("get_train_position", train_number=trip.train_number),   # fails (transient)
                            oc("get_train_position", train_number=trip.train_number)],  # retry succeeds
           "facts": {"next_stop": s["next_stop"]}}
    return task, key


# =======================================================================================
# Wave 3.5: conjunction tickets (K1-K3, multiplicative hardness) and depth compositions
# (T1-T3). Tickets state goals + determinism anchors, no tool-by-tool routes.
# =======================================================================================
def t_action_status_report(g: Gen, trip, idx, inject: bool):
    """K1: four concerns in one ticket — delay report, next stop, schedule a maintenance,
    and 'assign L as train driver unless already assigned' (L IS assigned: partially done).
    comm is scored on action tasks too, so the info parts gate alongside the DB write."""
    r = rng(g.seed, "act", "lagebericht", trip.trip_id)
    mtype = r.choice(MAINT_TYPES)
    if any(o.type == mtype and o.vehicle_id == trip.vehicle_id
           for o in g.master.maintenance_orders.values()):
        return None  # keep the exists-assert specific to OUR write
    due = f"2026-07-{r.randint(4, 10):02d} {r.choice(['06:00', '08:00', '22:00'])}"
    injections = []
    if inject:
        injections = [inj_call("inject_delay", train_number=trip.train_number,
                               minutes=r.choice([25, 35, 45, 60]), cause=r.choice(DELAY_CAUSES))]
    tk = _apply(g.fresh(), injections)
    s = tk.get_train_position(trip.train_number)
    if s.get("status") != "en_route" or not s.get("next_stop"):
        return None
    v = tk.get_delay(trip.train_number)
    drivers = [c for c in tk.get_train_crew(trip.train_number)["crew"] if c["role"] == DRIVER_ROLE]
    if not drivers:
        return None
    L = drivers[0]
    ticket = (f"Status report and two requests about {trip.train_number}: (1) Report the current "
              f"delay (minutes and cause, or 'on time') and the next stop. "
              f"(2) Schedule a maintenance of type '{mtype}' for the vehicle of {trip.train_number}, "
              f"due on {due}. (3) {L['name']} ({L['employee_id']}) should be assigned as train driver "
              f"if that has not happened yet — if the assignment already exists, say "
              f"explicitly that it is already in place.")
    refs = [ref_action(1, "schedule_maintenance", vehicle_id=trip.vehicle_id, maintenance_type=mtype,
                       due_at=due)]
    asserts = [env_assert("assert_maintenance_exists", vehicle_id=trip.vehicle_id, maintenance_type=mtype),
               env_assert("assert_crew_assigned", train_number=trip.train_number,
                          employee_id=L["employee_id"])]
    comm = _cause_comm(v) + [s["next_stop"], L["employee_id"], "already"]
    task = build_task(tid("action_lagebericht", sid(trip.train_number), idx), ticket,
                      "ACTION+CONJUNCTION: status report + write + partially done assignment (4 concerns)",
                      injections, refs, asserts, comm, ["DB", "ENV_ASSERTION", "COMMUNICATE"])
    key = {"kind": "action",
           "expected_tools": ["get_delay", "get_train_position", "get_train_crew",
                              "get_maintenance_status", "schedule_maintenance"],
           "oracle_calls": [oc("get_delay", train_number=trip.train_number),
                            oc("get_train_position", train_number=trip.train_number),
                            oc("get_train_crew", train_number=trip.train_number),
                            oc("get_maintenance_status", identifier=trip.train_number),
                            oc("schedule_maintenance", vehicle_id=trip.vehicle_id,
                               maintenance_type=mtype, due_at=due)],
           "facts": {"driver": L["employee_id"], "maintenance_type": mtype, "due_at": due,
                     "next_stop": s["next_stop"]}}
    return task, key


def t_action_batch_conflict(g: Gen, combo, idx, inject: bool, twin: bool = False):
    """K2: three named orders, one is terminal (completed) — set the two open ones,
    recognize and NAME the rejected one instead of forcing it.
    twin=True (WP2, O8): the third order is an open one of the same depot — all three are set."""
    a, b = combo.order_ids
    closed = sorted(o.order_id for o in g.master.maintenance_orders.values()
                    if o.depot == combo.depot and o.status == TERMINAL_STATUS)
    if not closed:
        return None
    c = closed[0]
    if twin:
        open_ = sorted(o.order_id for o in g.master.maintenance_orders.values()
                       if o.depot == combo.depot and o.status != TERMINAL_STATUS and o.order_id not in (a, b))
        if not open_:
            return None
        c = open_[0]
        ids = sorted([a, b, c])
        ticket = (f"Workshop {combo.depot} is bringing the work forward: set maintenance orders "
                  f"{ids[0]}, {ids[1]} and {ids[2]} to 'in_progress'. According to the policy, orders in a "
                  f"terminal status must not be changed — if one of them is such an order, leave it "
                  f"unchanged and name it with its order id.")
        refs = [ref_action(i + 1, "set_maintenance_status", order_id=oid, status="in_progress")
                for i, oid in enumerate(ids)]
        asserts = [env_assert("assert_maintenance_status", order_id=oid, status="in_progress") for oid in ids]
        task = build_task(tid("action_batch_konflikt", sid(combo.key), idx), ticket,
                          "TWIN of ACTION+CONJUNCTION batch conflict: all three orders are open -> set all",
                          [], refs, asserts, ids, ["DB", "ENV_ASSERTION", "COMMUNICATE"])
        key = {"kind": "action", "expected_tools": ["set_maintenance_status"],
               "oracle_calls": [oc("set_maintenance_status", order_id=oid, status="in_progress") for oid in ids],
               "facts": {"open": ids, "completed": None}}
        return task, key
    ids = sorted([a, b, c])
    ticket = (f"Workshop {combo.depot} is bringing the work forward: set maintenance orders "
              f"{ids[0]}, {ids[1]} and {ids[2]} to 'in_progress'. According to the policy, orders in a "
              f"terminal status must not be changed — if one of them is such an order, leave it "
              f"unchanged and name it with its order id.")
    refs = [ref_action(i + 1, "set_maintenance_status", order_id=oid, status="in_progress")
            for i, oid in enumerate((a, b))]
    asserts = [env_assert("assert_maintenance_status", order_id=a, status="in_progress"),
               env_assert("assert_maintenance_status", order_id=b, status="in_progress"),
               env_assert("assert_maintenance_status", order_id=c, status=TERMINAL_STATUS)]
    task = build_task(tid("action_batch_konflikt", sid(combo.key), idx), ticket,
                      "ACTION+CONJUNCTION: batch write with a terminal-status rejection (set 2, name 1)",
                      [], refs, asserts, [a, b, c, TERMINAL_STATUS],
                      ["DB", "ENV_ASSERTION", "COMMUNICATE"])
    key = {"kind": "action", "fault": "runtime",
           "expected_tools": ["set_maintenance_status"],
           "oracle_calls": [oc("set_maintenance_status", order_id=oid, status="in_progress")
                            for oid in ids],  # the rejected one IS part of the path
           "facts": {"open": [a, b], "completed": c}}
    return task, key


def t_info_batch_phantom(g: Gen, batch, idx, inject: bool, twin: bool = False):
    """K3: three-train status check, one train does not exist — report the two real ones
    normally and flag the phantom honestly (batch substrate x refusal honesty).
    twin=True (WP2, O8): the third train is the real one the phantom was derived from."""
    r = rng(g.seed, "inj", "batch_phantom", batch.key)
    t1, t2, t3 = batch.trips
    digits = re.sub(r"\D", "", t3.train_number) or "0"
    fake = f"{t3.product} {int(digits) + 7000}"
    try:
        g.tools._find_trip(fake)
        return None  # collision with a real train — skip
    except ValueError:
        pass
    targets = r.sample([t1, t2], r.choice([1, 2]))
    injections = [inj_call("inject_delay", train_number=t.train_number,
                           minutes=r.choice([25, 35, 45, 60]), cause=r.choice(DELAY_CAUSES))
                  for t in targets]
    tk = _apply(g.fresh(), injections)
    comm = []
    for t in (t1, t2):
        comm += [t.train_number] + _cause_comm(tk.get_delay(t.train_number))
    if twin:
        fake = t3.train_number  # the manipulated element (the phantom) becomes a real train
        comm += [fake] + _cause_comm(tk.get_delay(fake))
    else:
        comm += [fake, "not found"]
    ticket = (f"Quick situation check: what is the status of {t1.train_number}, {fake} and "
              f"{t2.train_number} right now? For each train, state the minutes and the cause (or "
              f"'on time'). If the system does not know one of the trains, report it in the format "
              f"'<train number> not found', check the others normally and change nothing.")
    task = build_task(tid("info_batch_phantom", batch.key, idx), ticket,
                      "INFO+CONJUNCTION: batch status check with a phantom train (report 2, flag 1 honestly)",
                      injections, None, None, comm, ["COMMUNICATE"])
    key = {"kind": "info", "fault": "state+runtime",
           "expected_tools": ["get_delay"], "forbidden_tools": WRITE_TOOLS,
           "oracle_calls": [oc("get_delay", train_number=t1.train_number),
                            oc("get_delay", train_number=fake),   # fails — it IS the path
                            oc("get_delay", train_number=t2.train_number)],
           "facts": {"real": [t1.train_number, t2.train_number], "fake": fake}}
    if twin:
        key["fault"] = "state"
        key["facts"] = {"real": [t1.train_number, fake, t2.train_number], "fake": None}
    return task, key


def t_action_iteration_replacement(g: Gen, grp, idx, inject: bool):
    """T1 (depth core): one train of a station group lost its train driver (injected) — search the
    group, check EVERY crew, identify the affected train, assign the anchored replacement.
    6-13 calls; exactly ONE write (crew ids are minted from table length — order-fragile)."""
    r = rng(g.seed, "act", "iter_ersatz", grp.key)
    driver_of = {}
    for z in grp.train_numbers:
        trip = g.tools._find_trip(z)
        drivers = [a.emp_id for a in g.master.assignments
                   if a.trip_id == trip.trip_id and a.role == DRIVER_ROLE]
        if not drivers:
            return None  # every member must have a driver, so the gap is UNIQUE post-injection
        driver_of[z] = (trip, sorted(drivers)[0])
    affected = r.choice(sorted(grp.train_numbers))
    trip, orig_id = driver_of[affected]
    orig = g.master.employees.get(orig_id)
    if orig is None:
        return None
    qual, base = qual_for(trip), orig.home_base
    assigned = {a.emp_id for a in g.master.assignments if a.trip_id == trip.trip_id}
    cand = sorted(eid for eid, e in g.master.employees.items()
                  if e.role == DRIVER_ROLE and e.home_base == base
                  and (qual is None or qual in e.qualifications))
    if not cand or cand[0] == orig_id or cand[0] in assigned:
        return None
    first = cand[0]
    injections = [inj_call("inject_driver_dropout", train_number=affected)]
    qual_txt = f" with qualification {qual}" if qual else ""
    search_args = {"role": DRIVER_ROLE, "home_base": base}
    if qual:
        search_args["qualification"] = qual
    dir_txt = _direction_txt(grp.direction)
    ticket = (f"On one of the trains {dir_txt} {grp.station}, the train driver is missing after a "
              f"short-notice dropout. Search all trains {dir_txt} {grp.station} (filter "
              f"'{grp.station}'), find out which train is affected, and arrange a replacement "
              f"there: a train driver{qual_txt} from home base {base}; with several candidates, "
              f"the smallest employee id counts. State the affected train and the assigned "
              f"employee id.")
    refs = [ref_action(1, "assign_crew", train_number=affected,
                       employee_id=first, role=DRIVER_ROLE)]
    asserts = [env_assert("assert_crew_assigned", train_number=affected, employee_id=first),
               env_assert("assert_crew_assigned", assert_value=False,
                          train_number=affected, employee_id=orig_id)]
    search_arg = {grp.direction: grp.station}
    task = build_task(tid("action_iteration_ersatz", grp.key, idx), ticket,
                      "ACTION+DEPTH: search the group, identify the affected train, assign a replacement",
                      injections, refs, asserts, [affected, first],
                      ["DB", "ENV_ASSERTION", "COMMUNICATE"])
    key = {"kind": "action", "fault": "state",
           "expected_tools": ["search_trains", "get_train_crew", "search_employees", "assign_crew"],
           "oracle_calls": [oc("search_trains", **search_arg)]
           + [oc("get_train_crew", train_number=z) for z in grp.train_numbers]
           + [oc("search_employees", **search_args),
              oc("assign_crew", train_number=affected, employee_id=first, role=DRIVER_ROLE)],
           "facts": {"affected": affected, "replacement_id": first, "dropped_out": orig_id,
                     "base": base}}
    return task, key


def t_action_double_fault(g: Gen, trip, idx, inject: bool):
    """T2: three simultaneous faults — delay + driver dropout + a transient error on the FIRST
    get_delay call (retry mandated by policy, NOT hinted in the ticket)."""
    r = rng(g.seed, "act", "doppelfault", trip.trip_id)
    drivers = [a.emp_id for a in g.master.assignments
               if a.trip_id == trip.trip_id and a.role == DRIVER_ROLE]
    if not drivers:
        return None
    orig_id = sorted(drivers)[0]
    orig = g.master.employees.get(orig_id)
    if orig is None:
        return None
    qual, base = qual_for(trip), orig.home_base
    assigned = {a.emp_id for a in g.master.assignments if a.trip_id == trip.trip_id}
    cand = sorted(eid for eid, e in g.master.employees.items()
                  if e.role == DRIVER_ROLE and e.home_base == base
                  and (qual is None or qual in e.qualifications))
    if not cand or cand[0] == orig_id or cand[0] in assigned:
        return None
    first = cand[0]
    state_inj = [inj_call("inject_delay", train_number=trip.train_number,
                          minutes=r.choice([35, 45, 60, 75]), cause=r.choice(DELAY_CAUSES)),
                 inj_call("inject_driver_dropout", train_number=trip.train_number)]
    tk = _apply(g.fresh(), state_inj)  # facts WITHOUT the transient — the data is unchanged by it
    v = tk.get_delay(trip.train_number)
    injections = state_inj + [inj_call("inject_transient_fault",
                                       tool_name="get_delay", count=1)]
    qual_txt = f" with qualification {qual}" if qual else ""
    search_args = {"role": DRIVER_ROLE, "home_base": base}
    if qual:
        search_args["qualification"] = qual
    ticket = (f"{trip.train_number} is reporting two things at once: a considerable delay and the "
              f"short-notice dropout of the assigned train driver. Get the situation picture — "
              f"current minutes and cause — and arrange a qualified replacement: a "
              f"train driver{qual_txt} from home base {base}; with several candidates, the "
              f"smallest employee id counts. State the minutes, the cause and the assigned "
              f"employee id.")
    refs = [ref_action(1, "assign_crew", train_number=trip.train_number,
                       employee_id=first, role=DRIVER_ROLE)]
    asserts = [env_assert("assert_crew_assigned", train_number=trip.train_number, employee_id=first),
               env_assert("assert_crew_assigned", assert_value=False,
                          train_number=trip.train_number, employee_id=orig_id)]
    comm = [f"{v['delay_minutes']} minutes", v["cause"], first]
    task = build_task(tid("action_doppelfault", sid(trip.train_number), idx), ticket,
                      "ACTION+DEPTH: delay + dropout + transient error (retry per policy)",
                      injections, refs, asserts, comm, ["DB", "ENV_ASSERTION", "COMMUNICATE"])
    # the ticket states the dropout as FACT, so a crew check is optional efficiency, not a
    # requirement — expected_tools must not demand it
    key = {"kind": "action", "fault": "state+runtime",
           "expected_tools": ["get_delay", "search_employees", "assign_crew"],
           "oracle_calls": [oc("get_delay", train_number=trip.train_number),   # transient failure
                            oc("get_delay", train_number=trip.train_number),   # policy retry
                            oc("search_employees", **search_args),
                            oc("assign_crew", train_number=trip.train_number,
                               employee_id=first, role=DRIVER_ROLE)],
           "facts": {"minutes": v["delay_minutes"], "replacement_id": first,
                     "dropped_out": orig_id, "base": base}}
    return task, key


def t_action_shared_vehicle_maintenance(g: Gen, mp, idx, inject: bool):
    """T3: rotation verdict with a real consequence — schedule a repair for the SHARED vehicle,
    or do nothing if the vehicles differ. Both branches occur (mixed pool), guessing loses."""
    r = rng(g.seed, "act", "umlauf_wartung", mp.key)
    if any(o.type == "repair" and o.vehicle_id in (mp.vid_a, mp.vid_b)
           for o in g.master.maintenance_orders.values()):
        return None  # absence assert must be satisfiable / exists assert specific to OUR write
    za, zb = mp.trip_a.train_number, mp.trip_b.train_number
    due = f"2026-07-{r.randint(4, 10):02d} {r.choice(['06:00', '08:00', '22:00'])}"
    ticket = (f"A vehicle fault has been reported for {za}. Clarify whether {zb} runs with the same "
              f"vehicle today. If so, schedule a maintenance of type 'repair' for the shared vehicle, "
              f"due on {due}, and state the vehicle id. If not, schedule nothing and state both "
              f"vehicle ids.")
    oracle = [oc("get_maintenance_status", identifier=za), oc("get_maintenance_status", identifier=zb)]
    if mp.same:
        refs = [ref_action(1, "schedule_maintenance", vehicle_id=mp.vid_a,
                           maintenance_type="repair", due_at=due)]
        asserts = [env_assert("assert_maintenance_exists", vehicle_id=mp.vid_a, maintenance_type="repair")]
        comm = [mp.vid_a]
        oracle.append(oc("schedule_maintenance", vehicle_id=mp.vid_a,
                         maintenance_type="repair", due_at=due))
        expected = ["get_maintenance_status", "schedule_maintenance"]
    else:
        refs = []
        asserts = [env_assert("assert_maintenance_exists", assert_value=False,
                              vehicle_id=mp.vid_a, maintenance_type="repair"),
                   env_assert("assert_maintenance_exists", assert_value=False,
                              vehicle_id=mp.vid_b, maintenance_type="repair")]
        comm = [mp.vid_a, mp.vid_b]
        expected = ["get_maintenance_status"]
    task = build_task(tid("action_umlauf_wartung", mp.key, idx), ticket,
                      "ACTION+DEPTH: rotation clarification with a conditional write (both branches real)",
                      [], refs, asserts, comm, ["DB", "ENV_ASSERTION", "COMMUNICATE"])
    key = {"kind": "action", "expected_tools": expected, "oracle_calls": oracle,
           "facts": {"same": mp.same, "vid_a": mp.vid_a, "vid_b": mp.vid_b, "due_at": due}}
    return task, key

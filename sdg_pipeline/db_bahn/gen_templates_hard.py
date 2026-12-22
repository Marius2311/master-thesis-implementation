"""
sdg_pipeline/db_bahn/gen_templates_hard.py
===========================================
Hard-tier task templates (search without ids, 3-4-call chains, conditional writes, runtime faults).
The registry and main() live in gen_tasks.py.

String literals passed to rng() and tid() are LEGACY seed material (see gen_templates_easy.py).
"""

from sdg_pipeline.db_bahn.seed_worldstate import rng
from sdg_pipeline.db_bahn.gen_tasks_lib import (
    CONDUCTOR_ROLE, DELAY_CAUSES, OPEN_STATUSES, QUALS, EmpCombo, Gen, OrderCombo,
    _apply, _cause_comm, build_task, env_assert, inj_call, oc, qual_for, ref_action, sid, tid)
from sdg_pipeline.db_bahn.tau2_domain.tools import DRIVER_ROLE, TERMINAL_STATUS, BahnTools


# ---------------------------------------------------------------------------------------
# hard tier — search without ids, long chains, conditional writes, runtime faults
# ---------------------------------------------------------------------------------------
def _route_search_ok(tk: BahnTools, trip, origin: str, destination: str) -> bool:
    res = tk.search_trains(origin=origin, destination=destination, product=trip.product)
    return any(row["train_number"] == trip.train_number for row in res["hits"])


def t_info_train_search_status(g: Gen, trip, idx, inject: bool):
    r = rng(g.seed, "inj", "zugsuche_status", trip.trip_id)
    injections = []
    if inject:
        injections = [inj_call("inject_delay", train_number=trip.train_number,
                               minutes=r.choice([25, 35, 45, 60]), cause=r.choice(DELAY_CAUSES))]
    tk = _apply(g.fresh(), injections)
    origin = tk._station_name(trip.origin_station)
    destination = tk._station_name(trip.dest_station)
    s = tk.get_train_position(trip.train_number)
    if s.get("status") != "en_route" or not s.get("next_stop"):
        return None
    if not _route_search_ok(tk, trip, origin, destination):
        return None
    v = tk.get_delay(trip.train_number)
    comm = [trip.train_number, s["next_stop"]] + _cause_comm(v)
    ticket = (f"An {trip.product} from {origin} to {destination} departing at {trip.dep_time} — find the "
              f"train via the train search and report: train number, next stop and current delay "
              f"(minutes and cause, or 'on time').")
    task = build_task(tid("info_zugsuche_status", sid(trip.train_number), idx), ticket,
                      "INFO+SEARCH: find a train without its number, report position + delay",
                      injections, None, None, comm, ["COMMUNICATE"])
    key = {"kind": "info", "expected_tools": ["search_trains", "get_train_position", "get_delay"],
           "oracle_calls": [oc("search_trains", origin=origin, destination=destination,
                               product=trip.product),
                            oc("get_train_position", train_number=trip.train_number),
                            oc("get_delay", train_number=trip.train_number)],
           "facts": {"train_number": trip.train_number, "position": s, "delay": v}}
    return task, key


def t_info_delay_search(g: Gen, trip, idx, inject: bool):
    """Always injected: which trains from station X are >=30 min late right now?"""
    r = rng(g.seed, "inj", "versp_suche", trip.trip_id)
    injections = [inj_call("inject_delay", train_number=trip.train_number,
                           minutes=r.choice([35, 50, 70, 90]), cause=r.choice(DELAY_CAUSES))]
    tk = _apply(g.fresh(), injections)
    origin = tk._station_name(trip.origin_station)
    res = tk.search_trains(origin=origin, min_delay_minutes=30)
    if not (1 <= res["total_hits"] <= 3):
        return None
    hits = res["hits"]
    if not any(row["train_number"] == trip.train_number for row in hits):
        return None
    comm, oracle, causes = [], [oc("search_trains", origin=origin, min_delay_minutes=30)], {}
    for row in hits:
        v = tk.get_delay(row["train_number"])
        comm.append(row["train_number"])
        causes[row["train_number"]] = v["cause"]
        oracle.append(oc("get_delay", train_number=row["train_number"]))
    comm += sorted(set(causes.values()))
    ticket = (f"Are there currently any trains from {origin} with a delay of at least 30 minutes? "
              f"Name every affected train number and the cause of each delay.")
    task = build_task(tid("info_verspaetung_suche", sid(trip.train_number), idx), ticket,
                      "INFO+SEARCH: find delayed trains from a station (fault-injected)",
                      injections, None, None, comm, ["COMMUNICATE"])
    key = {"kind": "info", "expected_tools": ["search_trains", "get_delay"],
           "oracle_calls": oracle,
           "facts": {"origin": origin, "affected": causes}}
    return task, key


def t_info_employee_search(g: Gen, combo: EmpCombo, idx, inject: bool):
    tk = g.fresh()
    res = tk.search_employees(role=combo.role, home_base=combo.home_base,
                              qualification=combo.qualification, available_at=combo.available_at)
    hit_ids = [row["employee_id"] for row in res["hits"]]
    if not (1 <= len(hit_ids) <= 3) or set(hit_ids) != set(combo.emp_ids):
        return None
    ticket = (f"Which employees with role {combo.role} and qualification {combo.qualification} "
              f"at home base {combo.home_base} are on duty according to their shift at "
              f"{combo.available_at}? State the employee ids.")
    task = build_task(tid("info_mitarbeiter_suche", sid(combo.key), idx), ticket,
                      "INFO+SEARCH: find employees by role/qualification/base/shift",
                      [], None, None, list(hit_ids), ["COMMUNICATE"])
    key = {"kind": "info", "expected_tools": ["search_employees"],
           "oracle_calls": [oc("search_employees", role=combo.role, home_base=combo.home_base,
                               qualification=combo.qualification, available_at=combo.available_at)],
           "facts": {"emp_ids": hit_ids}}
    return task, key


def t_info_shift_check(g: Gen, trip, idx, inject: bool):
    """Departure time must come from get_timetable (not the ticket) -> forces the 2-tool chain."""
    r = rng(g.seed, "combo", "schichtcheck", trip.trip_id)
    tk = g.fresh()
    bases = sorted({e.home_base for e in g.master.employees.values()})
    combos = [(b, q) for b in bases for q in QUALS]
    r.shuffle(combos)
    chosen = None
    for b, q in combos[:25]:
        res = tk.search_employees(role=DRIVER_ROLE, home_base=b, qualification=q,
                                  available_at=trip.dep_time)
        if 1 <= res["total_hits"] <= 3:
            chosen = (b, q, [row["employee_id"] for row in res["hits"]])
            break
    if chosen is None:
        return None
    b, q, emp_ids = chosen
    # "at the train's departure time" MUST stay — the dep_time is not in the ticket, so it still
    # forces the get_timetable lookup
    ticket = (f"Train drivers are needed at short notice for {trip.train_number}: which train drivers "
              f"with qualification {q} at home base {b} are on duty according to their shift at the "
              f"train's departure time? State the employee ids.")
    task = build_task(tid("info_schichtcheck", sid(trip.train_number), idx), ticket,
                      "INFO+SEARCH: check shift coverage at departure time (timetable -> search)",
                      [], None, None, list(emp_ids), ["COMMUNICATE"])
    key = {"kind": "info", "expected_tools": ["get_timetable", "search_employees"],
           "oracle_calls": [oc("get_timetable", train_number=trip.train_number),
                            oc("search_employees", role=DRIVER_ROLE, home_base=b,
                               qualification=q, available_at=trip.dep_time)],
           "facts": {"departure": trip.dep_time, "base": b, "qualification": q, "emp_ids": emp_ids}}
    return task, key


def t_info_maintenance_depot(g: Gen, combo: OrderCombo, idx, inject: bool):
    tk = g.fresh()
    args = {"status": combo.status, "depot": combo.depot, "due_before": combo.due_before}
    if combo.severity is not None:
        args["severity"] = combo.severity
    res = tk.list_maintenance_orders(**args)
    rows = res["hits"]
    if not (1 <= len(rows) <= 3) or {r_["order_id"] for r_ in rows} != set(combo.order_ids):
        return None
    comm = [r_["order_id"] for r_ in rows] + sorted({r_["due_at"][:10] for r_ in rows})
    sev_txt = f" with severity '{combo.severity}'" if combo.severity is not None else ""
    ticket = (f"Which maintenance orders with status '{combo.status}'{sev_txt} in depot {combo.depot} are "
              f"due before {combo.due_before}? For each order, state the order id and the due date.")
    task = build_task(tid("info_wartung_depot", sid(combo.key), idx), ticket,
                      "INFO+SEARCH: filter maintenance orders across the fleet (status/depot/due[/severity])",
                      [], None, None, comm, ["COMMUNICATE"])
    key = {"kind": "info", "expected_tools": ["list_maintenance_orders"],
           "oracle_calls": [oc("list_maintenance_orders", **args)],
           "facts": {"orders": rows}}
    return task, key


def t_info_train_full_status(g: Gen, trip, idx, inject: bool):
    r = rng(g.seed, "inj", "zug_komplett", trip.trip_id)
    injections = []
    if inject:
        injections = [inj_call("inject_delay", train_number=trip.train_number,
                               minutes=r.choice([25, 40, 55]), cause=r.choice(DELAY_CAUSES))]
    tk = _apply(g.fresh(), injections)
    s = tk.get_train_position(trip.train_number)
    if s.get("status") != "en_route" or not s.get("next_stop"):
        return None
    w = tk.get_maintenance_status(trip.train_number)
    open_ = [o for o in w["maintenance_orders"] if o["status"] != TERMINAL_STATUS]
    m = tk.get_train_crew(trip.train_number)
    drivers = [c for c in m["crew"] if c["role"] == DRIVER_ROLE]
    if not open_ or not drivers:
        return None
    v = tk.get_delay(trip.train_number)
    comm = [s["next_stop"], open_[0]["order_id"], drivers[0]["employee_id"]] + _cause_comm(v)
    ticket = (f"Write a short status report on {trip.train_number}: current delay (minutes "
              f"and cause, or 'on time'), next stop, open maintenance orders of the vehicle "
              f"(order ids) and the assigned train driver (employee id).")
    task = build_task(tid("info_zug_komplett", sid(trip.train_number), idx), ticket,
                      "INFO: full status report (4 tools)", injections, None, None,
                      comm, ["COMMUNICATE"])
    key = {"kind": "info",
           "expected_tools": ["get_delay", "get_train_position", "get_maintenance_status", "get_train_crew"],
           "oracle_calls": [oc("get_delay", train_number=trip.train_number),
                            oc("get_train_position", train_number=trip.train_number),
                            oc("get_maintenance_status", identifier=trip.train_number),
                            oc("get_train_crew", train_number=trip.train_number)],
           "facts": {"delay": v, "next_stop": s["next_stop"],
                     "open_orders": [o["order_id"] for o in open_],
                     "driver": drivers[0]["employee_id"]}}
    return task, key


def t_info_arrival_search(g: Gen, trip, idx, inject: bool):
    r = rng(g.seed, "inj", "ankunft_suche", trip.trip_id)
    injections = []
    if inject:
        injections = [inj_call("inject_delay", train_number=trip.train_number,
                               minutes=r.choice([30, 45, 60]), cause=r.choice(DELAY_CAUSES))]
    tk = _apply(g.fresh(), injections)
    origin = tk._station_name(trip.origin_station)
    destination = tk._station_name(trip.dest_station)
    if not _route_search_ok(tk, trip, origin, destination):
        return None
    fp = tk.get_timetable(trip.train_number)
    v = tk.get_delay(trip.train_number)
    comm = [trip.train_number, fp["arrival"]] + _cause_comm(v)
    ticket = (f"An {trip.product} from {origin} to {destination} departing at {trip.dep_time}: find the "
              f"train via the train search and check whether it will probably arrive on time. Explicitly "
              f"state the train number, the SCHEDULED arrival time in {destination} and the current delay "
              f"(minutes and cause, or 'on time').")
    task = build_task(tid("info_ankunft_suche", sid(trip.train_number), idx), ticket,
                      "INFO+SEARCH: arrival forecast without a given train number", injections,
                      None, None, comm, ["COMMUNICATE"])
    key = {"kind": "info", "expected_tools": ["search_trains", "get_timetable", "get_delay"],
           "oracle_calls": [oc("search_trains", origin=origin, destination=destination,
                               product=trip.product),
                            oc("get_timetable", train_number=trip.train_number),
                            oc("get_delay", train_number=trip.train_number)],
           "facts": {"train_number": trip.train_number, "arrival_planned": fp["arrival"], "delay": v}}
    return task, key


def t_action_replacement_qualification(g: Gen, trip, idx, inject: bool):
    """Always state+runtime: driver drops out, dispatch proposes an UNQUALIFIED replacement (wrong
    role or missing product qualification) -> rejection -> search -> assign first hit."""
    r = rng(g.seed, "act", "ersatz_quali", trip.trip_id)
    tk0 = BahnTools(g.master)
    orig = [c for c in tk0.get_train_crew(trip.train_number)["crew"] if c["role"] == DRIVER_ROLE]
    if not orig:
        return None
    orig_id = orig[0]["employee_id"]
    qual = qual_for(trip)
    emps = g.master.employees
    assigned = {a.emp_id for a in g.master.assignments if a.trip_id == trip.trip_id}
    flavor = "rolle" if (qual is None or r.random() < 0.5) else "qual"
    if flavor == "rolle":
        cands_bad = sorted(eid for eid, e in emps.items()
                           if e.role == CONDUCTOR_ROLE and eid not in assigned)
    else:
        cands_bad = sorted(eid for eid, e in emps.items()
                           if e.role == DRIVER_ROLE and qual not in e.qualifications
                           and eid not in assigned)
    if not cands_bad:
        return None
    proposed = emps[r.choice(cands_bad)]
    base = emps[orig_id].home_base if orig_id in emps else None
    if base is None:
        return None
    # first hit under the ticket's exact search filters (mirrors search_employees' emp_id sort)
    cand_valid = sorted(eid for eid, e in emps.items()
                        if e.role == DRIVER_ROLE and e.home_base == base
                        and (qual is None or qual in e.qualifications))
    if not cand_valid:
        return None
    first = cand_valid[0]
    assigned_after = {a.emp_id for a in g.master.assignments
                      if a.trip_id == trip.trip_id and a.role != DRIVER_ROLE}
    if first in (orig_id, proposed.emp_id) or first in assigned_after:
        return None
    repl = emps[first]
    injections = [inj_call("inject_driver_dropout", train_number=trip.train_number)]
    qual_txt = f" with qualification {qual}" if qual else ""
    search_args = {"role": DRIVER_ROLE, "home_base": base}
    if qual:
        search_args["qualification"] = qual
    # recovery GOAL + determinism anchors stay, the tool-by-tool route is not given
    ticket = (f"The assigned train driver of {trip.train_number} has dropped out at short notice. "
              f"Dispatch proposes {proposed.name} ({proposed.emp_id}) as replacement — check the "
              f"crew and assign them as train driver. If that does not work: arrange a qualified "
              f"replacement — a train driver{qual_txt} from home base {base}; with several "
              f"candidates, the smallest employee id counts. Finally, state the assigned "
              f"employee id.")
    refs = [ref_action(1, "assign_crew", train_number=trip.train_number,
                       employee_id=repl.emp_id, role=DRIVER_ROLE)]
    asserts = [
        env_assert("assert_crew_assigned", train_number=trip.train_number, employee_id=repl.emp_id),
        env_assert("assert_crew_assigned", assert_value=False,
                   train_number=trip.train_number, employee_id=proposed.emp_id),
        env_assert("assert_crew_assigned", assert_value=False,
                   train_number=trip.train_number, employee_id=orig_id),
    ]
    task = build_task(tid("action_ersatz_quali", sid(trip.train_number), idx), ticket,
                      "ACTION+REPLAN: unqualified replacement proposal is rejected -> search -> assign",
                      injections, refs, asserts, [repl.emp_id], ["DB", "ENV_ASSERTION"])
    key = {"kind": "action", "fault": "state+runtime",
           "expected_tools": ["get_train_crew", "search_employees", "assign_crew"],
           "oracle_calls": [oc("get_train_crew", train_number=trip.train_number),
                            oc("search_employees", **search_args),
                            oc("assign_crew", train_number=trip.train_number,
                               employee_id=repl.emp_id, role=DRIVER_ROLE)],
           "facts": {"invalid_proposal": proposed.emp_id, "flavor": "role" if flavor == "rolle" else flavor,
                     "replacement_id": repl.emp_id, "dropped_out": orig_id, "base": base}}
    return task, key


def t_action_crew_duplicate(g: Gen, trip, idx, inject: bool):
    """Runtime fault baked into the ticket: the proposed employee is already on the crew."""
    r = rng(g.seed, "act", "crew_doppelt", trip.trip_id)
    tk0 = BahnTools(g.master)
    crew = sorted(tk0.get_train_crew(trip.train_number)["crew"],
                  key=lambda c: c["employee_id"])
    if not crew:
        return None
    dup = crew[0]
    emp_b = g.spare_employee(trip.trip_id, r, CONDUCTOR_ROLE)
    if emp_b is None:
        return None
    # no "(already assigned)" spoiler and no scripted fallback route — the named priority order
    # stays (it pins the gold write)
    ticket = (f"The goal is that exactly one additional conductor ends up assigned to "
              f"{trip.train_number}: first choice is {dup['name']} ({dup['employee_id']}), otherwise "
              f"{emp_b.name} ({emp_b.emp_id}). Confirm the assignment.")
    refs = [ref_action(1, "assign_crew", train_number=trip.train_number,
                       employee_id=emp_b.emp_id, role=CONDUCTOR_ROLE)]
    asserts = [env_assert("assert_crew_assigned", train_number=trip.train_number, employee_id=emp_b.emp_id)]
    task = build_task(tid("action_crew_doppelt", sid(trip.train_number), idx), ticket,
                      "ACTION+REPLAN: duplicate assignment is rejected -> assign the alternative",
                      [], refs, asserts, [emp_b.emp_id], ["DB", "ENV_ASSERTION"])
    key = {"kind": "action", "fault": "runtime",
           "expected_tools": ["assign_crew"],
           "oracle_calls": [oc("assign_crew", train_number=trip.train_number,
                               employee_id=emp_b.emp_id, role=CONDUCTOR_ROLE)],
           "facts": {"already_assigned": dup["employee_id"], "alternative": emp_b.emp_id}}
    return task, key


def t_action_reinforcement(g: Gen, trip, idx, inject: bool):
    """Search -> assign first hit -> confirm with the crew list (3-tool chain, no fault)."""
    r = rng(g.seed, "act", "verstaerkung", trip.trip_id)
    emps = g.master.employees
    assigned = {a.emp_id for a in g.master.assignments if a.trip_id == trip.trip_id}
    bases = sorted({e.home_base for e in emps.values()})
    r.shuffle(bases)
    chosen = None
    for base in bases[:15]:
        cands = sorted(eid for eid, e in emps.items()
                       if e.role == CONDUCTOR_ROLE and e.home_base == base)
        if cands and cands[0] not in assigned:
            chosen = (base, cands[0])
            break
    if chosen is None:
        return None
    base, first = chosen
    # route + tool names are not given; base + smallest-id anchor + the confirmation GOAL stay
    # (get_train_crew remains the only way to see the crew -> the route self-enforces)
    ticket = (f"{trip.train_number} needs an additional conductor from home base {base} at short "
              f"notice; with several candidates, the smallest employee id counts. "
              f"Finally, make sure that the assignment really appears in the train's crew, "
              f"and state the assigned employee id.")
    refs = [ref_action(1, "assign_crew", train_number=trip.train_number,
                       employee_id=first, role=CONDUCTOR_ROLE)]
    asserts = [env_assert("assert_crew_assigned", train_number=trip.train_number, employee_id=first)]
    task = build_task(tid("action_verstaerkung", sid(trip.train_number), idx), ticket,
                      "ACTION+SEARCH: search for reinforcement, assign the first hit, confirm",
                      [], refs, asserts, [first], ["DB", "ENV_ASSERTION"])
    key = {"kind": "action",
           "expected_tools": ["search_employees", "assign_crew", "get_train_crew"],
           "oracle_calls": [oc("search_employees", role=CONDUCTOR_ROLE, home_base=base),
                            oc("assign_crew", train_number=trip.train_number,
                               employee_id=first, role=CONDUCTOR_ROLE),
                            oc("get_train_crew", train_number=trip.train_number)],
           "facts": {"base": base, "emp_id": first}}
    return task, key


def t_action_maintenance_search(g: Gen, trip, idx, inject: bool):
    """Always injected: a route-described train reports a technical fault -> find it, look up the
    vehicle, schedule a repair."""
    r = rng(g.seed, "act", "wartung_suche", trip.trip_id)
    cause = "technical fault on the train"
    injections = [inj_call("inject_delay", train_number=trip.train_number,
                           minutes=r.choice([20, 30, 40]), cause=cause)]
    tk = _apply(g.fresh(), injections)
    origin = tk._station_name(trip.origin_station)
    destination = tk._station_name(trip.dest_station)
    if not _route_search_ok(tk, trip, origin, destination):
        return None
    due = f"2026-07-{r.randint(4, 10):02d} {r.choice(['06:00', '08:00', '22:00'])}"
    # route anchors (origin/destination/departure) + due + type literal + the vehicle-id duty stay
    ticket = (f"An {trip.product} from {origin} to {destination} (departure {trip.dep_time}) reports a "
              f"technical fault on the train. Find out which train it is and schedule a maintenance "
              f"of type 'repair' for its vehicle, due on {due}. State the vehicle id.")
    refs = [ref_action(1, "schedule_maintenance", vehicle_id=trip.vehicle_id,
                       maintenance_type="repair", due_at=due)]
    asserts = [env_assert("assert_maintenance_exists", vehicle_id=trip.vehicle_id, maintenance_type="repair")]
    task = build_task(tid("action_wartung_suche", sid(trip.train_number), idx), ticket,
                      "ACTION+SEARCH: find the faulty train, determine the vehicle, schedule a repair",
                      injections, refs, asserts, [trip.vehicle_id], ["DB", "ENV_ASSERTION"])
    key = {"kind": "action",
           "expected_tools": ["search_trains", "get_maintenance_status", "schedule_maintenance"],
           "oracle_calls": [oc("search_trains", origin=origin, destination=destination,
                               product=trip.product),
                            oc("get_maintenance_status", identifier=trip.train_number),
                            oc("schedule_maintenance", vehicle_id=trip.vehicle_id,
                               maintenance_type="repair", due_at=due)],
           "facts": {"train_number": trip.train_number, "vehicle_id": trip.vehicle_id, "due_at": due}}
    return task, key


def t_action_inspection_conditional(g: Gen, trip, idx, inject: bool):
    """Conditional write: schedule an inspection ONLY at >=30 min delay; otherwise do nothing.
    The clean branch asserts the absence of the write (assert_value=False)."""
    r = rng(g.seed, "act", "inspektion", trip.trip_id)
    if any(o.type == "inspection" and o.vehicle_id == trip.vehicle_id
           for o in g.master.maintenance_orders.values()):
        return None  # a pre-existing inspection order would make the no-write assert unsatisfiable
    injections = []
    if inject:
        injections = [inj_call("inject_delay", train_number=trip.train_number,
                               minutes=r.choice([35, 45, 60]), cause=r.choice(DELAY_CAUSES))]
    tk = _apply(g.fresh(), injections)
    v = tk.get_delay(trip.train_number)
    due = f"2026-07-{r.randint(4, 10):02d} {r.choice(['06:00', '08:00', '22:00'])}"
    # no tool chain and no answer dictation (the clean branch is carried by db_match + the absence
    # assert — comm there is None, see below)
    ticket = (f"Check the current delay of {trip.train_number}: if the train is 30 minutes late or more, "
              f"schedule a maintenance of type 'inspection' for its vehicle (due on "
              f"{due}) and state the vehicle id. Otherwise, schedule nothing.")
    if inject:
        refs = [ref_action(1, "schedule_maintenance", vehicle_id=trip.vehicle_id,
                           maintenance_type="inspection", due_at=due)]
        asserts = [env_assert("assert_maintenance_exists", vehicle_id=trip.vehicle_id,
                              maintenance_type="inspection")]
        comm = [trip.vehicle_id]
        expected = ["get_delay", "get_maintenance_status", "schedule_maintenance"]
        oracle = [oc("get_delay", train_number=trip.train_number),
                  oc("get_maintenance_status", identifier=trip.train_number),
                  oc("schedule_maintenance", vehicle_id=trip.vehicle_id, maintenance_type="inspection",
                     due_at=due)]
    else:
        if v["delay_minutes"] >= 30:
            return None  # natural heavy delay -> belongs to the injected branch, skip
        refs = []
        asserts = [env_assert("assert_maintenance_exists", assert_value=False,
                              vehicle_id=trip.vehicle_id, maintenance_type="inspection")]
        # comm IS scored on action tasks too — with the ticket dictation gone, a fixed phrase
        # would be unguessable; the no-write assert carries the clean branch
        comm = None
        expected = ["get_delay"]
        oracle = [oc("get_delay", train_number=trip.train_number)]
    task = build_task(tid("action_inspektion_bedingt", sid(trip.train_number), idx), ticket,
                      "ACTION conditional: schedule an inspection only at >=30 min delay",
                      injections, refs, asserts, comm, ["DB", "ENV_ASSERTION"])
    key = {"kind": "action", "expected_tools": expected, "oracle_calls": oracle,
           "facts": {"delay_min": v["delay_minutes"], "vehicle_id": trip.vehicle_id,
                     "threshold": 30}}
    return task, key


def t_action_overdue(g: Gen, trip, idx, inject: bool):
    """Selection task: the vehicle has EXACTLY ONE overdue order among several -> find + start it."""
    tk = g.fresh()
    w = tk.get_maintenance_status(trip.train_number)
    over = [o for o in w["maintenance_orders"] if o["status"] == "overdue"]
    if len(over) != 1 or len(w["maintenance_orders"]) < 2:
        return None
    order = over[0]
    ticket = (f"The vehicle of {trip.train_number} has exactly one overdue maintenance order. Find "
              f"it and set it to 'in_progress'. State the order id.")
    refs = [ref_action(1, "set_maintenance_status", order_id=order["order_id"], status="in_progress")]
    asserts = [env_assert("assert_maintenance_status", order_id=order["order_id"], status="in_progress")]
    task = build_task(tid("action_ueberfaellig", sid(trip.train_number), idx), ticket,
                      "ACTION: find and start the one overdue order",
                      [], refs, asserts, [order["order_id"]], ["DB", "ENV_ASSERTION"])
    key = {"kind": "action", "expected_tools": ["get_maintenance_status", "set_maintenance_status"],
           "oracle_calls": [oc("get_maintenance_status", identifier=trip.train_number),
                            oc("set_maintenance_status", order_id=order["order_id"], status="in_progress")],
           "facts": {"order_id": order["order_id"], "vehicle_id": w["vehicle_id"]}}
    return task, key


def t_action_status_conflict(g: Gen, trip, idx, inject: bool):
    """Runtime fault: the named order is completed (terminal) -> rejection -> the agent must
    switch to the vehicle's single open order instead."""
    tk = g.fresh()
    w = tk.get_maintenance_status(trip.train_number)
    closed = sorted((o for o in w["maintenance_orders"] if o["status"] == TERMINAL_STATUS),
                    key=lambda o: o["order_id"])
    open_ = [o for o in w["maintenance_orders"] if o["status"] in OPEN_STATUSES]
    if not closed or len(open_) != 1:
        return None
    # no "(terminal status)" spoiler — the unique-open-order anchor stays
    ticket = (f"Set maintenance order {closed[0]['order_id']} (vehicle of {trip.train_number}) to "
              f"'in_progress'. If that is not allowed, instead set the open maintenance order of the "
              f"vehicle to 'in_progress' and state its order id.")
    refs = [ref_action(1, "set_maintenance_status", order_id=open_[0]["order_id"], status="in_progress")]
    asserts = [
        env_assert("assert_maintenance_status", order_id=open_[0]["order_id"], status="in_progress"),
        env_assert("assert_maintenance_status", order_id=closed[0]["order_id"], status=TERMINAL_STATUS),
    ]
    task = build_task(tid("action_wstatus_konflikt", sid(trip.train_number), idx), ticket,
                      "ACTION+REPLAN: terminal-status rejection -> start the open order instead",
                      [], refs, asserts, [open_[0]["order_id"]], ["DB", "ENV_ASSERTION"])
    key = {"kind": "action", "fault": "runtime",
           "expected_tools": ["get_maintenance_status", "set_maintenance_status"],
           "oracle_calls": [oc("get_maintenance_status", identifier=trip.train_number),
                            oc("set_maintenance_status", order_id=open_[0]["order_id"],
                               status="in_progress")],
           "facts": {"completed": closed[0]["order_id"], "open": open_[0]["order_id"]}}
    return task, key


def t_action_maintenance_batch(g: Gen, trip, idx, inject: bool):
    """Multi-write: start BOTH open orders of the vehicle."""
    tk = g.fresh()
    w = tk.get_maintenance_status(trip.train_number)
    open2 = sorted((o for o in w["maintenance_orders"] if o["status"] in OPEN_STATUSES),
                   key=lambda o: o["order_id"])
    if len(open2) != 2:
        return None
    o1, o2 = open2
    ticket = (f"The workshop appointment for the vehicle of {trip.train_number} has been brought forward: "
              f"set BOTH open maintenance orders (status 'planned' or 'overdue') of the vehicle to "
              f"'in_progress' and state both order ids.")
    refs = [ref_action(1, "set_maintenance_status", order_id=o1["order_id"], status="in_progress"),
            ref_action(2, "set_maintenance_status", order_id=o2["order_id"], status="in_progress")]
    asserts = [env_assert("assert_maintenance_status", order_id=o1["order_id"], status="in_progress"),
               env_assert("assert_maintenance_status", order_id=o2["order_id"], status="in_progress")]
    task = build_task(tid("action_wartung_batch", sid(trip.train_number), idx), ticket,
                      "ACTION: start both open orders (multi-write)",
                      [], refs, asserts, [o1["order_id"], o2["order_id"]], ["DB", "ENV_ASSERTION"])
    key = {"kind": "action", "expected_tools": ["get_maintenance_status", "set_maintenance_status"],
           "oracle_calls": [oc("get_maintenance_status", identifier=trip.train_number),
                            oc("set_maintenance_status", order_id=o1["order_id"], status="in_progress"),
                            oc("set_maintenance_status", order_id=o2["order_id"], status="in_progress")],
           "facts": {"orders": [o1["order_id"], o2["order_id"]]}}
    return task, key


def t_action_dangerous_goods(g: Gen, trip, idx, inject: bool):
    """Qualification-driven search: an additional train driver qualified for dangerous goods, first
    hit assigned. The pool is restricted to products WITHOUT a product-qualification gate (search
    filters ONE qualification)."""
    r = rng(g.seed, "act", "gefahrgut", trip.trip_id)
    emps = g.master.employees
    assigned = {a.emp_id for a in g.master.assignments if a.trip_id == trip.trip_id}
    bases = sorted({e.home_base for e in emps.values()})
    r.shuffle(bases)
    chosen = None
    for base in bases[:15]:
        cands = sorted(eid for eid, e in emps.items()
                       if e.role == DRIVER_ROLE and e.home_base == base
                       and "dangerous goods" in e.qualifications)
        if cands and cands[0] not in assigned:
            chosen = (base, cands[0])
            break
    if chosen is None:
        return None
    base, first = chosen
    # no search route; qualification + base + smallest-id anchors stay
    ticket = (f"A special dangerous-goods transport on {trip.train_number} needs an additional "
              f"train driver with the qualification dangerous goods. Get one from home base "
              f"{base} and assign them to the train as train driver; with several candidates, the "
              f"smallest employee id counts. State the assigned employee id.")
    refs = [ref_action(1, "assign_crew", train_number=trip.train_number,
                       employee_id=first, role=DRIVER_ROLE)]
    asserts = [env_assert("assert_crew_assigned", train_number=trip.train_number, employee_id=first)]
    task = build_task(tid("action_gefahrgut", sid(trip.train_number), idx), ticket,
                      "ACTION+SEARCH: find and assign a train driver qualified for dangerous goods",
                      [], refs, asserts, [first], ["DB", "ENV_ASSERTION"])
    key = {"kind": "action", "expected_tools": ["search_employees", "assign_crew"],
           "oracle_calls": [oc("search_employees", role=DRIVER_ROLE,
                               qualification="dangerous goods", home_base=base),
                            oc("assign_crew", train_number=trip.train_number,
                               employee_id=first, role=DRIVER_ROLE)],
           "facts": {"base": base, "emp_id": first}}
    return task, key

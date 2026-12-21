"""
sdg_pipeline/db_bahn/gen_templates_easy.py
===========================================
Easy/mid-tier task templates (1-2 calls). The registry and main() live in gen_tasks.py.

String literals passed to rng(), vary(), maybe_distractor() and tid() are LEGACY seed material (the
German template names of commit ce44439); they keep the random draws byte-stable across the WP0
translation and are never shown to the agent (see gen_tasks_lib.py).
"""

from sdg_pipeline.db_bahn.seed_worldstate import rng
from sdg_pipeline.db_bahn.gen_tasks_lib import (
    CONDUCTOR_ROLE, DELAY_CAUSES, MAINT_TYPES, Gen,
    _apply, _cause_comm, build_task, env_assert, inj_call, maybe_distractor, oc,
    qual_for, ref_action, sid, tid, vary)
from sdg_pipeline.db_bahn.tau2_domain.tools import DRIVER_ROLE, TERMINAL_STATUS, BahnTools


# ---------------------------------------------------------------------------------------
# easy/mid tier
# ---------------------------------------------------------------------------------------
def t_info_delay(g: Gen, trip, idx, inject: bool):
    r = rng(g.seed, "inj", "info_verspaetung", trip.trip_id)
    injections = []
    if inject:
        injections = [inj_call("inject_delay", train_number=trip.train_number,
                               minutes=r.choice([25, 35, 45, 60, 90]), cause=r.choice(DELAY_CAUSES))]
    tk = _apply(g.fresh(), injections)
    v = tk.get_delay(trip.train_number)
    # 1/3 of tickets carry a colleague's (unverified) claim to correct, plus an occasional
    # entity-free distractor sentence — dedicated rng streams, so the injection draw is byte-stable.
    base_q = (f"Check the current delay of {trip.train_number}. "
              f"How many minutes late is the train, and for what reason?")
    claim_q = (f"Supposedly {trip.train_number} is currently stuck with a considerable delay — "
               f"is that true? Check the current delay and state the minutes and the cause "
               f"(or 'on time').")
    ticket = vary(g, "info_verspaetung", trip.train_number, [base_q, base_q, claim_q]) \
        + maybe_distractor(g, "info_verspaetung", trip.train_number, p=0.25)
    task = build_task(tid("info_verspaetung", sid(trip.train_number), idx), ticket,
                      "INFO: look up the current delay + cause", injections, None, None,
                      _cause_comm(v), ["COMMUNICATE"])
    key = {"kind": "info", "expected_tools": ["get_delay"],
           "oracle_calls": [oc("get_delay", train_number=trip.train_number)], "facts": v}
    return task, key


def t_info_position(g: Gen, trip, idx, inject: bool):
    tk = g.fresh()
    s = tk.get_train_position(trip.train_number)
    if s.get("status") != "en_route" or not s.get("next_stop"):
        return None
    ticket = (f"Where is {trip.train_number} right now? In particular, name the next stop."
              + maybe_distractor(g, "info_standort", trip.train_number, p=0.25))
    task = build_task(tid("info_standort", sid(trip.train_number), idx), ticket,
                      "INFO: current position + next stop", [], None, None,
                      [s["next_stop"]], ["COMMUNICATE"])
    key = {"kind": "info", "expected_tools": ["get_train_position"],
           "oracle_calls": [oc("get_train_position", train_number=trip.train_number)], "facts": s}
    return task, key


def t_info_arrival(g: Gen, trip, idx, inject: bool):
    r = rng(g.seed, "inj", "info_ankunft", trip.trip_id)
    injections = []
    if inject:
        injections = [inj_call("inject_delay", train_number=trip.train_number,
                               minutes=r.choice([30, 45, 60, 75]), cause=r.choice(DELAY_CAUSES))]
    tk = _apply(g.fresh(), injections)
    s = tk.get_train_position(trip.train_number)
    if s.get("status") != "en_route":
        return None
    v = tk.get_delay(trip.train_number)
    fp = tk.get_timetable(trip.train_number)
    dest = fp["destination"]
    comm = [fp["arrival"], s["next_stop"]] + _cause_comm(v)
    ticket = (f"Where is {trip.train_number} on its way right now, and will the train probably arrive on "
              f"time in {dest}? In your answer, explicitly name the next stop, the SCHEDULED arrival time "
              f"in {dest} and the current delay (minutes and cause, or 'on time'); then briefly assess "
              f"whether the arrival will be on time.")
    task = build_task(tid("info_ankunft", sid(trip.train_number), idx), ticket,
                      "INFO: combine position + delay + arrival (3 tools)", injections,
                      None, None, comm, ["COMMUNICATE"])
    key = {"kind": "info", "expected_tools": ["get_train_position", "get_delay", "get_timetable"],
           "oracle_calls": [oc("get_train_position", train_number=trip.train_number),
                            oc("get_delay", train_number=trip.train_number),
                            oc("get_timetable", train_number=trip.train_number)],
           "facts": {"position": s, "delay": v, "arrival_planned": fp["arrival"], "destination": dest}}
    return task, key


def t_info_maintenance(g: Gen, trip, idx, inject: bool):
    tk = g.fresh()
    w = tk.get_maintenance_status(trip.train_number)
    open_ = [o for o in w["maintenance_orders"] if o["status"] != TERMINAL_STATUS]
    if not open_:
        return None
    comm = [open_[0]["order_id"], open_[0]["due_at"][:10]]
    ticket = (f"Which open maintenance orders exist for the vehicle of {trip.train_number}? "
              f"State the order id, type, status and due date."
              + maybe_distractor(g, "info_wartung", trip.train_number, p=0.25))
    task = build_task(tid("info_wartung", sid(trip.train_number), idx), ticket,
                      "INFO: open maintenance orders of a vehicle", [], None, None,
                      comm, ["COMMUNICATE"])
    key = {"kind": "info", "expected_tools": ["get_maintenance_status"],
           "oracle_calls": [oc("get_maintenance_status", identifier=trip.train_number)],
           "facts": {"vehicle_id": w["vehicle_id"], "open_orders": open_}}
    return task, key


def t_info_crew(g: Gen, trip, idx, inject: bool):
    tk = g.fresh()
    m = tk.get_train_crew(trip.train_number)
    drivers = [c for c in m["crew"] if c["role"] == DRIVER_ROLE]
    if not drivers:
        return None
    comm = [drivers[0]["employee_id"], drivers[0]["name"]]
    ticket = (f"Who is assigned to {trip.train_number} as train driver? "
              f"State the name and the employee id."
              + maybe_distractor(g, "info_crew", trip.train_number, p=0.25))
    task = build_task(tid("info_crew", sid(trip.train_number), idx), ticket,
                      "INFO: look up the crew of a train", [], None, None, comm, ["COMMUNICATE"])
    key = {"kind": "info", "expected_tools": ["get_train_crew"],
           "oracle_calls": [oc("get_train_crew", train_number=trip.train_number)],
           "facts": {"driver": drivers}}
    return task, key


def t_info_employee(g: Gen, emp, idx, inject: bool):
    """Lookup-by-ID gold path — the ticket NAMES the emp_id, the correct move is get_employee_details
    (not a blind search_employees through a 10-row page). comm uses id/role/base/quals — never the
    (ambiguous) name, and never the shift string (en-dash reproduction risk)."""
    tk = g.fresh()
    d = tk.get_employee_details(emp.emp_id)
    comm = [d["employee_id"], d["role"], d["home_base"]] + list(d["qualifications"])
    ticket = (f"What role and which qualifications does employee {emp.emp_id} have, and what is "
              f"their home base? State the employee id, role, home base and all qualifications.")
    task = build_task(tid("info_mitarbeiter", sid(emp.emp_id), idx), ticket,
                      "INFO: look up the master data of a KNOWN employee by id (lookup instead of search)",
                      [], None, None, comm, ["COMMUNICATE"])
    key = {"kind": "info", "expected_tools": ["get_employee_details"],
           "oracle_calls": [oc("get_employee_details", employee_id=emp.emp_id)],
           "facts": {"details": d}}
    return task, key


def t_action_maintenance(g: Gen, trip, idx, inject: bool):
    r = rng(g.seed, "act", "wartung", trip.trip_id)
    mtype = r.choice(MAINT_TYPES)
    due = f"2026-07-{r.randint(4, 10):02d} {r.choice(['06:00', '08:00', '22:00'])}"
    # the vehicle_id is only reachable via get_maintenance_status, so the route stays enforced
    ticket = (f"Schedule a maintenance of type '{mtype}' for the vehicle of {trip.train_number}, "
              f"due on {due}.")
    refs = [ref_action(1, "schedule_maintenance", vehicle_id=trip.vehicle_id, maintenance_type=mtype,
                       due_at=due)]
    asserts = [env_assert("assert_maintenance_exists", vehicle_id=trip.vehicle_id, maintenance_type=mtype)]
    task = build_task(tid("action_wartung", sid(trip.train_number), idx), ticket,
                      "ACTION: create a maintenance order (lookup + write)", [], refs, asserts,
                      None, ["DB", "ENV_ASSERTION"])
    key = {"kind": "action", "expected_tools": ["get_maintenance_status", "schedule_maintenance"],
           "oracle_calls": [oc("get_maintenance_status", identifier=trip.train_number),
                            oc("schedule_maintenance", vehicle_id=trip.vehicle_id,
                               maintenance_type=mtype, due_at=due)],
           "facts": {"vehicle_id": trip.vehicle_id, "maintenance_type": mtype, "due_at": due}}
    return task, key


def t_action_crew(g: Gen, trip, idx, inject: bool):
    r = rng(g.seed, "act", "crew", trip.trip_id)
    role = CONDUCTOR_ROLE if r.random() < 0.5 else DRIVER_ROLE
    emp = g.spare_employee(trip.trip_id, r, role,
                           qual_for(trip) if role == DRIVER_ROLE else None)
    if emp is None:
        return None
    ticket = (f"Assign {emp.name} (employee id {emp.emp_id}) to train {trip.train_number} "
              f"as {role} and confirm the assignment.")
    refs = [ref_action(1, "assign_crew", train_number=trip.train_number,
                       employee_id=emp.emp_id, role=role)]
    asserts = [env_assert("assert_crew_assigned", train_number=trip.train_number, employee_id=emp.emp_id)]
    task = build_task(tid("action_crew", sid(trip.train_number), idx), ticket,
                      "ACTION: assign an employee to a train", [], refs, asserts,
                      [emp.emp_id], ["DB", "ENV_ASSERTION"])
    key = {"kind": "action", "expected_tools": ["assign_crew"],
           "oracle_calls": [oc("assign_crew", train_number=trip.train_number,
                               employee_id=emp.emp_id, role=role)],
           "facts": {"emp_id": emp.emp_id, "role": role}}
    return task, key


def t_action_maintenance_status(g: Gen, trip, idx, inject: bool):
    tk = g.fresh()
    w = tk.get_maintenance_status(trip.train_number)
    open_ = [o for o in w["maintenance_orders"] if o["status"] != TERMINAL_STATUS]
    if not open_:
        return None
    order = open_[0]
    ticket = (f"Maintenance order {order['order_id']} (vehicle of {trip.train_number}) has been done. "
              f"Set its status to 'completed' and confirm briefly.")
    refs = [ref_action(1, "set_maintenance_status", order_id=order["order_id"], status="completed")]
    asserts = [env_assert("assert_maintenance_status", order_id=order["order_id"], status="completed")]
    task = build_task(tid("action_wartung_status", sid(trip.train_number), idx), ticket,
                      "ACTION: set a maintenance status", [], refs, asserts,
                      [order["order_id"]], ["DB", "ENV_ASSERTION"])
    key = {"kind": "action", "expected_tools": ["set_maintenance_status"],
           "oracle_calls": [oc("set_maintenance_status", order_id=order["order_id"], status="completed")],
           "facts": {"order_id": order["order_id"]}}
    return task, key


def t_action_replacement(g: Gen, trip, idx, inject: bool):
    """Always fault-injected: the assigned train driver drops out -> agent must check + assign spare."""
    r = rng(g.seed, "act", "ersatz", trip.trip_id)
    tk0 = BahnTools(g.master)
    orig = [c for c in tk0.get_train_crew(trip.train_number)["crew"] if c["role"] == DRIVER_ROLE]
    if not orig:
        return None
    repl = g.spare_employee(trip.trip_id, r, DRIVER_ROLE, qual_for(trip))
    if repl is None:
        return None
    injections = [inj_call("inject_driver_dropout", train_number=trip.train_number)]
    ticket = (f"The assigned train driver of {trip.train_number} has dropped out at short notice. "
              f"Check the current crew of the train and assign {repl.name} "
              f"(employee id {repl.emp_id}) as replacement train driver.")
    refs = [ref_action(1, "assign_crew", train_number=trip.train_number,
                       employee_id=repl.emp_id, role=DRIVER_ROLE)]
    asserts = [
        env_assert("assert_crew_assigned", train_number=trip.train_number, employee_id=repl.emp_id),
        env_assert("assert_crew_assigned", assert_value=False,
                   train_number=trip.train_number, employee_id=orig[0]["employee_id"]),
    ]
    task = build_task(tid("action_ersatz", sid(trip.train_number), idx), ticket,
                      "ACTION+REPLAN: detect the dropout and assign a replacement train driver (fault-injected)",
                      injections, refs, asserts, [repl.emp_id], ["DB", "ENV_ASSERTION"])
    key = {"kind": "action", "expected_tools": ["get_train_crew", "assign_crew"],
           "oracle_calls": [oc("get_train_crew", train_number=trip.train_number),
                            oc("assign_crew", train_number=trip.train_number,
                               employee_id=repl.emp_id, role=DRIVER_ROLE)],
           "facts": {"replacement_id": repl.emp_id, "dropped_out": orig[0]["employee_id"]}}
    return task, key

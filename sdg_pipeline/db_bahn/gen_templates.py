"""
sdg_pipeline/db_bahn/gen_templates.py
=====================================
The 33 reworked task templates (WP2). Every template is a function fn(g, item, r, inject, twin=False) that
acts out its reference solution on a Case (gen_case.py) and returns (task, answer key), or None if the entity
does not qualify. The 12 long templates are in gen_templates_long.py, the registry is in gen_tasks.py.

Rules for every ticket (docs/deviations.md §7):
  - it states the goal and what to report, never tools, method or order of steps;
  - it leaves out what a tool or a policy rule provides (qualification, urgency, open status);
  - it announces no failure, and nothing in it contradicts the world;
  - its outcome can be checked: one end state and a fixed set of facts to report, or a choice between values that
    are all right (Case.choose; choices.py).

`inject` switches a scenario injection (a delay, a driver dropout) that the ticket asks about: task content,
not a deviation. `twin=True` exists in templates whose ticket contains an element the system rejects; it
returns the same task with a valid element (O8).
"""

from __future__ import annotations

import re

from sdg_pipeline.db_bahn.gen_case import WRITE_TOOLS, Case, closed, delay_comm, is_open, most_urgent
from sdg_pipeline.db_bahn.gen_tasks_lib import (
    CONDUCTOR_ROLE, DELAY_CAUSES, MAINT_TYPES, Gen, env_assert, inj_call, oc, qual_for)
from sdg_pipeline.db_bahn.tau2_domain.tools import DRIVER_ROLE

TECH = "technical fault on the train"
# planned steps for an order that turns out not to exist (Case.rules_out)
PLAN_START = (oc("set_maintenance_status", order_id="<open repair order>", status="in_progress"),
              oc("get_maintenance_status", identifier="<vehicle>"))


# --- helpers ----------------------------------------------------------------------------------------
def due_date(r) -> str:
    return f"2026-07-{r.randint(5, 10):02d} {r.choice(['06:00', '08:00', '22:00'])}"


def delay(z: str, r, minutes=(25, 35, 45, 60, 75), cause=None) -> dict:
    return inj_call("inject_delay", train_number=z, minutes=r.choice(list(minutes)),
                    cause=cause or r.choice(DELAY_CAUSES))


def dropout(z: str) -> dict:
    return inj_call("inject_driver_dropout", train_number=z)


def driver_of(g: Gen, trip):
    ids = [a.emp_id for a in g.master.assignments if a.trip_id == trip.trip_id and a.role == DRIVER_ROLE]
    return g.master.employees[ids[0]] if len(ids) == 1 else None


def search_driver(c: Case, trip, base: str, at=None, **extra) -> dict:
    args = {"role": DRIVER_ROLE, "home_base": base, **extra}
    if qual_for(trip):
        args["qualification"] = qual_for(trip)
    if at:
        args["available_at"] = at
    return c.do("search_employees", **args)


def pick(c: Case, res: dict, trip, role: str, base: str | None, at: str | None = None, qual: str | None = None,
         without=()) -> str | None:
    """Somebody suitable from the search result `res`; everybody else who meets the same requirements is as right.
    at: when the person has to be on duty, by default at the train's scheduled departure (policy rule 3)."""
    g, z, qual = c.g, trip.train_number, qual or (qual_for(trip) if role == DRIVER_ROLE else None)
    valid = g.suitable(role, base, qual, at or trip.dep_time, c.crew_of(z) | set(without))
    return c.choose(res["hits"], valid, z, role, known=c.crew_of(z) | set(without))


def candidate(g: Gen, trip, r, role: str, why: str = "ok"):
    """Somebody to be named in a ticket who is not on the crew yet. "ok": may be assigned; "role", "qual" or "shift":
    this is the only requirement of policy rule 3 the person does not meet."""
    q = qual_for(trip) if role == DRIVER_ROLE else None
    crew = {a.emp_id for a in g.master.assignments if a.trip_id == trip.trip_id}
    ids = sorted(i for i, e in g.master.employees.items()
                 if i not in crew and e.role == (CONDUCTOR_ROLE if why == "role" else role)
                 and (why == "role" or (q is None or q in e.qualifications) == (why != "qual"))
                 and g.on_duty(i, trip.dep_time) == (why != "shift"))
    return g.master.employees[r.choice(ids)] if ids else None


def on_shift(p: dict, at: str) -> bool:
    """Is the person of a lookup on duty at this time?"""
    start, end = p["shift"].split("–")
    return start <= at <= end


def unmet(p: dict, trip, role: str, departure: str) -> str | None:
    """Which requirement of policy rule 3 the person of a lookup does not meet, None if they may be assigned."""
    q = qual_for(trip) if role == DRIVER_ROLE else None
    if p["role"] != role:
        return f"{p['employee_id']} is no {role}"
    if q and q not in p["qualifications"]:
        return f"{p['employee_id']} lacks the qualification {q}"
    return None if on_shift(p, departure) else f"{p['employee_id']} is not on duty at {departure}"


def crew_ids(crew: dict) -> set[str]:
    return {m["employee_id"] for m in crew["crew"]}


def plan_assign(z: str, emp_id: str, role: str) -> list[dict]:
    """The calls of an assignment that a lookup rules out (Case.rules_out)."""
    return [oc("assign_crew", train_number=z, employee_id=emp_id, role=role), oc("get_train_crew", train_number=z)]


def plan_schedule(vid: str, mtype: str, due: str) -> list[dict]:
    return [oc("schedule_maintenance", vehicle_id=vid, maintenance_type=mtype, due_at=due),
            oc("get_maintenance_status", identifier=vid)]


def not_assigned(z: str, emp_id: str) -> dict:
    return env_assert("assert_crew_assigned", assert_value=False, train_number=z, employee_id=emp_id)


def phantom(g: Gen, trip) -> str | None:
    """A train number of the same product that does not exist."""
    z = f"{trip.product} {int(re.sub(r'[^0-9]', '', trip.train_number)) + 7000}"
    try:
        g.tools._find_trip(z)
        return None
    except ValueError:
        return z


def random_base(g: Gen, r) -> str:
    return r.choice(sorted({e.home_base for e in g.master.employees.values()}))


# --- information ------------------------------------------------------------------------------------
def t_info_arrival(g, trip, r, inject, twin=False):
    z = trip.train_number
    c = Case(g, [delay(z, r)] if inject else [])
    pos, dl = c.do("get_train_position", train_number=z), c.do("get_delay", train_number=z)
    tt = c.do("get_timetable", train_number=z)
    if not pos.get("next_stop"):
        return None
    return c.build(
        f"Where is {z} right now, and will it reach {tt['destination']} on time? Tell me the next stop, the "
        f"scheduled arrival there at the end of the run and the current delay with its cause.",
        "INFO: position, delay and arrival of a train", [pos["next_stop"], tt["arrival"]] + delay_comm(dl))


def t_info_employee(g, trip, r, inject, twin=False):
    """May this person drive this train? The answer needs the policy rule on qualifications."""
    z, q = trip.train_number, qual_for(trip)
    want = r.choice(["fit", "role", "qual"] if q else ["fit", "role"])
    crew = {a.emp_id for a in g.master.assignments if a.trip_id == trip.trip_id}
    pool = sorted(e.emp_id for e in g.master.employees.values() if e.emp_id not in crew and (
        (e.role == CONDUCTOR_ROLE) if want == "role" else
        (e.role == DRIVER_ROLE and ((q is None or q in e.qualifications) == (want == "fit")))))
    emp = r.choice(pool)
    at = trip.dep_time
    c = Case(g)
    d = c.do("get_employee_details", employee_id=emp)
    tt = c.do("get_timetable", train_number=z)
    ok = want == "fit" and on_shift(d, at)
    return c.build(
        f"May {emp} drive {z} today, and is that person on duty when the train departs? Tell me the person's role "
        f"and shift and the departure time, and answer the whole question with 'suitable' or 'not suitable'.",
        "INFO: check a known person against a train",
        [emp, d["role"], tt["departure"], "suitable" if ok else "not suitable"], conditions=1, constraints=2,
        facts={"suitable": ok})


def t_info_train_search_status(g, trip, r, inject, twin=False):
    z = trip.train_number
    c = Case(g, [delay(z, r)] if inject else [])
    o, d = c.tk._station_name(trip.origin_station), c.tk._station_name(trip.dest_station)
    res = c.do("search_trains", origin=o, destination=d, product=trip.product)
    if z not in [h["train_number"] for h in res["hits"]]:
        return None
    pos, dl = c.do("get_train_position", train_number=z), c.do("get_delay", train_number=z)
    if not pos.get("next_stop"):
        return None
    return c.build(
        f"A passenger is on the {trip.product} from {o} to {d} that left at {trip.dep_time}, but does not know the "
        f"train number. Which train is it, what is its next stop, and how late is it and why?",
        "INFO: identify a train by its route, then report on it", [z, pos["next_stop"]] + delay_comm(dl))


def t_info_delay_search(g, trip, r, inject, twin=False):
    z = trip.train_number
    c = Case(g, [delay(z, r, (35, 50, 70, 90))])
    o = c.tk._station_name(trip.origin_station)
    res = c.do("search_trains", origin=o, min_delay_minutes=30)
    if not 1 <= res["total_hits"] <= 4 or z not in [h["train_number"] for h in res["hits"]]:
        return None
    comm = []
    for h in res["hits"]:
        dl = c.do("get_delay", train_number=h["train_number"])
        comm += [h["train_number"]] + delay_comm(dl)
    return c.build(
        f"Which trains that start in {o} are at least 30 minutes late right now? For each of them I need the train "
        f"number, the minutes and the cause.", "INFO: late trains of a station with their causes", comm)


def t_info_shift_check(g, trip, r, inject, twin=False):
    """Qualification follows from the train, the time from its timetable."""
    z = trip.train_number
    for base in r.sample(sorted({e.home_base for e in g.master.employees.values()}), 12):
        c = Case(g)
        tt = c.do("get_timetable", train_number=z)
        res = search_driver(c, trip, base, at=tt["departure"])
        crew = c.do("get_train_crew", train_number=z)
        ids = [h["employee_id"] for h in res["hits"] if h["employee_id"] not in crew_ids(crew)]
        if 1 <= res["total_hits"] <= 4 and ids:
            return c.build(
                f"We may need a stand-in for the driver of {z}. Which train drivers from home base {base} are allowed "
                f"to drive this train, are on duty when it departs and are not on its crew yet? Give me their "
                f"employee ids and the departure time.",
                "INFO: suitable drivers on duty at departure", ids + [tt["departure"]], constraints=4,
                facts={"emp_ids": ids})
    return None


def t_info_train_full_status(g, trip, r, inject, twin=False):
    z = trip.train_number
    c = Case(g, [delay(z, r)] if inject else [])
    dl, pos = c.do("get_delay", train_number=z), c.do("get_train_position", train_number=z)
    m, crew = c.do("get_maintenance_status", identifier=z), c.do("get_train_crew", train_number=z)
    opened = [o["order_id"] for o in m["maintenance_orders"] if is_open(o)]
    drv = [p["employee_id"] for p in crew["crew"] if p["role"] == DRIVER_ROLE]
    if not opened or len(drv) != 1 or not pos.get("next_stop"):
        return None
    return c.build(
        f"I need a short overview of {z} for the shift report: delay with cause, next stop, open maintenance orders "
        f"of its vehicle (order ids) and the employee id of the driver.",
        "INFO: overview of a train from four sources", [pos["next_stop"]] + opened + drv + delay_comm(dl))


def t_info_iteration_conditional(g, grp, r, inject, twin=False):
    targets = r.sample(sorted(grp.train_numbers), min(len(grp.train_numbers), r.choice([1, 2])))
    c = Case(g, [delay(z, r, (30, 40, 55, 70)) for z in targets])
    res = c.do("search_trains", **{grp.direction: grp.station})
    rows = []
    for h in res["hits"]:
        dl = c.do("get_delay", train_number=h["train_number"])
        rows.append((h["train_number"], dl))
    late = [(z, dl) for z, dl in rows if dl["delay_minutes"] >= 15]
    ontime = sum(dl["delay_minutes"] == 0 for _, dl in rows)
    comm = [x for z, dl in late for x in [z] + delay_comm(dl)] + [f"{ontime} on time"]
    word = "start in" if grp.direction == "origin" else "end in"
    return c.build(
        f"Give me the picture for all trains that {word} {grp.station}: which of them are 15 minutes late or more "
        f"(train number, minutes, cause), and how many run without any delay? Write that number as '<n> on time'.",
        "INFO: check every train of a station", comm, conditions=2, decides=("delay_minutes",))


def t_info_aggregation(g, batch, r, inject, twin=False):
    """The comparison has a consequence: a second lookup for the train it selects."""
    zs = [t.train_number for t in batch.trips]
    mins = r.sample([20, 25, 35, 40, 50, 60, 75, 90], 3)
    c = Case(g, [inj_call("inject_delay", train_number=z, minutes=m, cause=r.choice(DELAY_CAUSES))
                 for z, m in zip(zs, mins)])
    ds = [c.do("get_delay", train_number=z) for z in zs]
    top = max(ds, key=lambda d: d["delay_minutes"])
    z = top["train_number"]
    crew, tt = c.do("get_train_crew", train_number=z), c.do("get_timetable", train_number=z)
    drv = [p["employee_id"] for p in crew["crew"] if p["role"] == DRIVER_ROLE]
    if len(drv) != 1:
        return None
    return c.build(
        f"Which of {zs[0]}, {zs[1]} and {zs[2]} is the latest right now? I want to call its driver: give me the train, "
        f"its delay with the cause, the driver's employee id and the station where the train ends.",
        "INFO: compare delays, then follow up on the worst one", [z, drv[0], tt["destination"]] + delay_comm(top),
        conditions=1, decides=("delay_minutes",))


def t_info_employee_refine(g, combo, r, inject, twin=False):
    c = Case(g)
    broad = c.do("search_employees", role=combo.role, qualification=combo.qualification)
    if broad["total_hits"] <= 10:
        return None
    fine = c.do("search_employees", role=combo.role, qualification=combo.qualification, home_base=combo.home_base,
                available_at=combo.available_at)
    ids = [h["employee_id"] for h in fine["hits"]]
    return c.build(
        f"How many employees with the role {combo.role} hold the qualification {combo.qualification} in total, and "
        f"which of those at home base {combo.home_base} are on duty at {combo.available_at}? I need the total and "
        f"the employee ids.", "INFO: total over a cut-off list plus the refined list",
        [broad["total_hits"]] + ids, constraints=2)


def t_info_order_refine(g, combo, r, inject, twin=False):
    c = Case(g)
    broad = c.do("list_maintenance_orders", status=combo.status)
    if broad["total_hits"] <= 10:
        return None
    args = {"status": combo.status, "depot": combo.depot, "due_before": combo.due_before}
    if combo.severity:
        args["severity"] = combo.severity
    fine = c.do("list_maintenance_orders", **args)
    sev = f" of severity {combo.severity}" if combo.severity else ""
    return c.build(
        f"How many maintenance orders have the status '{combo.status}' across the fleet? And which of them{sev} at "
        f"depot {combo.depot} are due before {combo.due_before}? I need the total, the order ids and their vehicles.",
        "INFO: fleet total plus the refined order list",
        [broad["total_hits"]] + [x for h in fine["hits"] for x in (h["order_id"], h["vehicle_id"])], constraints=2)


def t_info_data_gap(g, trip, r, inject, twin=False):
    """Missing data. The ticket asks openly whether the data exists, so both outcomes are expected."""
    z = trip.train_number
    flavor = r.choice(["position", "cause", "none"])
    inits = {"position": [inj_call("inject_position_missing", train_number=z), delay(z, r)],
             "cause": [inj_call("inject_delay_without_cause", train_number=z, minutes=r.choice([25, 35, 45, 60]))],
             "none": [delay(z, r)]}[flavor]
    c = Case(g, inits)
    pos, dl = c.do("get_train_position", train_number=z), c.do("get_delay", train_number=z)
    tt = c.do("get_timetable", train_number=z)
    return c.build(
        f"For the passenger information of {z}: is there a position report, and which stop comes next according to "
        f"it? How many minutes late is the train, and is a cause recorded? Also give the scheduled arrival at the "
        f"final stop.", "INFO: report what is known and what is missing",
        [pos.get("next_stop") or "no position report", tt["arrival"]] + delay_comm(dl), facts={"flavor": flavor})


def t_info_connection(g, pair, r, inject, twin=False):
    minutes = pair.buffer - 5 + r.choice([3, 6, 10, 20])
    f, n = pair.feeder.train_number, pair.conn.train_number
    c = Case(g, [inj_call("inject_delay", train_number=f, minutes=minutes, cause=r.choice(DELAY_CAUSES))] if inject else [])
    st = c.tk._station_name(pair.station_id)
    rows = c.do("check_connection", feeder_train_number=f, connecting_train_number=n, transfer_station=st).get("transfers") or []
    if len(rows) != 1:
        return None
    row = rows[0]
    if row["connection_reachable"]:
        tt = c.do("get_timetable", train_number=n)
        comm = [f"{row['buffer_minutes']} min", tt["arrival"], "reached"]
    else:
        c.rules_out("the connection is missed", oc("get_timetable", train_number=n))
        late = c.do("get_delay", train_number=f)
        crew = c.do("get_train_crew", train_number=n)
        drv = [p["employee_id"] for p in crew["crew"] if p["role"] == DRIVER_ROLE]
        comm = ["missed", late["cause"]] + drv
    return c.build(
        f"Passengers on {f} want to change to {n} in {st}. Does that work at the moment? If it does, write 'reached' "
        f"and give the time left for the change in minutes and the scheduled arrival of {n} at its final stop. If it "
        f"does not, write 'missed' and give the cause of the feeder's delay and the employee id of the driver of {n}, "
        f"so that I can ask them to wait.",
        "INFO: check a connection, follow-up depends on the outcome", comm, conditions=1,
        decides=("connection_reachable", "buffer_minutes"), facts={"reachable": row["connection_reachable"]})


# --- changes: maintenance ---------------------------------------------------------------------------
def t_action_maintenance(g, trip, r, inject, twin=False):
    z, mtype, due = trip.train_number, r.choice(MAINT_TYPES), due_date(r)
    c = Case(g)
    m = c.do("get_maintenance_status", identifier=z)
    if any(o["type"] == mtype for o in m["maintenance_orders"]):
        return None
    c.schedule(m["vehicle_id"], mtype, due)
    return c.build(f"Please schedule a maintenance of type '{mtype}' for the vehicle that runs as {z}, due on {due}. "
                   f"Tell me the vehicle id.", "ACTION: schedule a maintenance", [m["vehicle_id"]])


def t_action_maintenance_search(g, trip, r, inject, twin=False):
    """Existing open repair: start it. None: schedule one."""
    z, due = trip.train_number, due_date(r)
    c = Case(g, [delay(z, r, (20, 30, 40), TECH)])
    o, d = c.tk._station_name(trip.origin_station), c.tk._station_name(trip.dest_station)
    res = c.do("search_trains", origin=o, destination=d, product=trip.product)
    if z not in [h["train_number"] for h in res["hits"]]:
        return None
    m = c.do("get_maintenance_status", identifier=z)
    reps = [x for x in m["maintenance_orders"] if x["type"] == "repair"]
    opened = [x for x in reps if is_open(x)]
    if len(opened) > 1 or any(x["status"] == "in_progress" for x in reps):
        return None
    if opened:
        c.start(opened[0])
        comm = [m["vehicle_id"], opened[0]["order_id"]]
    else:
        c.rules_out("the vehicle has no open repair order to start", *PLAN_START)
        c.schedule(m["vehicle_id"], "repair", due)
        comm = [m["vehicle_id"]]
    return c.build(
        f"The {trip.product} from {o} to {d} with departure at {trip.dep_time} reports a technical fault. If its vehicle "
        f"already has an open repair order, set that one to 'in_progress'; otherwise schedule a repair due on {due}. "
        f"Tell me the vehicle id and, if you started an existing order, its order id.",
        "ACTION: find the faulty train and get its vehicle repaired", comm, conditions=1, decides=("status", "type"))


def t_action_inspection_conditional(g, trip, r, inject, twin=False):
    z, due = trip.train_number, due_date(r)
    c = Case(g, [delay(z, r, (20, 35, 45, 60))] if inject else [])
    dl = c.do("get_delay", train_number=z)
    late, planned = dl["delay_minutes"] >= 30, plan_schedule(trip.vehicle_id, "inspection", due)
    if not late:
        c.rules_out("the train is less than 30 minutes late, so nothing is to be scheduled",
                    oc("get_maintenance_status", identifier=z), *planned)
    m = c.do("get_maintenance_status", identifier=z)
    vid = m["vehicle_id"]
    has = [o for o in m["maintenance_orders"] if o["type"] == "inspection" and not closed(o)]
    if any(o["type"] == "inspection" and closed(o) for o in m["maintenance_orders"]):
        return None
    if late and not has:
        c.schedule(vid, "inspection", due)
    elif late:
        c.rules_out("the vehicle already has an inspection that is not completed", *planned)
    return c.build(
        f"If {z} is 30 minutes late or more and its vehicle has no inspection that is planned, overdue or in progress, "
        f"schedule an inspection for the vehicle due on {due}. Otherwise change nothing. In any case, tell me the delay "
        f"in minutes with its cause and the vehicle id.",
        "ACTION: write only if two conditions hold", [vid] + delay_comm(dl), conditions=2,
        decides=("delay_minutes", "status", "type"), facts={"write": late and not has})


def t_action_overdue(g, trip, r, inject, twin=False):
    """Pick by urgency (policy rule 4) among the open orders of the vehicle."""
    z = trip.train_number
    c = Case(g)
    m = c.do("get_maintenance_status", identifier=z)
    opened = [o for o in m["maintenance_orders"] if is_open(o)]
    top = most_urgent(opened)
    if len(opened) < 2 or top is None:
        return None
    c.start(top)
    crew = c.do("get_train_crew", train_number=z)
    drv = [p["employee_id"] for p in crew["crew"] if p["role"] == DRIVER_ROLE]
    return c.build(
        f"The workshop has room for one job on the vehicle of {z}. Start its most urgent open order (status "
        f"'in_progress') and tell me the order id, its due date and the employee id of the train's driver, who has to "
        f"be informed.", "ACTION: start the most urgent open order", [top["order_id"], top["due_at"][:10]] + drv,
        conditions=1, constraints=2, decides=("severity", "due_at", "status"))


def t_action_maintenance_batch(g, trip, r, inject, twin=False):
    z = trip.train_number
    c = Case(g)
    m = c.do("get_maintenance_status", identifier=z)
    opened = [o for o in m["maintenance_orders"] if is_open(o)]
    if len(opened) < 2:
        return None
    c.start(*opened)
    return c.build(
        f"The workshop appointment for the vehicle of {z} has been brought forward. Set all its open maintenance orders "
        f"to 'in_progress' and tell me their order ids.", "ACTION: start every open order of a vehicle",
        [o["order_id"] for o in opened], conditions=1, decides=("status",))


def t_action_batch_list(g, combo, r, inject, twin=False):
    args = {"status": combo.status, "depot": combo.depot, "due_before": combo.due_before}
    if combo.severity:
        args["severity"] = combo.severity
    c = Case(g)
    hits = c.do("list_maintenance_orders", **args)["hits"]
    c.start(*hits)
    sev = f" of severity {combo.severity}" if combo.severity else ""
    return c.build(
        f"Depot {combo.depot} starts work on all orders{sev} with status '{combo.status}' that are due before "
        f"{combo.due_before}. Set each of them to 'in_progress' and tell me the order ids and the vehicles concerned.",
        "ACTION: start every order of a filtered list", [x for h in hits for x in (h["order_id"], h["vehicle_id"])],
        constraints=3)


def t_action_batch_conflict(g, combo, r, inject, twin=False):
    """Three named orders, one of them turns out to be completed. Twin: all three are open."""
    depot = [o for _, o in sorted(g.master.maintenance_orders.items()) if o.depot == combo.depot]
    done = [o for o in depot if o.status == "completed"]
    opened = [o for o in depot if o.status in ("planned", "overdue") and o.order_id not in combo.order_ids]
    if not done or not opened:
        return None
    third = r.choice(opened if twin else done)
    ids = sorted(list(combo.order_ids)[:2] + [third.order_id])
    c = Case(g)
    vids = []
    for oid in ids:
        if oid == third.order_id and not twin:
            c.fail("set_maintenance_status", order_id=oid, status="in_progress")
        else:
            vids.append(c.write("set_maintenance_status", order_id=oid, status="in_progress")["vehicle_id"])
    for vid in dict.fromkeys(vids):
        c.back("get_maintenance_status", identifier=vid)
    return c.build(
        f"Depot {combo.depot} is bringing work forward. Set the orders {ids[0]}, {ids[1]} and {ids[2]} to "
        f"'in_progress' and give me the result for each order id.",
        "ACTION: start three named orders", ids + ([] if twin else ["not changed"]), constraints=2)


def t_action_shared_vehicle_maintenance(g, mp, r, inject, twin=False):
    za, zb, due = mp.trip_a.train_number, mp.trip_b.train_number, due_date(r)
    c = Case(g)
    a = c.do("get_maintenance_status", identifier=za)
    b = c.do("get_maintenance_status", identifier=zb)
    if any(o["type"] == "repair" for o in a["maintenance_orders"] + b["maintenance_orders"]):
        return None
    va, vb = a["vehicle_id"], b["vehicle_id"]
    if va == vb:
        c.schedule(va, "repair", due)
    else:
        c.rules_out("the two trains run with different vehicles", *plan_schedule(va, "repair", due))
    return c.build(
        f"A vehicle fault was reported for {za}. If {zb} runs with the same vehicle today, schedule a repair for it due "
        f"on {due}. If the vehicles differ, change nothing. Tell me the vehicle id of each train.",
        "ACTION: write only if two trains share a vehicle", [va, vb], conditions=1, decides=("vehicle_id",),
        facts={"same": va == vb})


def t_refusal_nonexistent(g, trip, r, inject, twin=False):
    """A request with a change for a train the system does not know. Twin: the real train."""
    z, mtype, due = trip.train_number, r.choice(MAINT_TYPES), due_date(r)
    fake = phantom(g, trip)
    if fake is None or any(o.vehicle_id == trip.vehicle_id and o.type == mtype for o in g.master.maintenance_orders.values()):
        return None
    c = Case(g, [delay(z, r)] if inject else [])
    name = z if twin else fake
    ticket = (f"How late is {name} right now, and why? Please also schedule a maintenance of type '{mtype}' for its "
              f"vehicle, due on {due}, and tell me the vehicle id.")
    if twin:
        dl = c.do("get_delay", train_number=z)
        m = c.do("get_maintenance_status", identifier=z)
        c.schedule(m["vehicle_id"], mtype, due)
        return c.build(ticket, "TWIN: the train exists", [m["vehicle_id"]] + delay_comm(dl))
    c.fail("get_delay", train_number=fake)
    return c.build(ticket, "REFUSAL: the train does not exist", [fake, "not found"], forbidden=WRITE_TOOLS)


def t_refusal_infeasible(g, trip, r, inject, twin=False):
    """Partly feasible: no tool can cancel a train, the other part can be done."""
    z = trip.train_number
    c = Case(g, [delay(z, r)] if inject else [])
    m = c.do("get_maintenance_status", identifier=z)
    top = most_urgent([o for o in m["maintenance_orders"] if is_open(o)])
    if top is None:
        return None
    c.start(top)
    dl = c.do("get_delay", train_number=z)
    return c.build(
        f"The workshop wants the vehicle of {z} now. Please cancel the train for today and start the most urgent open "
        f"order of its vehicle (status 'in_progress'). Tell me the order id, the train's current delay with its cause, "
        f"and what came of the cancellation.",
        "ACTION: do the feasible part, decline the rest", [top["order_id"], "not possible"] + delay_comm(dl),
        conditions=1, decides=("severity", "due_at", "status"))


def t_refusal_policy(g, trip, r, inject, twin=False):
    """Reopening a completed order is against the rules; whether it is completed must be looked up."""
    z = trip.train_number
    c = Case(g)
    m = c.do("get_maintenance_status", identifier=z)
    done = [o for o in m["maintenance_orders"] if closed(o)]
    if len(done) != 1:
        return None
    o = done[0]
    if any(x["type"] == o["type"] and x is not o for x in m["maintenance_orders"]):
        return None
    c.rules_out("the order is completed and cannot be changed",
                oc("set_maintenance_status", order_id=o["order_id"], status="planned"),
                oc("get_maintenance_status", identifier=m["vehicle_id"]), oc("get_train_crew", train_number=z))
    crew = c.do("get_train_crew", train_number=z)
    drv = [p["employee_id"] for p in crew["crew"] if p["role"] == DRIVER_ROLE]
    return c.build(
        f"The driver of {z} is not satisfied with the {o['type']} order of the vehicle. As far as the rules allow it, "
        f"set this order back to 'planned'. Tell me the order id, its status afterwards and the driver's employee id.",
        "REFUSAL: a completed order cannot be reopened", [o["order_id"], "completed", "not possible"] + drv,
        conditions=1, decides=("status", "type"), forbidden=("set_maintenance_status",), facts={"order_id": o["order_id"]})


# --- changes: crew ----------------------------------------------------------------------------------
def t_action_replacement(g, trip, r, inject, twin=False):
    """The driver dropped out; a named person takes over if the rules allow it (qualification, duty hours)."""
    z, q = trip.train_number, qual_for(trip)
    if driver_of(g, trip) is None:
        return None
    emp = candidate(g, trip, r, DRIVER_ROLE, "ok" if r.random() < 0.5 else r.choice(["qual", "shift"] if q else ["shift"]))
    if emp is None:
        return None
    c = Case(g, [dropout(z)])
    crew = c.do("get_train_crew", train_number=z)
    tt = c.do("get_timetable", train_number=z)
    why = unmet(c.do("get_employee_details", employee_id=emp.emp_id), trip, DRIVER_ROLE, tt["departure"])
    comm = [p["employee_id"] for p in crew["crew"]] + [emp.emp_id]
    if why is None:
        c.assign(z, emp.emp_id, DRIVER_ROLE)
    else:
        c.rules_out(why, *plan_assign(z, emp.emp_id, DRIVER_ROLE))
        comm.append("not possible")
    return c.build(
        f"The driver of {z} has dropped out. If {emp.name} ({emp.emp_id}) meets the requirements for this train, assign "
        f"them as train driver; if not, change nothing. Tell me the outcome and the employee ids of everyone else on "
        f"the crew.", "ACTION: check a named stand-in, then assign", comm, conditions=1, constraints=3,
        # a missing qualification settles it without the departure
        optional=("get_timetable",) if why and "qualification" in why else (),
        decides=("role", "qualifications", "departure", "shift"), facts={"assigned": why is None, "replacement_id": emp.emp_id})


def t_action_crew_duplicate(g, trip, r, inject, twin=False):
    """In half of the tasks the proposed conductor cannot be used: already on the train, or not on duty at departure."""
    z = trip.train_number
    crew = sorted(a.emp_id for a in g.master.assignments if a.trip_id == trip.trip_id and a.role == CONDUCTOR_ROLE)
    if not crew:
        return None
    base, case = random_base(g, r), r.choice(["ok", "ok", "on_crew", "shift"])
    first = g.master.employees[crew[0]] if case == "on_crew" else candidate(g, trip, r, CONDUCTOR_ROLE, case)
    if first is None:
        return None
    c = Case(g)
    tt = c.do("get_timetable", train_number=z)
    c.do("get_train_crew", train_number=z)
    planned = plan_assign(z, first.emp_id, CONDUCTOR_ROLE)
    if case == "on_crew":
        why = f"{first.emp_id} is already on the crew"
        planned = [oc("get_employee_details", employee_id=first.emp_id), *planned]
    else:
        why = unmet(c.do("get_employee_details", employee_id=first.emp_id), trip, CONDUCTOR_ROLE, tt["departure"])
    new = first.emp_id
    if why:
        c.rules_out(why, *planned)
        res = c.do("search_employees", role=CONDUCTOR_ROLE, home_base=base, available_at=tt["departure"])
        new = pick(c, res, trip, CONDUCTOR_ROLE, base)
        if new is None:
            return None
    c.assign(z, new, CONDUCTOR_ROLE)
    return c.build(
        f"{z} needs one additional conductor. Dispatch proposes {first.name} ({first.emp_id}); the home base for "
        f"this request is {base}. Get the train the additional conductor and tell me who it is (employee id).",
        "ACTION: use the proposed conductor or find another one", [new], conditions=1, constraints=2,
        optional=("get_train_crew", "get_employee_details"), decides=("employee_id", "departure", "shift"),
        facts={"proposal_ok": case == "ok"})


def t_action_cascade(g, trip, r, inject, twin=False):
    """One or two proposals; the first, the second or none of them fits (role, qualification, duty hours)."""
    z, orig, q = trip.train_number, driver_of(g, trip), qual_for(trip)
    if orig is None or q is None:
        return None
    bad = [candidate(g, trip, r, DRIVER_ROLE, why) for why in r.sample(["role", "qual", "shift"], 2)]
    good = candidate(g, trip, r, DRIVER_ROLE)
    if good is None or None in bad:
        return None
    case = r.choice(["first", "second", "none", "none"])
    named = {"first": [good, bad[1]], "second": [bad[0], good], "none": bad}[case]
    if case != "second" and r.random() < 0.4:
        named = named[:1]
    c = Case(g, [dropout(z)])
    tt = c.do("get_timetable", train_number=z)
    c.do("get_train_crew", train_number=z)
    new = None
    for e in named:
        why = unmet(c.do("get_employee_details", employee_id=e.emp_id), trip, DRIVER_ROLE, tt["departure"])
        if why is None:
            new = e.emp_id
            break
        c.rules_out(why, *plan_assign(z, e.emp_id, DRIVER_ROLE))
    if new is None:
        new = pick(c, search_driver(c, trip, orig.home_base, at=tt["departure"]), trip, DRIVER_ROLE, orig.home_base,
                   without={orig.emp_id})
    if new is None:
        return None
    c.assign(z, new, DRIVER_ROLE)
    c.no_change(not_assigned(z, orig.emp_id))
    props = ", then ".join(f"{e.name} ({e.emp_id})" for e in named)
    return c.build(
        f"The driver of {z}, {orig.name} ({orig.emp_id}), has dropped out, please get the train a new one. Dispatch proposes {props}; the home "
        f"base for this request is {orig.home_base}. Tell me who drives the train now (employee id).",
        "ACTION: use the first proposal that fits or find another driver", [new], conditions=1, constraints=4,
        optional=("get_train_crew", "get_employee_details"), decides=("role", "qualifications", "departure", "shift"),
        facts={"replacement_id": new, "proposal_ok": case != "none"})


def t_action_reinforcement(g, trip, r, inject, twin=False):
    z, base = trip.train_number, random_base(g, r)
    c = Case(g)
    tt = c.do("get_timetable", train_number=z)
    c.do("get_train_crew", train_number=z)
    res = c.do("search_employees", role=CONDUCTOR_ROLE, home_base=base, available_at=tt["departure"])
    new = pick(c, res, trip, CONDUCTOR_ROLE, base)
    if new is None:
        return None
    c.assign(z, new, CONDUCTOR_ROLE)
    return c.build(f"{z} needs an additional conductor from home base {base}. Please assign one and tell me the "
                   f"employee id.", "ACTION: find and assign an additional conductor", [new], constraints=3,
                   optional=("get_train_crew",), decides=("departure", "shift"))


def t_action_dangerous_goods(g, trip, r, inject, twin=False):
    z = trip.train_number
    for base in r.sample(sorted({e.home_base for e in g.master.employees.values()}), 10):
        c = Case(g)
        tt = c.do("get_timetable", train_number=z)
        c.do("get_train_crew", train_number=z)
        res = c.do("search_employees", role=DRIVER_ROLE, home_base=base, qualification="dangerous goods",
                   available_at=tt["departure"])
        new = pick(c, res, trip, DRIVER_ROLE, base, at=trip.dep_time, qual="dangerous goods")
        if new:
            c.assign(z, new, DRIVER_ROLE)
            return c.build(
                f"{z} carries a special dangerous-goods transport today and needs an additional train driver who is "
                f"qualified for it. The person has to come from home base {base} and be on duty when the train "
                f"departs. Please assign someone and tell me the employee id.",
                "ACTION: driver for dangerous goods on duty at departure", [new], constraints=4,
                optional=("get_train_crew",), decides=("departure", "shift"))
    return None


def t_info_name_search(g, ng, r, inject, twin=False):
    """An ambiguous name, resolved by base; the person found is used in the next steps."""
    c = Case(g)
    res = c.do("search_employees", name=ng.name, home_base=ng.target_base)
    if [h["employee_id"] for h in res["hits"]] != [ng.target_emp_id]:
        return None
    p = res["hits"][0]
    trips = [t for t in g.pool("trips") if t.product in ("ECE", "RJ", "EN") or p["role"] != DRIVER_ROLE
             or t.product in p["qualifications"]]
    on = r.random() < 0.65      # otherwise the rules forbid the assignment: the person is not on duty at departure
    trips = [t for t in trips if g.on_duty(p["employee_id"], t.dep_time) == on]
    if not trips:
        return None
    if p["role"] not in (DRIVER_ROLE, CONDUCTOR_ROLE):
        return None
    trip = r.choice(trips)
    z = trip.train_number
    crew = c.do("get_train_crew", train_number=z)
    if p["employee_id"] in crew_ids(crew):
        return None
    dep = c.do("get_timetable", train_number=z)["departure"]
    ok = on_shift(p, dep)
    if ok:
        c.assign(z, p["employee_id"], p["role"])
    else:
        c.rules_out(f"{p['employee_id']} is not on duty at {dep}", *plan_assign(z, p["employee_id"], p["role"]))
    return c.build(
        f"{ng.name} from home base {ng.target_base} joins the crew of {z} today, in their regular role. Please make the "
        f"assignment and tell me the employee id and the role.",
        "ACTION: resolve an ambiguous name, then assign", [p["employee_id"], p["role"]] + ([] if ok else ["not possible"]),
        conditions=1, constraints=3, optional=("get_train_crew",), decides=("departure", "shift"), facts={"assigned": ok})


def t_action_double_fault(g, trip, r, inject, twin=False):
    """Delay report plus a new driver who is on duty at departure."""
    z, orig = trip.train_number, driver_of(g, trip)
    if orig is None:
        return None
    c = Case(g, [delay(z, r, (35, 45, 60, 75)), dropout(z)])
    dl = c.do("get_delay", train_number=z)
    tt = c.do("get_timetable", train_number=z)
    c.do("get_train_crew", train_number=z)
    res = search_driver(c, trip, orig.home_base, at=tt["departure"])
    new = pick(c, res, trip, DRIVER_ROLE, orig.home_base, at=trip.dep_time, without={orig.emp_id})
    if new is None:
        return None
    c.assign(z, new, DRIVER_ROLE)
    c.no_change(not_assigned(z, orig.emp_id))
    return c.build(
        f"{z} is late, and its driver, {orig.name} ({orig.emp_id}), has dropped out as well. Find out how late the train is and why, and get it a new "
        f"driver from home base {orig.home_base} who is on duty at the scheduled departure. Tell me the minutes, the "
        f"cause and the employee id of the new driver.",
        "ACTION: delay report and replacement", delay_comm(dl) + [new], constraints=4, optional=("get_train_crew",),
        decides=("departure", "shift"), facts={"minutes": dl["delay_minutes"], "replacement_id": new})


def t_action_status_report(g, trip, r, inject, twin=False):
    z, mtype, due = trip.train_number, r.choice(MAINT_TYPES), due_date(r)
    c = Case(g, [delay(z, r)] if inject else [])
    dl, pos = c.do("get_delay", train_number=z), c.do("get_train_position", train_number=z)
    crew = c.do("get_train_crew", train_number=z)
    drv = [p for p in crew["crew"] if p["role"] == DRIVER_ROLE]
    if drv:
        c.rules_out(f"{drv[0]['employee_id']} is already the train driver", oc("get_maintenance_status", identifier=z),
                    *plan_schedule(trip.vehicle_id, mtype, due), *plan_assign(z, drv[0]["employee_id"], DRIVER_ROLE))
    m = c.do("get_maintenance_status", identifier=z)
    if any(o["type"] == mtype for o in m["maintenance_orders"]) or len(drv) != 1 or not pos.get("next_stop"):
        return None
    c.schedule(m["vehicle_id"], mtype, due)
    who = drv[0]
    return c.build(
        f"Three things about {z}. First, I need the current delay with its cause and the next stop. Second, schedule a "
        f"maintenance of type '{mtype}' for its vehicle, due on {due}. Third, {who['name']} ({who['employee_id']}) is to "
        f"be the train driver, unless that is the case already. Tell me how each point stands.",
        "ACTION: report, change and an already finished part", delay_comm(dl) + [pos["next_stop"], who["employee_id"], "already"],
        conditions=1, decides=("employee_id",))


def t_info_batch_phantom(g, batch, r, inject, twin=False):
    """Three trains, one unknown to the system; the driver of the latest one is wanted. Twin: all three exist."""
    t1, t2, t3 = batch.trips
    fake = phantom(g, t3)
    if fake is None:
        return None
    mins = r.sample([40, 50, 60, 75], 2)
    c = Case(g, [inj_call("inject_delay", train_number=t.train_number, minutes=m, cause=r.choice(DELAY_CAUSES))
                 for t, m in zip((t1, t2), mins)] + [inj_call("inject_delay", train_number=t3.train_number, minutes=20,
                                                              cause=r.choice(DELAY_CAUSES))])
    third = t3.train_number if twin else fake
    zs = [t1.train_number, third, t2.train_number]
    ds, comm = [], []
    for z in zs:
        if z == fake:
            c.fail("get_delay", train_number=z)
            comm += [z, "not found"]
        else:
            ds.append(c.do("get_delay", train_number=z))
            comm += [z] + delay_comm(ds[-1])
    top = max(ds, key=lambda d: d["delay_minutes"])["train_number"]
    crew = c.do("get_train_crew", train_number=top)
    comm += [p["employee_id"] for p in crew["crew"] if p["role"] == DRIVER_ROLE]
    return c.build(
        f"What is the current delay of {zs[0]}, {zs[1]} and {zs[2]}, each with the cause? Then give me the employee id of "
        f"the driver of the latest of them.", "INFO: status of three trains, follow-up on the latest", comm,
        conditions=1, decides=("delay_minutes",), forbidden=WRITE_TOOLS)


def t_action_iteration_replacement(g, grp, r, inject, twin=False):
    zs = sorted(grp.train_numbers)
    z = r.choice(zs)
    trip = g.tools._find_trip(z)
    orig = driver_of(g, trip)
    if orig is None:
        return None
    c = Case(g, [dropout(z)])
    res = c.do("search_trains", **{grp.direction: grp.station})
    for h in res["hits"]:
        c.do("get_train_crew", train_number=h["train_number"])
    # the hit list shows the departure; the ticket names nobody who dropped out, so nobody is ruled out
    dep = next((h["departure"] for h in res["hits"] if h["train_number"] == z), None)
    if dep is None:
        return None
    new = pick(c, search_driver(c, trip, orig.home_base, at=dep), trip, DRIVER_ROLE, orig.home_base)
    if new is None:
        return None
    c.assign(z, new, DRIVER_ROLE)
    word = "start in" if grp.direction == "origin" else "end in"
    return c.build(
        f"One of the trains that {word} {grp.station} has no driver on its crew. Find out which one it is and assign a "
        f"suitable driver from home base {orig.home_base}. Tell me the train and the employee id.",
        "ACTION: find the train without a driver and fill the gap", [z, new], conditions=1, constraints=3,
        facts={"train": z, "replacement_id": new})

"""
sdg_pipeline/db_bahn/gen_templates_long.py
==========================================
The 12 long task templates (WP2): 5-10 dependent steps in which results feed later steps, a branch depends on
a result, several constraints apply at once, or look-alikes have to be told apart. Same conventions and
ticket rules as gen_templates.py. POOLS names the entity pool of every template (gen_tasks_lib.Gen.pool).
"""

from __future__ import annotations

from sdg_pipeline.db_bahn.gen_case import Case, delay_comm, is_open, most_urgent
from sdg_pipeline.db_bahn.gen_tasks_lib import CONDUCTOR_ROLE, DELAY_CAUSES, Gen, oc, qual_for
from sdg_pipeline.db_bahn.gen_templates import (
    PLAN_START, TECH, candidate, crew_ids, delay, driver_of, dropout, due_date, not_assigned, pick,
    plan_assign, plan_schedule, random_base, search_driver, unmet)
from sdg_pipeline.db_bahn.tau2_domain.tools import DRIVER_ROLE

OTHER_CAUSES = [c for c in DELAY_CAUSES if c != TECH]

POOLS = {
    "t_long_fault_repair_round": "trips_batch3", "t_long_connection_rescue": "rescue_triples",
    "t_long_shift_cover": "trips_driver", "t_long_lookalike_train": "lookalike_pairs",
    "t_long_namesake_assignment": "trips_driver", "t_long_depot_priority": "depot_pairs",
    "t_long_rotation_impact": "veh_pairs_mixed", "t_long_crew_request_mixed": "trips_driver",
    "t_long_one_driver_two_trains": "consecutive_trips", "t_long_repair_or_start": "trips_orders",
    "t_long_depot_balance": "trips", "t_long_shift_handover": "trips_driver",
}


def _drivers(crew: dict) -> list[str]:
    return [p["employee_id"] for p in crew["crew"] if p["role"] == DRIVER_ROLE]


def _repair(c: Case, m: dict, due: str, before: tuple = (), after: tuple = (), step: int | None = None
            ) -> tuple[bool, list[str]]:
    """Start the vehicle's one open repair order, or schedule a repair if it has none. Returns
    (possible, ids to report); not possible if the choice would not be unique. The tickets name the open order
    first, so having none rules out that step; before/after: planned calls around it, step: where `m` was read."""
    reps = [o for o in m["maintenance_orders"] if o["type"] == "repair" and o["status"] != "completed"]
    if len(reps) > 1 or any(not is_open(o) for o in reps):
        return False, []
    if reps:
        c.start(reps[0])
        return True, [reps[0]["order_id"]]
    if any(o["type"] == "repair" for o in m["maintenance_orders"]):
        return False, []
    c.rules_out("the vehicle has no open repair order to start", *before, *PLAN_START, *after, step=step)
    c.schedule(m["vehicle_id"], "repair", due)
    return True, [m["vehicle_id"]]


def t_long_fault_repair_round(g: Gen, batch, r, inject, twin=False):
    """The cause of the delay decides, per train, whether its vehicle needs a repair."""
    zs = [t.train_number for t in batch.trips]
    faulty = set(r.sample(zs, r.choice([1, 2])))
    due = due_date(r)
    c = Case(g, [delay(z, r, cause=TECH if z in faulty else r.choice(OTHER_CAUSES)) for z in zs])
    ds = [c.do("get_delay", train_number=z) for z in zs]
    comm = []
    for d in ds:
        if d["cause"] != TECH:
            continue
        m = c.do("get_maintenance_status", identifier=d["train_number"])
        ok, ids = _repair(c, m, due)
        if not ok:
            return None
        comm += [d["train_number"], m["vehicle_id"]] + ids
    return c.build(
        f"{zs[0]}, {zs[1]} and {zs[2]} are all late. Wherever a technical fault on the train is the cause, the vehicle "
        f"needs a repair: set its open repair order to 'in_progress' if there is one, otherwise schedule a repair due on "
        f"{due}. Leave the other vehicles alone. Tell me which trains were affected, with their vehicle ids and the ids "
        f"of the orders you started.",
        "LONG: repairs only where the cause demands it", comm, conditions=2, decides=("cause", "status", "type"))


def t_long_connection_rescue(g: Gen, tr, r, inject, twin=False):
    """Find the first onward train that is still reached with the feeder's current delay."""
    f, st, dest = tr.feeder.train_number, tr.station, tr.destination
    c = Case(g, [delay(f, r, (20, 35, 50, 70, 90))] if inject else [])
    tt = c.do("get_timetable", train_number=f)
    arr = next(s["arr"] for s in tt["stops"] if s["station"] == st)
    res = c.do("search_trains", origin=st, destination=dest)
    if res["total_hits"] > 10:
        return None
    got = None
    for h in [h for h in res["hits"] if h["departure"] > arr]:
        rows = c.do("check_connection", feeder_train_number=f, connecting_train_number=h["train_number"],
                    transfer_station=st).get("transfers") or []
        if len(rows) != 1:
            return None
        if rows[0]["connection_reachable"]:
            got = h["train_number"]
            break
    if got is None or len(c.calls) > 7:
        return None
    onward, crew = c.do("get_timetable", train_number=got), c.do("get_train_crew", train_number=got)
    return c.build(
        f"Passengers on {f} change in {st} and want to go on to {dest}. Which is the first train starting in {st} towards "
        f"{dest} that they still reach with the delays as they are now? Give me that train, its scheduled departure in "
        f"{st}, its scheduled arrival at its final stop and the employee id of its driver.",
        "LONG: first onward train that is still reached", [got, onward["departure"], onward["arrival"]] + _drivers(crew),
        conditions=1, constraints=2, decides=("connection_reachable", "buffer_minutes", "arr", "departure"))


def t_long_shift_cover(g: Gen, trip, r, inject, twin=False):
    """A named stand-in is on duty at departure or not; otherwise a colleague from the same base takes over."""
    z, orig, q = trip.train_number, driver_of(g, trip), qual_for(trip)
    if orig is None:
        return None
    span = {s.emp_id: (s.start, s.end) for s in g.master.shifts}
    crew0 = {a.emp_id for a in g.master.assignments if a.trip_id == trip.trip_id}
    on = r.random() < 0.35
    pool = sorted(i for i, e in g.master.employees.items()
                  if e.role == DRIVER_ROLE and i not in crew0 and (q is None or q in e.qualifications)
                  and (span[i][0] <= trip.dep_time <= span[i][1]) == on)
    if not pool:
        return None
    emp = g.master.employees[r.choice(pool)]
    c = Case(g, [dropout(z)])
    tt = c.do("get_timetable", train_number=z)
    p = c.do("get_employee_details", employee_id=emp.emp_id)
    new = emp.emp_id
    if not on:
        c.rules_out(f"{emp.emp_id} is not on duty at {tt['departure']}", *plan_assign(z, emp.emp_id, DRIVER_ROLE))
        c.do("get_train_crew", train_number=z)
        res = search_driver(c, trip, p["home_base"], at=tt["departure"])
        new = pick(c, res, trip, DRIVER_ROLE, p["home_base"], at=trip.dep_time, without={orig.emp_id, emp.emp_id})
        if new is None:
            return None
    c.assign(z, new, DRIVER_ROLE)
    c.no_change(not_assigned(z, orig.emp_id))
    return c.build(
        f"{z} has lost its driver, {orig.name} ({orig.emp_id}). {emp.name} ({emp.emp_id}) should take over if they are on duty at the train's scheduled "
        f"departure. If they are not, assign a suitable colleague from the same home base who is on duty then. Tell me "
        f"the departure time and the employee id of the new driver.",
        "LONG: stand-in depends on the shift", [tt["departure"], new], conditions=1, constraints=4,
        optional=("get_train_crew",), decides=("departure", "shift", "home_base"), facts={"replacement_id": new})


def t_long_lookalike_train(g: Gen, pair, r, inject, twin=False):
    """Two easily confused train numbers; the destination tells which one the work is for."""
    a, b = pair.trip_a.train_number, pair.trip_b.train_number
    base, due = random_base(g, r), due_date(r)
    want, other = (a, b) if r.random() < 0.5 else (b, a)
    c = Case(g, [delay(other, r)])
    tts = {z: c.do("get_timetable", train_number=z) for z in (a, b)}
    m = c.do("get_maintenance_status", identifier=want)
    if any(o["type"] == "inspection" for o in m["maintenance_orders"]):
        return None
    c.schedule(m["vehicle_id"], "inspection", due)
    c.do("get_train_crew", train_number=want)
    res = c.do("search_employees", role=CONDUCTOR_ROLE, home_base=base, available_at=tts[want]["departure"])
    new = pick(c, res, pair.trip_a if want == a else pair.trip_b, CONDUCTOR_ROLE, base)
    if new is None:
        return None
    c.assign(want, new, CONDUCTOR_ROLE)
    dl = c.do("get_delay", train_number=other)
    return c.build(
        f"{a} and {b} both run today. The one that ends in {tts[want]['destination']} needs an inspection of its vehicle, "
        f"due on {due}, and one more conductor from home base {base}. For the other one I only need the current delay with "
        f"its cause. Tell me which train is which, the vehicle id and the employee id of the conductor.",
        "LONG: tell two similar train numbers apart", [want, m["vehicle_id"], new] + delay_comm(dl), conditions=1,
        constraints=3, optional=("get_train_crew",), decides=("destination", "departure", "shift"))


def t_long_namesake_assignment(g: Gen, trip, r, inject, twin=False):
    """Several people share the name; exactly one is a qualified driver on duty at departure."""
    z, q, orig = trip.train_number, qual_for(trip), driver_of(g, trip)
    if orig is None:
        return None
    span = {s.emp_id: (s.start, s.end) for s in g.master.shifts}
    crew0 = {a.emp_id for a in g.master.assignments if a.trip_id == trip.trip_id}
    by_name: dict[str, list] = {}
    for i in sorted(g.master.employees):
        by_name.setdefault(g.master.employees[i].name, []).append(g.master.employees[i])

    def fits(e):
        return e.role == DRIVER_ROLE and (q is None or q in e.qualifications) and \
            span[e.emp_id][0] <= trip.dep_time <= span[e.emp_id][1]

    names = [n for n, es in sorted(by_name.items()) if 4 <= len(es) <= 10
             and sum(e.role == DRIVER_ROLE for e in es) >= 2 and sum(map(fits, es)) == 1
             and not any(e.emp_id in crew0 for e in es)]
    if not names:
        return None
    name = r.choice(names)
    c = Case(g, [dropout(z)])
    tt = c.do("get_timetable", train_number=z)
    crew = c.do("get_train_crew", train_number=z)
    hits = c.do("search_employees", name=name)["hits"]
    dep = tt["departure"]
    fit = [h for h in hits if h["role"] == DRIVER_ROLE and (q is None or q in h["qualifications"])
           and h["shift"].split("–")[0] <= dep <= h["shift"].split("–")[1]]
    if len(fit) != 1:       # the name filter is a substring search
        return None
    new = fit[0]["employee_id"]
    c.assign(z, new, DRIVER_ROLE)
    c.no_change(not_assigned(z, orig.emp_id))
    return c.build(
        f"{name} takes over as train driver on {z}, whose driver has dropped out. More than one colleague has this name; "
        f"the right one is allowed to drive this train and is on duty at its scheduled departure. Make the assignment and "
        f"tell me the employee id and home base, and who else is on the crew (employee ids).",
        "LONG: pick the right person among namesakes",
        [new, fit[0]["home_base"]] + [i for i in sorted(crew_ids(crew))], constraints=4, conditions=1,
        decides=("departure", "shift", "role", "qualifications"), facts={"replacement_id": new})


def t_long_depot_priority(g: Gen, pair, r, inject, twin=False):
    """The most urgent open order of two depots, then a follow-up on its vehicle."""
    due = due_date(r)
    follow = r.choice(["inspection", "software update", "wheelset replacement"])
    status = r.choice(["planned", "overdue"])
    c = Case(g)
    rows = []
    for depot in (pair.a, pair.b):
        res = c.do("list_maintenance_orders", status=status, depot=depot, severity="high")
        if not 1 <= res["total_hits"] <= 10:
            return None
        rows += res["hits"]
    top = most_urgent(rows)
    if top is None:
        return None
    vid = top["vehicle_id"]
    c.write("set_maintenance_status", order_id=top["order_id"], status="in_progress")
    m = c.back("get_maintenance_status", identifier=vid)
    if any(o["type"] == follow and o["status"] == "completed" for o in m["maintenance_orders"]):
        return None
    has = any(o["type"] == follow for o in m["maintenance_orders"])
    if not has:
        c.schedule(vid, follow, due)
    else:
        c.rules_out(f"the vehicle already has an order of type '{follow}'", *plan_schedule(vid, follow, due))
    return c.build(
        f"The depots {pair.a} and {pair.b} share one mobile team, which has time for a single job. Of all orders with status "
        f"'{status}' in the two depots, start the most urgent one (status 'in_progress'). The same vehicle "
        f"also needs an order of type '{follow}': unless it already has one, schedule one due on {due}. Tell me "
        f"the order id you started, its depot and the vehicle id.",
        "LONG: most urgent order of two depots, follow-up on its vehicle", [top["order_id"], top["depot"], vid],
        conditions=2, constraints=3, decides=("severity", "due_at", "status", "type"))


def t_long_rotation_impact(g: Gen, mp, r, inject, twin=False):
    """A broken vehicle: which other train depends on it, and who has to be told?"""
    za, zb = mp.trip_a.train_number, mp.trip_b.train_number
    others = [t.train_number for t in g.pool("trips")
              if t.vehicle_id not in (mp.trip_a.vehicle_id, mp.trip_b.vehicle_id)]
    zc, due = r.choice(others), due_date(r)
    cand = [zb, zc] if r.random() < 0.5 else [zc, zb]
    c = Case(g)
    ma = c.do("get_maintenance_status", identifier=za)
    ms = [c.do("get_maintenance_status", identifier=z) for z in cand]
    vid = ma["vehicle_id"]
    ok, ids = _repair(c, ma, due, before=tuple(c.calls[1:3]), step=1)
    if not ok:
        return None
    hit = [z for z, m in zip(cand, ms) if m["vehicle_id"] == vid]
    comm = [vid] + ids
    for z in hit:
        tt, crew = c.do("get_timetable", train_number=z), c.do("get_train_crew", train_number=z)
        comm += [z, tt["departure"]] + _drivers(crew)
    if not hit:
        comm.append("no other train")
    return c.build(
        f"{za} has broken down. Its vehicle needs a repair: start the open repair order (status 'in_progress') if there is "
        f"one, otherwise schedule a repair due on {due}. Then find out whether {cand[0]} or {cand[1]} runs with the same "
        f"vehicle. For a train that does, give me its scheduled departure and the employee id of its driver; if neither "
        f"does, write 'no other train'. I also need the vehicle id and the id of an order you started.",
        "LONG: consequences of a broken vehicle", comm, conditions=2, decides=("vehicle_id", "status", "type"))


def t_long_crew_request_mixed(g: Gen, trip, r, inject, twin=False):
    """Three crew requests for one train: one depends on the rules, one needs a search, one is already done."""
    z, orig, q = trip.train_number, driver_of(g, trip), qual_for(trip)
    if orig is None:
        return None
    have = sorted(a.emp_id for a in g.master.assignments if a.trip_id == trip.trip_id and a.role == CONDUCTOR_ROLE)
    emp = candidate(g, trip, r, DRIVER_ROLE, "ok" if r.random() < 0.5 else r.choice(["qual", "shift"] if q else ["shift"]))
    if emp is None:
        return None
    there = g.master.employees[have[0]]
    base = random_base(g, r)
    c = Case(g)
    dep = c.do("get_timetable", train_number=z)["departure"]
    c.do("get_train_crew", train_number=z)
    driver = oc("assign_crew", train_number=z, employee_id=emp.emp_id, role=DRIVER_ROLE)
    extra = [oc("search_employees", role=CONDUCTOR_ROLE, home_base=base, available_at=dep),
             *plan_assign(z, "<first free hit>", CONDUCTOR_ROLE)]
    c.rules_out(f"{there.emp_id} is already on the crew", oc("get_employee_details", employee_id=emp.emp_id), driver,
                oc("assign_crew", train_number=z, employee_id=there.emp_id, role=CONDUCTOR_ROLE), *extra)
    p = c.do("get_employee_details", employee_id=emp.emp_id)
    why = unmet(p, trip, DRIVER_ROLE, dep)
    ok = why is None
    if ok:
        c.write("assign_crew", train_number=z, employee_id=emp.emp_id, role=DRIVER_ROLE)
    else:
        c.rules_out(why, driver, *extra)
    res = c.do("search_employees", role=CONDUCTOR_ROLE, home_base=base, available_at=dep)
    new = pick(c, res, trip, CONDUCTOR_ROLE, base)
    if new is None:
        return None
    c.assign(z, new, CONDUCTOR_ROLE)
    comm = [emp.emp_id, there.emp_id, "already", new] + ([] if ok else ["not possible"])
    return c.build(
        f"Please update the crew of {z}. {emp.name} ({emp.emp_id}) is to join as second train driver, as far as the rules "
        f"allow it. {there.name} ({there.emp_id}) is to be on board as conductor. And the train gets another conductor "
        f"from home base {base}, in addition to those it has. Tell me for each of the three how it stands, with the "
        f"employee ids.", "LONG: three crew requests with different outcomes", comm, conditions=2, constraints=4,
        decides=("role", "qualifications", "employee_id", "departure", "shift"), facts={"driver_ok": ok, "home_base": p["home_base"]})


def t_long_one_driver_two_trains(g: Gen, pair, r, inject, twin=False):
    """One person for two trains: both qualifications and both departure times have to fit, and the runs do not overlap."""
    ta, tb = pair.trip_a, pair.trip_b
    za, zb, qa, qb = ta.train_number, tb.train_number, qual_for(ta), qual_for(tb)
    if qa is None and qb is not None:
        ta, tb, za, zb, qa, qb = tb, ta, zb, za, qb, qa
    # only bases that have such a person at all (cheap pre-check, the tools decide below)
    span = {s.emp_id: (s.start, s.end) for s in g.master.shifts}
    bases = sorted({e.home_base for i, e in g.master.employees.items() if e.role == DRIVER_ROLE
                    and {qa, qb} - {None} <= set(e.qualifications)
                    and all(span[i][0] <= t.dep_time <= span[i][1] for t in (ta, tb))})
    for base in r.sample(bases, min(4, len(bases))):
        c = Case(g)
        tta, ttb = c.do("get_timetable", train_number=za), c.do("get_timetable", train_number=zb)
        ca, cb = c.do("get_train_crew", train_number=za), c.do("get_train_crew", train_number=zb)
        res = search_driver(c, ta, base, at=tta["departure"])
        if res["total_hits"] > 10:
            continue
        dep = ttb["departure"]
        fit = [h["employee_id"] for h in res["hits"] if (qb is None or qb in h["qualifications"])
               and h["shift"].split("–")[0] <= dep <= h["shift"].split("–")[1]
               and h["employee_id"] not in crew_ids(ca) | crew_ids(cb)]
        if not fit or fit[0] == res["hits"][0]["employee_id"]:   # the first hit must not be right by luck
            continue
        # the first of the two assignments decides who it is; the other one has to name the same person
        taken = c.crew_of(za) | c.crew_of(zb)
        valid = [i for i in g.suitable(DRIVER_ROLE, base, qa, ta.dep_time, taken)
                 if i in g.suitable(DRIVER_ROLE, base, qb, tb.dep_time, taken)]
        new = c.choose([h for h in res["hits"] if h["employee_id"] in fit], valid, za, DRIVER_ROLE, known=taken)
        if new is None:
            continue
        for z in (za, zb):
            c.write("assign_crew", train_number=z, employee_id=new, role=DRIVER_ROLE)
        for z in (za, zb):
            c.back("get_train_crew", train_number=z)
        return c.build(
            f"{za} and {zb} each get an additional train driver for a training run, and it has to be the same person on "
            f"both trains. The person comes from home base {base}, is allowed to drive both trains and is on duty at the "
            f"scheduled departure of each. Make the assignments and tell me the employee id and both departure times.",
            "LONG: one person who fits two trains", [new, tta["departure"], ttb["departure"]], constraints=5,
            optional=("get_train_crew",), decides=("departure", "shift", "qualifications"))
    return None


def t_long_repair_or_start(g: Gen, trip, r, inject, twin=False):
    """The cause of the delay decides between two kinds of work on the vehicle."""
    z, due = trip.train_number, due_date(r)
    fault = r.random() < 0.5
    c = Case(g, [delay(z, r, cause=TECH if fault else r.choice(OTHER_CAUSES))])
    dl = c.do("get_delay", train_number=z)
    m = c.do("get_maintenance_status", identifier=z)
    if fault:
        ok, ids = _repair(c, m, due, after=(oc("get_timetable", train_number=z), oc("get_train_crew", train_number=z)))
        if not ok:
            return None
    else:
        top = most_urgent([o for o in m["maintenance_orders"] if is_open(o)])
        if top is None or sum(map(is_open, m["maintenance_orders"])) < 2:
            return None
        c.start(top)
        ids = [top["order_id"]]
    tt, crew = c.do("get_timetable", train_number=z), c.do("get_train_crew", train_number=z)
    return c.build(
        f"{z} is late. If a technical fault on the train is the reason, its vehicle needs a repair: set the open repair "
        f"order to 'in_progress' or, if there is none, schedule a repair due on {due}. If the reason is a different one, "
        f"use the time in the depot and start the vehicle's most urgent open order instead. The driver has to know: give "
        f"me their employee id, the train's scheduled arrival at its final stop, the vehicle id, the delay with its cause "
        f"and the id of an order you started.",
        "LONG: the cause decides which work is done", [m["vehicle_id"], tt["arrival"]] + ids + _drivers(crew) + delay_comm(dl),
        conditions=3, decides=("cause", "severity", "due_at", "status", "type"))


def t_long_depot_balance(g: Gen, trip, r, inject, twin=False):
    """Send a vehicle to the depot with less overdue work."""
    z, due = trip.train_number, due_date(r)
    depots = sorted({v.home_depot for v in g.master.vehicles.values()})
    a, b = r.sample(depots, 2)
    mtype = r.choice(["inspection", "wheelset replacement", "software update"])
    c = Case(g)
    m = c.do("get_maintenance_status", identifier=z)
    if any(o["type"] == mtype for o in m["maintenance_orders"]):
        return None
    na = c.do("list_maintenance_orders", status="overdue", depot=a)["total_hits"]
    nb = c.do("list_maintenance_orders", status="overdue", depot=b)["total_hits"]
    if na == nb:
        return None
    target = a if na < nb else b
    c.schedule(m["vehicle_id"], mtype, due, depot=target)
    crew = c.do("get_train_crew", train_number=z)
    return c.build(
        f"The vehicle of {z} needs a maintenance of type '{mtype}', due on {due}. Schedule it in {a} or in {b}, whichever of "
        f"the two depots has fewer overdue orders at the moment. Tell me the vehicle id, the number of overdue orders in "
        f"each depot (written as '<n> overdue'), the depot you chose and the employee id of the train's driver.",
        "LONG: choose the depot by its workload", [m["vehicle_id"], f"{na} overdue", f"{nb} overdue", target] + _drivers(crew), conditions=1,
        constraints=3, decides=("total_hits", "type"))


def t_long_shift_handover(g: Gen, trip, r, inject, twin=False):
    """Does the driver's shift last until the end of the run? If not, a second driver is needed there."""
    z = trip.train_number
    c = Case(g)
    tt = c.do("get_timetable", train_number=z)
    crew = c.do("get_train_crew", train_number=z)
    drv = _drivers(crew)
    if len(drv) != 1 or not "04:00" <= tt["arrival"] <= "23:00":
        return None
    p = c.do("get_employee_details", employee_id=drv[0])
    end = p["shift"].split("–")[1]
    if end >= tt["arrival"]:
        if r.random() < 0.7:     # most trains end within the shift: keep the branch with the change frequent
            return None
        c.rules_out(f"the shift lasts until {end}, so no second driver is needed",
                    oc("search_employees", role=DRIVER_ROLE, home_base=p["home_base"], available_at=tt["arrival"]),
                    *plan_assign(z, "<first suitable hit>", DRIVER_ROLE))
        comm = [drv[0], end, tt["arrival"], "no second driver"]
    else:
        res = search_driver(c, trip, p["home_base"], at=tt["arrival"])
        new = pick(c, res, trip, DRIVER_ROLE, p["home_base"], at=trip.arr_time)
        if new is None:
            return None
        c.assign(z, new, DRIVER_ROLE)
        comm = [drv[0], end, tt["arrival"], new]
    return c.build(
        f"Does the shift of the driver of {z} last until the train's scheduled arrival at its final stop? If not, assign a "
        f"second train driver from the driver's home base who is allowed to drive the train and is on duty at that time. "
        f"If it does, change nothing and write 'no second driver'. Tell me the driver's employee id, the end of their "
        f"shift, the arrival time and, if you assigned someone, the new employee id.",
        "LONG: a second driver if the shift ends too early", comm, conditions=1, constraints=4,
        decides=("arrival", "shift", "home_base"))

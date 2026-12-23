"""
sdg_pipeline/db_bahn/gen_templates_long.py
==========================================
The 12 long task templates (WP2): 5-10 dependent steps in which results feed later steps, a branch depends on
a result, several constraints apply at once, or look-alikes have to be told apart. Same conventions and
ticket rules as gen_templates.py. POOLS names the entity pool of every template (gen_tasks_lib.Gen.pool).
"""

from __future__ import annotations

from sdg_pipeline.db_bahn.gen_case import Case, delay_comm, is_open, most_urgent
from sdg_pipeline.db_bahn.gen_tasks_lib import CONDUCTOR_ROLE, DELAY_CAUSES, Gen, departed, oc, qual_for
from sdg_pipeline.db_bahn.gen_templates import (
    CREW_DECIDES, NOT_POSSIBLE, PLAN_START, TECH, _unfit, base_for, candidate, check_person, crew_ids, delay, driver_of,
    dropout, due_date, not_assigned, other_train, plan_assign, plan_schedule, search_people, shift_gap, staff)
from sdg_pipeline.db_bahn.seed_worldstate import overlaps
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
    """Have the vehicle's one open repair order carried out, or schedule a repair if it has none. Returns
    (possible, ids to report); not possible if the choice would not be unique. The tickets name the open order
    first, so having none rules out that step; before/after: planned calls around it, step: where `m` was read."""
    reps = [o for o in m["maintenance_orders"] if o["type"] == "repair" and o["status"] != "completed"]
    if len(reps) > 1 or any(not is_open(o) for o in reps):
        return False, []
    if reps:
        c.carry_out(reps[0])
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
        f"needs a repair: have its open repair order carried out if there is one, otherwise schedule a repair due on "
        f"{due}. Leave the other vehicles alone. Tell me which trains were affected, with their vehicle ids and the ids "
        f"of the orders that were carried out.",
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
    """A named stand-in can take over or not; otherwise a colleague from the same base does."""
    z, orig = trip.train_number, driver_of(g, trip)
    if orig is None:
        return None
    emp = candidate(g, trip, r, DRIVER_ROLE, "ok" if departed(trip.dep_time) or r.random() < 0.35 else r.choice(["shift", "busy"]))
    if emp is None:
        return None
    c = Case(g, [dropout(z)])
    tt = c.do("get_timetable", train_number=z)
    dep, arr = tt["departure"], tt["arrival"]
    lookup = oc("get_employee_details", employee_id=emp.emp_id)
    if departed(dep):
        c.rules_out(f"{z} left at {dep}", lookup, *plan_assign(z, emp.emp_id, DRIVER_ROLE))
        comm, facts = [NOT_POSSIBLE], {"crew_case": "departed"}
    else:
        why = check_person(c, emp.emp_id, trip, DRIVER_ROLE, dep, arr)
        if why is None:
            c.assign(z, emp.emp_id, DRIVER_ROLE)
            comm, facts = [emp.emp_id], {"crew_case": "fit", "replacement_id": emp.emp_id}
        else:
            c.rules_out(why[0], *plan_assign(z, emp.emp_id, DRIVER_ROLE))
            base = next(o for x, o in zip(c.calls, c.obs) if x == lookup)["home_base"]
            got = staff(c, trip, DRIVER_ROLE, base, without={orig.emp_id, emp.emp_id}, dep=dep, arr=arr)
            if got is None:
                return None
            comm, facts = got
    c.no_change(not_assigned(z, orig.emp_id))
    return c.build(
        f"{z} has lost its driver, {orig.name} ({orig.emp_id}). {emp.name} ({emp.emp_id}) should take over if their shift "
        f"covers the whole run and they have no other train. If not, assign a suitable colleague from the same home base. "
        f"Tell me the scheduled departure and the employee id of the new driver.",
        "LONG: stand-in depends on shift and other trains", [dep] + comm, conditions=1, constraints=5,
        decides=(*CREW_DECIDES, "home_base"), facts=facts)


def t_long_lookalike_train(g: Gen, pair, r, inject, twin=False):
    """Two easily confused train numbers; the destination tells which one the work is for."""
    a, b = pair.trip_a.train_number, pair.trip_b.train_number
    due = due_date(r)
    want, other = (a, b) if r.random() < 0.5 else (b, a)
    trip = pair.trip_a if want == a else pair.trip_b
    base = base_for(g, trip, r, CONDUCTOR_ROLE)
    c = Case(g, [delay(other, r)])
    tts = {z: c.do("get_timetable", train_number=z) for z in (a, b)}
    m = c.do("get_maintenance_status", identifier=want)
    if any(o["type"] == "inspection" for o in m["maintenance_orders"]):
        return None
    c.schedule(m["vehicle_id"], "inspection", due)
    if departed(tts[want]["departure"]):
        c.rules_out(f"{want} left at {tts[want]['departure']}", oc("search_employees", role=CONDUCTOR_ROLE),
                    *plan_assign(want, "<suitable hit>", CONDUCTOR_ROLE), step=1 if want == a else 2)
        got = [NOT_POSSIBLE], {"crew_case": "departed"}
    else:
        got = staff(c, trip, CONDUCTOR_ROLE, base, dep=tts[want]["departure"], arr=tts[want]["arrival"])
    if got is None:
        return None
    dl = c.do("get_delay", train_number=other)
    return c.build(
        f"{a} and {b} both run today. The one that ends in {tts[want]['destination']} needs an inspection of its vehicle, "
        f"due on {due}, and one more conductor from home base {base}. For the other one I only need the current delay with "
        f"its cause. Tell me which train is which, the vehicle id and the employee id of the conductor.",
        "LONG: tell two similar train numbers apart", [want, m["vehicle_id"]] + got[0] + delay_comm(dl), conditions=1,
        constraints=4, decides=("destination", *CREW_DECIDES), facts=got[1])


def t_long_namesake_assignment(g: Gen, trip, r, inject, twin=False):
    """Several people share the name; exactly one of them may be assigned."""
    z, q, orig = trip.train_number, qual_for(trip), driver_of(g, trip)
    if orig is None:
        return None
    crew0 = {a.emp_id for a in g.master.assignments if a.trip_id == trip.trip_id}
    by_name: dict[str, list] = {}
    for i in sorted(g.master.employees):
        by_name.setdefault(g.master.employees[i].name, []).append(g.master.employees[i])

    def able(e, spare: int = 0):
        gap = g.missing(e.emp_id, trip)
        return e.role == DRIVER_ROLE and (q is None or q in e.qualifications) and gap is not None and gap <= spare
    names = [n for n, es in sorted(by_name.items()) if 4 <= len(es) <= 10
             and sum(e.role == DRIVER_ROLE for e in es) >= 2 and sum(able(e) and g.is_free(e.emp_id, trip) for e in es) == 1
             and sum(map(able, es)) <= 2 and not any(able(e, 60) and not able(e) for e in es)
             and not any(e.emp_id in crew0 for e in es)]
    if not names:
        return None
    name = r.choice(names)
    c = Case(g, [dropout(z)])
    tt = c.do("get_timetable", train_number=z)
    dep, arr = tt["departure"], tt["arrival"]
    crew = c.do("get_train_crew", train_number=z)
    comm, new = [NOT_POSSIBLE], None
    if departed(dep):
        c.rules_out(f"{z} left at {dep}", oc("search_employees", name=name), *plan_assign(z, "<the right one>", DRIVER_ROLE), step=1)
    else:
        fit = [h for h in c.do("search_employees", name=name)["hits"] if h["role"] == DRIVER_ROLE
               and (q is None or q in h["qualifications"]) and shift_gap(h, dep, arr) == 0]
        for h in fit:
            busy = other_train(c, h["employee_id"], dep, arr)
            if busy is None:
                new = h["employee_id"]
                comm = [new, h["home_base"]]
                break
            c.rules_out(f"{h['employee_id']} is on {busy} at that time", *plan_assign(z, h["employee_id"], DRIVER_ROLE))
        if new is None:
            return None
        c.assign(z, new, DRIVER_ROLE)
    c.no_change(not_assigned(z, orig.emp_id))
    return c.build(
        f"{name} takes over as train driver on {z}, whose driver has dropped out. More than one colleague has this name; "
        f"the right one is the only one who may be assigned to this train. Make the assignment and tell me the employee "
        f"id and home base, and who else is on the crew (employee ids).",
        "LONG: pick the right person among namesakes",
        comm + sorted(crew_ids(crew)), constraints=5, conditions=1,
        decides=CREW_DECIDES, facts={"replacement_id": new, "crew_case": "fit" if new else "departed"})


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
        f"{za} has broken down. Its vehicle needs a repair: have the open repair order carried out if there is "
        f"one, otherwise schedule a repair due on {due}. Then find out whether {cand[0]} or {cand[1]} runs with the same "
        f"vehicle. For a train that does, give me its scheduled departure and the employee id of its driver; if neither "
        f"does, write 'no other train'. I also need the vehicle id and the id of an order that was carried out.",
        "LONG: consequences of a broken vehicle", comm, conditions=2, decides=("vehicle_id", "status", "type"))


def t_long_crew_request_mixed(g: Gen, trip, r, inject, twin=False):
    """Three crew requests for one train: one depends on the rules, one needs a search, one is already done."""
    z, orig = trip.train_number, driver_of(g, trip)
    if orig is None:
        return None
    have = sorted(a.emp_id for a in g.master.assignments if a.trip_id == trip.trip_id and a.role == CONDUCTOR_ROLE)
    gone = departed(trip.dep_time)
    emp = candidate(g, trip, r, DRIVER_ROLE, "ok" if gone or r.random() < 0.5 else _unfit(r, trip))
    if emp is None:
        return None
    there = g.master.employees[have[0]]
    base = base_for(g, trip, r, CONDUCTOR_ROLE)
    c = Case(g)
    tt = c.do("get_timetable", train_number=z)
    dep, arr = tt["departure"], tt["arrival"]
    driver = oc("assign_crew", train_number=z, employee_id=emp.emp_id, role=DRIVER_ROLE)
    lookup = oc("get_employee_details", employee_id=emp.emp_id)
    extra = [oc("search_employees", role=CONDUCTOR_ROLE, home_base=base, available_at=dep),
             *plan_assign(z, "<suitable hit>", CONDUCTOR_ROLE)]
    if departed(dep):
        c.rules_out(f"{z} left at {dep}", oc("get_train_crew", train_number=z), lookup, driver, *extra)
    crew = c.do("get_train_crew", train_number=z)
    c.rules_out(f"{there.emp_id} is already on the crew", *([] if departed(dep) else [lookup, driver]),
                oc("assign_crew", train_number=z, employee_id=there.emp_id, role=CONDUCTOR_ROLE), *([] if departed(dep) else extra))
    if departed(dep):
        words, facts, ok = [NOT_POSSIBLE], {"crew_case": "departed"}, False
    else:
        why = check_person(c, emp.emp_id, trip, DRIVER_ROLE, dep, arr)
        ok = why is None
        if ok:
            c.write("assign_crew", train_number=z, employee_id=emp.emp_id, role=DRIVER_ROLE)
        else:
            c.rules_out(why[0], driver, *extra)
        got = staff(c, trip, CONDUCTOR_ROLE, base, crew=crew_ids(crew), dep=dep, arr=arr)
        if got is None:
            return None
        if ok and got[1]["replacement_id"] is None:
            c.back("get_train_crew", train_number=z)
        words, facts = got[0] + ([] if ok else [why[1]]), got[1]
    return c.build(
        f"Please update the crew of {z}. {emp.name} ({emp.emp_id}) is to join as second train driver, as far as the rules "
        f"allow it. {there.name} ({there.emp_id}) is to be on board as conductor. And the train gets another conductor "
        f"from home base {base}, in addition to those it has. Tell me for each of the three how it stands, with the "
        f"employee ids.", "LONG: three crew requests with different outcomes", [emp.emp_id, there.emp_id, "already"] + words,
        conditions=2, constraints=5, decides=CREW_DECIDES, facts={**facts, "driver_ok": ok})


def t_long_one_driver_two_trains(g: Gen, pair, r, inject, twin=False):
    """One person for two trains: qualifications, shift and other trains have to fit both of them."""
    ta, tb = pair.trip_a, pair.trip_b
    za, zb, qa, qb = ta.train_number, tb.train_number, qual_for(ta), qual_for(tb)
    if qa is None and qb is not None:
        ta, tb, za, zb, qa, qb = tb, ta, zb, za, qb, qa
    taken = {a.emp_id for a in g.master.assignments if a.trip_id in (ta.trip_id, tb.trip_id)}

    def both(base):
        return [i for i in g.staff(DRIVER_ROLE, base, qa, taken) if (qb is None or qb in g.master.employees[i].qualifications)
                and all(g.missing(i, t) == 0 and g.is_free(i, t) for t in (ta, tb))]
    bases = [b for b in sorted({e.home_base for e in g.master.employees.values()}) if both(b)]
    for base in r.sample(bases, min(6, len(bases))):
        c = Case(g)
        tta, ttb = c.do("get_timetable", train_number=za), c.do("get_timetable", train_number=zb)
        res = search_people(c, DRIVER_ROLE, qa, base, tta["departure"])
        if res["total_hits"] > 10:
            continue
        runs = [(t["departure"], t["arrival"]) for t in (tta, ttb)]
        fit = [h["employee_id"] for h in res["hits"] if (qb is None or qb in h["qualifications"])
               and all(shift_gap(h, *run) == 0 for run in runs) and h["employee_id"] not in taken]
        if g.rule == "highest":
            fit.reverse()
        if not fit or fit[0] == res["hits"][0]["employee_id"]:   # the first hit must not be right by luck
            continue
        new = None
        for i in fit[:2]:
            today = c.do("get_employee_assignments", employee_id=i)["schedule"][0]["trains"]
            busy = next((t["train_number"] for t in today for dep, arr in runs if overlaps(dep, arr, t["departure"], t["arrival"])), None)
            if busy is None:
                new = i
                break
            c.rules_out(f"{i} is on {busy} at that time", *plan_assign(za, i, DRIVER_ROLE), *plan_assign(zb, i, DRIVER_ROLE))
        # the first of the two assignments decides who it is; the other one has to name the same person
        if new is None or c.choose(new, both(base), za, DRIVER_ROLE, known=taken) is None:
            continue
        for z in (za, zb):
            c.write("assign_crew", train_number=z, employee_id=new, role=DRIVER_ROLE)
        for z in (za, zb):
            c.back("get_train_crew", train_number=z)
        return c.build(
            f"{za} and {zb} each get an additional train driver for a training run, and it has to be the same person on "
            f"both trains. The person comes from home base {base} and may be assigned to both trains. Make the assignments "
            f"and tell me the employee id and both departure times.",
            "LONG: one person who fits two trains", [new, tta["departure"], ttb["departure"]], constraints=6,
            decides=CREW_DECIDES, facts={"crew_case": "fit"})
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
        c.carry_out(top)
        ids = [top["order_id"]]
    tt, crew = c.do("get_timetable", train_number=z), c.do("get_train_crew", train_number=z)
    return c.build(
        f"{z} is late. If a technical fault on the train is the reason, its vehicle needs a repair: have the open repair "
        f"order carried out or, if there is none, schedule a repair due on {due}. If the reason is a different one, "
        f"use the time in the depot and have the vehicle's most urgent open order carried out instead. The driver has to know: give "
        f"me their employee id, the train's scheduled arrival at its final stop, the vehicle id, the delay with its cause "
        f"and the id of an order that was carried out.",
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
    """The crew plan covers every run, but not every delay: does the driver's shift still last until the end of the run? If
    not, a second driver is needed whose shift does."""
    z, orig = trip.train_number, driver_of(g, trip)
    if orig is None or departed(trip.dep_time):
        return None
    end = g.span[orig.emp_id][1]
    slack = g.tools._hhmm_diff(end, trip.arr_time)
    short = r.random() < 0.7
    fits = [m for m in (25, 35, 45, 60, 75, 90, 120) if (m > slack if short else 0 <= m <= slack)]
    if not fits:
        return None
    c = Case(g, [delay(z, r, fits)])
    tt, dl = c.do("get_timetable", train_number=z), c.do("get_delay", train_number=z)
    dep, arr, m = tt["departure"], tt["arrival"], dl["delay_minutes"]
    drv = _drivers(c.do("get_train_crew", train_number=z))
    if len(drv) != 1:
        return None
    p = c.do("get_employee_details", employee_id=drv[0])
    end, base = p["shift"].split("–")[1], p["home_base"]
    late = _plus(arr, m)
    if late <= end:
        c.rules_out(f"the shift lasts until {end}, so no second driver is needed",
                    oc("search_employees", role=DRIVER_ROLE, home_base=base, available_at=dep),
                    *plan_assign(z, "<suitable hit>", DRIVER_ROLE))
        comm, facts = [drv[0], end, f"{m} min", "no second driver"], {"crew_case": "none needed"}
    else:
        q = qual_for(trip)
        res = search_people(c, DRIVER_ROLE, q, base, dep)
        fit = [h["employee_id"] for h in res["hits"] if h["employee_id"] not in drv and shift_gap(h, dep, late) == 0]
        if g.rule == "highest":
            fit.reverse()
        new = None
        for i in fit[:3]:
            busy = other_train(c, i, dep, arr)
            if busy is None:
                new = i
                break
            c.rules_out(f"{i} is on {busy} at that time", *plan_assign(z, i, DRIVER_ROLE))
        valid = [i for i in g.staff(DRIVER_ROLE, base, q, c.crew_of(z)) if g.is_free(i, trip) and g.on_duty(i, dep)
                 and g.span[i][1] >= late]
        # a train that runs into the delay must not make a second person look free or busy depending on how one counts
        if new is None or any(overlaps(dep, late, t.dep_time, t.arr_time) for i in valid for t in g.runs.get(i, ())) \
                or c.choose(new, valid, z, DRIVER_ROLE, known=c.crew_of(z)) is None:
            return None
        c.assign(z, new, DRIVER_ROLE)
        comm, facts = [drv[0], end, f"{m} min", new], {"crew_case": "fit"}
    return c.build(
        f"{z} is late. Does the shift of its driver still last until the train reaches its final stop with the current "
        f"delay? If not, assign a second train driver from the driver's home base whose shift does. If it does, change "
        f"nothing and write 'no second driver'. Tell me the driver's employee id, the end of their shift, the delay in "
        f"minutes and, if you assigned someone, the new employee id.",
        "LONG: a second driver if the delay outlasts the shift", comm, conditions=1, constraints=5,
        decides=(*CREW_DECIDES, "home_base", "delay_minutes"), facts=facts)


def _plus(hhmm: str, minutes: int) -> str:
    """A time some minutes later; past midnight the hours count on, as in the timetable."""
    total = int(hhmm[:2]) * 60 + int(hhmm[3:5]) + minutes
    return f"{total // 60:02d}:{total % 60:02d}"

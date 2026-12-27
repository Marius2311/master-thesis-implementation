"""
sdg_pipeline/db_bahn/gen_templates_goal.py
==========================================
The 12 goal-only templates: the ticket names a problem or a goal and nothing else. What has to be done, under which
constraints and what belongs in the answer follows from the standards of the domain (policy.md, rule 8), so the agent
has to work out the steps itself. Specification: docs/deviations.md §6.1.

Rules for these tickets, on top of those in gen_templates.py:
  - no step, condition or constraint is spelled out; at most the home base is named, which nobody could guess;
  - everything the grading asks for stands in the policy, so a careful agent can know it;
  - often several results are right (any suitable person, any due date in time). They are all accepted (choices.py).
Every ticket exists in several wordings, because a short ticket would otherwise be learned by its sentence.
"""

from __future__ import annotations

from sdg_pipeline.db_bahn.gen_case import Case, delay_comm, is_open, most_urgent
from sdg_pipeline.db_bahn.gen_tasks_lib import CONDUCTOR_ROLE, DELAY_CAUSES, Gen, departed, oc, qual_for
from sdg_pipeline.db_bahn.gen_templates import (
    CREW_DECIDES, TECH, base_for, delay, driver_of, dropout, find_person, not_assigned, plan_assign, staff, word_for)
from sdg_pipeline.db_bahn.seed_worldstate import SIM_DATE, SIM_NOW
from sdg_pipeline.db_bahn.tau2_domain.tools import DRIVER_ROLE, TERMINAL_STATUS

OTHER_CAUSES = [c for c in DELAY_CAUSES if c != TECH]
MIN_CONDUCTORS = 2                                               # policy rule 8, crew
REPAIR_WINDOW = (f"{SIM_DATE} {SIM_NOW[:5]}", "2026-07-02 23:59")  # policy rule 8: within the next three days

POOLS = {       # entity pool and number of tickets per entity
    "t_goal_driver": ("trips_driver", 1), "t_goal_staffing": ("trips", 1), "t_goal_fault": ("trips", 1),
    "t_goal_fault_by_route": ("trips_route_page", 1), "t_goal_fault_and_driver": ("trips_driver", 1),
    "t_goal_ready": ("trips", 1), "t_goal_station_gap": ("station_iter_groups", 4),
    "t_goal_late_trains": ("trips_batch3", 1), "t_goal_workshop": ("trips_orders", 1),
    "t_goal_status": ("trips_full_status", 3), "t_goal_onward": ("rescue_triples", 1), "t_goal_stand_in": ("trips_driver", 1),
}


# --- shared parts -----------------------------------------------------------------------------------
# Every draw happens before the first call: a run that is misled by a manipulated result (gen_tasks.act_naively) must
# still belong to the same ticket.
def say(w: float, wordings: list[str]) -> str:
    return wordings[int(w * len(wordings))]


def _base(g: Gen, r, trip, orig=None, role: str = DRIVER_ROLE) -> str | None:
    """Half of the tickets name a home base, the others leave it open. orig: who dropped out."""
    base = base_for(g, trip, r, role, without={orig.emp_id} if orig else (), default=orig.home_base if orig else None)
    return None if r.random() < 0.4 else base


def _from(base: str | None) -> str:
    return f" The home base for this request is {base}." if base else ""


def _search_args(trip, role: str, base: str | None) -> dict:
    args = {"role": role, "available_at": trip.dep_time}
    if base:
        args["home_base"] = base
    if role == DRIVER_ROLE and qual_for(trip):
        args["qualification"] = qual_for(trip)
    return args


def _plan_find(trip, role: str, base: str | None) -> list[dict]:
    """The same as planned steps that a lookup may rule out."""
    return [oc("get_timetable", train_number=trip.train_number), oc("search_employees", **_search_args(trip, role, base)),
            *plan_assign(trip.train_number, "<suitable hit>", role)]


def _repair_state(m: dict) -> tuple[str, dict | None] | None:
    """What the standard asks for: have the open repair order carried out, schedule one, or nothing. None if that is unclear."""
    reps = [o for o in m["maintenance_orders"] if o["type"] == "repair"]
    if not reps:
        return "schedule", None
    if len(reps) > 1 or not (is_open(reps[0]) or reps[0]["status"] == "in_progress"):
        return None
    return ("start" if is_open(reps[0]) else "running"), reps[0]


def _plan_start(vid: str = "<vehicle>", what: str = "<open repair order>") -> list[dict]:
    return [oc("set_maintenance_status", order_id=what, status=TERMINAL_STATUS), oc("get_maintenance_status", identifier=vid)]


def _due(r) -> str:
    return r.choice(["2026-06-30 08:00", "2026-07-01 08:00", "2026-07-01 22:00", "2026-07-02 06:00"])


def _repair(c: Case, due: str, m: dict, after: tuple = (), step: int | None = None) -> list[str] | None:
    """Do what the standard asks for after a technical fault. Returns the facts to report. A plan will first expect an
    open order; after: planned calls behind the repair, step: where `m` was read."""
    state = _repair_state(m)
    if state is None:
        return None
    what, order = state
    vid = m["vehicle_id"]
    if what == "start":
        c.carry_out(order)
        return [order["order_id"]]
    if what == "schedule":
        c.rules_out("the vehicle has no open repair order to start", *_plan_start(vid), *after, step=step)
        c.schedule_open(vid, "repair", due, REPAIR_WINDOW)
        return [vid]
    c.rules_out("a repair of the vehicle is in progress already", *_plan_start(vid), *after, step=step)
    return [order["order_id"], "already"]


# --- crew -------------------------------------------------------------------------------------------
def t_goal_driver(g: Gen, trip, r, inject, twin=False):
    w = r.random()
    z, orig = trip.train_number, driver_of(g, trip)
    if orig is None:
        return None
    base = _base(g, r, trip, orig)
    c = Case(g, [dropout(z)])
    got = staff(c, trip, DRIVER_ROLE, base, without={orig.emp_id})
    if got is None:
        return None
    c.no_change(not_assigned(z, orig.emp_id))
    who = f"{orig.name} ({orig.emp_id})"
    return c.build(say(w, [
        f"The driver of {z}, {who}, has dropped out. Please get the train a new one.",
        f"{who} called in sick and was supposed to drive {z}. Please find somebody else.",
        f"{z} has no driver any more: {who} is unavailable. Please take care of it.",
    ]) + _from(base), "GOAL: replace a driver", got[0], constraints=4, decides=CREW_DECIDES,
        facts={**got[1], "base_named": bool(base)})


def t_goal_staffing(g: Gen, trip, r, inject, twin=False):
    """A driver is missing, a conductor is missing, or nobody is."""
    w = r.random()
    z, orig = trip.train_number, driver_of(g, trip)
    n = sum(a.trip_id == trip.trip_id and a.role == CONDUCTOR_ROLE for a in g.master.assignments)
    if orig is None:
        return None
    gone = n >= MIN_CONDUCTORS and r.random() < 0.55
    if departed(trip.dep_time) and n >= MIN_CONDUCTORS and not gone:
        return None     # nothing is missing on a train that has left: too easy to be useful
    base = _base(g, r, trip, role=DRIVER_ROLE if gone else CONDUCTOR_ROLE)
    c = Case(g, [dropout(z)] if gone else [])
    crew = c.do("get_train_crew", train_number=z)["crew"]
    role = DRIVER_ROLE if not any(p["role"] == DRIVER_ROLE for p in crew) else \
        CONDUCTOR_ROLE if sum(p["role"] == CONDUCTOR_ROLE for p in crew) < MIN_CONDUCTORS else None
    facts = {"missing": role or "nobody"}
    if role:
        got = staff(c, trip, role, base, crew={p["employee_id"] for p in crew})
        if got is None:
            return None
        comm = got[0]
        facts.update(got[1])
    else:
        c.rules_out("the crew is complete", *_plan_find(trip, CONDUCTOR_ROLE, base))
        comm = ["already"]
    return c.build(say(w, [
        f"Please make sure that {z} is fully staffed.",
        f"Is anyone missing on {z}? If so, please sort it out.",
        f"{z} has to run with a complete crew today. Please take care of it.",
    ]) + _from(base), "GOAL: complete a crew", comm, conditions=2, constraints=4, decides=CREW_DECIDES, facts=facts)


def t_goal_station_gap(g: Gen, grp, r, inject, twin=False):
    w = r.random()
    zs = sorted(grp.train_numbers)
    if len(zs) > 7:
        return None
    z = r.choice(zs)
    trip = g.tools._find_trip(z)
    orig = driver_of(g, trip)
    if orig is None:
        return None
    base = _base(g, r, trip, orig)
    c = Case(g, [dropout(z)])
    res = c.do("search_trains", **{grp.direction: grp.station})
    gap = None
    for h in res["hits"]:
        crew = c.do("get_train_crew", train_number=h["train_number"])
        if not any(p["role"] == DRIVER_ROLE for p in crew["crew"]):
            gap = h
    if gap is None or gap["train_number"] != z:
        return None
    got = staff(c, trip, DRIVER_ROLE, base)
    if got is None:
        return None
    word = "start in" if grp.direction == "origin" else "end in"
    return c.build(say(w, [
        f"One of the trains that {word} {grp.station} has no driver. Please fix that and tell me which train it was.",
        f"None of the trains that {word} {grp.station} may be without a driver today. Please see to it and tell me "
        f"where one was missing.",
    ]) + _from(base), "GOAL: find and close a gap", [z] + got[0], conditions=1, constraints=4, decides=CREW_DECIDES,
        # the list of trains shows the departure already
        optional=("get_timetable",) if got[1]["crew_case"] == "departed" else (), facts={"train": z, **got[1]})


def t_goal_stand_in(g: Gen, trip, r, inject, twin=False):
    """A question: the answer itself is the choice, and nothing may be changed."""
    w = r.random()
    z, orig = trip.train_number, driver_of(g, trip)
    if orig is None:
        return None
    if departed(trip.dep_time):
        return None
    base = base_for(g, trip, r, DRIVER_ROLE, without={orig.emp_id}, default=orig.home_base)
    c = Case(g)
    got = find_person(c, trip, DRIVER_ROLE, base, without=c.crew_of(z), answer=True)
    if got is None:
        return None
    who = f"{orig.name} ({orig.emp_id})"
    return c.build(say(w, [
        f"{who} may not make it to {z} today. Who could drive the train instead? Please name exactly one "
        f"employee id.",
        f"In case {who} cannot drive {z}: name exactly one person who could step in (employee id).",
    ]) + _from(base), "GOAL: name a possible stand-in", [got[0] or word_for(got[1])], constraints=5, decides=CREW_DECIDES,
        facts={"crew_case": got[1]})


# --- vehicles ---------------------------------------------------------------------------------------
def t_goal_fault(g: Gen, trip, r, inject, twin=False):
    w = r.random()
    due, rare = _due(r), r.random() < 0.6     # most vehicles have no repair order: thin that case out
    z = trip.train_number
    c = Case(g, [delay(z, r, (20, 30, 40), TECH)])
    comm = _repair(c, due, c.do("get_maintenance_status", identifier=z))
    if comm is None or (rare and _case_of(c) == "schedule"):
        return None
    return c.build(say(w, [
        f"{z} reports a technical fault. Please take care of it.",
        f"There is something technically wrong with {z}. Please do what is necessary.",
        f"Technical fault on {z}. Please see to it that the vehicle gets fixed.",
    ]), "GOAL: technical fault", comm, conditions=2, decides=("status", "type"), facts={"case": _case_of(c)})


def _case_of(c: Case) -> str:
    return "schedule" if any(x["name"] == "schedule_maintenance" for x in c.refs) else "start" if c.refs else "running"


def t_goal_fault_by_route(g: Gen, trip, r, inject, twin=False):
    w = r.random()
    due, rare = _due(r), r.random() < 0.6     # most vehicles have no repair order: thin that case out
    z = trip.train_number
    c = Case(g, [delay(z, r, (20, 30, 40), TECH)])
    o, d = c.tk._station_name(trip.origin_station), c.tk._station_name(trip.dest_station)
    res = c.do("search_trains", origin=o, destination=d, product=trip.product)
    if z not in [h["train_number"] for h in res["hits"]]:
        return None
    comm = _repair(c, due, c.do("get_maintenance_status", identifier=z))
    if comm is None or (rare and _case_of(c) == "schedule"):
        return None
    return c.build(say(w, [
        f"The {trip.product} from {o} to {d} with departure at {trip.dep_time} has a technical fault. Please take care of it "
        f"and tell me the train number.",
        f"A technical fault was reported for the {trip.product} that leaves {o} for {d} at {trip.dep_time}. Please do what "
        f"is necessary. Which train is it?",
    ]), "GOAL: technical fault, train known by its route", [z] + comm, conditions=2, decides=("status", "type"),
        facts={"case": _case_of(c)})


def t_goal_fault_and_driver(g: Gen, trip, r, inject, twin=False):
    w = r.random()
    due = _due(r)
    z, orig = trip.train_number, driver_of(g, trip)
    if orig is None:
        return None
    base = _base(g, r, trip, orig)
    c = Case(g, [delay(z, r, (20, 30, 40), TECH), dropout(z)])
    comm = _repair(c, due, c.do("get_maintenance_status", identifier=z), after=tuple(_plan_find(trip, DRIVER_ROLE, base)))
    if comm is None:
        return None
    got = staff(c, trip, DRIVER_ROLE, base, without={orig.emp_id})
    if got is None:
        return None
    c.no_change(not_assigned(z, orig.emp_id))
    who = f"{orig.name} ({orig.emp_id})"
    return c.build(say(w, [
        f"{z} has two problems: a technical fault, and its driver {who} has dropped out. Please solve both.",
        # not "of everything": the crew may lack a conductor as well, and the standards ask for two
        f"Bad news about {z}: {who} cannot drive it today, and the train reports a technical fault. Please take care of "
        f"these two problems.",
    ]) + _from(base), "GOAL: technical fault and missing driver", comm + got[0], conditions=2, constraints=4,
        decides=("status", "type", *CREW_DECIDES), facts={"case": _case_of(c), **got[1]})


def t_goal_ready(g: Gen, trip, r, inject, twin=False):
    """Crew and vehicle against the standard; at most one gap in the crew."""
    w = r.random()
    z, orig = trip.train_number, driver_of(g, trip)
    if orig is None or departed(trip.dep_time):
        return None
    n = sum(a.trip_id == trip.trip_id and a.role == CONDUCTOR_ROLE for a in g.master.assignments)
    late = [o for o in g.master.maintenance_orders.values()
            if o.vehicle_id == trip.vehicle_id and o.status == "overdue" and o.severity == "high"]
    # few vehicles have such an order; without a preference for them the second half of the task would hardly matter
    if len(late) > 2 or (not late and r.random() < 0.75):
        return None
    gone = n >= MIN_CONDUCTORS and r.random() < 0.5
    base = _base(g, r, trip, role=DRIVER_ROLE if gone else CONDUCTOR_ROLE)
    c = Case(g, [dropout(z)] if gone else [])
    crew = c.do("get_train_crew", train_number=z)["crew"]
    m = c.do("get_maintenance_status", identifier=z)
    role = DRIVER_ROLE if not any(p["role"] == DRIVER_ROLE for p in crew) else \
        CONDUCTOR_ROLE if sum(p["role"] == CONDUCTOR_ROLE for p in crew) < MIN_CONDUCTORS else None
    start = [o for o in m["maintenance_orders"] if o["status"] == "overdue" and o["severity"] == "high"]
    plan = _plan_start(m["vehicle_id"], "<overdue order of high severity>")
    if role is None:
        c.rules_out("the crew is complete", oc("get_maintenance_status", identifier=z),
                    *_plan_find(trip, CONDUCTOR_ROLE, base), *plan, step=1)
    if not start:
        c.rules_out("the vehicle has no overdue order of high severity",
                    *plan, *(_plan_find(trip, role, base) if role else ()), step=2)
    c.carry_out(*start)
    comm, facts = [o["order_id"] for o in start], {"missing": role or "nobody", "orders": len(start)}
    if role:
        got = staff(c, trip, role, base, crew={p["employee_id"] for p in crew})
        if got is None:
            return None
        comm += got[0]
        facts.update(got[1])
    return c.build(say(w, [
        f"Please get {z} ready to run.",
        f"Is {z} ready to run? If anything is missing, please put it right.",
        f"{z} has to be ready to run today. Please make sure that nothing stands in the way.",
    ]) + _from(base), "GOAL: a train that is ready to run", comm or ["already"], conditions=3, constraints=4,
        decides=("status", "severity", *CREW_DECIDES), facts=facts)


def t_goal_late_trains(g: Gen, batch, r, inject, twin=False):
    """The cause of each delay decides whether anything has to be done."""
    w = r.random()
    due = _due(r)
    zs = [t.train_number for t in batch.trips]
    faulty = set(r.sample(zs, r.choice([1, 2])))
    c = Case(g, [delay(z, r, cause=TECH if z in faulty else r.choice(OTHER_CAUSES)) for z in zs])
    ds = [c.do("get_delay", train_number=z) for z in zs]
    comm = []
    for d in ds:
        if d["cause"] != TECH:
            continue
        got = _repair(c, due, c.do("get_maintenance_status", identifier=d["train_number"]))
        if got is None:
            return None
        comm += [d["train_number"]] + got
    return c.build(say(w, [
        f"{zs[0]}, {zs[1]} and {zs[2]} are late. If a technical fault is behind it, please take care of it and tell me "
        f"which trains were affected.",
        f"I have three late trains: {zs[0]}, {zs[1]} and {zs[2]}. Please deal with every technical fault among them and "
        f"tell me which trains had one.",
    ]), "GOAL: technical faults among late trains", comm, conditions=3, decides=("cause", "status", "type"))


def t_goal_workshop(g: Gen, trip, r, inject, twin=False):
    w = r.random()
    z = trip.train_number
    c = Case(g)
    m = c.do("get_maintenance_status", identifier=z)
    opened = [o for o in m["maintenance_orders"] if is_open(o)]
    top = most_urgent(opened)
    if len(opened) < 2 or top is None:
        return None
    c.carry_out(top)
    return c.build(say(w, [
        f"The workshop has time for one job on the vehicle of {z}. Please make use of it.",
        f"There is a free slot in the workshop for the vehicle of {z}, enough for one job. Please have the right one carried out.",
    ]), "GOAL: use workshop time", [top["order_id"]], conditions=1, constraints=2, decides=("severity", "due_at", "status"))


# --- information ------------------------------------------------------------------------------------
def t_goal_status(g: Gen, trip, r, inject, twin=False):
    w = r.random()
    z = trip.train_number
    c = Case(g, [delay(z, r)] if r.random() < 0.6 else [])
    dl, pos = c.do("get_delay", train_number=z), c.do("get_train_position", train_number=z)
    crew, m = c.do("get_train_crew", train_number=z), c.do("get_maintenance_status", identifier=z)
    opened = [o["order_id"] for o in m["maintenance_orders"] if is_open(o)]
    drv = [p["employee_id"] for p in crew["crew"] if p["role"] == DRIVER_ROLE]
    if not opened or len(drv) != 1 or not pos.get("next_stop"):
        return None
    return c.build(say(w, [
        f"Please give me a status report of {z}.", f"I need the status report of {z} for the shift handover.",
        f"How do things stand with {z}? A normal status report will do."]),
        "GOAL: status report", [pos["next_stop"]] + drv + opened + delay_comm(dl))


def t_goal_onward(g: Gen, tr, r, inject, twin=False):
    w = r.random()
    f, st, dest = tr.feeder.train_number, tr.station, tr.destination
    c = Case(g, [delay(f, r, (20, 35, 50, 70, 90))] if r.random() < 0.7 else [])
    arr = next(s["arr"] for s in c.do("get_timetable", train_number=f)["stops"] if s["station"] == st)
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
            got = h
            break
    if got is None or len(c.calls) > 8:
        return None
    return c.build(say(w, [
        f"Passengers on {f} get off in {st} and want to go on to {dest}. How do they continue?",
        f"What do we tell the passengers on {f} who change in {st} and are heading for {dest}?",
    ]), "GOAL: onward travel", [got["train_number"], got["departure"]], conditions=1, constraints=2,
        optional=("get_timetable",), decides=("connection_reachable", "buffer_minutes", "arr", "departure"))

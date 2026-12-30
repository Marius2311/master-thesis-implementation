"""
sdg_pipeline/db_bahn/gen_templates_new.py
=========================================
The 10 templates of the test group `test_new`: the same world, tools, rules, prompt and answer format as the 57 templates of
the pool, but combinations of steps that none of them has. No training, no development task and no choice of a checkpoint uses
them, so they show whether a model plans, or mostly recognises the kinds of tickets it was trained on (docs/new-templates.md).

Same conventions as gen_templates.py. In addition:
  - every single step occurs in the training templates; only their combination is new. A failure then comes from the
    combination and not from a tool, a rule or a fixed wording that the model never saw;
  - reference paths are about as long as in the pool (4 to 9 calls), because a longer ticket would be harder for another reason;
  - a ticket leaves at most ONE person open: choices.py swaps values one after the other, so two open people of the same role
    in one ticket could be mixed up.
POOLS names the entities (NewGen.pool), GOAL_ONLY the templates whose ticket only names a goal or a problem.
"""

from __future__ import annotations

from collections import Counter, namedtuple

from sdg_pipeline.db_bahn.gen_case import Case, delay_comm, is_open, most_urgent
from sdg_pipeline.db_bahn.gen_tasks_lib import (
    CONDUCTOR_ROLE, MAX_MISSING, NOW, Gen, departed, oc, qual_for, sid)
from sdg_pipeline.db_bahn.gen_templates import (
    CREW_DECIDES, PLAN_START, TECH, base_for, check_person, crew_ids, delay, driver_of, due_date, plan_assign,
    staff)
from sdg_pipeline.db_bahn.gen_templates_goal import OTHER_CAUSES, _case_of, _due, _repair, say
from sdg_pipeline.db_bahn.gen_templates_long import _drivers
from sdg_pipeline.db_bahn.gen_templates_long import _repair as _repair_detailed
from sdg_pipeline.db_bahn.seed_worldstate import rng
from sdg_pipeline.db_bahn.tau2_domain.tools import DRIVER_ROLE, MAX_HITS

Person = namedtuple("Person", "key emp trip")               # somebody and the one train they still have to work on today
Pick = namedtuple("Pick", "key trips")                      # trains named in one ticket
Slot = namedtuple("Slot", "key depot at")
Day = namedtuple("Day", "key date people")                  # exactly one of the people is free on that date
Origin = namedtuple("Origin", "key station trips")
TECHNICIAN = "technician"
DAYS = ("2026-06-30", "2026-07-01")

POOLS = {
    "t_new_sick_person": "new_sick", "t_new_driver_of_other_train": "new_two_trains",
    "t_new_smaller_crew": "new_conductors", "t_new_most_open_orders": "new_orders",
    "t_new_order_and_technician": "new_technician", "t_new_missed_connection_repair": "connection_pairs",
    "t_new_station_faults": "new_station_late", "t_new_free_on_day": "new_free_day",
    "t_new_fault_and_onward": "rescue_triples", "t_new_status_of_late_train": "trips_full_status",
}
GOAL_ONLY = frozenset({"t_new_sick_person", "t_new_fault_and_onward", "t_new_status_of_late_train"})
N = 400     # entities per pool that is drawn at random


def unclear_repair(m: dict) -> bool:
    """The rules ask for "the open repair order" and do not say whether a wheelset replacement is one. The answer keys count the type
    "repair" only. The 27B hesitated at exactly this point (docs/new-templates.md, section 7), so no ticket of these templates needs it."""
    return any(o["type"] == "wheelset replacement" and (is_open(o) or o["status"] == "in_progress") for o in m["maintenance_orders"])


class NewGen(Gen):
    """Gen plus the entity pools of the new templates."""

    def _build_pool(self, kind: str) -> list:
        if not kind.startswith("new_"):
            return super()._build_pool(kind)
        r, db = rng(self.seed, "new templates", kind), self.master
        ahead = [t for t in self.pool("trips_driver") if not departed(t.dep_time) and t.train_number not in self.off_shift]
        if kind == "new_sick":
            # whatever the person did earlier today is over, so nothing is left open about a train on its way
            return [Person(i, db.employees[i], ts[-1]) for i, all_ in sorted(self.runs.items())
                    for ts in [sorted(all_, key=lambda t: t.dep_time)] if db.employees[i].role in (DRIVER_ROLE, CONDUCTOR_ROLE)
                    and not departed(ts[-1].dep_time) and all(t.arr_time < NOW for t in ts[:-1])]
        if kind == "new_two_trains":
            out = []
            routes = {t.trip_id for t in self.pool("trips_route_page")}
            for a in r.sample(ahead, len(ahead)):
                if a.trip_id not in routes:
                    continue
                rest, d = [t for t in ahead if t is not a], driver_of(self, a)
                # hardly anybody can take a train at random, so half of the tickets are drawn from those that work out
                able = [t for t in rest if d and qual_for(t) in (None, *d.qualifications) and self.missing(d.emp_id, t) == 0
                        and self.is_free(d.emp_id, t)]
                b = r.choice(able if able and r.random() < 0.7 else rest)
                out.append(Pick(f"{sid(a.train_number)}+{sid(b.train_number)}", (a, b)))
            return out
        if kind == "new_conductors":
            n = Counter(a.trip_id for a in db.assignments if a.role == CONDUCTOR_ROLE)
            one, two = [t for t in ahead if n[t.trip_id] == 1], [t for t in ahead if n[t.trip_id] == 2]
            return self._picks(r, lambda: [r.choice(one), r.choice(two)])
        if kind == "new_orders":
            n = Counter(o.vehicle_id for o in db.maintenance_orders.values() if o.status in ("planned", "overdue"))
            some, few = [t for t in self.pool("trips_driver") if n[t.vehicle_id] >= 2], self.pool("trips_driver")

            def draw():
                top = r.choice(some)
                return [top, *r.sample([t for t in few if n[t.vehicle_id] < n[top.vehicle_id]], 2)]
            return self._picks(r, draw)
        if kind == "new_technician":
            depots = sorted({v.home_depot for v in db.vehicles.values()})
            return [Slot(f"{sid(d)}+{t.replace(':', '')}", d, t) for d in depots
                    for t in ("13:30", "15:00", "16:30", "18:30", "20:00", "21:30", "22:30", "23:30")]      # all still to come today
        if kind == "new_free_day":
            plan = {(d.emp_id, d.date): (d.day_off, len(d.trip_ids)) for d in db.duty_days}
            out = []
            for date in DAYS:
                state = {i: plan.get((i, date)) for i in self.by_role[DRIVER_ROLE]}
                free = [i for i, s in state.items() if s == (False, 0)]
                off = [i for i, s in state.items() if s and s[0]]
                busy = [i for i, s in state.items() if s and not s[0] and 1 <= s[1] <= 2]
                for _ in range(N // len(DAYS)):
                    people = [r.choice(free), r.choice(busy), r.choice(off + busy)]
                    if len(set(people)) == 3:
                        r.shuffle(people)
                        out.append(Day("+".join([date, *people]), date, tuple(db.employees[i] for i in people)))
            return list({x.key: x for x in out}.values())
        if kind == "new_station_late":
            by: dict[str, list] = {}
            for t in self.pool("trips"):
                by.setdefault(t.origin_station, []).append(t)
            out = []
            for st, ts in sorted(by.items()):
                for _ in range(8 if len(ts) >= 3 else 0):
                    pick = r.sample(ts, 2)
                    out.append(Origin("+".join(sid(t.train_number) for t in pick), self.tools._station_name(st), tuple(pick)))
            return list({x.key: x for x in out}.values())
        raise ValueError(kind)

    def passes_earlier(self, station: str, dest: str, after: str, before: str, feeder: str) -> bool:
        """Does a train that starts or ends elsewhere run from `station` to `dest` and leave between the two times?"""
        if not hasattr(self, "_runs_of"):
            self._runs_of: dict[str, list] = {}
            for s in sorted(self.master.schedule, key=lambda s: s.seq):
                self._runs_of.setdefault(s.trip_id, []).append((self.tools._station_name(s.station_id), s.dep))
        for i, run in self._runs_of.items():
            t, names = self.master.trips[i], [n for n, _ in run]
            if station in names[:-1] and dest in names[names.index(station) + 1:] and t.train_number != feeder \
                    and (names[0], names[-1]) != (station, dest) and after < run[names.index(station)][1] <= before:
                return True
        return False

    @staticmethod
    def _picks(r, draw) -> list[Pick]:
        """Tickets that name two or three trains with different vehicles, in random order."""
        out = {}
        for _ in range(N):
            ts = draw()
            r.shuffle(ts)
            if len({t.vehicle_id for t in ts}) == len(ts):
                key = "+".join(sid(t.train_number) for t in ts)
                out[key] = Pick(key, tuple(ts))
        return list(out.values())


# --- crew -------------------------------------------------------------------------------------------
def t_new_sick_person(g: Gen, item, r, inject, twin=False):
    """GOAL. Known is a person, not a train: which train do they leave behind, and who takes it over?"""
    w, e, trip, rare = r.random(), item.emp, item.trip, r.random() < 0.75
    if e.role == DRIVER_ROLE and driver_of(g, trip) is None:
        return None
    base = base_for(g, trip, r, e.role, without={e.emp_id}, default=e.home_base)
    c = Case(g)
    left = [t for t in c.do("get_employee_assignments", employee_id=e.emp_id)["schedule"][0]["trains"] if t["departure"] >= NOW]
    if len(left) != 1 or left[0]["train_number"] != trip.train_number:
        return None
    got = staff(c, trip, e.role, base, without={e.emp_id}, dep=left[0]["departure"], arr=left[0]["arrival"])
    # late in the day few people are left; "needs approval" must not become the usual answer
    if got is None or (rare and not g.trial and got[1]["crew_case"] == "approval"):
        return None
    who, z = f"{e.name} ({e.emp_id})", trip.train_number
    return c.build(say(w, [
        f"{who} has gone home sick. Please find somebody else for the train they would still have worked on today, and tell me "
        f"which train that is.",
        f"{who} fell ill and cannot work any more today. Somebody else has to do their next train. Please take care of it "
        f"and tell me the train.",
    ]) + f" The home base for this request is {base}.", "NEW, GOAL: replace a person whose train is not named", [z] + got[0],
        conditions=1, constraints=4, decides=CREW_DECIDES, facts={"train": z, "role": e.role, "sick": e.emp_id, "base": base, **got[1]})


def t_new_driver_of_other_train(g: Gen, item, r, inject, twin=False):
    """The person asked for is only known as the driver of another train, and that train only by its route."""
    a, b = item.trips
    za, zb, drv = a.train_number, b.train_number, driver_of(g, a)
    if drv is None or drv.emp_id in {x.emp_id for x in g.master.assignments if x.trip_id == b.trip_id}:
        return None
    # the verdict has to follow from one rule: a shift that misses at most an hour depends on who insists on whom, and a shift
    # that does not fit needs approval only if nothing else speaks against the person
    q, gap, free = qual_for(b), g.missing(drv.emp_id, b), g.is_free(drv.emp_id, b)
    able = q is None or q in drv.qualifications
    if able and (gap is None or gap > 0) and (not free or (gap or 99) <= MAX_MISSING):
        return None
    if not (able and gap == 0 and free) and r.random() < 0.5:      # still too many that do not work out
        return None
    c = Case(g)
    o, d = c.tk._station_name(a.origin_station), c.tk._station_name(a.dest_station)
    if za not in [h["train_number"] for h in c.do("search_trains", origin=o, destination=d, product=a.product)["hits"]]:
        return None
    ids = _drivers(c.do("get_train_crew", train_number=za))
    if len(ids) != 1:
        return None
    tt = c.do("get_timetable", train_number=zb)
    why = check_person(c, ids[0], b, DRIVER_ROLE, tt["departure"], tt["arrival"])
    if why is None:
        c.assign(zb, ids[0], DRIVER_ROLE)
    else:
        c.rules_out(why[0], *plan_assign(zb, ids[0], DRIVER_ROLE))
    return c.build(
        f"{zb} needs a second train driver. It should be the person who drives the {a.product} from {o} to {d} at "
        f"{a.dep_time} today, as far as the rules allow it; if they do not, leave the crew "
        f"as it is. Tell me the employee id of this person, the scheduled departure of {zb} and what came of it.", "NEW: a person known only through another train",
        [ids[0], tt["departure"]] + ([why[1]] if why else []), conditions=1, constraints=4,
        # a missing qualification settles it without the run, but the departure is asked for anyway
        decides=CREW_DECIDES, facts={"train": zb, "person": ids[0], "crew_case": why[1] if why else "fit"})


def t_new_smaller_crew(g: Gen, item, r, inject, twin=False):
    """Compare two crews; the smaller one gets another conductor, who has to know how late the train is."""
    zs = [t.train_number for t in item.trips]
    n = {t.train_number: sum(x.trip_id == t.trip_id and x.role == CONDUCTOR_ROLE for x in g.master.assignments) for t in item.trips}
    low = min(item.trips, key=lambda t: n[t.train_number])
    base = base_for(g, low, r, CONDUCTOR_ROLE)
    c = Case(g, [delay(low.train_number, r)])
    crews = [c.do("get_train_crew", train_number=z) for z in zs]
    count = [sum(p["role"] == CONDUCTOR_ROLE for p in x["crew"]) for x in crews]
    if count.count(min(count)) != 1:
        return None
    k = count.index(min(count))
    trip = item.trips[k]
    got = staff(c, trip, CONDUCTOR_ROLE, base, crew=crew_ids(crews[k]))
    if got is None:
        return None
    late = c.do("get_delay", train_number=zs[k])
    if len(c.calls) > 9 and not g.trial:
        return None
    return c.build(
        f"Either {zs[0]} or {zs[1]} gets one more conductor: the train that has fewer of them on its crew. The person has to come "
        f"from home base {base}. Please make the assignment and tell me the train, the employee id and the current delay of this "
        f"train with its cause, so that I can inform the conductor.",
        "NEW: compare two crews, then assign", [zs[k]] + got[0] + delay_comm(late), conditions=1, constraints=4,
        decides=CREW_DECIDES, facts={"train": zs[k], "base": base, **got[1]})


# --- vehicles ---------------------------------------------------------------------------------------
def t_new_most_open_orders(g: Gen, item, r, inject, twin=False):
    """Compare the open work on three vehicles; the worst one gets another order, and its driver is wanted."""
    zs, due = [t.train_number for t in item.trips], due_date(r)
    mtype = r.choice(["inspection", "wheelset replacement", "software update"])
    c = Case(g)
    ms = [c.do("get_maintenance_status", identifier=z) for z in zs]
    count = [sum(map(is_open, m["maintenance_orders"])) for m in ms]
    if count.count(max(count)) != 1:
        return None
    k = count.index(max(count))
    if any(o["type"] == mtype for o in ms[k]["maintenance_orders"]):
        return None
    c.schedule(ms[k]["vehicle_id"], mtype, due)
    drv = _drivers(c.do("get_train_crew", train_number=zs[k]))
    if len(drv) != 1:
        return None
    return c.build(
        f"One of the vehicles of {zs[0]}, {zs[1]} and {zs[2]} can go to the workshop. It should be the one with the most open "
        f"maintenance orders. Schedule a maintenance of type '{mtype}' for it, due on {due}, and tell me the train, the vehicle "
        f"id and the employee id of the train's driver.", "NEW: compare three vehicles, then schedule",
        [zs[k], ms[k]["vehicle_id"], drv[0]], conditions=1, constraints=1, decides=("status",),
        facts={"train": zs[k], "open": max(count)})


def t_new_order_and_technician(g: Gen, item, r, inject, twin=False):
    """Work on an order starts only if enough technicians are on duty: maintenance and staff in one ticket."""
    status, need, rare = r.choice(["planned", "overdue"]), r.choice([2, 3, 4]), r.random() < 0.4
    c = Case(g)
    orders = c.do("list_maintenance_orders", status=status, depot=item.depot, severity="high")
    top = most_urgent(orders["hits"])
    if top is None or orders["total_hits"] > MAX_HITS:
        return None
    res = c.do("search_employees", role=TECHNICIAN, home_base=item.depot, available_at=item.at)
    ids, enough = [h["employee_id"] for h in res["hits"]], res["total_hits"] >= need
    if not g.trial and (not 1 <= len(ids) <= 5 or (not enough and rare)):
        return None
    if enough:
        c.carry_out(top, status="in_progress")
    else:
        c.rules_out("too few technicians are on duty at that time",
                    oc("set_maintenance_status", order_id=top["order_id"], status="in_progress"),
                    oc("get_maintenance_status", identifier=top["vehicle_id"]))
    return c.build(
        f"Which order of severity high with status '{status}' is the most urgent one at depot {item.depot}? The work takes {need} "
        f"technicians. If at least {need} technicians from home base {item.depot} are on duty at {item.at} today, set this order to "
        f"'in_progress'; if not, change nothing and write 'too few technicians'. Tell me the order id, the vehicle id and the "
        f"employee ids of all technicians from there who are on duty at that time.",
        "NEW: start an order only if enough technicians are on duty",
        [top["order_id"], top["vehicle_id"]] + ids + ([] if enough else ["too few technicians"]), conditions=1, constraints=5,
        decides=("severity", "due_at", "status", "role"),
        facts={"technicians": ids, "need": need, "at": item.at, "depot": item.depot, "order_id": top["order_id"]})


def t_new_missed_connection_repair(g: Gen, pair, r, inject, twin=False):
    """A missed connection leads to its cause, and the cause to the vehicle."""
    f, n, due = pair.feeder.train_number, pair.conn.train_number, due_date(r)
    u = r.random()      # drawn: 12 % reached, 20 % missed for another reason, the rest because of a technical fault
    minutes = pair.buffer - 5 + (r.choice([3, 6, 10, 20]) if u >= 0.12 else -r.choice([1, 2, 3]))
    cause = TECH if u >= 0.32 or (u < 0.12 and r.random() < 0.5) else r.choice(OTHER_CAUSES)
    c = Case(g, [delay(f, r, (minutes,), cause)])
    st = c.tk._station_name(pair.station_id)
    rows = c.do("check_connection", feeder_train_number=f, connecting_train_number=n, transfer_station=st).get("transfers") or []
    # a train that is late itself often waits long enough; "reached" ends the ticket after one call, so it stays rare
    if len(rows) != 1 or (rows[0]["connection_reachable"] and u >= 0.12 and not g.trial):
        return None
    look, start = oc("get_maintenance_status", identifier=f), list(PLAN_START)
    if rows[0]["connection_reachable"]:
        c.rules_out("the connection is reached", oc("get_delay", train_number=f), look, *start)
        comm, case = ["reached", f"{rows[0]['buffer_minutes']} min"], "reached"
    else:
        dl = c.do("get_delay", train_number=f)
        comm, case = ["missed", dl["cause"]], "other cause"
        if dl["cause"] == TECH:
            m = c.do("get_maintenance_status", identifier=f)
            ok, ids = _repair_detailed(c, m, due)
            if not ok or unclear_repair(m):
                return None
            comm, case = comm + ids, "repair"
        else:
            c.rules_out("the delay has another cause", look, *start)
    return c.build(
        f"Do passengers on {f} still catch {n} in {st}? If they do, write 'reached' and give me the minutes left for the change. "
        f"If they do not, write 'missed' and give me the cause of the delay of {f}. Only if it is missed because of a technical "
        f"fault on {f}, its vehicle needs a repair as well: have the open repair order carried out if there is one, otherwise schedule "
        f"a repair due on {due}, and tell me the order id or the vehicle id.",
        "NEW: a missed connection leads to a repair", comm, conditions=3,
        decides=("connection_reachable", "buffer_minutes", "cause", "status", "type"), facts={"case": case})


def t_new_station_faults(g: Gen, item, r, inject, twin=False):
    """Find the late trains of a station, then deal with those that have a technical fault."""
    due, st = due_date(r), item.station
    a, b = item.trips
    c = Case(g, [delay(a.train_number, r, (35, 50, 70), TECH), delay(b.train_number, r, (35, 50, 70), r.choice(OTHER_CAUSES))])
    res = c.do("search_trains", origin=st, min_delay_minutes=30)
    if not 2 <= res["total_hits"] <= 3 or any(h["origin"] != st for h in res["hits"]):
        return None
    ds = [c.do("get_delay", train_number=h["train_number"]) for h in res["hits"]]
    faulty = [d["train_number"] for d in ds if d["cause"] == TECH]
    if not c.g.trial and faulty != [a.train_number]:
        return None
    comm = []
    for z in faulty:
        m = c.do("get_maintenance_status", identifier=z)
        ok, ids = _repair_detailed(c, m, due)
        if not ok or unclear_repair(m):
            return None
        comm += [z] + ids
    others = [d["train_number"] for d in ds if d["train_number"] not in faulty]
    return c.build(
        f"Some trains that start in {st} are at least 30 minutes late. If a technical fault on the train is the cause, its vehicle "
        f"needs a repair: have the open repair order carried out if there is one, otherwise schedule a repair due on {due}. Tell "
        f"me which train was affected, the id of the order carried out or of the vehicle, and which trains are late for another "
        f"reason.", "NEW: find late trains, repair where a fault is the cause", comm + others, conditions=2,
        decides=("cause", "status", "type"), facts={"train": a.train_number})


def t_new_fault_and_onward(g: Gen, tr, r, inject, twin=False):
    """GOAL. One technical fault, two consequences: the vehicle and the passengers."""
    w, due, rare = r.random(), _due(r), r.random() < 0.5
    f, st, dest = tr.feeder.train_number, tr.station, tr.destination
    c = Case(g, [delay(f, r, (20, 35, 50, 70), TECH)])
    m = c.do("get_maintenance_status", identifier=f)
    if unclear_repair(m):
        return None
    comm = _repair(c, due, m,
                   after=(oc("get_timetable", train_number=f), oc("search_trains", origin=st, destination=dest)))
    if comm is None or (rare and _case_of(c) == "schedule"):
        return None
    arr = next(s["arr"] for s in c.do("get_timetable", train_number=f)["stops"] if s["station"] == st)
    res = c.do("search_trains", origin=st, destination=dest)
    if res["total_hits"] > MAX_HITS:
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
    # a train that only passes through both stations cannot be found with search_trains; the answer must hold for the real timetable too
    if got is None or len(c.calls) > 9 or g.passes_earlier(st, dest, arr, got["departure"], f):
        return None
    return c.build(say(w, [
        f"{f} has a technical fault. Please take care of the vehicle, and tell me how the passengers who change in {st} get on to "
        f"{dest}.",
        f"Technical fault on {f}. Two things, please: see to it that the vehicle gets fixed, and find out which train the "
        f"passengers can take from {st} to {dest}.",
    ]), "NEW, GOAL: technical fault and onward travel", comm + [got["train_number"], got["departure"]], conditions=3, constraints=2,
        optional=("get_timetable",), decides=("connection_reachable", "buffer_minutes", "arr", "departure", "status", "type"),
        facts={"case": _case_of(c), "onward": got["train_number"]})


# --- information ------------------------------------------------------------------------------------
def t_new_free_on_day(g: Gen, item, r, inject, twin=False):
    """Three people on one of the next days, then the record of the one who is free."""
    c = Case(g)
    comm, free = [], []
    for e in item.people:
        day = next(d for d in c.do("get_employee_assignments", employee_id=e.emp_id)["schedule"] if d["date"] == item.date)
        if day["status"] == "no assignment":
            free.append(e.emp_id)
        else:
            comm += [t["train_number"] for t in day["trains"]] or ["day off"]
    if len(free) != 1:
        return None
    p = c.do("get_employee_details", employee_id=free[0])
    who = [f"{e.name} ({e.emp_id})" for e in item.people]
    return c.build(
        f"On {item.date} I need somebody for a training course. {who[0]}, {who[1]} and {who[2]} have volunteered. Who of them has "
        f"neither a train nor a day off on that day? Tell me the employee id and home base of this person, and for the other two which "
        f"trains they work on that day or that it is their day off.", "NEW: who is free on another day",
        [free[0], p["home_base"]] + comm, conditions=1, constraints=2, decides=("status", "date"), facts={"free": free[0], "date": item.date})


def t_new_status_of_late_train(g: Gen, trip, r, inject, twin=False):
    """GOAL. Which train the standard report is about has to be found out first."""
    w, z = r.random(), trip.train_number
    c = Case(g, [delay(z, r, (35, 50, 65, 80))])
    st = c.tk._station_name(trip.dest_station)
    res = c.do("search_trains", destination=st, min_delay_minutes=30)
    if not res["hits"] or (not g.trial and [h["train_number"] for h in res["hits"]] != [z]):
        return None
    z = res["hits"][0]["train_number"]
    dl, pos = c.do("get_delay", train_number=z), c.do("get_train_position", train_number=z)
    crew, m = c.do("get_train_crew", train_number=z), c.do("get_maintenance_status", identifier=z)
    opened, drv = [o["order_id"] for o in m["maintenance_orders"] if is_open(o)], _drivers(crew)
    if not opened or len(drv) != 1 or not pos.get("next_stop"):
        return None
    return c.build(say(w, [
        f"One of the trains that end in {st} is more than 30 minutes late. Please give me a status report of it.",
        f"A train to {st} is running more than half an hour late. I need the status report of that train.",
    ]), "NEW, GOAL: status report of a train known by its delay", [z, pos["next_stop"]] + drv + opened + delay_comm(dl),
        conditions=1, constraints=2, decides=("train_number",), facts={"train": z})

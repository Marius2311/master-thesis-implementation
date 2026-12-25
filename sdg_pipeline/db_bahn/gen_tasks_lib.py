"""
sdg_pipeline/db_bahn/gen_tasks_lib.py
=====================================
Shared infrastructure of the task generator: vocabulary, the entity pools of the templates (Gen) and the
task/answer-key building blocks. All orders and draws are seeded (CLAUDE.md hard rule 3).
"""

import random
import re
from collections import Counter, namedtuple
from functools import cached_property
from pathlib import Path
from typing import Optional

from sdg_pipeline.db_bahn.seed_worldstate import SHIFT_HOURS, SIM_NOW, overlaps, rng
from sdg_pipeline.db_bahn.tau2_domain.data_model import BahnDB
from sdg_pipeline.db_bahn.tau2_domain.tools import (
    DRIVER_ROLE, MAX_HITS, QUALIFIED_PRODUCTS, TERMINAL_STATUS, BahnTools)

# DELIBERATE SUBSETS of seed_worldstate.py's world vocab (NOT the same lists): these drive what
# tasks INJECT/TARGET, the seed lists drive what exists in the frozen world. seed's extra entries
# ("cleaning" maintenance, passenger-flow delay causes) exist in db.json but are never task goals.
# Changing any entry or its ORDER changes the generated task pool (seeded RNG draws by index).
DELAY_CAUSES = ["signal failure", "construction work", "technical fault on the train", "medical emergency"]
MAINT_TYPES = ["inspection", "repair", "wheelset replacement", "software update"]
QUALS = ["ICE", "IC", "EC", "night", "dangerous goods"]
CONDUCTOR_ROLE = "conductor"
NOW = SIM_NOW[:5]
MAX_MISSING = 60        # minutes a shift may end before the arrival if nobody else is left (policy rule 3)
OPEN_STATUSES = ("planned", "overdue")  # orders that may still be started

EmpCombo = namedtuple("EmpCombo", "key role qualification home_base available_at emp_ids")
OrderCombo = namedtuple("OrderCombo", "key status depot due_before severity order_ids")  # severity: None = no filter
# pool items (all carry .key for the (template, entity) dedup in gen_tasks.py)
TripBatch = namedtuple("TripBatch", "key trips")                          # 3 trips per ticket
StationGroup = namedtuple("StationGroup", "key direction station train_numbers")  # 3-10 search_trains hits
ConnectionPair = namedtuple("ConnectionPair", "key feeder conn station_id arr dep buffer")
VehPair = namedtuple("VehPair", "key vehicle_id trip_a trip_b")           # shared vehicle
NameGroup = namedtuple("NameGroup", "key name emp_ids target_emp_id target_base")  # ambiguous name
MixPair = namedtuple("MixPair", "key same trip_a trip_b vid_a vid_b")     # same/different vehicle
TripPair = namedtuple("TripPair", "key trip_a trip_b")
DepotPair = namedtuple("DepotPair", "key a b")
Rescue = namedtuple("Rescue", "key feeder station destination")           # feeder -> trains starting at station

_DIRECTIONS = (("from", "origin", "origin_station"), ("to", "destination", "dest_station"))
# order-filter cutoffs covering the real due_at range (sim -48h..+120h = 2026-06-27..07-04)
_CUTOFFS = ["2026-06-27 12:00", "2026-06-28", "2026-06-28 12:00", "2026-06-29",
            "2026-06-29 12:00", "2026-06-30", "2026-06-30 12:00", "2026-07-01",
            "2026-07-01 12:00", "2026-07-02", "2026-07-03", "2026-07-04"]


def sid(s: str) -> str:
    """Content-derived id fragment: umlaut-transliterated, [A-Za-z0-9_.-] only."""
    for a, b in (("ä", "ae"), ("ö", "oe"), ("ü", "ue"), ("Ä", "Ae"), ("Ö", "Oe"), ("Ü", "Ue"), ("ß", "ss")):
        s = s.replace(a, b)
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", str(s)).strip("-")


def qual_for(trip) -> Optional[str]:
    """Product qualification required for a train-driver assignment on this trip (None if ungated)."""
    return trip.product if trip.product in QUALIFIED_PRODUCTS else None


def _order_key(prefix: str, status: str, depot: str, cutoff: str, sev: Optional[str]) -> str:
    return f"{prefix}{status}|{depot}|{cutoff}|{sev or 'all'}"


# ---------------------------------------------------------------------------------------
# small helpers around the domain
# ---------------------------------------------------------------------------------------
class Gen:
    def __init__(self, db_path: Path, seed: int):
        self.master = BahnDB.load(str(db_path))
        self.seed = seed
        self.tools = BahnTools(self.master)  # read-only eligibility queries on the master copy
        self._pool_cache: dict[str, list] = {}
        self.trial: Optional[dict] = None   # a deviation the next Case runs into (gen_tasks.act_naively)
        self.rule: Optional[str] = None     # "lowest" | "highest": the ticket names one of several suitable people
        # runs longer than a shift: nobody can cover them, so crew tasks avoid these trains
        self.off_shift = frozenset(off_shift_trains(self.master))

    def fresh(self) -> BahnTools:
        """Independent DB copy + toolkit (for fact computation / reference replay)."""
        return BahnTools(self.master.replay_copy())  # copies what tools mutate (data_model.replay_copy)

    # eligibility pools (deterministic order)
    def pool(self, kind: str) -> list:
        if kind not in self._pool_cache:
            self._pool_cache[kind] = self._build_pool(kind)
        return self._pool_cache[kind]

    def _build_pool(self, kind: str) -> list:
        db = self.master
        if kind == "trips":
            return sorted(db.trips.values(), key=lambda t: t.trip_id)
        if kind == "trips_pos":
            pos = {p.trip_id for p in db.positions}
            return [t for t in self.pool("trips") if t.trip_id in pos]
        if kind == "trips_orders":
            veh = {o.vehicle_id for o in db.maintenance_orders.values()}
            return [t for t in self.pool("trips") if t.vehicle_id in veh]
        if kind == "trips_driver":
            drv = {a.trip_id for a in db.assignments if a.role == DRIVER_ROLE}
            return [t for t in self.pool("trips") if t.trip_id in drv]
        if kind == "trips_driver_ungated_product":
            # dangerous-goods template: products without a product-qualification gate (search can only
            # filter ONE qualification, so the assignment must not additionally require ICE/IC/EC)
            return [t for t in self.pool("trips_driver") if t.product not in QUALIFIED_PRODUCTS]
        if kind == "trips_route_page":
            # trips findable via search_trains(origin, destination, product) within one result page,
            # and uniquely pinned by the ticket's departure (unique dep_time within the route group)
            groups: dict[tuple, list] = {}
            for t in self.pool("trips"):
                groups.setdefault((t.origin_station, t.dest_station, t.product), []).append(t)
            out = []
            for ts in groups.values():
                if len(ts) > 10:
                    continue
                deps = Counter(t.dep_time for t in ts)
                out.extend(t for t in ts if deps[t.dep_time] == 1)
            return sorted(out, key=lambda t: t.trip_id)
        if kind == "trips_pos_route":
            pos = {p.trip_id for p in db.positions}
            return [t for t in self.pool("trips_route_page") if t.trip_id in pos]
        if kind == "trips_full_status":
            pos = {p.trip_id for p in db.positions}
            open_veh = {o.vehicle_id for o in db.maintenance_orders.values() if o.status != TERMINAL_STATUS}
            drv = {a.trip_id for a in db.assignments if a.role == DRIVER_ROLE}
            return [t for t in self.pool("trips")
                    if t.trip_id in pos and t.vehicle_id in open_veh and t.trip_id in drv]
        # ------------------------------ wave-3 pools ---------------------------------------
        if kind == "trips_batch3":
            # deterministic disjoint 3-trip groups for batch/aggregation tickets
            trips = list(self.pool("trips"))
            order = rng(self.seed, "pool_batch3").sample(range(len(trips)), len(trips))
            return [TripBatch("+".join(sid(trips[j].train_number) for j in order[i:i + 3]),
                              tuple(trips[j] for j in order[i:i + 3]))
                    for i in range(0, len(order) - 2, 3)]
        if kind == "station_iter_groups":
            # stations whose full-name origin/destination filter yields 3-10 search_trains hits.
            # Hit counting mirrors the tool exactly (substring on the STATION NAME); both
            # directions are separate pool items.
            name_of = {sid_: s.name for sid_, s in self.master.stations.items()}
            out = []
            for st_id in sorted(self.master.stations):
                lo = name_of[st_id].lower()
                for word, direction, attr in _DIRECTIONS:
                    hits = [t for t in self.pool("trips")
                            if lo in name_of.get(getattr(t, attr), getattr(t, attr)).lower()]
                    if 3 <= len(hits) <= 10:
                        hits.sort(key=lambda t: (t.dep_time, t.train_number))  # tool result order
                        out.append(StationGroup(f"{word}-{sid(name_of[st_id])}", direction,
                                                name_of[st_id],
                                                tuple(t.train_number for t in hits)))
            return out
        if kind == "order_combos_batch":
            return self._order_combos_batch()
        if kind == "emp_refine_combos":
            # base combos whose BROAD (role, qualification) search overflows the result page
            # (>MAX_HITS incl. note line) while the refined 4-filter combo lands at 1-3 hits
            broad = Counter()
            for e in self.master.employees.values():
                for q in e.qualifications:
                    broad[(e.role, q)] += 1
            return [c for c in self._emp_combos() if broad[(c.role, c.qualification)] > MAX_HITS]
        if kind == "order_refine_combos":
            # combos whose BROAD (status) search overflows the page; refined combo 1-3 hits
            status_count = Counter(o.status for o in self.master.maintenance_orders.values())
            return [c for c in self._order_combos() if status_count[c.status] > MAX_HITS]
        if kind == "connection_pairs":
            return self._connection_pairs()
        if kind == "trips_same_vehicle":
            # vehicles serving >=2 trips — the two smallest train numbers per vehicle
            by_veh: dict[str, list] = {}
            for t in self.pool("trips"):
                by_veh.setdefault(t.vehicle_id, []).append(t)
            out = []
            for vid in sorted(by_veh):
                ts = sorted(by_veh[vid], key=lambda t: t.train_number)
                if len(ts) >= 2:
                    out.append(VehPair(vid, vid, ts[0], ts[1]))
            return out
        if kind == "trips_veh_completed":
            # vehicles with >=1 terminal (completed) order -> policy-refusal target
            ok = {v for v, os_ in self._veh_orders().items()
                  if any(o.status == TERMINAL_STATUS for o in os_)}
            return self._rep_trip_per_vehicle(ok)
        if kind == "employees_common_name":
            # unique names are near-nonexistent (624 name combos for 3,800 staff), so the
            # name-search template is ALWAYS the ambiguous variant (search -> refine by base)
            return self._name_groups()
        # ----------------------------- wave-3.5 pools --------------------------------------
        if kind == "trips_pos_driver":
            # trips with a live position AND an assigned train driver (4-facet status report)
            pos = {p.trip_id for p in self.master.positions}
            drv = {a.trip_id for a in self.master.assignments if a.role == DRIVER_ROLE}
            return [t for t in self.pool("trips") if t.trip_id in pos and t.trip_id in drv]
        if kind == "order_batch_conflict":
            # (status, depot, due_before[, sev]) combos with EXACTLY 2 open hits, in a depot
            # that also has >=1 terminal (completed) order -> 2 succeed, 1 gets rejected
            closed_depots = {o.depot for o in self.master.maintenance_orders.values()
                             if o.status == TERMINAL_STATUS}
            return [c for c in self._order_combos_batch()
                    if len(c.order_ids) == 2 and c.depot in closed_depots]
        if kind == "veh_pairs_mixed":
            # same-vehicle pairs + equally many different-vehicle pairs, so the
            # verdict is genuinely open and both branches of the conditional write occur
            same = [MixPair(f"same-{p.key}", True, p.trip_a, p.trip_b,
                            p.vehicle_id, p.vehicle_id)
                    for p in self.pool("trips_same_vehicle")]
            rep: dict[str, object] = {}
            for t in self.pool("trips"):
                cur = rep.get(t.vehicle_id)
                if cur is None or t.train_number < cur.train_number:
                    rep[t.vehicle_id] = t
            vids = sorted(rep)
            diff = [MixPair(f"diff-{vids[i]}-{vids[i + 1]}", False,
                            rep[vids[i]], rep[vids[i + 1]], vids[i], vids[i + 1])
                    for i in range(0, len(vids) - 1, 2)]
            return same + diff[:len(same)]
        # ------------------------------ WP2 pools (long templates) -------------------------
        if kind == "consecutive_trips":
            # two trains that one person can really work on: the second departs after the first has arrived and within
            # the length of a shift after the first departure; neither of them has left yet
            trips, r = self.pool("trips_driver"), rng(self.seed, "pool_consecutive_trips")
            pairs = {}
            trips = [t for t in trips if not departed(t.dep_time)]
            for t in r.sample(trips, len(trips)):
                last = f"{int(t.dep_time[:2]) + SHIFT_HOURS:02d}{t.dep_time[2:]}"
                later = [u for u in trips if t.arr_time < u.dep_time and u.arr_time <= last]
                if later:
                    u = r.choice(later)
                    pairs[t.train_number] = TripPair(f"{sid(t.train_number)}+{sid(u.train_number)}", t, u)
            return list(pairs.values())
        if kind == "lookalike_pairs":
            # same product, two neighbouring digits swapped, different final stops
            by = {t.train_number: t for t in self.pool("trips")}
            out = {}
            for z, t in sorted(by.items()):
                p, k = z.split()
                for a in range(len(k) - 1):
                    w = f"{p} {k[:a]}{k[a + 1]}{k[a]}{k[a + 2:]}"
                    if w > z and w in by and self.tools._station_name(by[w].dest_station) != \
                            self.tools._station_name(t.dest_station):
                        out[f"{sid(z)}+{sid(w)}"] = TripPair(f"{sid(z)}+{sid(w)}", t, by[w])
            return [out[k] for k in sorted(out)]
        if kind == "depot_pairs":
            depots = sorted({v.home_depot for v in self.master.vehicles.values()})
            return [DepotPair(f"{sid(a)}+{sid(b)}", a, b) for i, a in enumerate(depots) for b in depots[i + 1:]]
        if kind == "rescue_triples":
            return self._rescue_triples()
        raise ValueError(kind)

    def _rescue_triples(self) -> list:
        """(feeder that has not arrived yet, transfer station, destination) with at least two trains that start at the station towards
        the destination after the feeder's planned arrival, the first within an hour."""
        starts: dict[tuple, list] = {}
        for t in self.pool("trips"):
            starts.setdefault((t.origin_station, t.dest_station), []).append(t.dep_time)
        by_origin: dict[str, list] = {}
        for (o, d), deps in sorted(starts.items()):
            by_origin.setdefault(o, []).append((d, sorted(deps)))
        stops: dict[str, list] = {}
        for s in self.master.schedule:
            stops.setdefault(s.trip_id, []).append(s)
        out = []
        for f in self.pool("trips"):
            ss = sorted(stops[f.trip_id], key=lambda s: s.seq)
            route = {s.station_id for s in ss}
            for s in ss[1:]:
                for d, deps in by_origin.get(s.station_id, []):
                    later = [x for x in deps if x > s.arr]
                    if departed(s.arr):     # the passengers are still on their way
                        continue
                    if d in route or len(later) < 2 or self.tools._hhmm_diff(later[0], s.arr) > 60:
                        continue
                    st, de = self.tools._station_name(s.station_id), self.tools._station_name(d)
                    out.append(Rescue(f"{sid(f.train_number)}+{sid(st)}+{sid(de)}", f, st, de))
        return out

    def _veh_orders(self) -> dict[str, list]:
        m: dict[str, list] = {}
        for o in self.master.maintenance_orders.values():
            m.setdefault(o.vehicle_id, []).append(o)
        return m

    def _rep_trip_per_vehicle(self, vehicles: set) -> list:
        """One representative trip per qualifying vehicle (smallest train number): the (template,
        train number) dedup then automatically prevents near-duplicate answers for shared vehicles."""
        by_veh: dict[str, object] = {}
        for t in self.pool("trips"):
            if t.vehicle_id in vehicles:
                cur = by_veh.get(t.vehicle_id)
                if cur is None or t.train_number < cur.train_number:
                    by_veh[t.vehicle_id] = t
        return [by_veh[v] for v in sorted(by_veh)]

    def _shift_of(self) -> dict:
        shift_of = {}
        for s in self.master.shifts:
            shift_of.setdefault(s.emp_id, s)
        return shift_of

    def _emp_combos(self) -> list:
        """Filter combos (role, qualification, home_base, available_at) with 1-3 matches —
        the tool decides availability, communicate checks exact emp_ids."""
        shift_of = self._shift_of()
        emp_by: dict[tuple, list] = {}
        for eid in sorted(self.master.employees):
            e = self.master.employees[eid]
            emp_by.setdefault((e.role, e.home_base), []).append(e)
        # 12 times at the edges of the day, when few people are on duty
        times = ["00:30", "01:15", "01:45", "02:15", "02:45", "03:15",
                 "04:30", "05:45", "20:45", "21:30", "22:15", "23:00"]
        combos = []
        for (role, base), emps in sorted(emp_by.items()):
            for q in QUALS:
                having_q = [e for e in emps if q in e.qualifications]
                if not having_q:
                    continue
                for um in times:
                    hits = tuple(e.emp_id for e in having_q
                                 if (sh := shift_of.get(e.emp_id)) and sh.start <= um <= sh.end)
                    if 1 <= len(hits) <= 3:
                        combos.append(EmpCombo(f"{role}|{q}|{base}|{um}",
                                               role, q, base, um, hits))
        return combos

    def _order_combos(self) -> list:
        """Filter combos (status, depot, due_before[, severity]) with 1-3 matching orders:
        12 half-daily cutoffs plus severity as optional 4th dimension."""
        depots = sorted({o.depot for o in self.master.maintenance_orders.values()})
        combos = []
        for status in ("planned", "in_progress", "overdue"):
            for depot in depots:
                for cutoff in _CUTOFFS:
                    for sev in (None, "low", "medium", "high"):
                        hits = tuple(sorted(o.order_id for o in self.master.maintenance_orders.values()
                                            if o.status == status and o.depot == depot
                                            and o.due_at < cutoff
                                            and (sev is None or o.severity == sev)))
                        if 1 <= len(hits) <= 3:
                            combos.append(OrderCombo(_order_key("", status, depot, cutoff, sev),
                                                     status, depot, cutoff, sev, hits))
        return combos

    def _order_combos_batch(self) -> list:
        """(status, depot, due_before) combos with 2-3 OPEN orders (planned/overdue) — batch-write
        targets. Only set_maintenance_status batches safely: it is commutative and mints no ids
        (schedule_maintenance/assign_crew derive new ids from table length -> order-dependent hashes)."""
        depots = sorted({o.depot for o in self.master.maintenance_orders.values()})
        combos = []
        for status in OPEN_STATUSES:
            for depot in depots:
                for cutoff in _CUTOFFS:
                    for sev in (None, "low", "medium", "high"):
                        hits = tuple(sorted(o.order_id for o in self.master.maintenance_orders.values()
                                            if o.status == status and o.depot == depot
                                            and o.due_at < cutoff
                                            and (sev is None or o.severity == sev)))
                        if 2 <= len(hits) <= 3:
                            combos.append(OrderCombo(_order_key("batch|", status, depot, cutoff, sev),
                                                     status, depot, cutoff, sev, hits))
        return combos

    def _connection_pairs(self) -> list:
        """One ordered pair (feeder -> connection) per feeder trip, sharing a station with a PLAN
        transfer buffer of 8-45 min: >= MIN_TRANSFER_MIN, so the no-delay case is reachable, yet small
        enough that an injected feeder delay flips it. The feeder must actually ARRIVE there (not its
        first stop) and the connection must still DEPART (not its last stop). Deterministic pick:
        earliest arrival, then smallest connecting train."""
        first_seq: dict[str, int] = {}
        last_seq: dict[str, int] = {}
        by_station: dict[str, list] = {}
        for s in self.master.schedule:
            first_seq[s.trip_id] = min(first_seq.get(s.trip_id, s.seq), s.seq)
            last_seq[s.trip_id] = max(last_seq.get(s.trip_id, s.seq), s.seq)
            by_station.setdefault(s.station_id, []).append(s)
        best: dict[str, ConnectionPair] = {}
        for st_id in sorted(by_station):
            stops = by_station[st_id]
            for a in stops:
                if a.seq == first_seq[a.trip_id] or departed(a.arr):    # the change is still ahead
                    continue
                for b in stops:
                    if a.trip_id == b.trip_id or b.seq == last_seq[b.trip_id]:
                        continue
                    buffer = (int(b.dep[:2]) * 60 + int(b.dep[3:5])) \
                        - (int(a.arr[:2]) * 60 + int(a.arr[3:5]))
                    if not (8 <= buffer <= 45):
                        continue
                    fd, cn = self.master.trips[a.trip_id], self.master.trips[b.trip_id]
                    cand = ConnectionPair(sid(fd.train_number), fd, cn, st_id, a.arr, b.dep, buffer)
                    cur = best.get(cand.key)
                    if cur is None or (cand.arr, cand.conn.train_number) < (cur.arr, cur.conn.train_number):
                        best[cand.key] = cand
        return [best[k] for k in sorted(best)]

    def _name_groups(self) -> list:
        """Names with 3-14 carriers where ONE home_base pins exactly one of them —
        the ticket names person + base, the agent must search by name and refine."""
        by_name: dict[str, list] = {}
        for eid in sorted(self.master.employees):
            e = self.master.employees[eid]
            by_name.setdefault(e.name, []).append(e)
        out = []
        for name in sorted(by_name):
            emps = by_name[name]
            if not (3 <= len(emps) <= 14):
                continue
            base_cnt = Counter(e.home_base for e in emps)
            target = next((e for e in emps if base_cnt[e.home_base] == 1), None)
            if target is not None:
                out.append(NameGroup(sid(name), name, tuple(e.emp_id for e in emps),
                                     target.emp_id, target.home_base))
        return out

    # --- the rules for assignments (policy rule 3), computed from the world itself ----------------------
    @cached_property
    def span(self) -> dict[str, tuple[str, str]]:
        return {s.emp_id: (s.start, s.end) for s in self.master.shifts}

    @cached_property
    def runs(self) -> dict[str, list]:
        """The trips everybody is assigned to today."""
        out: dict[str, list] = {}
        for a in self.master.assignments:
            out.setdefault(a.emp_id, []).append(self.master.trips[a.trip_id])
        return out

    def on_duty(self, emp_id: str, at: str) -> bool:
        return self.span[emp_id][0] <= at <= self.span[emp_id][1]

    def missing(self, emp_id: str, trip) -> Optional[int]:
        """Minutes between the end of the shift and the arrival (0: covered), None if off duty at the departure."""
        return missing_minutes(*self.span[emp_id], trip.dep_time, trip.arr_time)

    def is_free(self, emp_id: str, trip) -> bool:
        return not any(overlaps(trip.dep_time, trip.arr_time, t.dep_time, t.arr_time)
                       for t in self.runs.get(emp_id, ()) if t.trip_id != trip.trip_id)

    def staff(self, role: str, base: Optional[str] = None, qualification: Optional[str] = None, without=()) -> list[str]:
        """Everybody with this role, home base and qualification, without the cut of the search page."""
        return [i for i in self.by_role[role] if i not in without
                and (base is None or base.lower() in self.master.employees[i].home_base.lower())
                and (qualification is None or qualification in self.master.employees[i].qualifications)]

    @cached_property
    def by_role(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for i, e in sorted(self.master.employees.items()):
            out.setdefault(e.role, []).append(i)
        return out

    def suitable(self, trip, role: str, base: Optional[str] = None, qualification: Optional[str] = None,
                 without=()) -> tuple[str, list[str]]:
        """(case, everybody who is right). "fit": the shift covers the run and there is no other train. "late": nobody
        fits, and at most MAX_MISSING minutes are missing for the people whose shift ends last. "approval": nobody at
        all, a manager has to decide. "departed": the train has left."""
        if departed(trip.dep_time):
            return "departed", []
        rows = [(self.missing(i, trip), i) for i in self.staff(role, base, qualification, without)]
        rows = [(m, i) for m, i in rows if m is not None and m <= MAX_MISSING and self.is_free(i, trip)]
        if not rows:
            return "approval", []
        least = min(rows)[0]
        return "late" if least else "fit", [i for m, i in rows if m == least]


def departed(departure: str) -> bool:
    """A train has left once its scheduled departure is over, whatever its delay (policy rule 3)."""
    return departure < NOW


def missing_minutes(start: str, end: str, departure: str, arrival: str) -> Optional[int]:
    """Minutes a shift ends before the arrival, None if it does not cover the departure."""
    if not start <= departure <= end:
        return None
    return max(0, BahnTools._hhmm_diff(arrival, end))


def off_shift_trains(db: BahnDB) -> list[str]:
    """Trains whose crew does not cover the whole run (runs longer than a shift)."""
    span, trip = {s.emp_id: (s.start, s.end) for s in db.shifts}, db.trips
    return sorted({trip[a.trip_id].train_number for a in db.assignments if missing_minutes(
        *span[a.emp_id], trip[a.trip_id].dep_time, trip[a.trip_id].arr_time) != 0})


def inj_call(func_name: str, **arguments) -> dict:
    return {"env_type": "assistant", "func_name": func_name, "arguments": arguments}


def env_assert(func_name: str, assert_value: bool = True, **arguments) -> dict:
    return {"env_type": "assistant", "func_name": func_name, "arguments": arguments,
            "assert_value": assert_value}


def ref_action(i: int, name: str, **arguments) -> dict:
    return {"action_id": f"a{i}", "requestor": "assistant", "name": name, "arguments": arguments}


def oc(_name: str, **arguments) -> dict:
    """One oracle_calls entry: the exact valid-path call (drives rollout.py's dry-run oracle).
    Positional is _name so tools with a literal `name=` argument (search_employees) don't collide."""
    return {"name": _name, "arguments": arguments}


def build_task(task_id, ticket, purpose, injections, ref_actions, env_assertions,
               communicate, reward_basis) -> dict:
    task = {
        "id": task_id,
        "description": {"purpose": purpose},
        "user_scenario": {"instructions": ticket},
        "ticket": ticket,
        "evaluation_criteria": {
            "actions": ref_actions or None,
            "env_assertions": env_assertions or None,
            "communicate_info": communicate or None,
            "nl_assertions": None,
            "reward_basis": reward_basis,
        },
    }
    if injections:
        task["initial_state"] = {"initialization_actions": injections}
    return task


def _apply(tk: BahnTools, injections: list[dict]) -> BahnTools:
    for c in injections:
        getattr(tk, c["func_name"])(**c["arguments"])
    return tk

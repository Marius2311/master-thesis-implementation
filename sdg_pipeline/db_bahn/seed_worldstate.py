"""
sdg_pipeline/db_bahn/seed_worldstate.py
=======================================
Phase 0 of Plan (B): build a DETERMINISTIC, frozen "Deutsche Bahn world-state" from the
real gtfs.de `de_fv` snapshot + sha256-seeded synthetic generators, and write it as a single
`db.json` (the tau2 `db_bahn` domain loads this into `BahnDB`).

Real tables (from de_fv): stations, lines, trips (+ synthesized train number), schedule, calendar.
Synthetic, seeded: delays, positions, vehicles, maintenance_orders, employees, shifts, assignments,
duty_days (the next two days of every employee).

Determinism (Plan P0-4/P1-4): every random draw comes from `rng(*keys)` = a random.Random seeded by
sha256("SEED|table|pk") — NEVER Python's builtin hash() (which is per-process salted). The sim-clock is
frozen (SIM_DATE + SIM_NOW): all time-derived values (delays, positions) are precomputed as columns; tools
only read them. Same GTFS snapshot + same --seed ⇒ byte-identical db.json.

Standalone (no tau2 import) so it runs under any Python (sdg image or host).

Usage:
    python sdg_pipeline/db_bahn/seed_worldstate.py \
        --gtfs-dir data/raw/db_sandbox/gtfs_de_fv \
        --out data/raw/db_sandbox/db.json --seed 42

Attribution: schedule/station data © gtfs.de / DELFI e.V., licensed under CC-BY-4.0. Synthetic tables
(delays, positions, vehicles, maintenance, employees, shifts, assignments) are MOCK and clearly labeled.
"""

import argparse
import csv
import hashlib
import json
import random
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable

# --- frozen sim-clock (Plan decision, in the de_fv 7-day window) --------------------------
SIM_DATE = "2026-06-29"          # Monday, inside the snapshot's validity window
SIM_NOW = "12:00:00"             # the frozen "now" for positions / running trips
_WEEKDAY_COLS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]

DEPOTS = ["München-Pasing", "Berlin Rummelsburg", "Frankfurt Griesheim", "Hamburg-Eidelstedt",
          "Köln Betriebsbahnhof", "Dortmund Bbf", "Leipzig Hbf Süd", "Stuttgart Rosenstein",
          "Nürnberg West", "Hannover Leinhausen",
          # wave-2.5 world enlargement: 10 more depots -> smaller per-depot buckets keep the
          # 1-3-hit filter-combo windows alive at ~4x orders. Names pairwise non-substring
          # (search_employees/list_maintenance_orders match depot filters as substrings).
          "Dresden-Friedrichstadt", "Bremen Sebaldsbrück", "Karlsruhe Rheinbrücke",
          "Mannheim Rangierbahnhof", "Duisburg-Wedau", "Rostock Seehafen", "Erfurt Nord",
          "Saarbrücken Burbach", "Kiel Meimersdorf", "Augsburg Oberhausen"]
# Home bases of the staff: the depots and 30 more stations. With 50 bases a search for people who are on duty at one base
# mostly fits on one result page, so "nobody is suitable there" can be told from the page.
BASES = DEPOTS + ["Ulm Hbf", "Regensburg Ost", "Würzburg Zell", "Kassel Bahndreieck", "Magdeburg Rothensee",
                  "Braunschweig Ringgleis", "Osnabrück Hörne", "Münster Geist", "Bielefeld Brackwede", "Hamm Heessen",
                  "Halle Südstadt", "Chemnitz Hilbersdorf", "Cottbus Sandow", "Schwerin Görries", "Freiburg Wiehre",
                  "Offenburg Windschläg", "Konstanz Petershausen", "Trier Ehrang", "Koblenz Mosel", "Mainz Bischofsheim",
                  "Göttingen Grone", "Fulda Lehnerz", "Bamberg Hallstadt", "Passau Auerbach", "Lindau Reutin",
                  "Aachen Rothe Erde", "Wuppertal Langerfeld", "Oldenburg Krusenbusch", "Stralsund Rügendamm",
                  "Görlitz Schlauroth"]
VEHICLE_TYPES = {"ICE": ["ICE 1", "ICE 3", "ICE 4", "ICE 3neo"], "ICE 42": ["ICE 4"],
                 "IC": ["IC 2", "IC 1"], "EC": ["EC"], "ECE": ["ICE 3neo"],
                 "RJ": ["railjet"], "EN": ["Nightjet"]}
# Staff per role. Enough drivers and conductors that every run of up to one shift can be covered without anybody being
# on two trains at once, and that most requests still find somebody who is free.
STAFF = {"train driver": 1600, "conductor": 1200, "dispatcher": 500, "technician": 500}
SHIFT_HOURS = 10                 # shifts start on the hour from 00:00 to 20:00; 20:00-30:00 ends at 06:00 the next day
FIRST = ["Anna", "Ben", "Clara", "David", "Eva", "Felix", "Greta", "Hans", "Ines", "Jonas",
         "Katrin", "Lars", "Mia", "Noah", "Olga", "Paul", "Rita", "Sven", "Tina", "Uwe",
         "Vera", "Emil", "Lena", "Karl", "Nina", "Otto"]
LAST = ["Müller", "Schmidt", "Schneider", "Fischer", "Weber", "Meyer", "Wagner", "Becker",
        "Hoffmann", "Schäfer", "Koch", "Bauer", "Richter", "Klein", "Wolf", "Schröder",
        "Neumann", "Schwarz", "Zimmermann", "Braun", "Krüger", "Hartmann", "Lange", "Werner"]
# WORLD vocab (what exists in db.json). gen_tasks.py deliberately uses SUBSETS of these for what
# tasks inject/target — the lists are related but NOT interchangeable (see comment there).
MAINT_TYPES = ["inspection", "repair", "cleaning", "wheelset replacement", "software update"]
MAINT_STATUS = ["planned", "in_progress", "completed", "overdue"]
DELAY_CAUSES = ["construction work", "signal failure", "delay of a preceding train",
                "waiting for connecting passengers", "technical fault on the train", "medical emergency"]


def rng(*keys) -> random.Random:
    """Deterministic per-entity RNG: sha256('SEED|k1|k2|...') -> random.Random. NEVER builtin hash()."""
    h = hashlib.sha256("|".join(str(k) for k in keys).encode()).digest()
    return random.Random(int.from_bytes(h[:8], "big"))


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def hhmm_add(t: str, seconds: int) -> str:
    """Add seconds to a GTFS HH:MM:SS (may exceed 24h); return HH:MM."""
    h, m, s = (int(x) for x in t.split(":"))
    total = h * 3600 + m * 60 + s + seconds
    return f"{total // 3600:02d}:{(total % 3600) // 60:02d}"


# --- calendar: which services run on SIM_DATE ---------------------------------------------
def active_services(gtfs: Path, sim: date) -> set[str]:
    wd = _WEEKDAY_COLS[sim.weekday()]
    ymd = sim.strftime("%Y%m%d")
    active = set()
    for row in read_csv(gtfs / "calendar.txt"):
        if row.get(wd) == "1" and row["start_date"] <= ymd <= row["end_date"]:
            active.add(row["service_id"])
    cd = gtfs / "calendar_dates.txt"
    if cd.exists():
        for row in read_csv(cd):
            if row["date"] != ymd:
                continue
            if row["exception_type"] == "1":
                active.add(row["service_id"])
            elif row["exception_type"] == "2":
                active.discard(row["service_id"])
    return active


def build_real(gtfs: Path, seed: int, sim: date) -> dict:
    # stations = parent stations (location_type == "1"); real names + coords
    stations, stop_to_station = {}, {}
    for row in read_csv(gtfs / "stops.txt"):
        sid = row["stop_id"]
        parent = row.get("parent_station") or ""
        stop_to_station[sid] = parent if parent else sid
        if row.get("location_type") == "1":
            stations[sid] = {"station_id": sid, "name": row["stop_name"],
                             "lat": float(row["stop_lat"]), "lon": float(row["stop_lon"]),
                             "eva": None}
    # map platform-children coords onto their parent if the parent lacked a row
    for row in read_csv(gtfs / "stops.txt"):
        p = stop_to_station.get(row["stop_id"])
        if p and p not in stations and row.get("stop_lat"):
            stations[p] = {"station_id": p, "name": row["stop_name"],
                           "lat": float(row["stop_lat"]), "lon": float(row["stop_lon"]), "eva": None}

    lines = {r["route_id"]: {"line_id": r["route_id"], "product": r["route_short_name"].split()[0],
                             "short_name": r["route_short_name"]}
             for r in read_csv(gtfs / "routes.txt")}

    active = active_services(gtfs, sim)
    trips = {}
    for r in read_csv(gtfs / "trips.txt"):
        if r["service_id"] not in active:
            continue
        trips[r["trip_id"]] = {"trip_id": r["trip_id"], "line_id": r["route_id"],
                               "service_id": r["service_id"]}
    # schedule (stop_times) for active trips only, mapped to parent stations
    schedule = []
    for r in read_csv(gtfs / "stop_times.txt"):
        tid = r["trip_id"]
        if tid not in trips:
            continue
        st = stop_to_station.get(r["stop_id"], r["stop_id"])
        schedule.append({"trip_id": tid, "seq": int(r["stop_sequence"]), "station_id": st,
                         "arr": (r["arrival_time"] or "")[:5], "dep": (r["departure_time"] or "")[:5],
                         "headsign": r.get("stop_headsign", "")})
    schedule.sort(key=lambda x: (x["trip_id"], x["seq"]))

    # synthesize a deterministic train number + origin/dest/headsign per trip
    by_trip = {}
    for s in schedule:
        by_trip.setdefault(s["trip_id"], []).append(s)
    used_numbers = set()
    for tid, stops in by_trip.items():
        prod = lines.get(trips[tid]["line_id"], {}).get("product", "IC")
        r = rng(seed, "zugnr", tid)
        base = {"ICE": 1000, "ECE": 1000, "IC": 2000, "EC": 100, "RJ": 60, "EN": 400}.get(prod, 900)
        num = base + r.randint(0, 899)
        while (prod, num) in used_numbers:
            num = base + r.randint(0, 899)
        used_numbers.add((prod, num))
        trips[tid].update({
            "train_number": f"{prod} {num}", "product": prod,
            "origin_station": stops[0]["station_id"], "dest_station": stops[-1]["station_id"],
            "headsign": stops[-1].get("headsign") or stations.get(stops[-1]["station_id"], {}).get("name", ""),
            "dep_time": stops[0]["dep"], "arr_time": stops[-1]["arr"],
        })
    return {"stations": list(stations.values()), "lines": list(lines.values()),
            "trips": list(trips.values()), "schedule": schedule, "_by_trip": by_trip,
            "_active": lambda day: active_services(gtfs, day)}


# --- synthetic seeded tables --------------------------------------------------------------
def build_synthetic(real: dict, seed: int, sim: date) -> dict:
    trips, by_trip, stations = real["trips"], real["_by_trip"], {s["station_id"]: s for s in real["stations"]}
    now_sec = sum(int(x) * f for x, f in zip(SIM_NOW.split(":"), (3600, 60, 1)))

    # vehicles: minted per trip into the product-family pool, then assigned from the pool
    # (wave-2.5: mint prob 0.5 -> 1.0 = one minted vehicle per trip; assignment still draws
    # from the whole pool, so ~half stay trip-less "reserve fleet" -> more order-pattern
    # vehicles for the maintenance templates + realistic depot stock for list_maintenance_orders)
    vehicles, veh_pool = [], {}
    for t in trips:
        prod = t["product"]
        pool = veh_pool.setdefault(prod, [])
        r = rng(seed, "veh", t["trip_id"])
        if not pool or r.random() < 1.0:  # always grow the pool (one vehicle minted per trip)
            vtype = r.choice(VEHICLE_TYPES.get(t.get("short_name", prod), VEHICLE_TYPES.get(prod, ["IC 2"])))
            vid = f"{vtype.replace(' ', '')}-{9000 + len(vehicles)}"
            vehicles.append({"vehicle_id": vid, "type": vtype, "capacity": r.choice([250, 380, 460, 830]),
                             "home_depot": r.choice(DEPOTS)})
            pool.append(vid)
    plan_vehicles(trips, veh_pool, seed)

    # delays (frozen at sim clock): per active trip, a head delay propagated down the stops
    delays = []
    for tid, stops in by_trip.items():
        r = rng(seed, "delay", tid)
        roll = r.random()
        head = 0 if roll < 0.70 else (r.randint(120, 900) if roll < 0.95 else r.randint(900, 5400))
        cause = "" if head == 0 else r.choice(DELAY_CAUSES)
        for s in stops:
            jitter = 0 if head == 0 else r.randint(-60, 120)
            d = max(0, head + jitter)
            delays.append({"trip_id": tid, "seq": s["seq"], "delay_sec": d,
                           "cause": cause, "remark": (f"+{d // 60} min: {cause}" if d else "on time")})

    # positions: only trips en route at SIM_NOW; interpolate along stop sequence (no shapes.txt)
    def to_sec(hhmm):
        if not hhmm or ":" not in hhmm:
            return None
        h, m = int(hhmm[:2]), int(hhmm[3:5])
        return h * 3600 + m * 60

    positions = []
    for tid, stops in by_trip.items():
        segs = [(s, stations.get(s["station_id"])) for s in stops if stations.get(s["station_id"])]
        if len(segs) < 2:
            continue
        dep0, arrN = to_sec(segs[0][0]["dep"]), to_sec(segs[-1][0]["arr"])
        if dep0 is None or arrN is None or not (dep0 <= now_sec <= arrN):
            continue
        cur = next((i for i in range(len(segs) - 1)
                    if (to_sec(segs[i][0]["dep"]) or 0) <= now_sec <= (to_sec(segs[i + 1][0]["arr"]) or 0)), 0)
        a, b = segs[cur][1], segs[cur + 1][1]
        t0 = to_sec(segs[cur][0]["dep"]) or now_sec
        t1 = to_sec(segs[cur + 1][0]["arr"]) or (t0 + 1)
        frac = max(0.0, min(1.0, (now_sec - t0) / max(1, t1 - t0)))
        positions.append({"trip_id": tid, "lat": round(a["lat"] + frac * (b["lat"] - a["lat"]), 5),
                          "lon": round(a["lon"] + frac * (b["lon"] - a["lon"]), 5),
                          "progress_pct": round(100 * (cur + frac) / (len(segs) - 1), 1),
                          "next_station_id": b["station_id"], "at_station": None,
                          "source": "interpolated_from_schedule (mock)"})

    # maintenance orders: every vehicle carries 1-3 (wave-2.5: was [0,0,1,1,2] on ~548 vehicles;
    # ~1070 vehicles x mean 1.8 orders feed the pattern pools ueberfaellig/konflikt/2open)
    maintenance = []
    for i, v in enumerate(vehicles):
        r = rng(seed, "maint", v["vehicle_id"])
        for _ in range(r.choice([1, 1, 2, 2, 3])):
            hours = r.randint(-48, 120)
            mtype, status = r.choice(MAINT_TYPES), r.choice(MAINT_STATUS)
            # status and due date must agree at the sim clock: only an overdue order may be past due and
            # still open. Otherwise the world itself would contradict what an agent reads, and a check
            # could not tell that from an injected deviation (WP2). A completed order may have any date.
            now_h = now_sec // 3600
            rd = rng(seed, "maint_due", len(maintenance))
            if status == "overdue" and hours >= now_h:
                hours = rd.randint(-48, now_h - 1)
            elif status in ("planned", "in_progress") and hours <= now_h:
                hours = rd.randint(now_h + 1, 120)
            due = datetime.combine(sim, datetime.min.time()) + timedelta(hours=hours)
            maintenance.append({
                "order_id": f"WO-{2026}-{len(maintenance) + 1000}", "vehicle_id": v["vehicle_id"],
                "type": mtype, "status": status,
                "depot": v["home_depot"], "due_at": due.strftime("%Y-%m-%d %H:%M"),
                "severity": r.choice(["low", "medium", "high"])})

    employees, shifts = [], []
    for role in (role for role, n in STAFF.items() for _ in range(n)):
        i = len(employees)
        r = rng(seed, "emp", i)
        employees.append({"emp_id": f"MA-{4000 + i}", "name": f"{r.choice(FIRST)} {r.choice(LAST)}",
                          "role": role, "home_base": r.choice(BASES),
                          "qualifications": r.sample(["ICE", "IC", "EC", "night", "dangerous goods"], k=r.randint(1, 3))})
        shifts.append({"shift_id": f"SH-{i}", "emp_id": f"MA-{4000 + i}", **_shift(r.randint(0, 24 - SHIFT_HOURS + 6)),
                       "base": employees[-1]["home_base"]})
    # ids carry no information about the role: the staff list is shuffled before the ids are given out
    order = rng(seed, "staff_order").sample(range(len(employees)), len(employees))
    for new, old in enumerate(order):
        employees[old]["emp_id"] = shifts[old]["emp_id"] = f"MA-{4000 + new}"
        shifts[old]["shift_id"] = f"SH-{new}"
    employees.sort(key=lambda e: e["emp_id"])
    shifts.sort(key=lambda x: x["emp_id"])
    assignments = plan_crews(trips, employees, shifts, seed)

    return {"vehicles": vehicles, "delays": delays, "positions": positions,
            "maintenance_orders": maintenance, "employees": employees, "shifts": shifts,
            "assignments": assignments, "duty_days": plan_next_days(trips, employees, assignments, seed, sim, real["_active"])}


# The world must not contradict the rules by itself (WP2): no vehicle and no person is on two trains at once, an assigned
# driver holds the qualification the policy demands for the product (rule 3), and shifts cover the whole run.
def overlaps(dep_a: str, arr_a: str, dep_b: str, arr_b: str) -> bool:
    """Do two runs overlap by their scheduled times? Arriving and leaving in the same minute is no overlap."""
    return dep_a < arr_b and dep_b < arr_a


def _shift(start: int) -> dict:
    return {"start": f"{start:02d}:00", "end": f"{start + SHIFT_HOURS:02d}:00"}


def plan_vehicles(trips: list[dict], pools: dict[str, list[str]], seed: int) -> None:
    """Gives every trip a vehicle of its product that is not on another run, if possible one that ended where the trip
    starts. About half of the fleet stays without a trip (reserve)."""
    free_at, at = {}, {}        # vehicle -> arrival and final stop of its last run
    for t in sorted(trips, key=lambda t: (t["dep_time"], t["trip_id"])):
        r = rng(seed, "vehsel", t["trip_id"])
        free = [v for v in pools[t["product"]] if free_at.get(v, "") <= t["dep_time"]]
        here = [v for v in free if at.get(v) == t["origin_station"]]
        t["vehicle_id"] = v = r.choice(here if here and r.random() < 0.7 else free)
        free_at[v], at[v] = t["arr_time"], t["dest_station"]


def plan_crews(trips: list[dict], employees: list[dict], shifts: list[dict], seed: int) -> list[dict]:
    """One driver and one or two conductors per trip, the longest runs first, without anybody being on two trains at once.
    People who work already are preferred, so that others stay free. If nobody's shift fits, somebody who has no train
    yet gets a fitting shift. Runs longer than a shift are the exception: their crew is only on duty at departure
    (off_shift_trips), and the task generator leaves these trains out of crew requests."""
    shift = {s["emp_id"]: s for s in shifts}
    staff = {role: [e for e in employees if e["role"] == role] for role in ("train driver", "conductor")}
    busy: dict[str, list[tuple[str, str]]] = {}
    crews = {}

    def minutes(t: str) -> int:
        return int(t[:2]) * 60 + int(t[3:5])
    for t in sorted(trips, key=lambda t: (minutes(t["dep_time"]) - minutes(t["arr_time"]), t["trip_id"])):
        r, dep, arr = rng(seed, "assign", t["trip_id"]), t["dep_time"], t["arr_time"]
        crew = []
        for role in ["train driver"] + ["conductor"] * r.randint(1, 2):
            able = [e["emp_id"] for e in staff[role] if role == "conductor" or t["product"] not in ("ICE", "IC", "EC")
                    or t["product"] in e["qualifications"]]
            idle = [i for i in able if not any(overlaps(dep, arr, *run) for run in busy.get(i, ()))]
            fit = [i for i in idle if shift[i]["start"] <= dep and arr <= shift[i]["end"]]
            if not fit:
                start = max(0, -(-(minutes(arr) - SHIFT_HOURS * 60) // 60))
                fit = [r.choice([i for i in idle if i not in busy])]
                shift[fit[0]].update(_shift(min(start, int(dep[:2]))))
            emp = r.choice([i for i in fit if i in busy] or fit)
            busy.setdefault(emp, []).append((dep, arr))
            crew.append((emp, role))
        crews[t["trip_id"]] = crew
    rows = [(t["trip_id"], emp, role) for t in trips for emp, role in crews[t["trip_id"]]]
    return [{"assignment_id": f"AS-{i}", "trip_id": trip, "emp_id": emp, "role": role}
            for i, (trip, emp, role) in enumerate(rows)]


def plan_next_days(trips: list[dict], employees: list[dict], assignments: list[dict], seed: int, sim: date,
                   active: Callable) -> list[dict]:
    """What everybody does on the next two days: a day off, or on duty with some of today's trains if they run then."""
    own: dict[str, list[str]] = {}
    for a in assignments:
        own.setdefault(a["emp_id"], []).append(a["trip_id"])
    service = {t["trip_id"]: t["service_id"] for t in trips}
    out = []
    for n in (1, 2):
        day = sim + timedelta(days=n)
        runs = active(day)
        for e in employees:
            r = rng(seed, "duty_day", n, e["emp_id"])
            off = r.random() < 0.25
            mine = [] if off or r.random() < 0.4 else [x for x in own.get(e["emp_id"], []) if service[x] in runs]
            out.append({"emp_id": e["emp_id"], "date": day.isoformat(), "day_off": off, "trip_ids": mine})
    return out


def off_shift_trips(trips: list[dict], shifts: list[dict], assignments: list[dict]) -> list[str]:
    """Trains with at least one crew member whose shift does not cover the whole run."""
    span = {s["emp_id"]: (s["start"], s["end"]) for s in shifts}
    run = {t["trip_id"]: (t["dep_time"], t["arr_time"]) for t in trips}
    return sorted({a["trip_id"] for a in assignments
                   if not (span[a["emp_id"]][0] <= run[a["trip_id"]][0] and run[a["trip_id"]][1] <= span[a["emp_id"]][1])})


def main():
    ap = argparse.ArgumentParser(description="Seed the frozen db_bahn world-state (db.json)")
    ap.add_argument("--gtfs-dir", default="data/raw/db_sandbox/gtfs_de_fv")
    ap.add_argument("--out", default="data/raw/db_sandbox/db.json")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sim-date", default=SIM_DATE)
    args = ap.parse_args()

    gtfs = Path(args.gtfs_dir)
    sim = date.fromisoformat(args.sim_date)
    real = build_real(gtfs, args.seed, sim)
    synth = build_synthetic(real, args.seed, sim)

    def keyed(rows, k):
        return {r[k]: r for r in rows}

    # entity tables -> dict keyed by pk (tau2 DB idiom + O(1) lookup); relational tables -> list
    db = {"meta": {"seed": args.seed, "sim_date": args.sim_date, "sim_now": SIM_NOW,
                   "n_orders": len(synth["maintenance_orders"]),  # seeded orders; later ids are new (get_hash)
                   "source": "gtfs.de de_fv (CC-BY-4.0); synthetic tables are MOCK",
                   "attribution": "Schedule/station data © gtfs.de / DELFI e.V., CC-BY-4.0"},
          "stations": keyed(real["stations"], "station_id"),
          "lines": keyed(real["lines"], "line_id"),
          "trips": keyed(real["trips"], "trip_id"),
          "vehicles": keyed(synth["vehicles"], "vehicle_id"),
          "maintenance_orders": keyed(synth["maintenance_orders"], "order_id"),
          "employees": keyed(synth["employees"], "emp_id"),
          "schedule": real["schedule"], "delays": synth["delays"],
          "positions": synth["positions"], "shifts": synth["shifts"],
          "assignments": synth["assignments"], "duty_days": synth["duty_days"]}

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(db, ensure_ascii=False, indent=2, sort_keys=True)
    out.write_text(payload, encoding="utf-8")
    digest = hashlib.sha256(payload.encode()).hexdigest()[:16]

    counts = {k: len(v) for k, v in db.items() if isinstance(v, (list, dict)) and k != "meta"}
    print(f"trains that run longer than a shift: "
          f"{len(off_shift_trips(real['trips'], synth['shifts'], synth['assignments']))} of {len(real['trips'])}")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB) sha256={digest}")
    for k, v in counts.items():
        print(f"  {k:20s}: {v}")
    (out.parent / "world_manifest.json").write_text(
        json.dumps({"sha256_16": digest, "counts": counts, "meta": db["meta"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

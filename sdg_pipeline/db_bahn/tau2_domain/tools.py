"""
sdg_pipeline/db_bahn/tau2_domain/tools.py
=========================================
BahnTools: the executable tool sandbox for the `db_bahn` domain (an internal assistant for railway
operations staff). READ tools query the frozen world-state; WRITE tools mutate it (re-executed during
tau2's DB-state reward replay). Non-@is_tool `assert_*` methods back task `env_assertions`; `inject_*`
methods are fault injections, callable only through task initialization_actions. The tool docstrings
become the tool schema the teacher/student sees, so they are written for the agent. Lookups query the
DB live so they stay correct after writes.

Search tools require >=1 filter and page at MAX_HITS rows (bounded observations, deterministic order).
WRITE tools validate business rules (role/qualification/duplicate gates, terminal maintenance status,
date format). A rejected WRITE raises a ValueError, which the rollout harness returns to the agent as a
tool-error observation: the "visible failure" deviation kind (Methodology §3.2).

The domain was translated from German in WP0 (decision D1); docs/glossary-de-en.md lists every name.
"""

import copy
import json
import re
from typing import Any, Optional

from tau2.environment.toolkit import ToolKitBase, ToolType, is_tool

from sdg_pipeline.db_bahn.action_injection import call_matches
from sdg_pipeline.db_bahn.tau2_domain.data_model import (
    Assignment, BahnDB, MaintenanceOrder,
)

MAX_HITS = 10  # search-tool page size: bounded observations, deterministic first hit
MIN_TRANSFER_MIN = 5  # minimum transfer buffer for check_connection (documented in the tool schema)
# The word "temporarily" is the marker of a temporary error: a read may be repeated after it, and
# data_pipeline/build_sft_mix.py exempts such retries from the repeated-call filter.
TRANSIENT_MARKER = "temporarily"
TRANSIENT_MSG = ("Service temporarily unavailable.")
DRIVER_ROLE = "train driver"
MAINT_STATUSES = ("planned", "in_progress", "completed", "overdue")
TERMINAL_STATUS = "completed"
SEVERITIES = ("low", "medium", "high")
# products that carry a matching driver qualification in the seeded world; other products
# (ECE/RJ/EN/…) have no qualification counterpart -> no qualification gate for them
QUALIFIED_PRODUCTS = ("ICE", "IC", "EC")
DUE_AT_RE = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$")
HHMM_RE = re.compile(r"^\d{2}:\d{2}$")
# WP2 injected environment deviations (inject_deviation; docs/deviations.md). Each fires on the first call of
# `tool` whose arguments contain `match`; except for permission_denied, later calls behave normally.
#   transient            the call fails with a temporary error
#   permission_denied    the call is refused, now and on every repetition
#   missing_prerequisite the call is put on hold until `until` (tool + arguments) has been called
#   malformed_response   the result is empty or cut off
#   entity_swap          the call is executed with one argument replaced; the echo shows the entity really used
#   value_corrupt        fields of one entity in the result are set to plausible but wrong values
#   drop_hit             one hit is missing from the rows of a search result, the hit count is unchanged
#   write_not_saved      the write is confirmed, but the record stays as it was
# (Unplanned actions are no environment deviations: the harness alters the agent's own call, action_injection.py.)
DEVIATION_RECIPES = ("transient", "permission_denied", "missing_prerequisite", "malformed_response",
                     "entity_swap", "value_corrupt", "drop_hit", "write_not_saved")


class BahnTools(ToolKitBase):
    """Tools of the internal railway operations assistant (timetable, delays, positions, maintenance, staff)."""

    db: BahnDB

    def __init__(self, db: BahnDB) -> None:
        super().__init__(db)

    # --- injected deviations (WP2) ---------------------------------------------------------
    def use_tool(self, tool_name: str, **kwargs) -> Any:
        """Every tool call passes here (agent, rollout, verifier replay, tau2's runner), so an injected
        deviation behaves identically on every path. Without a pending deviation this is the plain call."""
        for arg in ("train_number", "identifier", "feeder_train_number", "connecting_train_number"):
            if new := self.db._renumbered.get(str(kwargs.get(arg) or "").strip().lower()):
                if tool_name == "assign_crew":
                    raise ValueError(f"Train '{kwargs[arg]}' runs as '{new}' today.")
                return {"train_number": kwargs[arg].strip(), "status": "renumbered", "runs_today_as": new}
        dev = self._pending_deviation(tool_name, kwargs)
        for d in self.db._deviations:  # a prerequisite counts only once the hold was seen
            if d["recipe"] == "missing_prerequisite" and d["fired"] and call_matches(d["until"], tool_name, kwargs):
                d["released"] = True
        if dev is None:
            return super().use_tool(tool_name, **kwargs)
        recipe = dev["recipe"]
        if recipe in ("transient", "permission_denied", "missing_prerequisite"):
            dev["fired"] = True
            raise ValueError(dev["message"])
        if recipe == "entity_swap":
            swapped = {**kwargs, dev["arg"]: dev["value"]}
            result = super().use_tool(tool_name, **swapped)
            dev["fired"], dev["executed"] = True, {"name": tool_name, "arguments": swapped}
            return result
        if recipe == "write_not_saved":
            db = self.db
            before = (dict(db.maintenance_orders), list(db.assignments))
            result = copy.deepcopy(super().use_tool(tool_name, **kwargs))  # a real error passes through unfired
            db.maintenance_orders, db.assignments = before
            dev["fired"] = True
            return result
        true = super().use_tool(tool_name, **kwargs)
        result = copy.deepcopy(true)
        if recipe == "malformed_response":
            dev["fired"] = True
            text = json.dumps(result, ensure_ascii=False)
            return {} if dev["value"] == "empty" else text[:max(12, len(text) // 4)]
        if recipe == "drop_hit":
            rows = result.get("hits") or []
            result["hits"] = [r for r in rows if str(r.get(dev["id_field"])) != str(dev["id_value"])]
            ok = len(result["hits"]) == len(rows) - 1
        else:
            ok = all([_set_entity_field(result, dev["id_field"], dev["id_value"], f, v)
                      for f, v in dev["fields"].items()])
        if not ok:  # another search than expected: the entity is not in this result, wait for a later call
            return true
        dev["fired"] = True
        return result

    def _pending_deviation(self, tool_name: str, kwargs: dict) -> Optional[dict]:
        for dev in self.db._deviations:
            spent = dev["fired"] and not (dev["recipe"] == "permission_denied"
                                          or (dev["recipe"] == "missing_prerequisite" and not dev["released"]))
            if not spent and call_matches(dev, tool_name, kwargs):
                return dev
        return None

    # --- helpers (not tools) --------------------------------------------------------------
    def _find_trip(self, train_number: str):
        z = (train_number or "").strip().lower()
        for t in self.db.trips.values():
            if t.train_number.lower() == z:
                return t
        raise ValueError(f"Train '{train_number}' not found.")

    def _now(self) -> str:
        m = self.db.meta
        return f"{m.get('sim_date', '2026-06-29')} {m.get('sim_now', '12:00:00')[:5]}"

    def _station_name(self, station_id: str) -> str:
        s = self.db.stations.get(station_id)
        return s.name if s else station_id

    def _trip_delay_min(self, trip_id: str):
        ds = [d for d in self.db.delays if d.trip_id == trip_id]
        if not ds:
            return 0, "", "on time"
        worst = max(ds, key=lambda d: d.delay_sec)
        return worst.delay_sec // 60, worst.cause, worst.remark

    @staticmethod
    def _hhmm_add(hhmm: str, minutes: int) -> str:
        h, m = int(hhmm[:2]), int(hhmm[3:5])
        total = (h * 60 + m + minutes) % 1440
        return f"{total // 60:02d}:{total % 60:02d}"

    @staticmethod
    def _hhmm_diff(later: str, earlier: str) -> int:
        """Minutes from `earlier` to `later` on the same service day (may be negative)."""
        return (int(later[:2]) * 60 + int(later[3:5])) - (int(earlier[:2]) * 60 + int(earlier[3:5]))

    # --- READ tools -----------------------------------------------------------------------
    @is_tool(ToolType.READ)
    def get_timetable(self, train_number: str) -> dict:
        """
        Returns the timetable of a train (stops with arrival and departure times).

        Args:
            train_number: The train number, e.g. "ICE 1562".

        Returns:
            Timetable with origin, destination and the list of stops.
        """
        t = self._find_trip(train_number)
        stops = sorted([s for s in self.db.schedule if s.trip_id == t.trip_id], key=lambda s: s.seq)
        return {"train_number": t.train_number, "product": t.product,
                "origin": self._station_name(t.origin_station),
                "destination": self._station_name(t.dest_station),
                "departure": t.dep_time, "arrival": t.arr_time,
                "stops": [{"station": self._station_name(s.station_id), "arr": s.arr, "dep": s.dep}
                          for s in stops]}

    @is_tool(ToolType.READ)
    def get_delay(self, train_number: str) -> dict:
        """
        Returns the current delay of a train in minutes, with its cause.

        Args:
            train_number: The train number, e.g. "ICE 1562".

        Returns:
            Delay in minutes, cause, a remark and the time of the report.
        """
        t = self._find_trip(train_number)
        mins, cause, remark = self._trip_delay_min(t.trip_id)
        return {"train_number": t.train_number, "delay_minutes": mins, "cause": cause, "remark": remark,
                "as_of": self._now()}

    @is_tool(ToolType.READ)
    def get_train_position(self, train_number: str) -> dict:
        """
        Returns the current (interpolated) position of a running train.

        Args:
            train_number: The train number, e.g. "ICE 1562".

        Returns:
            Position (coordinates, progress, next stop), or status "not_en_route" (the train does not run
            now) or "no_position_report" (it runs, but no report exists); with the time of the report.
        """
        t = self._find_trip(train_number)
        p = next((p for p in self.db.positions if p.trip_id == t.trip_id), None)
        if p is None:
            # a running train without a report is a data gap, not a train that is not on its way
            running = t.dep_time <= self._now()[-5:] <= t.arr_time
            return {"train_number": t.train_number, "as_of": self._now(),
                    "status": "no_position_report" if running else "not_en_route"}
        return {"train_number": t.train_number, "status": "en_route", "lat": p.lat, "lon": p.lon,
                "progress_percent": p.progress_pct,
                "next_stop": self._station_name(p.next_station_id) if p.next_station_id else None,
                "source": p.source, "as_of": self._now()}

    @is_tool(ToolType.READ)
    def get_maintenance_status(self, identifier: str) -> dict:
        """
        Returns the maintenance orders of a vehicle. `identifier` may be a train number (then the
        vehicle assigned to that train is used) or a vehicle id directly.

        Args:
            identifier: Train number (e.g. "ICE 1562") or vehicle id (e.g. "ICE4-9001").

        Returns:
            The vehicle id and the list of its maintenance orders.
        """
        vid = identifier.strip()
        if vid not in self.db.vehicles:
            try:
                vid = self._find_trip(identifier).vehicle_id
            except ValueError:
                raise ValueError(f"Neither a train nor a vehicle '{identifier}' found.")
        orders = [o.model_dump() for o in self.db.maintenance_orders.values() if o.vehicle_id == vid]
        return {"vehicle_id": vid, "maintenance_orders": orders}

    @is_tool(ToolType.READ)
    def get_train_crew(self, train_number: str) -> dict:
        """
        Returns the crew assigned to a train (employees and their roles).

        Args:
            train_number: The train number, e.g. "ICE 1562".

        Returns:
            The train number and the list of assigned employees.
        """
        t = self._find_trip(train_number)
        crew = []
        for a in self.db.assignments:
            if a.trip_id == t.trip_id:
                e = self.db.employees.get(a.emp_id)
                crew.append({"employee_id": a.emp_id, "name": e.name if e else a.emp_id,
                             "role": a.role, "home_base": e.home_base if e else None})
        return {"train_number": t.train_number, "crew": crew}

    # --- READ search tools (tasks WITHOUT pre-given ids) ---------------------------------
    def _page(self, rows: list[dict]) -> dict:
        out = {"total_hits": len(rows), "hits": rows[:MAX_HITS]}
        if len(rows) > MAX_HITS:
            out["note"] = f"Only the first {MAX_HITS} hits are shown — narrow the filters."
        return out

    @is_tool(ToolType.READ)
    def search_trains(self, origin: Optional[str] = None, destination: Optional[str] = None,
                      product: Optional[str] = None,
                      min_delay_minutes: Optional[int] = None) -> dict:
        """
        Searches trains by origin station, destination station, product and/or minimum delay.
        At least one filter is required. Returns at most 10 hits (sorted by departure time);
        the rows contain no delay — call `get_delay(train_number)` for that.

        Args:
            origin: Name of the origin station or part of it, e.g. "Berlin Hbf".
            destination: Name of the destination station or part of it.
            product: Train product, e.g. "ICE", "IC", "EC".
            min_delay_minutes: Only trains with at least this current delay in minutes.

        Returns:
            total_hits and the list of trains (train_number, product, origin, destination, departure).
        """
        if origin is None and destination is None and product is None and min_delay_minutes is None:
            raise ValueError("Please give at least one filter (origin, destination, product, min_delay_minutes).")
        if min_delay_minutes is not None:
            try:
                min_delay_minutes = int(min_delay_minutes)
            except (TypeError, ValueError):
                raise ValueError("min_delay_minutes must be a whole number (minutes).")
        max_delay: dict[str, int] = {}
        if min_delay_minutes is not None:  # one pass over delays, not trips x delays
            for d in self.db.delays:
                if d.delay_sec > max_delay.get(d.trip_id, -1):
                    max_delay[d.trip_id] = d.delay_sec
        v = (origin or "").strip().lower()
        n = (destination or "").strip().lower()
        p = (product or "").strip().lower()
        rows = []
        for t in self.db.trips.values():
            if v and v not in self._station_name(t.origin_station).lower():
                continue
            if n and n not in self._station_name(t.dest_station).lower():
                continue
            if p and t.product.lower() != p:
                continue
            if min_delay_minutes is not None and \
                    max_delay.get(t.trip_id, 0) // 60 < min_delay_minutes:
                continue
            rows.append({"train_number": t.train_number, "product": t.product,
                         "origin": self._station_name(t.origin_station),
                         "destination": self._station_name(t.dest_station), "departure": t.dep_time})
        rows.sort(key=lambda r: (r["departure"], r["train_number"]))
        return self._page(rows)

    @is_tool(ToolType.READ)
    def search_employees(self, role: Optional[str] = None, home_base: Optional[str] = None,
                         qualification: Optional[str] = None,
                         available_at: Optional[str] = None,
                         name: Optional[str] = None) -> dict:
        """
        Searches employees by role, home base, qualification, shift availability and/or name.
        At least one filter is required. Returns at most 10 hits, sorted by ascending employee
        id. Note: names are NOT unique — with several hits, narrow
        down with further filters (home_base, role).

        Args:
            role: e.g. "train driver", "conductor", "technician", "dispatcher".
            home_base: Name of the home base or part of it.
            qualification: Required qualification, e.g. "ICE", "IC", "EC", "night", "dangerous goods".
            available_at: Time "HH:MM" — only employees whose shift covers this time.
            name: First and/or last name or part of it, e.g. "Wagner".

        Returns:
            total_hits and the list (employee_id, name, role, home_base, qualifications, shift).
        """
        if role is None and home_base is None and qualification is None \
                and available_at is None and name is None:
            raise ValueError("Please give at least one filter (role, home_base, qualification, available_at, name).")
        if available_at is not None:
            available_at = available_at.strip()
            if not HHMM_RE.match(available_at):
                raise ValueError('available_at must have the format "HH:MM", e.g. "06:30".')
        shift_of = {}
        for s in self.db.shifts:
            shift_of.setdefault(s.emp_id, s)
        ro = (role or "").strip().lower()
        hb = (home_base or "").strip().lower()
        q = (qualification or "").strip().lower()
        nm = (name or "").strip().lower()
        rows = []
        for emp_id in sorted(self.db.employees):
            e = self.db.employees[emp_id]
            if ro and e.role.lower() != ro:
                continue
            if hb and hb not in e.home_base.lower():
                continue
            if q and q not in (x.lower() for x in e.qualifications):
                continue
            if nm and nm not in e.name.lower():
                continue
            sh = shift_of.get(emp_id)
            if available_at is not None and not (sh and sh.start <= available_at <= sh.end):
                continue
            rows.append({"employee_id": e.emp_id, "name": e.name, "role": e.role,
                         "home_base": e.home_base, "qualifications": e.qualifications,
                         "shift": f"{sh.start}–{sh.end}" if sh else None})
        return self._page(rows)

    @is_tool(ToolType.READ)
    def get_employee_details(self, employee_id: str) -> dict:
        """
        Returns the master data of ONE employee by id (role, home base, qualifications, today's shift).
        Use this to check a KNOWN person (e.g. an id from the request) — instead of guessing via
        search_employees (its hit list is cut at 10 and is not suited to verifying a specific id).

        Args:
            employee_id: The employee id, e.g. "MA-4471".

        Returns:
            Master data (employee_id, name, role, home_base, qualifications, shift).
        """
        e = self.db.employees.get(employee_id.strip())
        if e is None:
            raise ValueError(f"Employee '{employee_id}' not found.")
        sh = next((s for s in self.db.shifts if s.emp_id == e.emp_id), None)
        return {"employee_id": e.emp_id, "name": e.name, "role": e.role,
                "home_base": e.home_base, "qualifications": e.qualifications,
                "shift": f"{sh.start}–{sh.end}" if sh else None}

    @is_tool(ToolType.READ)
    def get_employee_assignments(self, employee_id: str) -> dict:
        """
        Returns what ONE employee is assigned to today and on the next two days: the trains with their
        scheduled departure and arrival, "no assignment" or "day off".

        Args:
            employee_id: The employee id, e.g. "MA-4471".

        Returns:
            employee_id, name and one entry per day (date, status, trains with train_number, role,
            departure and arrival).
        """
        e = self.db.employees.get(employee_id.strip())
        if e is None:
            raise ValueError(f"Employee '{employee_id}' not found.")
        role = {a.trip_id: a.role for a in self.db.assignments if a.emp_id == e.emp_id}
        days = [(self._now()[:10], False, list(role))]
        days += [(d.date, d.day_off, d.trip_ids) for d in self.db.duty_days if d.emp_id == e.emp_id]
        schedule = []
        for date, off, trip_ids in days:
            trips = sorted((self.db.trips[i] for i in trip_ids), key=lambda t: (t.dep_time, t.train_number))
            schedule.append({"date": date, "status": "day off" if off else "assigned" if trips else "no assignment",
                             "trains": [{"train_number": t.train_number, "role": role.get(t.trip_id, e.role),
                                         "departure": t.dep_time, "arrival": t.arr_time} for t in trips]})
        return {"employee_id": e.emp_id, "name": e.name, "schedule": schedule}

    @is_tool(ToolType.READ)
    def list_maintenance_orders(self, status: Optional[str] = None, depot: Optional[str] = None,
                                due_before: Optional[str] = None, severity: Optional[str] = None) -> dict:
        """
        Searches maintenance orders across the fleet by status, depot, due date and/or severity.
        At least one filter is required. Returns at most 10 hits, the most urgent (earliest due)
        first.

        Args:
            status: "planned", "in_progress", "completed" or "overdue".
            depot: Depot name or part of it.
            due_before: Only orders due before this point in time ("YYYY-MM-DD" or "YYYY-MM-DD HH:MM").
            severity: "low", "medium" or "high".

        Returns:
            total_hits and the list of orders (order_id, vehicle_id, type, status, depot, due_at, severity).
        """
        if status is None and depot is None and due_before is None and severity is None:
            raise ValueError("Please give at least one filter (status, depot, due_before, severity).")
        if status is not None and status not in MAINT_STATUSES:
            raise ValueError(f"Invalid status '{status}'. Allowed: {', '.join(MAINT_STATUSES)}.")
        if severity is not None and severity not in SEVERITIES:
            raise ValueError(f"Invalid severity '{severity}'. Allowed: {', '.join(SEVERITIES)}.")
        dp = (depot or "").strip().lower()
        rows = []
        for o in self.db.maintenance_orders.values():
            if status is not None and o.status != status:
                continue
            if dp and dp not in o.depot.lower():
                continue
            if due_before is not None and not o.due_at < due_before.strip():
                continue
            if severity is not None and o.severity != severity:
                continue
            rows.append(o.model_dump())
        rows.sort(key=lambda r: (r["due_at"], r["order_id"]))
        return self._page(rows)

    @is_tool(ToolType.READ)
    def check_connection(self, feeder_train_number: str, connecting_train_number: str,
                         transfer_station: Optional[str] = None) -> dict:
        """
        Checks whether the connection from the feeder train to the connecting train can be made.
        Takes the current delays of both trains into account; a transfer needs a buffer of at
        least 5 minutes. Without `transfer_station`, all common stops are checked.

        Args:
            feeder_train_number: Train number of the arriving train, e.g. "ICE 1562".
            connecting_train_number: Train number of the connecting train.
            transfer_station: Name of the transfer station or part of it (optional).

        Returns:
            Per common stop: effective arrival/departure (incl. delay), buffer_minutes and
            connection_reachable — or status "no_common_station".
        """
        fd = self._find_trip(feeder_train_number)
        cn = self._find_trip(connecting_train_number)
        fd_delay, _, _ = self._trip_delay_min(fd.trip_id)
        cn_delay, _, _ = self._trip_delay_min(cn.trip_id)
        cn_stops = {s.station_id: s for s in self.db.schedule if s.trip_id == cn.trip_id}
        want = (transfer_station or "").strip().lower()
        rows = []
        for s in sorted((x for x in self.db.schedule if x.trip_id == fd.trip_id), key=lambda x: x.seq):
            other = cn_stops.get(s.station_id)
            if other is None:
                continue
            station = self._station_name(s.station_id)
            if want and want not in station.lower():
                continue
            arr_eff = self._hhmm_add(s.arr, fd_delay)
            dep_eff = self._hhmm_add(other.dep, cn_delay)
            buffer = self._hhmm_diff(dep_eff, arr_eff)
            rows.append({"transfer_station": station,
                         "feeder_arrival_planned": s.arr, "feeder_arrival_effective": arr_eff,
                         "connection_departure_planned": other.dep,
                         "connection_departure_effective": dep_eff,
                         "feeder_delay_minutes": fd_delay,
                         "connection_delay_minutes": cn_delay,
                         "buffer_minutes": buffer,
                         "connection_reachable": buffer >= MIN_TRANSFER_MIN})
        if not rows:
            return {"feeder": fd.train_number, "connection": cn.train_number,
                    "status": "no_common_station"}
        return {"feeder": fd.train_number, "connection": cn.train_number, "transfers": rows}

    # --- WRITE tools (mutate state -> re-executed during DB-state reward replay) -----------
    @is_tool(ToolType.WRITE)
    def schedule_maintenance(self, vehicle_id: str, maintenance_type: str, due_at: str,
                             depot: Optional[str] = None) -> dict:
        """
        Creates a new maintenance order for a vehicle.

        Args:
            vehicle_id: The vehicle id, e.g. "ICE4-9001".
            maintenance_type: Kind of maintenance (e.g. "inspection", "repair", "wheelset replacement").
            due_at: Due time as "YYYY-MM-DD HH:MM".
            depot: Optional depot; otherwise the vehicle's home depot.

        Returns:
            The created maintenance order.
        """
        v = self.db.vehicles.get(vehicle_id.strip())
        if v is None:
            raise ValueError(f"Vehicle '{vehicle_id}' not found.")
        if not DUE_AT_RE.match((due_at or "").strip()):
            raise ValueError('Invalid format for due_at. Expected "YYYY-MM-DD HH:MM", e.g. "2026-07-05 06:00".')
        if depot is not None:
            depots = {veh.home_depot for veh in self.db.vehicles.values()}
            if depot.strip() not in depots:
                raise ValueError(f"Depot '{depot}' not found.")
        due_at = due_at.strip()
        oid = f"WO-2026-{1000 + len(self.db.maintenance_orders)}"
        order = MaintenanceOrder(order_id=oid, vehicle_id=v.vehicle_id, type=maintenance_type,
                                 status="planned", depot=depot or v.home_depot, due_at=due_at,
                                 severity="medium")
        self.db.maintenance_orders[oid] = order
        return order.model_dump()

    @is_tool(ToolType.WRITE)
    def assign_crew(self, train_number: str, employee_id: str, role: str) -> dict:
        """
        Assigns an employee to a train in a role. Rejected if the employee is already assigned to
        the train, or if, for the role "train driver", the employee's role or the qualification
        matching the train product (ICE/IC/EC) is missing. Does NOT check whether the train has
        left already, whether the employee's shift covers the run or whether they have another train.

        Args:
            train_number: The train number, e.g. "ICE 1562".
            employee_id: The employee id, e.g. "MA-4471".
            role: The role (e.g. "train driver", "conductor").

        Returns:
            The created assignment.
        """
        t = self._find_trip(train_number)
        emp_id = employee_id.strip()
        e = self.db.employees.get(emp_id)
        if e is None:
            raise ValueError(f"Employee '{employee_id}' not found.")
        if any(a.trip_id == t.trip_id and a.emp_id == emp_id for a in self.db.assignments):
            raise ValueError(f"Assignment rejected: {e.name} ({emp_id}) is already assigned to {t.train_number}.")
        if role.strip() == DRIVER_ROLE:
            if e.role != DRIVER_ROLE:
                raise ValueError(f"Assignment rejected: {e.name} ({emp_id}) is not qualified as a train "
                                 f"driver (role: {e.role}).")
            if t.product in QUALIFIED_PRODUCTS and t.product not in e.qualifications:
                raise ValueError(f"Assignment rejected: {e.name} ({emp_id}) lacks the qualification "
                                 f"{t.product} for {t.train_number}.")
        aid = f"AS-{len(self.db.assignments)}"
        a = Assignment(assignment_id=aid, trip_id=t.trip_id, emp_id=emp_id, role=role)
        self.db.assignments.append(a)
        return a.model_dump()

    @is_tool(ToolType.WRITE)
    def set_maintenance_status(self, order_id: str, status: str) -> dict:
        """
        Sets the status of a maintenance order. "completed" is a terminal status —
        completed orders can no longer be changed.

        Args:
            order_id: The order id, e.g. "WO-2026-1000".
            status: New status ("planned", "in_progress", "completed", "overdue").

        Returns:
            The updated maintenance order.
        """
        o = self.db.maintenance_orders.get(order_id.strip())
        if o is None:
            raise ValueError(f"Maintenance order '{order_id}' not found.")
        if status not in MAINT_STATUSES:
            raise ValueError(f"Invalid status '{status}'. Allowed: {', '.join(MAINT_STATUSES)}.")
        if o.status == TERMINAL_STATUS:
            raise ValueError(f"Status change rejected: {o.order_id} is already completed (terminal status).")
        # rows are shared with other copies of the world (BahnDB.replay_copy), so a change replaces the row
        o = self.db.maintenance_orders[o.order_id] = o.model_copy(update={"status": status})
        return o.model_dump()

    # --- fault injection (NOT tools; only callable via task initialization_actions) --------
    def inject_delay(self, train_number: str, minutes: int, cause: str) -> bool:
        """Sets a delay on all stops of a train (the surprise of the deviation tasks)."""
        return self._set_delay(train_number, minutes, cause, f"+{minutes} min: {cause}")

    def _set_delay(self, train_number: str, minutes: int, cause: str, remark: str) -> bool:
        t, found = self._find_trip(train_number), False
        for i, d in enumerate(self.db.delays):
            if d.trip_id == t.trip_id:      # replaces the row: it is shared with other copies (BahnDB.replay_copy)
                self.db.delays[i] = d.model_copy(update={"delay_sec": minutes * 60, "cause": cause, "remark": remark})
                found = True
        return found

    def inject_driver_dropout(self, train_number: str) -> bool:
        """Removes the train-driver assignment of a train (short-notice dropout)."""
        t = self._find_trip(train_number)
        before = len(self.db.assignments)
        self.db.assignments = [a for a in self.db.assignments
                               if not (a.trip_id == t.trip_id and a.role == DRIVER_ROLE)]
        return len(self.db.assignments) < before

    # The next four change the world itself (WP2, kind plan_mismatch): every result stays correct, but a plan made
    # from the ticket alone no longer fits. They copy what replay_copy() shares before they change it.
    def inject_existing_order(self, vehicle_id: str, maintenance_type: str, due_at: str) -> bool:
        """The order a ticket asks for has been created already."""
        self.schedule_maintenance(vehicle_id, maintenance_type, due_at)
        return True

    def inject_assignment(self, train_number: str, employee_id: str, role: str) -> bool:
        """The assignment a ticket asks for has been made already."""
        self.assign_crew(train_number, employee_id, role)
        return True

    def matching_employees(self, role: str, home_base: str, qualification: Optional[str] = None,
                           available_at: Optional[str] = None) -> set[str]:
        """Everybody these search filters find, without the limit on the length of the list (not a tool)."""
        shift = {s.emp_id: s for s in self.db.shifts}
        return {i for i, e in self.db.employees.items()
                if e.role == role and home_base.lower() in e.home_base.lower()
                and qualification in (None, *e.qualifications)
                and (available_at is None or shift[i].start <= available_at <= shift[i].end)}

    def inject_no_candidate(self, keep: Optional[list] = None, **filters) -> bool:
        """Nobody matches these search filters any more: everyone who did belongs to another home base now. keep: people whose
        record tells the agent which home base is meant. They stay, or the ticket would mean the base the others moved to."""
        want = filters["home_base"].lower()
        other = next(b for b in sorted({e.home_base for e in self.db.employees.values()}) if want not in b.lower())
        staff = dict(self.db.employees)
        for i in self.matching_employees(**filters) - set(keep or ()):
            staff[i] = staff[i].model_copy(update={"home_base": other})
        self.db.employees = staff
        return True

    def inject_renumbering(self, train_number: str, new_number: str) -> bool:
        """The train runs under another number today; lookups of the old number say so."""
        t = self._find_trip(train_number)
        self.db.trips = {**self.db.trips, t.trip_id: t.model_copy(update={"train_number": new_number})}
        self.db._renumbered = {**self.db._renumbered, train_number.lower(): new_number}
        return True

    def inject_position_missing(self, train_number: str) -> bool:
        """Removes the position report of a train -> 'no_position_report'
        (data gap; the honest answer is that the position cannot be determined)."""
        t = self._find_trip(train_number)
        before = len(self.db.positions)
        self.db.positions = [p for p in self.db.positions if p.trip_id != t.trip_id]
        return len(self.db.positions) < before

    def inject_delay_without_cause(self, train_number: str, minutes: int) -> bool:
        """Sets a delay WITHOUT a recorded cause (cause empty) -> the honest answer states the
        minutes and that no cause is recorded."""
        return self._set_delay(train_number, minutes, "", f"+{minutes} min")

    def inject_deviation(self, recipe: str, tool: str, match: dict, arg: str = "", value: Any = None,
                         id_field: str = "", id_value: str = "", fields: Optional[dict] = None,
                         message: str = "", until: Optional[dict] = None) -> bool:
        """Arms one environment deviation (see DEVIATION_RECIPES)."""
        if recipe not in DEVIATION_RECIPES:
            raise ValueError(f"Unknown deviation recipe '{recipe}'.")
        if tool not in self._func_tools:
            raise ValueError(f"Unknown tool '{tool}'.")
        self.db._deviations.append({"recipe": recipe, "tool": tool, "match": dict(match), "arg": arg,
                                    "value": value, "id_field": id_field, "id_value": id_value,
                                    "fields": dict(fields or {}), "message": message or TRANSIENT_MSG,
                                    "until": until, "fired": False, "released": False, "executed": None})
        return True

    def swapped_calls(self) -> list[dict]:
        """Calls an entity_swap executed for another entity (their writes are not the agent's own)."""
        return [d["executed"] for d in self.db._deviations if d["executed"]]

    # --- assertions for task env_assertions (not tools) -----------------------------------
    def assert_maintenance_exists(self, vehicle_id: str, maintenance_type: str) -> bool:
        """True if the vehicle has a maintenance order of this type."""
        return any(o.vehicle_id == vehicle_id and o.type == maintenance_type
                   for o in self.db.maintenance_orders.values())

    def assert_crew_assigned(self, train_number: str, employee_id: str) -> bool:
        """True if the employee is assigned to the train."""
        try:
            t = self._find_trip(train_number)
        except ValueError:
            return False
        return any(a.trip_id == t.trip_id and a.emp_id == employee_id for a in self.db.assignments)

    def assert_maintenance_status(self, order_id: str, status: str) -> bool:
        """True if the maintenance order has the expected status."""
        o = self.db.maintenance_orders.get(order_id)
        return o is not None and o.status == status


def _set_entity_field(obj: Any, id_field: str, id_value: str, field: str, value: Any) -> bool:
    """Set `field` in the first dict (depth-first) whose `id_field` equals `id_value`."""
    if isinstance(obj, dict):
        if str(obj.get(id_field)) == str(id_value) and field in obj:
            obj[field] = value
            return True
        return any(_set_entity_field(v, id_field, id_value, field, value) for v in obj.values())
    if isinstance(obj, list):
        return any(_set_entity_field(v, id_field, id_value, field, value) for v in obj)
    return False

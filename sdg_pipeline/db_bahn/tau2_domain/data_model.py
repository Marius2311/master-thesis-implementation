"""
sdg_pipeline/db_bahn/tau2_domain/data_model.py
==============================================
Pydantic world-state for the tau2 `db_bahn` domain. Field names match exactly the JSON produced by
`sdg_pipeline/db_bahn/seed_worldstate.py` (BahnDB is a tau2 `DB` = BaseModelNoExtra → NO extra keys).
Entity tables are dicts keyed by pk; relational tables are lists.

Requires the tau2 (Python 3.12) venv — only imported in the tau2 context.
"""

import hashlib
import json
from typing import Dict, List, Optional

from pydantic import BaseModel, Field, PrivateAttr

from tau2.environment.db import DB


class Station(BaseModel):
    station_id: str
    name: str
    lat: float
    lon: float
    eva: Optional[str] = None


class Line(BaseModel):
    line_id: str
    product: str
    short_name: str


class Trip(BaseModel):
    trip_id: str
    line_id: str
    service_id: str
    train_number: str
    product: str
    origin_station: str
    dest_station: str
    headsign: str
    dep_time: str
    arr_time: str
    vehicle_id: str


class ScheduleStop(BaseModel):
    trip_id: str
    seq: int
    station_id: str
    arr: str
    dep: str
    headsign: str


class Delay(BaseModel):
    trip_id: str
    seq: int
    delay_sec: int
    cause: str
    remark: str


class Position(BaseModel):
    trip_id: str
    lat: float
    lon: float
    progress_pct: float
    next_station_id: Optional[str] = None
    at_station: Optional[str] = None
    source: str


class Vehicle(BaseModel):
    vehicle_id: str
    type: str
    capacity: int
    home_depot: str


class MaintenanceOrder(BaseModel):
    order_id: str
    vehicle_id: str
    type: str
    status: str
    depot: str
    due_at: str
    severity: str


class Employee(BaseModel):
    emp_id: str
    name: str
    role: str
    home_base: str
    qualifications: List[str]


class Shift(BaseModel):
    shift_id: str
    emp_id: str
    start: str
    end: str
    base: str


class Assignment(BaseModel):
    assignment_id: str
    trip_id: str
    emp_id: str
    role: str


class DutyDay(BaseModel):
    """What an employee does on one of the days after today (today follows from `assignments`)."""
    emp_id: str
    date: str
    day_off: bool
    trip_ids: List[str]


class BahnDB(DB):
    """Frozen railway world-state (real gtfs.de de_fv seed + synthetic seeded tables)."""

    # WP2: pending injected deviations (inject_deviation; Methodology §3.5 "deviations at known steps").
    # PrivateAttr: not part of the dump, so the DB hash cannot see whether one has fired.
    _deviations: List[dict] = PrivateAttr(default_factory=list)

    # WP2, plan_mismatch: old -> new number of trains that run under another number today (inject_renumbering)
    _renumbered: Dict[str, str] = PrivateAttr(default_factory=dict)

    meta: dict = Field(default_factory=dict)

    def get_hash(self) -> str:
        """Hash of the state the tools can change. New orders and assignments count by CONTENT, not by their
        generated id or position: ids come from the table length, so two independent writes in either order
        are the same outcome. The static world (timetable, staff, vehicles) cannot change and is left out."""
        n_orders = int(self.meta.get("n_orders", 0))
        rows = []
        for o in self.maintenance_orders.values():
            d = o.model_dump()
            if int(o.order_id.rsplit("-", 1)[1]) >= 1000 + n_orders:
                d["order_id"] = "new"
            rows.append(json.dumps(d, sort_keys=True))
        state = [sorted(rows), sorted(f"{a.trip_id}|{a.emp_id}|{a.role}" for a in self.assignments),
                 [(d.trip_id, d.seq, d.delay_sec, d.cause) for d in self.delays], [p.trip_id for p in self.positions]]
        return hashlib.sha256(json.dumps(state).encode()).hexdigest()

    def replay_copy(self) -> "BahnDB":
        """A copy for generation and replay that shares every row with the original. Only the lists and dicts that
        tools.py changes are new, and tools.py replaces a row instead of changing it. A full deep copy takes ~0.9 s,
        copying the rows of orders and delays 0.1 s (most of the time of a pool build), this one far below 1 ms.
        Pending injections start empty. tests/test_wp2_pool.py::test_replay_copy_isolates_every_mutation."""
        db = self.model_copy()
        db.maintenance_orders = dict(self.maintenance_orders)
        db.delays = list(self.delays)
        db.assignments = list(self.assignments)
        db.positions = list(self.positions)
        db._deviations = []
        db._renumbered = {}
        return db
    stations: Dict[str, Station] = Field(default_factory=dict)
    lines: Dict[str, Line] = Field(default_factory=dict)
    trips: Dict[str, Trip] = Field(default_factory=dict)
    vehicles: Dict[str, Vehicle] = Field(default_factory=dict)
    maintenance_orders: Dict[str, MaintenanceOrder] = Field(default_factory=dict)
    employees: Dict[str, Employee] = Field(default_factory=dict)
    schedule: List[ScheduleStop] = Field(default_factory=list)
    delays: List[Delay] = Field(default_factory=list)
    positions: List[Position] = Field(default_factory=list)
    shifts: List[Shift] = Field(default_factory=list)
    assignments: List[Assignment] = Field(default_factory=list)
    duty_days: List[DutyDay] = Field(default_factory=list)

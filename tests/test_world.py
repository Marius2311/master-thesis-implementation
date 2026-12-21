"""World data (seed_worldstate.py): the frozen world must not contradict itself or the domain rules (WP2).

Only an injected deviation may contradict anything the agent reads; a contradiction in the seeded data would
look like a deviation without a label. Runs on the generated db.json (skipped if it is not there).
"""

import json
from collections import Counter
from pathlib import Path

import pytest

from sdg_pipeline.db_bahn.seed_worldstate import SIM_DATE, SIM_NOW, off_shift_trips

DB = Path("data/raw/db_sandbox/db.json")
NOW = f"{SIM_DATE} {SIM_NOW[:5]}"
GATED = ("ICE", "IC", "EC")


@pytest.fixture(scope="module")
def db():
    if not DB.exists():
        pytest.skip("db.json not generated")
    return json.loads(DB.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def span(db):
    return {s["emp_id"]: (s["start"], s["end"]) for s in db["shifts"]}


def test_status_and_due_date_agree(db):
    bad = [o["order_id"] for o in db["maintenance_orders"].values()
           if (o["status"] == "overdue" and o["due_at"] >= NOW)
           or (o["status"] in ("planned", "in_progress") and o["due_at"] <= NOW)]
    assert not bad, f"{len(bad)} orders contradict their due date, e.g. {bad[:5]}"


def test_assigned_drivers_are_qualified(db):
    trips, emps = db["trips"], db["employees"]
    drivers = [a for a in db["assignments"] if a["role"] == "train driver"]
    assert drivers
    for a in drivers:
        product, emp = trips[a["trip_id"]]["product"], emps[a["emp_id"]]
        assert emp["role"] == "train driver"
        assert product not in GATED or product in emp["qualifications"], a


def test_nobody_is_twice_on_one_crew(db):
    n = Counter((a["trip_id"], a["emp_id"]) for a in db["assignments"])
    assert max(n.values()) == 1


def test_crews_are_on_shift_at_departure(db, span):
    """Exceptions are only trains that depart when no shift runs at all."""
    lo, hi = min(s for s, _ in span.values()), max(e for _, e in span.values())
    off = off_shift_trips(list(db["trips"].values()), db["shifts"], db["assignments"])
    for tid in off:
        dep = db["trips"][tid]["dep_time"]
        assert not lo <= dep <= hi, f"{db['trips'][tid]['train_number']} departs {dep} with an off-shift crew"
    assert len(off) <= 0.05 * len(db["trips"])


def test_enough_stand_ins_on_shift(db, span):
    """Every train inside the shift windows has at least five other suitable drivers on shift."""
    crew = {}
    for a in db["assignments"]:
        crew.setdefault(a["trip_id"], set()).add(a["emp_id"])
    drivers = [e for e in db["employees"].values() if e["role"] == "train driver"]
    lo, hi = min(s for s, _ in span.values()), max(e for _, e in span.values())
    for tid, t in db["trips"].items():
        if not lo <= t["dep_time"] <= hi:
            continue
        free = [e for e in drivers if e["emp_id"] not in crew[tid]
                and (t["product"] not in GATED or t["product"] in e["qualifications"])
                and span[e["emp_id"]][0] <= t["dep_time"] <= span[e["emp_id"]][1]]
        assert len(free) >= 5, t["train_number"]

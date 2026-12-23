"""World data (seed_worldstate.py): the frozen world must not contradict itself or the domain rules (WP2).

Only an injected deviation may contradict anything the agent reads; a contradiction in the seeded data would
look like a deviation without a label. Runs on the generated db.json (skipped if it is not there).
"""

import json
from collections import Counter
from pathlib import Path

import pytest

from sdg_pipeline.db_bahn.seed_worldstate import SHIFT_HOURS, SIM_DATE, SIM_NOW, off_shift_trips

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


def _overlap(runs):
    runs = sorted(runs)
    return any(b[0] < a[1] for a, b in zip(runs, runs[1:]))


def test_nobody_and_no_vehicle_is_on_two_trains_at_once(db):
    runs = {}
    for a in db["assignments"]:
        t = db["trips"][a["trip_id"]]
        runs.setdefault(a["emp_id"], []).append((t["dep_time"], t["arr_time"]))
    for t in db["trips"].values():
        runs.setdefault(t["vehicle_id"], []).append((t["dep_time"], t["arr_time"]))
    assert not [k for k, v in runs.items() if _overlap(v)]
    assert sum(len(v) > 1 for v in runs.values()) > 300


def test_crews_are_on_shift_for_the_whole_run(db):
    """Exceptions are only the few trains that run longer than a shift."""
    off = off_shift_trips(list(db["trips"].values()), db["shifts"], db["assignments"])
    for tid in off:
        t = db["trips"][tid]
        assert _minutes(t["arr_time"]) - _minutes(t["dep_time"]) > (SHIFT_HOURS - 1) * 60, t["train_number"]
    assert len(off) <= 0.03 * len(db["trips"])


def _minutes(t):
    return int(t[:2]) * 60 + int(t[3:])


def test_the_next_days_are_consistent(db):
    """Two entries per person, no train on a day off, and nobody on two trains at once."""
    assert len(db["duty_days"]) == 2 * len(db["employees"])
    for d in db["duty_days"]:
        assert not (d["day_off"] and d["trip_ids"])
        assert not _overlap([(db["trips"][t]["dep_time"], db["trips"][t]["arr_time"]) for t in d["trip_ids"]])


def test_somebody_is_free_for_almost_every_train(db, span):
    """Trains that have not left yet: for more than 9 of 10 a suitable driver is on duty for the whole run and has no other train."""
    busy = {}
    for a in db["assignments"]:
        t = db["trips"][a["trip_id"]]
        busy.setdefault(a["emp_id"], []).append((t["dep_time"], t["arr_time"]))
    drivers = [e for e in db["employees"].values() if e["role"] == "train driver"]
    ahead = [t for t in db["trips"].values() if t["dep_time"] >= SIM_NOW[:5]]
    none = [t["train_number"] for t in ahead if not any(
        (t["product"] not in GATED or t["product"] in e["qualifications"])
        and span[e["emp_id"]][0] <= t["dep_time"] and t["arr_time"] <= span[e["emp_id"]][1]
        and not any(t["dep_time"] < b and a < t["arr_time"] for a, b in busy.get(e["emp_id"], [])) for e in drivers)]
    # the rest are long runs: the tickets with a missing shift hour or "needs approval" come from them
    assert 0 < len(none) <= 0.1 * len(ahead), none

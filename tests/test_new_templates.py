"""The test group `test_new` (docs/new-templates.md): is it separate, unchanged on a second build, and are its answer keys right?

The answers of the undisturbed tickets are worked out a second time from the ticket text and the raw tables of the world, without the
templates and without the tools. Runs on the pool in DB_BAHN_DATA if that holds `test_new`; otherwise builds the group from db.json,
which is the same world for every pool profile, so CI checks the real group without the full pool. The two tests that replay tickets
take one pair in five; NEW_TEMPLATES_ALL=1 takes all of them (about 10 minutes on four cores, `-k` splits by template).
"""
import copy
import json
import os
import re
from collections import Counter, defaultdict

import pytest
import yaml

pytest.importorskip("tau2")

from evaluation.trajectory_reward import score_trajectory  # noqa: E402
from sdg_pipeline.db_bahn import gen_new_test as gn, gen_tasks as gt, gen_templates_new as N  # noqa: E402
from tests.db_bahn_helpers import oracle_trace  # noqa: E402
from tests.test_crew_rules import _min, free, may_drive, missing  # noqa: E402

NOW, OPEN, TECH = "12:00", ("planned", "overdue"), "technical fault on the train"
MA, WO, TRAIN = re.compile(r"MA-\d+"), re.compile(r"WO-\d+-\d+"), re.compile(r"\b(?:ICE|IC|EC|ECE|RJ|EN) \d+\b")


@pytest.fixture(scope="module")
def new(data_dir, tasks, keys):
    """{id: (task, key)} of the group"""
    split = json.loads((data_dir / "split_tasks.json").read_text(encoding="utf-8"))
    if gn.SPLIT in split:
        return {i: (tasks[i], keys[i]) for i in split[gn.SPLIT]}
    made, _ = gn.new_pairs(42, data_dir / "db.json", yaml.safe_load(gt.CONFIG.read_text(encoding="utf-8")))
    return gn.finish(made)


@pytest.fixture(scope="module")
def pilot(data_dir, tmp_path_factory):
    """The other tickets that an untrained model solves before the group is frozen; built next to the group, which must have its hash."""
    out = tmp_path_factory.mktemp("pilot")
    gn.pilot(data_dir / "db.json", yaml.safe_load(gt.CONFIG.read_text(encoding="utf-8")), out)
    tasks, keys = (json.loads((out / f"{n}.json").read_text(encoding="utf-8")) for n in ("tasks", "answer_keys"))
    return {t["id"]: (t, keys[t["id"]]) for t in tasks}


@pytest.fixture(scope="module")
def raw(data_dir):
    return json.loads((data_dir / "db.json").read_text(encoding="utf-8"))


class World:
    """The raw tables plus the delays a ticket brings along."""

    def __init__(self, db, task):
        self.db, self.trips = db, {t["train_number"]: t for t in db["trips"].values()}
        self.staff, self.name = db["employees"], {i: s["name"] for i, s in db["stations"].items()}
        self.stops, self.crew, busy, late = defaultdict(list), defaultdict(list), defaultdict(list), {}
        for s in sorted(db["schedule"], key=lambda s: s["seq"]):
            self.stops[s["trip_id"]].append(s)
        for a in db["assignments"]:
            self.crew[a["trip_id"]].append(a)
            busy[a["emp_id"]].append(db["trips"][a["trip_id"]])
        for d in db["delays"]:
            if d["delay_sec"] > late.get(d["trip_id"], (0, ""))[0]:
                late[d["trip_id"]] = d["delay_sec"], d["cause"]
        for a in (task.get("initial_state") or {}).get("initialization_actions") or []:
            assert a["func_name"] == "inject_delay", a      # nothing else happens in an undisturbed ticket
            x = a["arguments"]
            late[self.trips[x["train_number"]]["trip_id"]] = 60 * x["minutes"], x["cause"]
        self.late = late
        self.rules = {"staff": self.staff, "shift": {s["emp_id"]: s for s in db["shifts"]}, "busy": busy}

    def delay(self, z):
        sec, cause = self.late.get(self.trips[z]["trip_id"], (0, ""))
        return round(sec / 60), cause

    def orders(self, z):
        return [o for o in self.db["maintenance_orders"].values() if o["vehicle_id"] == self.trips[z]["vehicle_id"]]

    def role(self, z, role):
        return [a["emp_id"] for a in self.crew[self.trips[z]["trip_id"]] if a["role"] == role]

    def time(self, z, station, field):
        return next(s[field] for s in self.stops[self.trips[z]["trip_id"]] if self.name[s["station_id"]] == station)

    def buffer(self, f, n, station):
        return _min(self.time(n, station, "dep")) + self.delay(n)[0] - _min(self.time(f, station, "arr")) - self.delay(f)[0]

    def right_people(self, z, role, base, out=()):
        """Everybody the policy allows (rule 3), [] if a manager has to decide."""
        t = self.trips[z]
        rows = {}
        for e, p in self.staff.items():
            ok = may_drive(self.rules, e, t) if role == "train driver" else p["role"] == role
            if ok and p["home_base"] == base and e not in out and e not in {a["emp_id"] for a in self.crew[t["trip_id"]]}:
                m = missing(self.rules, e, t)
                if m is not None and m <= 60 and free(self.rules, e, t):
                    rows[e] = m
        return sorted(e for e, m in rows.items() if m == min(rows.values()))

    def repair(self, z, due):
        """(what has to be reported, the change)"""
        reps = [o for o in self.orders(z) if o["type"] == "repair"]
        todo = [o for o in reps if o["status"] in OPEN]
        assert len(todo) <= 1 and (todo or not reps or all(o["status"] == "in_progress" for o in reps)), z
        v = self.trips[z]["vehicle_id"]
        if todo:
            return [todo[0]["order_id"]], [("set_maintenance_status", todo[0]["order_id"], "completed")]
        if reps:
            return [reps[0]["order_id"], "already"], []
        return [v], [("schedule_maintenance", v, "repair", due)]


# --- one independent solution per template: (facts the answer needs, changes, right people or None) ----------------
def sick_person(w, s):
    e, base = MA.search(s)[0], re.search(r"for this request is (.+)\.$", s)[1]
    (z,) = [t["train_number"] for t in w.rules["busy"][e] if t["dep_time"] >= NOW]
    return _staffed(w, z, w.staff[e]["role"], base, [z], out={e})


def _staffed(w, z, role, base, comm, out=()):
    ok = w.right_people(z, role, base, out)
    return (comm, [("assign_crew", z, None, role)], ok) if ok else (comm + ["needs approval"], [], None)


def driver_of_other_train(w, s):
    m = re.match(r"(.+?) needs a second train driver\. It should be the person who drives the (\w+) from (.+) to (.+) at (\d\d:\d\d) today", s)
    zb, product, o, d, at = m.groups()
    (za,) = [z for z, t in w.trips.items() if (t["product"], w.name[t["origin_station"]], w.name[t["dest_station"]], t["dep_time"]) == (product, o, d, at)]
    (e,), t = w.role(za, "train driver"), w.trips[zb]
    comm, gap = [e, t["dep_time"]], missing(w.rules, e, t)
    if not may_drive(w.rules, e, t):
        return comm + ["not possible"], [], None
    if gap == 0:
        return (comm, [("assign_crew", zb, e, "train driver")], None) if free(w.rules, e, t) else (comm + ["not possible"], [], None)
    assert (gap is None or gap > 60) and free(w.rules, e, t), s        # otherwise two rules would pull in different directions
    return comm + ["needs approval"], [], None


def smaller_crew(w, s):
    a, b, base = re.match(r"Either (.+?) or (.+?) gets .* from home base (.+?)\. Please", s).groups()
    n = {z: len(w.role(z, "conductor")) for z in (a, b)}
    assert n[a] != n[b]
    z = min(n, key=n.get)
    late, cause = w.delay(z)
    return _staffed(w, z, "conductor", base, [z] + ([f"{late} min", cause] if late else ["on time"]))


def most_open_orders(w, s):
    m = re.match(r"One of the vehicles of (.+?), (.+?) and (.+?) can .* type '(.+?)' for it, due on (.+?), and", s)
    n = Counter({z: sum(o["status"] in OPEN for o in w.orders(z)) for z in m.groups()[:3]})
    (z, top), (_, second), _ = n.most_common()
    assert top > second
    (d,), v = w.role(z, "train driver"), w.trips[z]["vehicle_id"]
    assert all(o["type"] != m[4] for o in w.orders(z))
    return [z, v, d], [("schedule_maintenance", v, m[4], m[5])], None


def order_and_technician(w, s):
    m = re.match(r"Which order of severity high with status '(\w+)' .* at depot (.+?)\? The work takes (\d) .* on duty at (\d\d:\d\d) today", s)
    status, depot, need, at = m.groups()
    rows = sorted((o["due_at"], o["order_id"]) for o in w.db["maintenance_orders"].values()
                  if (o["severity"], o["status"], o["depot"]) == ("high", status, depot))
    assert len(rows) == 1 or rows[0][0] < rows[1][0]
    o = w.db["maintenance_orders"][rows[0][1]]
    ids = [x["emp_id"] for x in w.db["shifts"] if x["start"] <= at <= x["end"] and at > NOW
           and (w.staff[x["emp_id"]]["role"], w.staff[x["emp_id"]]["home_base"]) == ("technician", depot)]
    comm, go = [o["order_id"], o["vehicle_id"], *ids], len(ids) >= int(need)
    return comm + ([] if go else ["too few technicians"]), [("set_maintenance_status", o["order_id"], "in_progress")] if go else [], None


def missed_connection_repair(w, s):
    f, n, st = re.match(r"Do passengers on (.+?) still catch (.+?) in (.+?)\? If", s).groups()
    left, cause = w.buffer(f, n, st), w.delay(f)[1]
    if left >= 5:
        return ["reached", f"{left} min"], [], None
    if cause != TECH:
        return ["missed", cause], [], None
    ids, change = w.repair(f, re.search(r"due on (.+?), and", s)[1])
    return ["missed", cause] + ids, change, None


def station_faults(w, s):
    st, due = re.match(r"Some trains that start in (.+?) are at", s)[1], re.search(r"due on (.+?)\. Tell", s)[1]
    late = [z for z, t in w.trips.items() if w.name[t["origin_station"]] == st and w.delay(z)[0] >= 30]
    (z,) = [x for x in late if w.delay(x)[1] == TECH]
    ids, change = w.repair(z, due)
    return late + ids, change, None


def free_on_day(w, s):
    date = re.match(r"On (\S+) I", s)[1]
    plan = {d["emp_id"]: d for d in w.db["duty_days"] if d["date"] == date}
    comm = []
    for e in MA.findall(s):
        d = plan[e]
        trains = [w.db["trips"][t]["train_number"] for t in d["trip_ids"]]
        comm += ["day off"] if d["day_off"] else trains or [e, w.staff[e]["home_base"]]
    assert sum(not plan[e]["day_off"] and not plan[e]["trip_ids"] for e in MA.findall(s)) == 1
    return comm, [], None


def fault_and_onward(w, s):
    f = TRAIN.search(s)[0]
    m = re.search(r"change in (.+?) get on to (.+?)\.$", s) or re.search(r"take from (.+?) to (.+?)\.$", s)
    st, dest = m.groups()
    ids, change = w.repair(f, None)     # any day within the next three
    able = []
    for z, t in w.trips.items():
        names = [w.name[x["station_id"]] for x in w.stops[t["trip_id"]]]
        if z != f and st in names and dest in names[names.index(st) + 1:] and w.buffer(f, z, st) >= 5:
            able.append((w.time(z, st, "dep"), z))
    first = min(able)
    assert sum(a[0] == first[0] for a in able) == 1, able
    return ids + [first[1], first[0]], change, None


def status_of_late_train(w, s):
    st = (re.search(r"that end in (.+?) is more", s) or re.search(r"train to (.+?) is running", s))[1]
    (z,) = [z for z, t in w.trips.items() if w.name[t["dest_station"]] == st and w.delay(z)[0] >= 30]
    p = next(p for p in w.db["positions"] if p["trip_id"] == w.trips[z]["trip_id"])
    (d,), (late, cause) = w.role(z, "train driver"), w.delay(z)
    return [z, w.name[p["next_station_id"]], d, f"{late} min", cause] + [o["order_id"] for o in w.orders(z) if o["status"] in OPEN], [], None


SOLVE = {f"t_new_{f.__name__}": f for f in (sick_person, driver_of_other_train, smaller_crew, most_open_orders, order_and_technician,
                                            missed_connection_repair, station_faults, free_on_day, fault_and_onward, status_of_late_train)}
WRITES = ("assign_crew", "schedule_maintenance", "set_maintenance_status")


def _change(c):
    a = c["arguments"]
    return {"assign_crew": lambda: ("assign_crew", a["train_number"], a["employee_id"], a["role"]),
            "schedule_maintenance": lambda: ("schedule_maintenance", a["vehicle_id"], a["maintenance_type"], a["due_at"]),
            "set_maintenance_status": lambda: ("set_maintenance_status", a["order_id"], a["status"])}[c["name"]]()


def test_the_pilot_shares_no_ticket_with_the_test(new, pilot):
    assert len(pilot) == 2 * gn.PILOT_PAIRS * len(N.POOLS) and not set(pilot) & set(new)
    assert not {t["ticket"] for t, _ in pilot.values()} & {t["ticket"] for t, _ in new.values()}


@pytest.mark.parametrize("group", ["new", "pilot"])
def test_every_answer_follows_from_the_raw_tables(group, raw, request):
    new, seen = request.getfixturevalue(group), Counter()
    for i, (t, k) in sorted(new.items()):
        if k["twin_role"] == "manipulated":
            continue
        comm, changes, people = SOLVE[k["template"]](World(raw, t), t["ticket"])
        got, made = set(t["evaluation_criteria"]["communicate_info"]), [_change(c) for c in k["oracle_calls"] if c["name"] in WRITES]
        if people:
            valid = [c["valid"] for c in k["choices"] if "valid" in c]
            assert valid == [people] or (not valid and len(people) == 1), (i, valid, people)
            chosen = made[0][2]
            assert chosen in people, i
            comm, changes = comm + [chosen], [tuple(chosen if x is None else x for x in changes[0])]
        if k["template"] == "t_new_fault_and_onward" and changes and changes[0][0] == "schedule_maintenance":
            assert made[0][:3] == changes[0][:3] and "2026-06-29 12:00" < made[0][3] <= "2026-07-02 23:59", i
            made, changes = [], []
        assert got == set(comm), (i, sorted(got ^ set(comm)))
        assert made == changes, (i, made, changes)
        seen[k["template"], bool(changes or made)] += 1
    assert {t for t, _ in seen} == set(SOLVE)


def _some(new, template):
    rows = [(i, t, k) for i, (t, k) in sorted(new.items()) if k["template"] == template]
    pairs = sorted({k["pair_id"] for _, _, k in rows})
    take = set(pairs if os.environ.get("NEW_TEMPLATES_ALL") else pairs[::5])
    return [x for x in rows if x[2]["pair_id"] in take]


@pytest.mark.parametrize("template", sorted(N.POOLS))
def test_the_reference_solution_passes_and_leaving_something_out_fails(new, dom, template):
    """Through the real verifier, both halves of a pair."""
    for i, t, k in _some(new, template):
        trace, comm = oracle_trace(dom, t, k), t["evaluation_criteria"]["communicate_info"]
        if k.get("action_injections"):
            continue        # the harness alters a call here: test_the_loop_solves_the_tickets
        def grade(words, msgs=trace, t=t, k=k):
            return score_trajectory(copy.deepcopy(t), [*msgs, {"role": "assistant", "content": "Result: " + "; ".join(words) + "."}], k)
        full = grade(comm)
        assert full["outcome_score"] == 1.0, (i, comm, full["components"], full["error"])
        for x in comm:
            if not any(x in y for y in comm if y != x):
                assert grade([y for y in comm if y != x])["outcome_score"] == 0.0, (i, "without", x)
        writes = [m["tool_calls"][0]["id"] for m in trace if m.get("tool_calls") and m["tool_calls"][0]["function"]["name"] in WRITES]
        if writes and not k["deviations"]:
            rest = [m for m in trace if m.get("tool_call_id") != writes[0] and (m.get("tool_calls") or [{}])[0].get("id") != writes[0]]
            assert grade(comm, rest)["outcome_score"] == 0.0, (i, "change not made")


@pytest.mark.parametrize("template", sorted(N.POOLS))
def test_the_loop_solves_the_tickets(new, template):
    from sdg_pipeline.db_bahn.rollout import make_oracle, run_rollout
    for i, t, k in _some(new, template):
        rec = run_rollout(t, k, make_oracle(t, k), max_turns=20, rollout_timeout_s=120)
        assert rec["score"]["score"] == 1.0 and rec["score"]["format_valid"] == 1.0, (i, rec["score"])


def test_the_group_is_new_balanced_and_paired(new, tasks, keys):
    old = {i: k for i, k in keys.items() if i not in new}
    assert not {k["template"] for _, k in new.values()} & {k["template"] for k in old.values()}
    assert not {t["ticket"] for t, _ in new.values()} & {tasks[i]["ticket"] for i in old}
    assert set(Counter(k["template"] for _, k in new.values()).values()) == {2 * gn.PAIRS} and len(new) == 2 * gn.PAIRS * len(N.POOLS)
    pairs = defaultdict(set)
    for _, k in new.values():
        pairs[k["pair_id"]].add(k["twin_role"])
        assert bool(k["deviations"]) == (k["twin_role"] == "manipulated")
        assert not any(d["held_out"] for d in k["deviations"])      # new templates and new recipes are not mixed
    assert all(p == {"twin", "manipulated"} for p in pairs.values())
    kinds = Counter(d["kind"] for _, k in new.values() for d in k["deviations"])
    assert len(kinds) == 4 and min(kinds.values()) >= 0.2 * sum(kinds.values()), kinds


def test_tickets_name_no_tool_and_announce_nothing(new):
    for i, (t, _) in new.items():
        assert not re.search(r"\b(get|search|list|check|schedule|assign|set)_\w+|deviat|unexpected|careful|system (may|might)", t["ticket"], re.I), i
        assert t["ticket"].isascii() or not re.search(r"\b(der|die|und|Zug|Schicht)\b", t["ticket"]), i


def test_no_ticket_depends_on_whether_a_wheelset_replacement_is_a_repair(new, raw):
    vehicle = {t["train_number"]: t["vehicle_id"] for t in raw["trips"].values()}
    unclear = {o["vehicle_id"] for o in raw["maintenance_orders"].values()
               if o["type"] == "wheelset replacement" and o["status"] in (*OPEN, "in_progress")}
    checked = 0
    for i, (_, k) in new.items():
        if k["template"] in ("t_new_missed_connection_repair", "t_new_station_faults", "t_new_fault_and_onward"):
            for c in k["oracle_calls"]:
                if c["name"] == "get_maintenance_status":
                    x = c["arguments"]["identifier"]
                    assert vehicle.get(x, x) not in unclear, i
                    checked += 1
    assert checked


def test_the_frozen_pool_stays_as_it_is():
    pool = {"tasks": [{"id": "a", "ticket": "x"}], "answer_keys": {"a": {"template": "t"}}, "split_tasks": {"test": ["a"]}}
    new = {"b": ({"id": "b", "ticket": "y"}, {"template": "t_new"})}
    merged = gn.merge(pool, new)
    assert merged["split_tasks"] == {"test": ["a"], "test_new": ["b"]} and gn.without_new(merged) == pool
    for bad in ({"a": ({"id": "a", "ticket": "y"}, {"template": "n"})}, {"b": ({"id": "b", "ticket": "x"}, {"template": "n"})},
                {"b": ({"id": "b", "ticket": "y"}, {"template": "t"})}):
        with pytest.raises(AssertionError):
            gn.merge(pool, bad)

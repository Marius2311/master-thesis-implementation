"""WP2 acceptance on the generated pool: twin pairs, deviation labels, splits (brief §6 WP2; O2, O8, D4).

Runs on whatever pool DB_BAHN_DATA points to (skipped without one). Expensive checks (label replay, oracle
rollouts) run on a deterministic sample per template, the structural ones on the whole pool."""

import copy
import json
from collections import Counter, defaultdict

import pytest

pytest.importorskip("tau2")

from sdg_pipeline.db_bahn import deviations as dv  # noqa: E402

SPLITS = ("test", "dev", "rl_train", "sft_train")


@pytest.fixture(scope="module")
def splits(data_dir):
    p = data_dir / "split_tasks.json"
    if not p.exists():
        pytest.skip("split_tasks.json missing")
    return json.loads(p.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def wp2(keys):
    if not all("twin_role" in k for k in keys.values()):
        pytest.skip("pool predates WP2 (no twin labels) — regenerate with gen_tasks.py")
    return keys


@pytest.fixture(scope="module")
def pairs(wp2):
    by = defaultdict(dict)
    for tid, k in wp2.items():
        if k["twin_role"] != "none":
            by[k["pair_id"]][k["twin_role"]] = tid
    return dict(by)


@pytest.fixture(scope="module")
def master(data_dir):
    from sdg_pipeline.db_bahn.tau2_domain.data_model import BahnDB
    return BahnDB.load(str(data_dir / "db.json"))


def _sample(pairs, keys, per_template=3):
    by_tpl = defaultdict(list)
    for pid in sorted(pairs):
        by_tpl[keys[pid]["template"]].append(pid)
    return [pid for tpl in sorted(by_tpl) for pid in by_tpl[tpl][:per_template]]


# --- structure (whole pool) ------------------------------------------------------------------------
def test_every_labelled_task_has_exactly_one_twin(wp2, pairs):
    for tid, k in wp2.items():
        if k["deviations"]:
            assert k["twin_role"] == "manipulated", tid
        if k["twin_role"] == "twin":
            assert not k["deviations"], tid
    for pid, members in pairs.items():
        assert set(members) == {"manipulated", "twin"}, (pid, members)
        assert pid in members.values()
    roles = Counter(k["twin_role"] for k in wp2.values())
    assert roles["manipulated"] == roles["twin"] == len(pairs)


def test_twins_land_in_the_same_split_and_splits_are_clean(wp2, splits, pairs):
    assert "heldout_eval" not in splits
    where = {}
    for name in SPLITS:
        for tid in splits[name]:
            assert tid not in where, f"{tid} in {where.get(tid)} and {name}"
            where[tid] = name
    assert set(where) == set(wp2)
    for pid, m in pairs.items():
        assert where[m["manipulated"]] == where[m["twin"]], pid
    assert set(splits["bakeoff_dev"]) <= set(splits["dev"])
    templates = {k["template"] for k in wp2.values()}
    for name in SPLITS:
        assert {wp2[t]["template"] for t in splits[name]} == templates, f"template missing in {name}"


def test_injected_twins_differ_only_in_the_injection(tasks, wp2, pairs):
    """An environment-injected pair: identical ticket and criteria; the manipulated task adds exactly one
    injection, one recovery call on the reference path and, for a swapped write, the stray gold write."""
    for pid, m in pairs.items():
        mt, tt = tasks[m["manipulated"]], tasks[m["twin"]]
        mk, tk = wp2[m["manipulated"]], wp2[m["twin"]]
        if not m["manipulated"].endswith("__dev"):
            continue
        assert mt["ticket"] == tt["ticket"]
        mi = (mt.get("initial_state") or {}).get("initialization_actions") or []
        ti = (tt.get("initial_state") or {}).get("initialization_actions") or []
        assert mi[:-1] == ti and mi[-1]["func_name"] in ("inject_deviation", "inject_transient_fault"), pid
        a = copy.deepcopy(mt["evaluation_criteria"]); b = copy.deepcopy(tt["evaluation_criteria"])
        stray = [x for x in a.get("actions") or [] if str(x.get("action_id", "")).endswith("_stray")]
        a["actions"] = [x for x in a.get("actions") or [] if x not in stray] or b.get("actions")
        assert a == b and len(stray) <= 1, pid
        assert len(mk["oracle_calls"]) == len(tk["oracle_calls"]) + 1, pid
        drop = {"deviations", "twin_role", "oracle_calls", "expected_calls", "injected"}
        assert {f: v for f, v in mk.items() if f not in drop} == {f: v for f, v in tk.items() if f not in drop}, pid


def test_all_three_kinds_are_represented(wp2):
    kinds = Counter(lab["kind"] for k in wp2.values() for lab in k["deviations"])
    assert set(kinds) == {"failure", "departure", "wrong_state"}, kinds


# --- labels (sample, replayed independently) ------------------------------------------------------
def test_labels_hold_on_replay(master, tasks, wp2, pairs):
    """The deviation fires at its trigger, is detectable from the stated evidence at its detect step, and
    the twin path shows none."""
    for pid in _sample(pairs, wp2):
        m = pairs[pid]
        probs = dv.check_labels(master, tasks[m["manipulated"]], wp2[m["manipulated"]],
                                twin=(tasks[m["twin"]], wp2[m["twin"]]))
        assert not probs, (pid, probs)


def test_a_planted_wrong_label_is_caught(master, tasks, wp2, pairs):
    """The label check is a measurement instrument: shifting a label by one step must be detected."""
    caught = 0
    for pid in _sample(pairs, wp2, 1):
        m = pairs[pid]
        k = copy.deepcopy(wp2[m["manipulated"]])
        lab = k["deviations"][0]
        if lab["trigger"]["oracle_step"] == lab["detect_oracle_step"] == len(k["oracle_calls"]):
            continue
        lab["trigger"]["oracle_step"] += 1
        lab["detect_oracle_step"] += 1
        caught += bool(dv.check_labels(master, tasks[m["manipulated"]], k))
    assert caught >= 3


# --- the oracle solves both twins and its checks follow the labels -------------------------------
def test_oracle_solves_both_twins_with_checks_at_the_labelled_steps(tasks, wp2, pairs):
    from agent_format.parser import parse_trace
    from sdg_pipeline.db_bahn.rollout import make_oracle, run_rollout
    for pid in _sample(pairs, wp2, 2):
        for role, tid in sorted(pairs[pid].items()):
            t, k = tasks[tid], wp2[tid]
            rec = run_rollout(t, k, make_oracle(t, k), max_turns=20, rollout_timeout_s=120)
            assert rec["score"]["score"] == 1.0, (tid, rec["score"])
            tr = parse_trace(rec["messages"])
            assert tr.format_valid, (tid, tr.format_errors)
            dev_steps = sorted(c.step for c in tr.checks if c.verdict == "deviation")
            assert dev_steps == sorted(lab["detect_oracle_step"] for lab in k["deviations"]), (tid, dev_steps)
            assert [c.kind for c in tr.checks if c.verdict == "deviation"] == \
                [lab["kind"] for lab in sorted(k["deviations"], key=lambda x: x["detect_oracle_step"])], tid


def test_no_wrong_state_on_write_results(wp2):
    """A corrupted write echo has no coherent recovery (redoing the write duplicates it): never generated."""
    for tid, k in wp2.items():
        for lab in k["deviations"]:
            if lab["kind"] == "wrong_state":
                assert lab["trigger"]["tool"] not in dv.WRITE_TOOLS, tid


def test_candidates_never_corrupt_a_write_echo(master, tasks, wp2):
    pools = dv.ValuePools(master, 42)
    checked = 0
    for tid in sorted(wp2):
        k = wp2[tid]
        if k["twin_role"] != "twin" or not any(c["name"] in dv.WRITE_TOOLS for c in k["oracle_calls"]):
            continue
        for cand in dv.candidates(master, pools, tasks[tid], k)["wrong_state"]:
            assert cand["lazy_corrupt"][1]["name"] not in dv.WRITE_TOOLS, tid
        checked += 1
        if checked >= 20:
            break
    assert checked


def test_replay_copy_isolates_every_mutation(master):
    """replay_copy shares the static world; every mutation the tools and injections can make must stay in
    the copy and leave the master (and a second copy) untouched."""
    from sdg_pipeline.db_bahn.tau2_domain.tools import BahnTools
    before = master.get_hash()
    a, b = BahnTools(master.replay_copy()), BahnTools(master.replay_copy())
    trip = sorted(master.trips.values(), key=lambda t: t.trip_id)[0]
    a.inject_delay(trip.train_number, 45, "signal fault")
    a.inject_driver_dropout(trip.train_number)
    a.inject_position_missing(trip.train_number)
    order = next(o for o in sorted(master.maintenance_orders.values(), key=lambda o: o.order_id)
                 if o.status != "completed")
    a.set_maintenance_status(order.order_id, "overdue" if order.status != "overdue" else "planned")
    a.schedule_maintenance(order.vehicle_id, "inspection", "2026-07-08 08:00")
    a.inject_transient_fault("get_delay")
    a.inject_deviation("entity_swap", "get_delay", {}, arg="train_number", value=trip.train_number)
    assert master.get_hash() == before == b.db.get_hash() != a.db.get_hash()
    assert not master._transient and not master._deviations and not b.db._deviations

"""
sdg_pipeline/db_bahn/gen_tasks.py
=================================
Template-based task generation for the tau2 `db_bahn` domain (English since WP0; see translation_map.py).
Every task ships its own machine-checkable ANSWER-KEY (KAG principle):

  - ACTION tasks -> `evaluation_criteria.actions` (reference write calls, replayed by tau2 to derive the
    target DB hash) + `env_assertions` (assert_* methods). reward_basis = [DB, ENV_ASSERTION].
  - INFO tasks   -> expected facts COMPUTED by running the real domain tools on a fresh DB copy
    (post fault-injection), stored in answer_keys.json for the tool-grounding checker, plus
    a few distinctive `communicate_info` substrings. reward_basis = [COMMUNICATE].

Wave-2 design (2026-07-08, supersedes the archived wave 1):
  - 26 templates: 10 polished easy/mid singles+chains, 16 hard ones — search tasks WITHOUT pre-given
    ids (search_trains / search_employees / list_maintenance_orders), 3-4-tool chains, conditional writes,
    and RUNTIME faults (a WRITE tool rejects: wrong role/qualification, duplicate, terminal status).
  - Uniform answer-key schema for every task: kind, template, injected,
    fault in {none, state, runtime, state+runtime}, expected_tools, expected_calls,
    oracle_calls (the exact valid-path calls — drives rollout.py's oracle), facts.
  - Search->write determinism: tickets pin the choice via "the smallest employee id counts"
    (matches the tools' deterministic sort) or the generator verifies 1-3 hits; the DB-hash reward
    pins the exact entity either way. Rejected attempts are NEVER in reference actions (they do not
    mutate state, so the gold hash stays clean).

Scenario injections (inject_delay, inject_driver_dropout, …) via `initial_state.initialization_actions`
are TASK CONTENT: the ticket asks about them, a correct plan expects them, so they are no deviation.
The ticket-steered rejections of `runtime` templates whose reference path avoids the rejected call are
deviations only if the agent causes them (labelled by WP3's replay rule, D7).

Deviations at known steps and twins (WP2; Methodology §3.5, O2, O8; sdg_pipeline/db_bahn/deviations.py):
  - every answer key carries `deviations` (labels: kind, trigger step + match, detect step, evidence,
    impact), `twin_role` (manipulated | twin | none) and `pair_id`;
  - a task whose reference path itself fails (ticket-steered, transient) is labelled and paired with a
    twin: a template variant (TWIN_TEMPLATES, twin=True) or, for transient errors, the task without them;
  - --pair-rate of the clean tasks get ONE injected deviation (failure / departure / wrong_state); the
    clean task is the twin. Every pair is re-checked by deviations.check_labels — any problem HARD-FAILs.

Determinism: entity sampling, injections, deviation picks and splits via sha256-seeded RNG (same helper
as seed_worldstate); task ids are content-derived (template__entity__nr, +"__dev" / "__twin"), NOT uuids
-> byte-identical re-runs (tests/test_wp2_determinism.py).
Splits (D4): per template over GROUPS (a twin pair is one group, so both twins share a split): test /
dev / rl_train / sft_train with fixed group counts; bakeoff_dev = one task per template from dev. Every
decision uses dev, test only the final evaluation. Disjointness, completeness, twin co-location and
template coverage are HARD-FAIL-checked before writing. rl_train is the GRPO reserve, never rolled out
for SFT.

Run inside the tau2 venv (needs tau2 + the domain):
    PYTHONPATH=. <tau2-venv>/bin/python sdg_pipeline/db_bahn/gen_tasks.py --seed 42
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Callable, NamedTuple, Optional

from sdg_pipeline.db_bahn.seed_worldstate import rng
from sdg_pipeline.db_bahn.gen_tasks_lib import Gen
from sdg_pipeline.db_bahn.tau2_domain.environment import DATA_DIR, DB_PATH
from sdg_pipeline.db_bahn.gen_templates_easy import (
    t_action_crew, t_action_maintenance, t_action_maintenance_status, t_action_replacement,
    t_info_arrival, t_info_crew, t_info_delay, t_info_employee, t_info_maintenance, t_info_position)
from sdg_pipeline.db_bahn.gen_templates_hard import (
    t_action_crew_duplicate, t_action_dangerous_goods, t_action_inspection_conditional,
    t_action_maintenance_batch, t_action_maintenance_search, t_action_overdue,
    t_action_reinforcement, t_action_replacement_qualification, t_action_status_conflict,
    t_info_arrival_search, t_info_delay_search, t_info_employee_search, t_info_maintenance_depot,
    t_info_shift_check, t_info_train_full_status, t_info_train_search_status)
from sdg_pipeline.db_bahn.gen_templates_wave3 import (
    t_action_batch_conflict, t_action_batch_list, t_action_cascade, t_action_double_fault,
    t_action_iteration_replacement, t_action_shared_vehicle_maintenance, t_action_status_report,
    t_info_aggregation, t_info_batch_delay, t_info_batch_phantom, t_info_connection,
    t_info_data_gap, t_info_employee_refine, t_info_iteration_conditional, t_info_name_search,
    t_info_order_refine, t_info_partially_done, t_info_shared_vehicle, t_info_transient,
    t_refusal_infeasible, t_refusal_nonexistent, t_refusal_policy)
from sdg_pipeline.db_bahn import deviations as dv
from sdg_pipeline.db_bahn.translation_map import TEMPLATES_REV, english_task_id


# ---------------------------------------------------------------------------------------
# registry — one Spec per template; n is the per-template target (dedup + eligibility discount)
# ---------------------------------------------------------------------------------------
class Spec(NamedTuple):
    fn: Callable
    pool: str
    n: int
    injectable: Optional[bool]        # True = prob fault_rate, False = never, None = always
    fault_rate: Optional[float] = None  # per-template override; None -> --fault-rate


TEMPLATES = [
    # wave-2.5 n-table (validated by exact seeder+generator replication, 2026-07-11):
    # target T ~= 10.5k with multi-tool (>=3 calls) >= 50% and fault 38-42%. n is a SOFT cap —
    # pool-capped templates carry a generous n to harvest their full eligible ceiling
    # (actual = min(n, eligible)); n-capped templates carry the calibrated exact value.
    # easy/mid tier (1-2 calls; deliberately bounded so the easy tier can't drown the mix)
    Spec(t_info_delay, "trips", 250, True),
    Spec(t_info_position, "trips_pos", 300, False),               # pool-capped ~245
    Spec(t_info_arrival, "trips_pos", 300, True),                 # pool-capped ~245 (3 calls!)
    Spec(t_info_maintenance, "trips_orders", 450, False),
    Spec(t_info_crew, "trips_driver", 300, False),
    Spec(t_info_employee, "employees", 300, False),            # NEW (A1): lookup-by-ID gold path
    Spec(t_action_maintenance, "trips", 400, False),
    Spec(t_action_crew, "trips_driver", 300, False),
    Spec(t_action_maintenance_status, "trips_orders", 450, False),
    Spec(t_action_replacement, "trips_driver", 250, None),
    # hard tier — the 3-4-call templates carry the >=50% multi-tool target,
    # so their n sits at/above their eligible ceilings (wave-2.5 recalibration)
    Spec(t_info_train_search_status, "trips_pos_route", 250, True),   # pool-capped ~181
    Spec(t_info_delay_search, "trips", 999, None),           # gate-capped ~890
    Spec(t_info_employee_search, "emp_filter_combos", 300, False),
    Spec(t_info_shift_check, "trips_driver", 450, False),
    Spec(t_info_maintenance_depot, "order_filter_combos", 150, False),
    Spec(t_info_train_full_status, "trips_full_status", 300, True),       # pool-capped ~221
    Spec(t_info_arrival_search, "trips_route_page", 999, True),    # pool-capped ~852
    Spec(t_action_replacement_qualification, "trips_driver", 1100, None),        # eligibility-capped ~1030
    Spec(t_action_crew_duplicate, "trips_driver", 180, False),
    Spec(t_action_reinforcement, "trips", 1100, False),            # pool-capped ~1070
    Spec(t_action_maintenance_search, "trips_route_page", 999, None),  # pool-capped ~852
    Spec(t_action_inspection_conditional, "trips", 800, True, 0.5),   # eligibility-capped ~705
    Spec(t_action_overdue, "trips_veh_overdue", 250, False),   # pool-capped ~136
    Spec(t_action_status_conflict, "trips_veh_conflict", 120, False),   # pool-capped ~57
    Spec(t_action_maintenance_batch, "trips_veh_2open", 250, False),         # pool-capped ~121
    Spec(t_action_dangerous_goods, "trips_driver_ungated_product", 100, False), # pool-capped ~88 (GTFS-fix)
    # wave-3 hardening tier (2026-07-18): the mechanics the SFT data never demanded —
    # parallel/batch, iteration over hits, aggregation, refusal, cascades, Umlauf ambiguity,
    # >10-hit refinement, data gaps, transfer logic, transient errors, ambiguous names
    # S5-corridor rebalance (2026-07-18): the three IN-CORRIDOR classes (base 6-42%) carry the
    # real learning signal -> harvest their full pools; the easy-for-base classes stay at their
    # calibrated n as style/format carriers (think, parallel, refusal wording, retry policy).
    Spec(t_info_batch_delay, "trips_batch3", 300, None),
    Spec(t_action_batch_list, "order_combos_batch", 999, False),           # pool-capped ~405 (CORRIDOR 42%)
    Spec(t_info_iteration_conditional, "station_iter_groups", 999, None),    # pool-capped, window 3-10 (CORRIDOR 6%)
    Spec(t_info_aggregation, "trips_batch3", 250, None),
    Spec(t_refusal_nonexistent, "trips", 150, False),
    Spec(t_refusal_infeasible, "trips", 150, False),
    Spec(t_refusal_policy, "trips_veh_completed", 200, False),       # pool-capped ~185
    Spec(t_action_cascade, "trips_driver", 200, None),
    Spec(t_info_shared_vehicle, "trips_same_vehicle", 250, False),      # pool-capped ~276
    Spec(t_info_employee_refine, "emp_refine_combos", 300, False),
    Spec(t_info_order_refine, "order_refine_combos", 400, False),          # (CORRIDOR 39%)
    Spec(t_info_data_gap, "trips_pos", 200, None),
    Spec(t_info_connection, "connection_pairs", 300, True, 0.5),
    Spec(t_info_partially_done, "trips_driver", 200, True),
    Spec(t_info_name_search, "employees_common_name", 250, False),        # pool-capped ~304
    Spec(t_info_transient, "trips_pos", 150, None),
    # wave-3.5 tier (2026-07-18): conjunction tickets (multiplicative hardness) + depth
    # compositions — where the corridor measurement located the real base-4B weakness
    Spec(t_action_status_report, "trips_pos_driver", 250, True),
    Spec(t_action_batch_conflict, "order_batch_conflict", 200, False),
    Spec(t_info_batch_phantom, "trips_batch3", 200, None),
    Spec(t_action_iteration_replacement, "station_iter_groups", 999, None),   # pool-capped ~60-75
    Spec(t_action_double_fault, "trips_driver", 250, None),
    Spec(t_action_shared_vehicle_maintenance, "veh_pairs_mixed", 250, False),
]


# templates whose reference path itself contains a failing call steered by the ticket (a non-existent
# train, rejected proposals, a terminal order): their twin is a template variant (twin=True) in which the
# manipulated element is a valid one (WP2, O8). Transient-error templates get a generic twin instead.
TWIN_TEMPLATES = {t_refusal_nonexistent, t_info_batch_phantom, t_action_batch_conflict, t_action_cascade}


# pools whose entity key is a filter combo or station group built from translated values: their task
# ids carry legacy vocabulary tokens that english_task_id() maps (all other entities are proper names)
_TOKEN_POOLS = {"emp_filter_combos", "order_filter_combos", "order_combos_batch", "emp_refine_combos",
                "order_refine_combos", "order_batch_conflict", "station_iter_groups"}


def _to_english(tasks: list, keys: dict):
    """Rename legacy task ids and template names to English, after every draw has been made on the
    legacy strings. Returns the id map. HARD-FAILs if the renaming is not one-to-one."""
    token_tpls = {TEMPLATES_REV[s.fn.__name__] for s in TEMPLATES if s.pool in _TOKEN_POOLS}
    eng_of_tpl = {TEMPLATES_REV[s.fn.__name__]: s.fn.__name__ for s in TEMPLATES}
    ren = {t["id"]: english_task_id(t["id"], keys[t["id"]]["template"] in token_tpls) for t in tasks}
    assert len(set(ren.values())) == len(ren), "HARD-FAIL: English task ids are not unique"
    for t in tasks:
        t["id"] = ren[t["id"]]
    new_keys = {}
    for old_id, k in keys.items():
        k["template"] = eng_of_tpl[k["template"]]
        new_keys[ren[old_id]] = k
    return tasks, new_keys, ren


def main():
    ap = argparse.ArgumentParser(description="Generate db_bahn tasks with answer keys, deviation labels and twins")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fault-rate", type=float, default=0.35,
                    help="share of scenario injections (delay etc.) in injectable templates — task content")
    ap.add_argument("--pair-rate", type=float, default=0.35,
                    help="share of clean tasks that get an injected deviation + twin (WP2, O8)")
    ap.add_argument("--n-bakeoff", type=int, default=len(TEMPLATES))
    # UNIFORM per-template group counts (a twin pair is one group). Every decision uses dev (D4);
    # test is touched only by the final evaluation.
    ap.add_argument("--n-test-per-template", type=int, default=10)
    ap.add_argument("--n-dev-per-template", type=int, default=10)
    ap.add_argument("--n-rl-per-template", type=int, default=20,
                    help="GRPO task reserve (from train) — disjoint from SFT, never rolled out for SFT")
    ap.add_argument("--out-dir", default=str(DATA_DIR))
    args = ap.parse_args()

    g = Gen(DB_PATH, args.seed)
    out_dir = Path(args.out_dir)

    tasks, keys, seen = [], {}, set()
    twins_legacy: dict[str, tuple[dict, dict]] = {}
    stats = Counter()
    for spec in TEMPLATES:
        # LEGACY template name: the seed material of every draw below (translation_map, WP0). The
        # English name replaces it only when the files are written.
        tname = TEMPLATES_REV[spec.fn.__name__]
        pool = g.pool(spec.pool)
        order = rng(args.seed, "pool", tname).sample(range(len(pool)), len(pool))
        made = 0
        for j in order:
            if made >= spec.n:
                break
            item = pool[j]
            # trips -> train_number; employees -> emp_id; combos and groups -> .key (legacy strings)
            entity = getattr(item, "train_number", None) or getattr(item, "emp_id", None) or item.key
            dedup_key = (tname, entity)
            if dedup_key in seen:  # unique (template, primary entity)
                stats["near_dup_skipped"] += 1
                continue
            if spec.injectable is None:
                inject = True
            elif spec.injectable:
                rate = spec.fault_rate if spec.fault_rate is not None else args.fault_rate
                inject = rng(args.seed, "faultroll", tname, entity).random() < rate
            else:
                inject = False
            res = spec.fn(g, item, made, inject)
            if res is None:
                stats[f"{tname}__ineligible"] += 1
                continue
            task, key = res
            if spec.fn in TWIN_TEMPLATES:  # no task without its twin (O8)
                tw = spec.fn(g, item, made, inject, twin=True)
                if tw is None:
                    stats[f"{tname}__no_twin"] += 1
                    continue
                twins_legacy[task["id"]] = tw
            seen.add(dedup_key)
            for t_, k_ in ((task, key),) + ((twins_legacy[task["id"]],) if task["id"] in twins_legacy else ()):
                k_["template"] = tname
                k_["injected"] = bool(t_.get("initial_state"))
                k_.setdefault("fault", "state" if k_["injected"] else "none")
                k_["expected_calls"] = len(k_.get("oracle_calls") or [])
            tasks.append(task)
            keys[task["id"]] = key
            made += 1
            stats[tname] += 1

    tasks, keys, ren = _to_english(tasks, keys)
    eng_of_tpl = {TEMPLATES_REV[s_.fn.__name__]: s_.fn.__name__ for s_ in TEMPLATES}
    twins = {}
    for legacy_id, (t_, k_) in twins_legacy.items():
        base = ren[legacy_id]
        t_["id"] = f"{base}__twin"
        k_["template"] = eng_of_tpl[k_["template"]]
        twins[base] = (t_, k_)

    tasks, keys, groups = _label_and_pair(g, tasks, keys, twins, args, stats)
    splits = _split(tasks, keys, groups, args)

    tasks.sort(key=lambda t: t["id"])
    (out_dir / "tasks.json").write_text(
        json.dumps(tasks, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    (out_dir / "split_tasks.json").write_text(
        json.dumps({k: sorted(v) for k, v in splits.items()}, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "answer_keys.json").write_text(
        json.dumps(keys, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    _report(tasks, keys, splits, stats, out_dir)


def _label_and_pair(g: Gen, tasks: list, keys: dict, twins: dict, args, stats: Counter):
    """WP2 (Methodology §3.5; O2, O8): label the deviations every task already contains, and turn a share
    of the clean tasks into twin pairs by injecting one detectable deviation. Every pair is re-checked
    independently (deviations.check_labels); any problem is a HARD-FAIL. Returns tasks, keys and the
    group of every task (a pair is one group, so both twins always land in the same split)."""
    master = g.master
    pools = dv.ValuePools(master, args.seed)
    out_tasks, out_keys, groups = [], {}, {}

    def add(t, k, role, pair):
        k["deviations"] = k.get("deviations") or []
        k["twin_role"], k["pair_id"] = role, pair
        k["injected"] = bool(t.get("initial_state"))
        k["expected_calls"] = len(k.get("oracle_calls") or [])
        out_tasks.append(t)
        out_keys[t["id"]] = k
        groups[t["id"]] = pair or t["id"]

    for task in sorted(tasks, key=lambda t: t["id"]):
        tid, key = task["id"], keys[task["id"]]
        existing = dv.existing_deviations(master, task, key)
        if existing:
            key["deviations"] = existing
            if tid in twins:
                twin = twins[tid]
            elif all(lab["recipe"] == "transient" for lab in existing):
                twin = dv.transient_twin(task, key, f"{tid}__twin")
            else:
                raise AssertionError(f"HARD-FAIL: {tid} has a deviation on its reference path but no twin")
            twin[1]["deviations"] = []
            pair = (task, key)
            stats["pairs_existing"] += 1
        else:
            pair = None
            if rng(args.seed, "pairroll", key["template"], tid).random() < args.pair_rate:
                cand = dv.pick(master, pools, task, key, args.seed)
                if cand is None:
                    stats["pair_no_candidate"] += 1
                else:
                    pair = dv.manipulate(task, key, cand, f"{tid}__dev")
                    twin = (task, key)
                    stats["pairs_injected"] += 1
        if pair is None:
            add(task, key, "none", None)
            continue
        probs = dv.check_labels(master, *pair, twin=twin)
        assert not probs, f"HARD-FAIL: labels of {pair[0]['id']}: {probs}"
        add(*pair, "manipulated", tid)
        add(*twin, "twin", tid)
    return out_tasks, out_keys, groups


def _split(tasks: list, keys: dict, groups: dict, args) -> dict:
    """Per template and over GROUPS: test, dev, rl_train, sft_train with fixed group counts (uniform per
    template), bakeoff_dev = one task per template from dev (teacher selection is a decision -> dev).
    HARD-FAILs: disjoint, complete, twins in the same split, every template in every split."""
    by_tpl: dict[str, list[str]] = {}
    for gid in sorted(set(groups.values())):
        by_tpl.setdefault(keys[gid]["template"], []).append(gid)
    members: dict[str, list[str]] = {}
    for tid, gid in groups.items():
        members.setdefault(gid, []).append(tid)
    splits = {"test": [], "dev": [], "rl_train": [], "sft_train": []}
    n_test, n_dev, n_rl = args.n_test_per_template, args.n_dev_per_template, args.n_rl_per_template
    bakeoff = []
    for tpl in sorted(by_tpl):
        gids = list(by_tpl[tpl])
        rng(args.seed, "split", tpl).shuffle(gids)
        parts = {"test": gids[:n_test], "dev": gids[n_test:n_test + n_dev],
                 "rl_train": gids[n_test + n_dev:n_test + n_dev + n_rl],
                 "sft_train": gids[n_test + n_dev + n_rl:]}
        for name, part in parts.items():
            assert part, f"HARD-FAIL: template {tpl} has no group in {name} ({len(gids)} groups)"
            for gid in part:
                splits[name] += sorted(members[gid])
        bakeoff.append(sorted(members[parts["dev"][0]])[0])
    splits["bakeoff_dev"] = bakeoff[:args.n_bakeoff]

    disjoint = [i for k in ("test", "dev", "rl_train", "sft_train") for i in splits[k]]
    assert len(disjoint) == len(set(disjoint)) == len(tasks), "HARD-FAIL: splits overlap or lose tasks"
    where = {i: k for k in ("test", "dev", "rl_train", "sft_train") for i in splits[k]}
    for gid, ms in members.items():
        assert len({where[m] for m in ms}) == 1, f"HARD-FAIL: twins of {gid} in different splits"
    assert set(splits["bakeoff_dev"]) <= set(splits["dev"]), "HARD-FAIL: bakeoff_dev must lie in dev"
    return splits


def _report(tasks, keys, splits, stats, out_dir):
    """Acceptance stats: difficulty profile, deviation labels and twin pairs of the generated pool."""
    n = len(tasks)
    multi = sum(1 for k in keys.values() if k["expected_calls"] >= 3)
    roles = Counter(k["twin_role"] for k in keys.values())
    kinds = Counter((lab["kind"], lab["recipe"]) for k in keys.values() for lab in k["deviations"])
    impact = Counter(lab["impact"] for k in keys.values() for lab in k["deviations"])
    print(f"tasks: {n}  (near-dup skipped: {stats['near_dup_skipped']})")
    for spec in TEMPLATES:
        tname = spec.fn.__name__
        ks = [k for k in keys.values() if k["template"] == tname]
        dk = Counter(lab["kind"] for k in ks for lab in k["deviations"])
        print(f"  {tname:38s}: {len(ks):4d}  pairs {sum(k['twin_role'] == 'manipulated' for k in ks):4d}  "
              f"kinds {dict(sorted(dk.items()))}")
    print(f"multi-tool (expected_calls>=3): {multi}/{n} = {multi / max(n, 1):.0%}")
    print(f"twin roles: {dict(roles)}   pairs: existing {stats['pairs_existing']}, injected "
          f"{stats['pairs_injected']}, no candidate {stats['pair_no_candidate']}")
    print(f"deviation labels: {dict(sorted(kinds.items()))}   outcome-relevant: {dict(impact)}")
    print("splits:", {k: len(v) for k, v in splits.items()})
    print(f"wrote tasks.json / split_tasks.json / answer_keys.json -> {out_dir}")


if __name__ == "__main__":
    main()

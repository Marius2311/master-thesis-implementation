"""
sdg_pipeline/db_bahn/gen_tasks.py
=================================
Builds the task pool of the tau2 `db_bahn` domain: tasks with machine-checkable answer keys, labelled
deviations, unmanipulated twins and splits (WP2; Methodology §3.5; O2, O8, D4).
Specification: docs/deviations.md. Size and composition: config/task_pool.yaml.

Order of work:
  1. every template (gen_templates.py, gen_templates_long.py) acts out clean tasks on the real tools;
  2. the tasks are split into test / dev / rl_train / sft_train, every split with about the same number of
     tasks from every template;
  3. within each split a share of the tasks becomes a twin pair: deviations.Chooser adds one deviation
     (about every tenth time two), balanced over kinds, recipes, position, delay and subtlety. A deviation
     is used only if missing it changes the outcome (act_naively). Held-out recipes are used in test only. Templates whose ticket leads to a rejection are always paired;
  4. every pair is re-checked independently (deviations.check_labels), any problem is a hard fail;
  5. the targets are checked; the full build stops without writing if one is missed.

Scenario injections (a delay, a driver dropout) are task content: the ticket asks about them and a correct
plan expects them, so they are no deviation.

Determinism: all draws go through the sha256-seeded rng; ids are derived from the content
(<template>__<entity>, +"__dev" for the manipulated and "__twin" for a template's valid twin).

Usage (tau2 venv; db.json from seed_worldstate.py first):
    PYTHONPATH=. python sdg_pipeline/db_bahn/gen_tasks.py --seed 42 --profile small     # tests, CI, coding
    PYTHONPATH=. python sdg_pipeline/db_bahn/gen_tasks.py --seed 42 --per-template 2    # a quick look
    PYTHONPATH=. python sdg_pipeline/db_bahn/gen_tasks.py --seed 42 --profile full      # the real pool
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, NamedTuple, Optional

import yaml

from sdg_pipeline.db_bahn import deviations as dv
from sdg_pipeline.db_bahn import gen_templates as T
from sdg_pipeline.db_bahn import gen_templates_goal as G
from sdg_pipeline.db_bahn import gen_templates_long as L
from sdg_pipeline.db_bahn.gen_tasks_lib import Gen, sid
from sdg_pipeline.db_bahn.seed_worldstate import rng
from sdg_pipeline.db_bahn.tau2_domain.environment import DATA_DIR, DB_PATH

SPLITS = ("test", "dev", "rl_train", "sft_train")
# clean tickets that take the place of the manipulated ones for the comparison model "ordinary fine-tuning", which must
# see no deviation but as many tickets as the full method (docs/training-data.md §6). Drawn from what the splits left over.
EXTRA = {"rl_extra_clean": "rl_train", "sft_extra_clean": "sft_train"}
MISSED = "HARD-FAIL: the pool misses its targets, nothing was written:\n  "
CONFIG = Path(__file__).resolve().parents[2] / "config" / "task_pool.yaml"


class Spec(NamedTuple):
    fn: Callable
    pool: str               # entity pool (gen_tasks_lib.Gen.pool)
    inject: float = 0.0     # share of tasks with the template's optional scenario injection
    variants: int = 1       # tasks per entity: small pools give several different tickets per entity


TEMPLATES = [
    # information
    Spec(T.t_info_arrival, "trips_pos", 0.5),
    Spec(T.t_info_employee, "trips"),
    Spec(T.t_info_train_search_status, "trips_pos_route", 0.5),
    Spec(T.t_info_delay_search, "trips"),
    Spec(T.t_info_shift_check, "trips_driver"),
    Spec(T.t_info_train_full_status, "trips_full_status", 0.5),
    Spec(T.t_info_iteration_conditional, "station_iter_groups", variants=4),
    Spec(T.t_info_aggregation, "trips_batch3"),
    Spec(T.t_info_employee_refine, "emp_refine_combos"),
    Spec(T.t_info_order_refine, "order_refine_combos"),
    Spec(T.t_info_data_gap, "trips_pos"),
    Spec(T.t_info_connection, "connection_pairs", 0.6),
    Spec(T.t_info_batch_phantom, "trips_batch3"),
    # changes
    Spec(T.t_action_maintenance, "trips"),
    Spec(T.t_action_maintenance_search, "trips_route_page"),
    Spec(T.t_action_inspection_conditional, "trips", 0.6),
    Spec(T.t_action_overdue, "trips_orders"),
    Spec(T.t_action_maintenance_batch, "trips_orders"),
    Spec(T.t_action_batch_list, "order_combos_batch"),
    Spec(T.t_action_batch_conflict, "order_batch_conflict", variants=3),
    Spec(T.t_action_shared_vehicle_maintenance, "veh_pairs_mixed"),
    Spec(T.t_action_replacement, "trips_driver"),
    Spec(T.t_action_crew_duplicate, "trips"),
    Spec(T.t_action_cascade, "trips_driver"),
    Spec(T.t_action_reinforcement, "trips"),
    Spec(T.t_action_dangerous_goods, "trips_driver_ungated_product", variants=4),
    Spec(T.t_info_name_search, "employees_common_name"),
    Spec(T.t_action_double_fault, "trips_driver"),
    Spec(T.t_action_status_report, "trips_pos_driver", 0.5),
    Spec(T.t_action_iteration_replacement, "station_iter_groups", variants=4),
    # requests with a part that is not possible
    Spec(T.t_refusal_nonexistent, "trips", 0.5),
    Spec(T.t_refusal_infeasible, "trips_orders", 0.5),
    Spec(T.t_refusal_policy, "trips_veh_completed"),
    # long tasks: 5-10 dependent steps
    *[Spec(getattr(L, name), pool, 0.7 if name == "t_long_connection_rescue" else 0.0,
           4 if pool == "depot_pairs" else 1) for name, pool in L.POOLS.items()],
    # goal-only tickets: the steps follow from the standards of policy rule 8
    *[Spec(getattr(G, name), pool, variants=n) for name, (pool, n) in G.POOLS.items()],
]

# the ticket leads to a rejection: always paired with the variant (twin=True) in which that element is valid
TWIN_TEMPLATES = {T.t_refusal_nonexistent, T.t_info_batch_phantom, T.t_action_batch_conflict}
# the ticket proposes people "in this order": if one is on the crew already, the rules ask for the next one, so the
# recipe already_in_place (drop the change) has no clear outcome here
PROPOSALS = {T.t_action_cascade, T.t_action_crew_duplicate}
# two writes that only make sense together: refusing one of them for good would leave the outcome open
ATOMIC = {L.t_long_one_driver_two_trains}
MAX_CALLS = 11      # longer reference paths would not fit the turn limit of the harness with a recovery


CREW_TOOLS = ("get_train_crew", "assign_crew", "search_employees", "get_employee_details", "get_employee_assignments")
STATUS_WORDS = (T.NOT_POSSIBLE, T.NEEDS_APPROVAL)      # policy rule 7: they exclude each other


def crew_off_shift(task: dict, key: dict, trains: frozenset) -> bool:
    """Does a task about crew involve one of the trains that run longer than a shift?"""
    if not any(c["name"] in CREW_TOOLS for c in key["oracle_calls"]):
        return False
    used = {v for c in key["oracle_calls"] for v in c["arguments"].values()}
    return any(z in used or re.search(rf"{re.escape(z)}(?!\d)", task["ticket"]) for z in trains)


class Group(NamedTuple):
    gid: str
    template: str
    task: dict
    key: dict
    twin: Optional[tuple[dict, dict]]
    naive: Callable[[dict], Optional[tuple[dict, dict]]]     # act_naively for this task
    usable: bool = True     # False: the valid twin involves a train whose crew is off shift
    mate: Optional["Group"] = None      # the same ticket with a rule that leaves one right person (matched)


def act_naively(g: Gen, act: Callable, trial: dict) -> Optional[tuple[dict, dict]]:
    """The task as the template builds it when the reference path runs into the deviation `trial` and takes every
    result at face value. None if it cannot be acted out like that (the path breaks off)."""
    g.trial = trial
    try:
        return act(False)
    except (AssertionError, IndexError, KeyError, StopIteration, TypeError, ValueError, AttributeError):
        return None
    finally:
        g.trial = None


def matched(g: Gen, gid: str, act: Callable, open_: tuple[dict, dict]) -> Optional[Group]:
    """The ticket once more, now with a rule that decides between the suitable people (docs/deviations.md §6.2).
    None if only one person is suitable anyway or something else is left open. The highest id is asked for
    wherever the search shows that person (about half of the tickets): results start with the lowest id, so an agent
    that ignores the rule and takes the first hit fails there."""
    task, key = open_
    if any("range" in c for c in key["choices"]) or not any(len(c.get("valid", ())) > 1 for c in key["choices"]):
        return None
    for rule in ("highest", "lowest"):
        def ruled(twin: bool, rule=rule):
            g.rule = rule
            try:
                return act(twin)
            finally:
                g.rule = None
        res = ruled(False)
        # one more or one less person to check is the only difference allowed; a template that has to move on to
        # another home base for this rule asks for something else
        if res is not None and abs(len(res[1]["oracle_calls"]) - len(key["oracle_calls"])) <= 1 \
                and len(res[1]["oracle_calls"]) <= MAX_CALLS and res[0]["ticket"].startswith(task["ticket"]):
            res[0]["id"] = f"{gid}__rule"
            res[1].update(template=key["template"], match_id=gid, selection=rule)
            if key.get("atomic"):
                res[1]["atomic"] = True
            key.update(match_id=gid, selection="any")
            return Group(res[0]["id"], key["template"], *res, None, lambda trial: act_naively(g, ruled, trial))
    return None


def crew_case(key: dict) -> Optional[str]:
    """How a request for a person ends: fit | late | departed | approval ... (gen_templates.find_person), else None."""
    return (key.get("facts") or {}).get("crew_case")


def template_groups(g: Gen, spec: Spec, limit: int, stats: dict, matched_share: float = 0.0,
                    departed_share: float = 0.0) -> list[Group]:
    """Up to `limit` clean tasks of one template, and the share of its entities that qualify. departed_share: how many of
    the crew requests may concern a train that has left; almost half of the day's trains have, and "not possible" must
    not become the usual answer (config/task_pool.yaml)."""
    name = spec.fn.__name__
    pool = [(item, v) for v in range(spec.variants) for item in g.pool(spec.pool)]
    out, tried, seen, ids, gone = [], 0, set(), set(), 0
    for j in rng(g.seed, "pool", name).sample(range(len(pool)), len(pool)):
        if len(out) >= limit:
            break
        item, v = pool[j]
        entity = getattr(item, "train_number", None) or item.key
        gid = f"{name}__{sid(entity)}" + (f"__v{v}" if v else "")
        assert gid not in ids, f"HARD-FAIL: id {gid} is not unique"
        ids.add(gid)
        tried += 1

        def act(twin: bool, item=item, entity=entity, v=v):
            r = rng(g.seed, "tpl", name, entity, v)
            return spec.fn(g, item, r, rng(g.seed, "scenario", name, entity, v).random() < spec.inject, twin=twin)
        res = act(False)
        if res is None or res[0]["ticket"] in seen or len(res[1]["oracle_calls"]) > MAX_CALLS \
                or crew_off_shift(*res, g.off_shift):
            continue
        if crew_case(res[1]) == "departed":
            # the first one after a random number of others, so that small pools do not all start with it
            if gone + rng(g.seed, "departed", name).random() >= departed_share * (len(out) + 1):
                continue
            gone += 1
        twin = None
        if spec.fn in TWIN_TEMPLATES:
            twin = act(True)
            if twin is None:
                continue
            twin[0]["id"] = f"{gid}__twin"
        task, key = res
        task["id"] = gid
        for k in (key,) + ((twin[1],) if twin else ()):
            k["template"] = name
            if spec.fn in ATOMIC:
                k["atomic"] = True
            if spec.fn in PROPOSALS:
                k["proposals"] = True
        seen.add(task["ticket"])
        mate = None
        if twin is None and spec.fn not in PROPOSALS and rng(g.seed, "matched", gid).random() < matched_share:
            mate = matched(g, gid, act, res)
        out.append(Group(gid, name, task, key, twin, lambda trial, act=act: act_naively(g, act, trial),
                         twin is None or not crew_off_shift(*twin, g.off_shift), mate))
    stats[name] = {"pool": len(pool), "tried": tried, "eligible": len(out),
                   "capacity": round(len(pool) * len(out) / max(1, tried))}
    return out


# --------------------------------------------------------------------------------------------------
# splits and pairs
# --------------------------------------------------------------------------------------------------
def goal_only(template: str) -> bool:
    return template in G.POOLS


def weight(template: str) -> float:
    """What a task of this template counts when the splits are filled. A template that always yields a rejection pair
    counts double, so rejected proposals do not crowd out the other failure recipes. A goal-only template counts half:
    12 of 57 templates then make up about a third of the tasks (docs/deviations.md §6.1)."""
    return 2 if template in {f.__name__ for f in TWIN_TEMPLATES} else 0.5 if goal_only(template) else 1


def may_enter(split: str, gid: str) -> bool:
    """Dev and test draw from two fixed halves of the tasks, whatever the size of the pool. Otherwise a dev task
    of the small pool, which calibrates the difficulty, could turn up in the test split of the full pool (D4)."""
    return split not in ("test", "dev") or split == ("test" if rng(0, "half", gid).random() < 0.5 else "dev")


def spread(xs: list[Group], seed: int) -> list[Group]:
    """The same tasks in an order in which every way a crew request can end (crew_case) turns up at regular intervals, so
    that all splits get about the same share of each. Separately for the two halves of may_enter."""
    strata: dict[tuple, list[Group]] = defaultdict(list)
    for x in xs:
        strata[may_enter("test", x.gid), crew_case(x.key) or ""].append(x)
    order = []
    for (half, case), ys in strata.items():
        off = rng(seed, "spread", ys[0].template, half, case).random()
        order += [((n + off) / len(ys), x.gid, x) for n, x in enumerate(ys)]
    return [x for _, _, x in sorted(order, key=lambda o: o[:2])]


def split_groups(groups: list[Group], sizes: dict, seed: int) -> dict[str, list[Group]]:
    """Every split gets at least one group of every template, then takes from the template it has the fewest of,
    so all kinds of tasks are equally frequent (a template with little variety is used up early, not repeated)."""
    left: dict[str, list[Group]] = defaultdict(list)
    for x in groups:
        left[x.template].append(x)
    for name, xs in left.items():
        rng(seed, "split", name).shuffle(xs)
        xs[:] = spread([x for x in xs if x.usable], seed)
        assert len(xs) >= len(SPLITS), f"HARD-FAIL: template {name} has only {len(xs)} tasks for {len(SPLITS)} splits"
    out = {s: [] for s in SPLITS}

    def take(s: str, x: Group) -> int:
        """Both versions of a matched ticket go into the same split and count like two tasks."""
        both = [x] + ([x.mate] if x.mate else [])
        out[s].extend(both)
        return len(both)
    for s in SPLITS:
        for name, xs in sorted(left.items()):
            i = next((i for i, x in enumerate(xs) if may_enter(s, x.gid)), None)
            assert i is not None, f"HARD-FAIL: template {name} has no task for {s}"
            take(s, xs.pop(i))
    for s in SPLITS:
        used: Counter = Counter()
        for x in out[s]:
            used[x.template] += weight(x.template)
        while len(out[s]) < sizes[s]:
            opts = [n for n, xs in left.items() if any(may_enter(s, x.gid) for x in xs)]
            if not opts:
                break
            n = min(opts, key=lambda n: (used[n], rng(seed, "tie", s, n, used[n]).random()))
            used[n] += weight(n) * take(s, left[n].pop(next(i for i, x in enumerate(left[n]) if may_enter(s, x.gid))))
    return out


def extra_clean(groups: list[Group], used: set[str], need: dict[str, Counter], seed: int) -> dict[str, list[tuple[dict, dict]]]:
    """For every extra split as many clean tasks per template as its split has manipulated ones (`need`). A template that is
    used up is replaced by others of the same class (goal-only or detailed), the least used first."""
    left: dict[str, list[Group]] = defaultdict(list)
    for x in groups:
        if x.gid not in used and x.usable:
            left[x.template].append(x)
    for name, xs in left.items():
        rng(seed, "extra", name).shuffle(xs)
        xs[:] = spread(xs, seed)
    out = {}
    for s, want in need.items():
        made: list[tuple[dict, dict]] = []
        got: Counter = Counter()

        def take(name: str, room: int) -> int:
            """The next ticket, with its matched version if there is room for both."""
            i = next((i for i, x in enumerate(left[name]) if room > 1 or x.mate is None), None)
            if i is None:
                return 0
            x = left[name].pop(i)
            made.append(x.twin or (x.task, x.key))
            if x.mate:
                made.append((x.mate.task, x.mate.key))
            n = 1 + bool(x.mate)
            got[name] += n
            return n
        missing: Counter = Counter()
        for name, n in sorted(want.items()):
            while got[name] < n and take(name, n - got[name]):
                pass
            missing[goal_only(name)] += n - got[name]
        for cls, n in sorted(missing.items()):
            while n:
                opts = [t for t in want if goal_only(t) == cls and any(n > 1 or x.mate is None for x in left[t])]
                assert opts, f"HARD-FAIL: {s}: {n} clean tasks missing"
                n -= take(min(opts, key=lambda t: (got[t] / want[t], rng(seed, "extra tie", s, t, got[t]).random())), n)
        out[s] = made
    return out


def pair_split(split: str, groups: list[Group], world: dv.World, share: float, cfg: dict,
               even_held_out: bool = False) -> dict:
    """Turns `share` of the groups of one split into twin pairs. Returns {task_id: (task, key, role, pair_id)}."""
    chooser, out = dv.Chooser(world, split, cfg, even_held_out), {}
    n_pairs = 0

    def pair(gid, manipulated, twin):
        probs = dv.check_labels(world.master, *manipulated, twin=twin)
        assert not probs, f"HARD-FAIL: labels of {manipulated[0]['id']}: {probs}"
        out[manipulated[0]["id"]] = (*manipulated, "manipulated", gid)
        out[twin[0]["id"]] = (*twin, "twin", gid)

    rest = []
    for x in groups:
        if x.twin is None:
            rest.append(x)
            continue
        x.key["deviations"] = dv.rejection_labels(world.master, x.task, x.key)
        chooser.count(x.key["deviations"])
        pair(x.gid, (x.task, x.key), x.twin)
        n_pairs += 1
    # templates take turns, so the pairs of a split spread over the templates like its tasks
    size = Counter(x.template for x in rest)
    rank, order = Counter(), []
    for x in sorted(rest, key=lambda x: rng(world.seed, "pairorder", x.gid).random()):
        rank[x.template] += 1
        order.append((rank[x.template] / size[x.template], x.gid, x))
    for _, _, x in sorted(order, key=lambda o: o[:2]):
        made = chooser.pick(x.task, x.key, f"{x.gid}__dev", x.naive) if n_pairs < round(share * len(groups)) else None
        if made is None:
            out[x.gid] = (x.task, x.key, "none", None)
        else:
            pair(x.gid, made, (x.task, x.key))
            n_pairs += 1
    return out


def finish_key(task: dict, key: dict, role: str, pair: Optional[str]) -> dict:
    """The answer key as written: labels, pair, and the fields later stages read."""
    k = {f: v for f, v in key.items() if f not in ("reread_steps", "decides", "atomic", "proposals")}   # generator internals
    k["deviations"] = k.get("deviations") or []
    k["twin_role"], k["pair_id"] = role, pair
    k["match_id"], k["selection"] = key.get("match_id"), key.get("selection")
    k["goal_only"] = goal_only(key["template"])
    # a value that a deviation removed from the solution is no choice any more
    left = {(c["name"], v) for c in k["oracle_calls"] for v in c["arguments"].values()} | \
        {(None, v) for v in task["evaluation_criteria"]["communicate_info"] or []}
    k["choices"] = [c for c in k.get("choices") or [] if (c["tool"], c["value"]) in left]
    # which of the two verdicts of rule 7 the answer has to give, and by that also which one would be wrong
    k["status"] = [w for w in STATUS_WORDS if w in (task["evaluation_criteria"]["communicate_info"] or [])]
    k["injected"] = bool(task.get("initial_state"))
    k["expected_calls"] = len(k["oracle_calls"])
    runtime = any(lab["evidence"]["type"] == "error" for lab in k["deviations"])
    k["fault"] = "+".join([f for f, on in (("state", k["injected"]), ("runtime", runtime)) if on]) or "none"
    return k


# --------------------------------------------------------------------------------------------------
# targets and report
# --------------------------------------------------------------------------------------------------
def check_targets(keys: dict, splits: dict, cfg: dict, counts: bool = True, only: Optional[str] = None) -> list[str]:
    """Missed targets of the pool, or of one split (empty = all met). counts=False: only the shares, not the absolute numbers
    of pairs (a small pool cannot reach those)."""
    out, t, dev = [], cfg["targets"], cfg["deviations"]
    for s in [only] if only else SPLITS:
        ks = [keys[i] for i in splits[s]]
        labs = [lab for k in ks for lab in k["deviations"]]
        man = [k for k in ks if k["twin_role"] == "manipulated"]
        ws = [lab for lab in labs if lab["kind"] == "wrong_state"]
        held = [lab for lab in labs if lab["held_out"]]
        if held and s != "test":
            out.append(f"{s}: held-out recipes used outside test")
        for kind in dv.KINDS:
            n = sum(any(lab["kind"] == kind and not lab["held_out"] for lab in k["deviations"]) for k in man)
            if counts and n < t["pairs_per_kind"].get(s, 0):
                out.append(f"{s}: {n} pairs with {kind}, target {t['pairs_per_kind'][s]}")
            if counts and s == "test":
                n = sum(any(lab["kind"] == kind and lab["held_out"] for lab in k["deviations"]) for k in man)
                if n < t["held_out_pairs_per_kind"]:
                    out.append(f"{s}: {n} held-out pairs with {kind}, target {t['held_out_pairs_per_kind']}")
        clean = sum(k["twin_role"] == "none" for k in ks)
        if counts and clean < t["clean_groups"].get(s, 0):
            out.append(f"{s}: {clean} clean unpaired tasks, target {t['clean_groups'][s]}")
        first = sum(lab["trigger"]["oracle_step"] == 1 for lab in labs) / max(1, len(labs))
        if first > dev["max_step1"]:
            out.append(f"{s}: {first:.0%} of the deviations at step 1, limit {dev['max_step1']:.0%}")
        late = sum(lab["delay"] > 0 for lab in ws) / max(1, len(ws))
        if late < dev["min_delayed"]:
            out.append(f"{s}: {late:.0%} of wrong_state visible later, target {dev['min_delayed']:.0%}")
        if missing := {x.fn.__name__ for x in TEMPLATES} - {k["template"] for k in ks}:
            out.append(f"{s}: templates missing: {sorted(missing)}")
    return out


def capacity_gaps(stats: dict, cfg: dict) -> list[str]:
    """Do the templates offer enough different tasks for the full pool, and every template for its share
    of test and dev? Estimated from the share of entities that qualified in this build."""
    full, out = cfg["profiles"]["full"], []
    total = sum(full["groups"].values())
    have = sum(min(st["capacity"], full["max_per_template"]) for st in stats.values())
    if have < total:
        out.append(f"about {have:.0f} different tasks for {total} groups")
    need = (full["groups"]["test"] + full["groups"]["dev"]) / len(stats) * 2
    out += [f"template {n}: only about {st['capacity']} different tasks" for n, st in stats.items() if st["capacity"] < need]
    return out


def table(rows: list[list], head: list[str]) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def report(keys: dict, splits: dict, stats: dict, missed: list[str], gaps: list[str]) -> str:
    """The acceptance report (pool_report.md): sizes, templates, and the count table kind x recipe x
    position x subtlety."""
    extra = {s: len(splits[s]) for s in EXTRA if s in splits}
    main = {i for s in SPLITS for i in splits[s]}
    keys = {i: k for i, k in keys.items() if i in main}
    where = {i: s for s in SPLITS for i in splits[s]}
    labs = [(where[i], k, lab) for i, k in keys.items() for lab in k["deviations"]]
    out = ["# Task pool report", ""]
    rows = []
    for s in SPLITS:
        ks = [keys[i] for i in splits[s]]
        ls = [lab for w, _, lab in labs if w == s]
        kinds = Counter(lab["kind"] for lab in ls)
        ws = [lab for lab in ls if lab["kind"] == "wrong_state"]
        man = [k for k in ks if k["twin_role"] == "manipulated"]
        rows.append([s, len(ks), len(man), sum(k["twin_role"] == "none" for k in ks), *(kinds[k] for k in dv.KINDS),
                     sum(lab["held_out"] for lab in ls),
                     f"{sum(x['trigger']['oracle_step'] == 1 for x in ls) / max(1, len(ls)):.0%}",
                     f"{sum(x['delay'] > 0 for x in ws) / max(1, len(ws)):.0%}",
                     sum(sum(x['recipe'] != 'rejected_proposal' for x in k['deviations']) > 1 for k in man)])
    out += [table(rows, ["split", "tasks", "pairs", "clean unpaired", *dv.KINDS, "held-out", "at step 1", "wrong_state visible later", "two deviations"]), "",
            *([f"Extra clean tasks, only for the model without deviation tickets and in no table below: {extra}", ""] if extra else []),
            "## Deviations: kind x recipe x position x subtlety", ""]
    cells = Counter((lab["kind"], lab["recipe"], c) for _, k, lab in labs
                    for c in ("n", lab["position"], lab["subtlety"]))
    cols = ["n", "early", "middle", "late", "obvious", "subtle"]
    out += [table([[kind, r + (" (held out)" if r in dv.HELD_OUT else ""), *(cells[kind, r, c] for c in cols)]
                   for kind in dv.KINDS for r in dv.RECIPES[kind]], ["kind", "recipe", *cols]), "",
            "## Every combination that occurs", ""]
    combos = Counter((lab["kind"], lab["recipe"], lab["position"], lab["subtlety"]) for _, _, lab in labs)
    out += [table([[*c, n] for c, n in sorted(combos.items())], ["kind", "recipe", "position", "subtlety", "n"]),
            "", "## How crew requests end (tasks without a deviation, share of the split's crew requests)", ""]
    ends = {s: Counter(c for i in splits[s] if keys[i]["twin_role"] != "manipulated" and (c := crew_case(keys[i]))) for s in SPLITS}
    kinds = sorted({c for n in ends.values() for c in n})
    out += [table([[s, sum(n.values()), *(f"{n[c]} ({n[c] / max(1, sum(n.values())):.0%})" for c in kinds)] for s, n in ends.items()],
                  ["split", "crew requests", *kinds]), "", "## Templates", ""]
    per = defaultdict(list)
    for k in keys.values():
        per[k["template"]].append(k)
    out += [table([[n, len(per[n]), sum(k["twin_role"] == "manipulated" for k in per[n]),
                    f"{min(k['structure']['chain'] for k in per[n])}-{max(k['structure']['chain'] for k in per[n])}", st["pool"],
                    f"{st['eligible'] / max(1, st['tried']):.0%}", st["capacity"]] for n, st in stats.items()],
                  ["template", "tasks", "pairs", "dependent steps", "entities", "eligible", "different tasks possible"]), ""]
    out += ["## Targets", ""] + ([f"- missed: {m}" for m in missed] or ["- all targets of this profile met"])
    out += [f"- capacity for the full pool: {x}" for x in gaps] or ["- capacity for the full pool: sufficient"]
    return "\n".join(out) + "\n"


def build(seed: int, profile: str, per_template: Optional[int] = None, cfg: Optional[dict] = None,
          db_path: Path = DB_PATH) -> tuple[list, dict, dict, str, list[str]]:
    """(tasks, answer keys, splits, report, missed targets)."""
    cfg = cfg or yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    prof = cfg["profiles"][profile]
    g = Gen(db_path, seed)
    world, stats = dv.World(g.master, seed), {}
    limit = per_template or prof["max_per_template"]
    groups = {}
    for spec in TEMPLATES:
        groups[spec.fn.__name__] = template_groups(g, spec, limit, stats, cfg.get("matched_share", 0.0),
                                                    cfg.get("departed_share", 0.0))
        print(f"  {spec.fn.__name__:40s} {stats[spec.fn.__name__]}", file=sys.stderr, flush=True)
    every = [x for xs in groups.values() for x in xs]
    if per_template:        # a quick look: the splits only take turns
        parts = {s: [x for xs in groups.values() for i, x in enumerate(xs) if SPLITS[i % 4] == s] for s in SPLITS}
    else:
        sizes = prof.get("groups") or {s: n * len(TEMPLATES) for s, n in prof["groups_per_template"].items()}
        parts = split_groups(every, sizes, seed)
    keys, tasks, splits = {}, [], {}
    for s in SPLITS:
        made = pair_split(s, parts[s], world, prof["pair_share"][s], cfg["deviations"], prof.get("even_held_out", False))
        splits[s] = sorted(made)
        for tid, (task, key, role, pair) in made.items():
            assert tid not in keys, f"HARD-FAIL: {tid} in two splits"
            keys[tid] = finish_key(task, key, role, pair)
            tasks.append(task)
        print(f"  {s:40s} {len(made)} tasks", file=sys.stderr, flush=True)
        # test and dev have the tightest targets and come first, so a missed one shows long before the build ends
        if prof["enforce"] and not per_template and (missed := check_targets(keys, splits, cfg, only=s)):
            sys.exit(MISSED + "\n  ".join(missed))
    if not per_template:
        need = {x: Counter(keys[i]["template"] for i in splits[s] if keys[i]["twin_role"] == "manipulated") for x, s in EXTRA.items()}
        used = {x.gid for s in SPLITS for x in parts[s]}
        for s, made in extra_clean(every, used, need, seed).items():
            splits[s] = sorted(t["id"] for t, _ in made)
            for task, key in made:
                assert task["id"] not in keys, f"HARD-FAIL: {task['id']} in two splits"
                keys[task["id"]] = finish_key(task, key, "none", None)
                tasks.append(task)
            print(f"  {s:40s} {len(made)} tasks", file=sys.stderr, flush=True)
    first = {}
    for tid in splits["dev"]:       # one task per template for choosing a teacher: a decision, so from dev (D4)
        first.setdefault(keys[tid]["template"], tid)
    splits["bakeoff_dev"] = sorted(first.values())
    missed = [] if per_template else check_targets(keys, splits, cfg, counts=prof["enforce"])
    tasks.sort(key=lambda t: t["id"])
    return tasks, keys, splits, report(keys, splits, stats, missed, capacity_gaps(stats, cfg)), missed


def main():
    ap = argparse.ArgumentParser(description="Generate db_bahn tasks with answer keys, deviation labels and twins")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--profile", default="small", help="profile of config/task_pool.yaml (small | full)")
    ap.add_argument("--per-template", type=int, default=None, help="only N groups per template, no targets")
    ap.add_argument("--out-dir", default=str(DATA_DIR))
    args = ap.parse_args()
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    tasks, keys, splits, rep, missed = build(args.seed, args.profile, args.per_template, cfg)
    print(rep)
    if missed and cfg["profiles"][args.profile]["enforce"] and not args.per_template:
        sys.exit(MISSED + "\n  ".join(missed))
    out = Path(args.out_dir)
    for name, obj in (("tasks.json", tasks), ("split_tasks.json", splits), ("answer_keys.json", keys)):
        (out / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=name != "split_tasks.json"),
                                encoding="utf-8")
    (out / "pool_report.md").write_text(rep, encoding="utf-8")
    print(f"wrote {len(tasks)} tasks, answer_keys.json, split_tasks.json and pool_report.md -> {out}")


if __name__ == "__main__":
    main()

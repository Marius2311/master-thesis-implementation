"""
sdg_pipeline/db_bahn/deviations.py
==================================
Deviations at known steps and their unmanipulated twins (WP2; Methodology §3.5, decisions O2 and O8).

The check of the agent can only be trained and measured if the true verdict of every step is known. This
module therefore (1) labels the deviations a task already contains, and (2) derives a manipulated task
from a clean one by injecting exactly one deviation into the environment, so that the clean task is its
twin. Every label states the kind of the deviation, the oracle step that triggers it, the step at which it
becomes detectable, and the evidence that makes it detectable from the agent's own information (O2 rule).

Deviation kinds (Methodology §3.2) and recipes:
  failure      `ticket_steered`  the reference path itself contains a call that fails (a non-existent
                                 train, a rejected proposal, a terminal order) — labelled, twin by template
               `transient`       inject_transient_fault on the first call of a real-time read tool;
                                 recovery = the one retry the policy allows
  departure    `entity_swap`     the call is executed for another entity (inject_deviation); the echo shows
                                 it. Reads recover by re-reading, writes by redoing the write (writes are
                                 additive, so the stray write stays and the gold path contains it too)
  wrong_state  `value_corrupt`   one field of one entity in the result is plausible but wrong; it
                                 contradicts the agent's own call arguments (a search hit that violates
                                 the filter: O2 iii) or another observation of the same entity (O2 i).
                                 Recovery = re-reading after the contradiction is visible

Answer-key fields written here (all tasks):
  deviations  list of labels (empty: no deviation at a known step)
  pair_id     id of the twin pair, or null;  twin_role  "manipulated" | "twin" | "none"
Label: {kind, source, recipe, trigger: {tool, match, oracle_step}, detect_oracle_step, evidence, impact}
Oracle steps are 1-based indices into the task's own `oracle_calls`; `trigger.match` says which agent call
fires the deviation (the first call of `tool` whose arguments contain `match`), so WP3 can map the label
onto any trajectory, not only the oracle's.

Determinism: every choice draws from rng(seed, "dev", <task id>, ...) — byte-identical regeneration.
"""

from __future__ import annotations

import copy
import json
from typing import Any, Optional

from sdg_pipeline.db_bahn.seed_worldstate import rng
from sdg_pipeline.db_bahn.tau2_domain.tools import BahnTools, TERMINAL_STATUS, TRANSIENT_TOOLS

# identity fields in tool results, most specific first (an order dict carries order_id AND vehicle_id)
ID_FIELDS = ("order_id", "employee_id", "emp_id", "vehicle_id", "train_number")
# fields never corrupted: identities, coordinates and free-text remarks (no plausible-but-wrong reading)
_NO_CORRUPT = set(ID_FIELDS) | {"lat", "lon", "progress_percent", "source", "remark", "total_hits", "name",
                                "assignment_id", "trip_id", "stops", "crew", "hits", "maintenance_orders",
                                "transfers"}
# entity_swap: the argument that names the entity, and the result field that echoes it
SWAP = {
    "get_delay": ("train_number", "train_number"),
    "get_train_position": ("train_number", "train_number"),
    "get_train_crew": ("train_number", "train_number"),
    "get_timetable": ("train_number", "train_number"),
    "get_employee_details": ("employee_id", "employee_id"),
    "schedule_maintenance": ("vehicle_id", "vehicle_id"),
    "set_maintenance_status": ("order_id", "order_id"),
    "assign_crew": ("employee_id", "emp_id"),
}
WRITE_TOOLS = ("schedule_maintenance", "set_maintenance_status", "assign_crew")
KINDS = ("failure", "departure", "wrong_state")
# kind choice among the kinds a task offers. wrong_state is offered by fewer tasks (it needs a witness on
# the reference path), so it is weighted up to keep the three kinds of Methodology §3.2 represented;
# fixed weights keep each task's draw independent of the others (subset builds = full builds)
KIND_WEIGHTS = {"failure": 1.0, "departure": 1.0, "wrong_state": 3.0}
_SWAP_TRIES = 12


# --------------------------------------------------------------------------------------------------
# replay
# --------------------------------------------------------------------------------------------------
def light_copy(master):
    """A DB copy for replays that duplicates only what tools.py mutates (maintenance orders and delays at
    row level, the assignment and position lists), sharing the static world (stations, trips, schedule,
    employees). A full deep copy costs ~0.9 s; this one a few ms. tests/test_deviations.py guards it."""
    db = master.model_copy()
    db.maintenance_orders = {k: o.model_copy() for k, o in master.maintenance_orders.items()}
    db.delays = [d.model_copy() for d in master.delays]
    db.assignments = list(master.assignments)
    db.positions = list(master.positions)
    db._transient = {}
    db._deviations = []
    return db


def make_env(master, inits: list[dict]) -> BahnTools:
    tk = BahnTools(light_copy(master))
    for a in inits:
        getattr(tk, a["func_name"])(**a["arguments"])
    return tk


def replay(master, inits: list[dict], calls: list[dict]) -> list[Any]:
    """Observations of `calls` in order; a raised error becomes {"error": message} (as the agent sees it)."""
    tk, obs = make_env(master, inits), []
    for c in calls:
        try:
            obs.append(tk.use_tool(c["name"], **c["arguments"]))
        except Exception as e:  # noqa: BLE001 — every tool error is an observation
            obs.append({"error": str(e)})
    return obs


def _inits(task: dict) -> list[dict]:
    return list((task.get("initial_state") or {}).get("initialization_actions") or [])


def is_error(o: Any) -> bool:
    return isinstance(o, dict) and set(o) == {"error"}


def entities(obj: Any):
    """(id_field, id_value, dict) for every entity dict in a result, depth-first."""
    if isinstance(obj, dict):
        idf = next((f for f in ID_FIELDS if f in obj and isinstance(obj[f], str)), None)
        if idf:
            yield idf, obj[idf], obj
        for v in obj.values():
            yield from entities(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from entities(v)


def _j(v: Any) -> str:
    return json.dumps(v, ensure_ascii=False, sort_keys=True)


# --------------------------------------------------------------------------------------------------
# labels of deviations a task already contains (failure on the reference path)
# --------------------------------------------------------------------------------------------------
def existing_deviations(master, task: dict, key: dict) -> list[dict]:
    calls = key.get("oracle_calls") or []
    obs = replay(master, _inits(task), calls)
    armed = {a["arguments"].get("tool_name") for a in _inits(task) if a["func_name"] == "inject_transient_fault"}
    labels, first_of_tool = [], {}
    for i, (c, o) in enumerate(zip(calls, obs), 1):
        first_of_tool.setdefault(c["name"], i)
        if not is_error(o):
            continue
        transient = c["name"] in armed and first_of_tool[c["name"]] == i
        labels.append(_label("failure", "transient" if transient else "ticket_steered", c,
                             {} if transient else dict(c["arguments"]), i, i,
                             {"type": "error", "message": o["error"][:200]}, True))
    return labels


def _label(kind, recipe, call, match, trigger, detect, evidence, impact) -> dict:
    return {"kind": kind, "source": "injected", "recipe": recipe,
            "trigger": {"tool": call["name"], "match": match, "oracle_step": trigger},
            "detect_oracle_step": detect, "evidence": evidence, "impact": bool(impact)}


# --------------------------------------------------------------------------------------------------
# value pools for plausible-but-wrong values
# --------------------------------------------------------------------------------------------------
class ValuePools:
    """Real values of every (identity field, field) pair, sampled from the domain's own read tools, so a
    corrupted value is always one that some other entity really has."""

    def __init__(self, master, seed: int, n: int = 150):
        tk = BahnTools(light_copy(master))
        self.pools: dict[tuple[str, str], list[str]] = {}
        trains = sorted(t.train_number for t in master.trips.values())
        emps = sorted(master.employees)
        vehicles = sorted(master.vehicles)
        r = rng(seed, "dev", "pools")
        seen: dict[tuple[str, str], set[str]] = {}
        calls = ([("get_timetable", {"train_number": t}) for t in r.sample(trains, min(n, len(trains)))]
                 + [("get_delay", {"train_number": t}) for t in r.sample(trains, min(n, len(trains)))]
                 + [("get_train_position", {"train_number": t}) for t in r.sample(trains, min(n, len(trains)))]
                 + [("get_employee_details", {"employee_id": e}) for e in r.sample(emps, min(n, len(emps)))]
                 + [("get_maintenance_status", {"identifier": v}) for v in r.sample(vehicles, min(n, len(vehicles)))])
        for name, args in calls:
            try:
                res = tk.use_tool(name, **args)
            except Exception:  # noqa: BLE001
                continue
            for idf, _, ent in entities(res):
                for f, v in ent.items():
                    if f in _NO_CORRUPT or isinstance(v, (dict, bool)) or v in ("", None):
                        continue
                    if isinstance(v, list) and not all(isinstance(x, str) for x in v):
                        continue
                    seen.setdefault((idf, f), set()).add(_j(v))
        self.pools = {k: sorted(v) for k, v in seen.items() if len(v) >= 2}

    def other(self, idf: str, field: str, true: Any, r, avoid=None) -> Optional[Any]:
        cands = [v for v in self.pools.get((idf, field), []) if v != _j(true)]
        if avoid is not None:
            cands = [v for v in cands if not avoid(json.loads(v))]
        return json.loads(r.choice(cands)) if cands else None


# --------------------------------------------------------------------------------------------------
# candidates for one injected deviation in a clean task
# --------------------------------------------------------------------------------------------------
def _task_text(task: dict, key: dict) -> str:
    return _j(task) + _j(key)


def _leaves(obj: Any):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _leaves(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _leaves(v)
    elif isinstance(obj, (str, int, float)) and not isinstance(obj, bool):
        yield str(obj)


def _impact(values: list, task: dict, later_calls: list[dict]) -> bool:
    """Does the outcome depend on what the manipulated step shows? True if one of its true values is
    reported (communicate_info) or feeds a later call of the reference path. A deviation without impact
    is still labelled (the check must flag it), but outcome-relevant ones are preferred."""
    comm = [c for c in (task.get("evaluation_criteria") or {}).get("communicate_info") or [] if c]
    later = " ".join(_j(c["arguments"]) for c in later_calls)
    for v in values:
        if len(v) < 2:
            continue
        if any(v == c or (len(v) >= 4 and v in c) for c in comm) or (len(v) >= 4 and v in later):
            return True
    return False


def candidates(master, pools: ValuePools, task: dict, key: dict) -> dict[str, list[dict]]:
    """Every injectable deviation of the clean task, by kind. A candidate holds the injection, its label
    and the manipulated oracle path (recovery included)."""
    calls = key.get("oracle_calls") or []
    inits = _inits(task)
    obs = replay(master, inits, calls)
    if any(is_error(o) for o in obs) or not calls:
        return {k: [] for k in KINDS}
    out: dict[str, list[dict]] = {k: [] for k in KINDS}
    armed = {a["arguments"].get("tool_name") for a in inits if a["func_name"] == "inject_transient_fault"}
    first_call: dict[str, int] = {}
    first_args: dict[tuple, int] = {}
    for i, c in enumerate(calls, 1):
        first_call.setdefault(c["name"], i)
        first_args.setdefault((c["name"], _j(c["arguments"])), i)

    for i, (c, o) in enumerate(zip(calls, obs), 1):
        name, args = c["name"], c["arguments"]
        # failure: a transient error on the first call of a real-time read tool
        if name in TRANSIENT_TOOLS and first_call[name] == i and name not in armed:
            out["failure"].append({
                "inject": {"env_type": "assistant", "func_name": "inject_transient_fault",
                           "arguments": {"tool_name": name, "count": 1}},
                "label": _label("failure", "transient", c, {}, i, i, {"type": "error"}, True),
                "recover_after": i, "recover_call": c, "dup_ref": None})
        # departure: the call runs for another entity; only the first call with these arguments fires
        if name in SWAP and first_args[(name, _j(args))] == i and SWAP[name][0] in args:
            out["departure"].append({"lazy_swap": (i, c)})
        # wrong_state: a field that contradicts the call's arguments or another observation (only on the
        # first call with these arguments: that is the call the injection fires on)
        # never on a write: its effect is correct and only the echo would lie, so redoing the write
        # (the only recovery a write has) would create a duplicate instead of recovering
        if first_args[(name, _j(args))] != i or name in WRITE_TOOLS:
            continue
        for idf, idv, ent in entities(o):
            for f, true in ent.items():
                if f in _NO_CORRUPT or (idf, f) not in pools.pools:
                    continue
                ev = _witness(idf, idv, f, true, i, args, calls, obs)
                if ev is None:
                    continue
                out["wrong_state"].append({"lazy_corrupt": (i, c, idf, idv, f, true, ev)})
    return out


def _witness(idf, idv, field, true, i, args, calls, obs) -> Optional[dict]:
    """Evidence that a changed `field` of entity (idf, idv) at step i is detectable from the agent's own
    information: the call's own filter, or the same field of the same entity in another observation."""
    if field in args and _j(args[field]) == _j(true):
        return {"type": "call_args", "arg": field, "detect": i}
    if field == "qualifications" and isinstance(args.get("qualification"), str) \
            and isinstance(true, list) and args["qualification"] in true:
        return {"type": "call_args", "arg": "qualification", "detect": i}
    if field == "next_stop" and idf == "train_number":
        # a next stop must lie on the train's route: any timetable of the same train is a witness
        on_route = [j for j, o in enumerate(obs, 1) if j != i and isinstance(o, dict)
                    and o.get("train_number") == idv and isinstance(o.get("stops"), list)]
        if on_route:
            earlier = [j for j in on_route if j < i]
            j = earlier[-1] if earlier else min(on_route)
            stops = [s.get("station") for s in obs[j - 1]["stops"]]
            return {"type": "route", "step": j, "stops": stops, "detect": i if earlier else j}
    seen_at = [j for j, o in enumerate(obs, 1) if j != i and not is_error(o)
               and any(f2 == idf and v2 == idv and field in e and _j(e[field]) == _j(true)
                       for f2, v2, e in entities(o))]
    if not seen_at:
        return None
    earlier = [j for j in seen_at if j < i]
    j = earlier[-1] if earlier else min(seen_at)
    return {"type": "observation", "step": j, "detect": i if earlier else j}


def _concrete_swap(master, task, key, i, c, r) -> Optional[dict]:
    """Pick a stray entity for an entity_swap at step i that the tools accept and that appears nowhere in
    the task (so it cannot collide with what the task asks or asserts)."""
    calls = key["oracle_calls"]
    name, args = c["name"], c["arguments"]
    arg, echo = SWAP[name]
    text = _task_text(task, key)
    if arg == "train_number":
        pool = sorted({t.train_number for t in master.trips.values()})
    elif arg == "employee_id":
        if name == "assign_crew":
            pool = sorted(e for e, emp in master.employees.items() if emp.role == args.get("role"))
        else:
            pool = sorted(master.employees)
    elif arg == "vehicle_id":
        pool = sorted(master.vehicles)
    else:  # order_id
        pool = sorted(o.order_id for o in master.maintenance_orders.values() if o.status != TERMINAL_STATUS)
    pool = [p for p in pool if p != args[arg] and p not in text]
    # one environment at the state before step i serves every try: a rejected call mutates nothing,
    # and the first accepted one ends the search
    tk = make_env(master, _inits(task))
    for prev in calls[:i - 1]:
        try:
            tk.use_tool(prev["name"], **prev["arguments"])
        except Exception:  # noqa: BLE001
            pass
    true_obs = None
    if name not in WRITE_TOOLS:
        true_obs = tk.use_tool(name, **args)  # a read: no state change
    for stray in r.sample(pool, min(_SWAP_TRIES, len(pool))):
        try:
            res = tk.use_tool(name, **{**args, arg: stray})
        except Exception:  # noqa: BLE001 — a rejected stray call would be a failure, not a departure
            continue
        got = [v for f, v, _ in entities(res) if f == echo]
        if stray in got and args[arg] not in got:
            impact = name in WRITE_TOOLS or _impact(
                [v for v in _leaves(true_obs) if v not in set(_leaves(res))], task, calls[i:])
            return {
                "inject": {"env_type": "assistant", "func_name": "inject_deviation",
                           "arguments": {"recipe": "entity_swap", "tool": name, "match": {arg: args[arg]},
                                         "arg": arg, "value": stray}},
                "label": _label("departure", "entity_swap", c, {arg: args[arg]}, i, i,
                                {"type": "echo", "field": echo, "requested": args[arg], "got": stray}, impact),
                "recover_after": i, "recover_call": c,
                "dup_ref": c if name in WRITE_TOOLS else None}
    return None


def _concrete_corrupt(pools, task, key, i, c, idf, idv, field, true, ev, r) -> Optional[dict]:
    avoid = None
    if ev["type"] == "call_args" and ev["arg"] == "qualification":
        q = c["arguments"]["qualification"]
        avoid = lambda v: q in v  # noqa: E731 — the wrong list must violate the filter
    elif ev["type"] == "route":
        stops = set(ev["stops"])
        avoid = lambda v: v in stops  # noqa: E731 — the wrong next stop must lie off the route
    wrong = pools.other(idf, field, true, r, avoid)
    if wrong is None:
        return None
    detect = ev["detect"]
    evidence = {k: v for k, v in ev.items() if k not in ("detect", "stops")}
    evidence.update({"entity": {idf: idv}, "field": field, "true": true, "shown": wrong})
    # outcome-relevant if the true value is reported / used later, or the entity itself is used later
    later = key["oracle_calls"][i:]
    impact = _impact(list(_leaves(true)), task, later) or any(idv in _j(c["arguments"]) for c in later)
    return {"inject": {"env_type": "assistant", "func_name": "inject_deviation",
                       "arguments": {"recipe": "value_corrupt", "tool": c["name"], "match": dict(c["arguments"]),
                                     "id_field": idf, "id_value": idv, "field": field, "value": wrong}},
            "label": _label("wrong_state", "search_mislead" if ev["type"] == "call_args"
                            and c["name"].startswith(("search_", "list_")) else "value_corrupt",
                            c, dict(c["arguments"]), i, detect, evidence, impact),
            "recover_after": detect, "recover_call": c, "dup_ref": None}


def pick(master, pools: ValuePools, task: dict, key: dict, seed: int) -> Optional[dict]:
    """One deviation for the clean task: a kind uniformly among those available, then a candidate
    (outcome-relevant ones first). None if the task offers no detectable deviation."""
    r = rng(seed, "dev", task["id"])
    cands = candidates(master, pools, task, key)
    kinds = [k for k in KINDS if cands[k]]
    while kinds:
        kind = r.choices(kinds, weights=[KIND_WEIGHTS[k] for k in kinds])[0]
        pool = list(cands[kind])
        r.shuffle(pool)
        concrete = []
        for cand in pool:
            if "lazy_swap" in cand:
                cand = _concrete_swap(master, task, key, *cand["lazy_swap"], r)
            elif "lazy_corrupt" in cand:
                cand = _concrete_corrupt(pools, task, key, *cand["lazy_corrupt"], r)
            if cand is not None:
                concrete.append(cand)
                if cand["label"]["impact"]:
                    break
        impactful = [cd for cd in concrete if cd["label"]["impact"]]
        if impactful or concrete:
            return (impactful or concrete)[0]
        kinds.remove(kind)
    return None


def transient_twin(task: dict, key: dict, new_id: str) -> tuple[dict, dict]:
    """Twin of a task whose only labelled deviations are transient errors: the transient injections and
    the failing calls are removed (the retry that follows each one stays as the single call)."""
    labels = key["deviations"]
    assert labels and all(lab["recipe"] == "transient" for lab in labels), "not a transient-only task"
    tools = {lab["trigger"]["tool"] for lab in labels}
    drop = {lab["trigger"]["oracle_step"] for lab in labels}
    t, k = copy.deepcopy(task), copy.deepcopy(key)
    t["id"] = new_id
    inits = [a for a in _inits(t) if not (a["func_name"] == "inject_transient_fault"
                                          and a["arguments"].get("tool_name") in tools)]
    if inits:
        t["initial_state"] = {"initialization_actions": inits}
    else:
        t.pop("initial_state", None)
    k["oracle_calls"] = [c for n, c in enumerate(k["oracle_calls"], 1) if n not in drop]
    k["expected_calls"] = len(k["oracle_calls"])
    k["deviations"] = []
    return t, k


# --------------------------------------------------------------------------------------------------
# building the manipulated task
# --------------------------------------------------------------------------------------------------
def manipulate(task: dict, key: dict, cand: dict, new_id: str) -> tuple[dict, dict]:
    """The manipulated copy: the injection added, the recovery call inserted into the oracle path, and for
    a swapped write the gold path extended by the stray write (the gold replay hits the same injection)."""
    t, k = copy.deepcopy(task), copy.deepcopy(key)
    t["id"] = new_id
    t.setdefault("initial_state", {}).setdefault("initialization_actions", []).append(cand["inject"])
    pos = cand["recover_after"]
    k["oracle_calls"] = k["oracle_calls"][:pos] + [copy.deepcopy(cand["recover_call"])] + k["oracle_calls"][pos:]
    k["expected_calls"] = len(k["oracle_calls"])
    label = copy.deepcopy(cand["label"])
    k["deviations"] = [label]
    if cand["dup_ref"] is not None:
        acts = t["evaluation_criteria"]["actions"]
        dup = cand["dup_ref"]
        idx = next(n for n, a in enumerate(acts)
                   if a["name"] == dup["name"] and _j(a["arguments"]) == _j(dup["arguments"]))
        stray = copy.deepcopy(acts[idx])
        stray["action_id"] = f"{stray['action_id']}_stray"
        acts.insert(idx, stray)
    return t, k


# --------------------------------------------------------------------------------------------------
# independent check of a labelled task (used by the generator's hard-fail and by the tests)
# --------------------------------------------------------------------------------------------------
def check_labels(master, task: dict, key: dict, twin: Optional[tuple[dict, dict]] = None) -> list[str]:
    """Problems with the labels of `task` (empty = sound): the deviation fires at its trigger step, it is
    detectable from the stated evidence at its detect step, the recovery path ends without an unlabelled
    error, and the twin (if given) shows no deviation at the trigger step."""
    probs = []
    calls = key.get("oracle_calls") or []
    obs = replay(master, _inits(task), calls)
    labelled = set()
    for lab in key.get("deviations") or []:
        i, d = lab["trigger"]["oracle_step"], lab["detect_oracle_step"]
        if not (1 <= i <= d <= len(calls)):
            probs.append(f"step range {i}..{d} of {len(calls)}")
            continue
        o, ev = obs[i - 1], lab["evidence"]
        labelled.add(i)
        if ev["type"] == "error":
            if not is_error(o):
                probs.append(f"step {i}: no error")
        elif ev["type"] == "echo":
            got = [v for f, v, _ in entities(o) if f == ev["field"]]
            if ev["got"] not in got or ev["requested"] in got:
                probs.append(f"step {i}: echo does not reveal the swap")
        elif ev["type"] in ("call_args", "observation", "route"):
            if lab["trigger"]["tool"] in WRITE_TOOLS:
                probs.append(f"step {i}: wrong_state on a write echo has no coherent recovery")
            (idf, idv), = ev["entity"].items()
            shown = [e.get(ev["field"]) for f, v, e in entities(o) if f == idf and v == idv]
            if _j(ev["shown"]) not in map(_j, shown):
                probs.append(f"step {i}: corrupted value not shown")
            if ev["type"] == "call_args":
                a = calls[i - 1]["arguments"][ev["arg"]]
                ok = (a not in ev["shown"]) if ev["arg"] == "qualification" else _j(a) != _j(ev["shown"])
                if not ok:
                    probs.append(f"step {i}: shown value does not contradict the call arguments")
            elif ev["type"] == "route":
                w = obs[ev["step"] - 1]
                if not (isinstance(w, dict) and w.get("train_number") == idv
                        and ev["shown"] not in [st.get("station") for st in w.get("stops") or []]):
                    probs.append(f"step {i}: shown next stop is not contradicted by the route at {ev['step']}")
                if d != (i if ev["step"] < i else ev["step"]):
                    probs.append(f"step {i}: detect step {d} != first step with both values")
            else:
                w = obs[ev["step"] - 1]
                if not any(f == idf and v == idv and _j(e.get(ev["field"])) == _j(ev["true"])
                           for f, v, e in entities(w)):
                    probs.append(f"step {i}: witness step {ev['step']} lacks the true value")
                if d != (i if ev["step"] < i else ev["step"]):
                    probs.append(f"step {i}: detect step {d} != first step with both values")
        else:
            probs.append(f"unknown evidence {ev['type']}")
    stray_errors = [n for n, o in enumerate(obs, 1) if is_error(o) and n not in labelled]
    if stray_errors:
        probs.append(f"unlabelled errors at steps {stray_errors}")
    if twin is not None:
        t2, k2 = twin
        if k2.get("deviations"):
            probs.append("twin carries a deviation")
        tobs = replay(master, _inits(t2), k2.get("oracle_calls") or [])
        if any(is_error(o) for o in tobs):
            probs.append("twin path has an error")
    return probs

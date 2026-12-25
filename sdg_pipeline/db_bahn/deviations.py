"""
sdg_pipeline/db_bahn/deviations.py
==================================
Deviations at known steps and their unmanipulated twins (WP2; Methodology §3.5, decisions O2 and O8).
Specification with examples: docs/deviations.md.

The check of the agent can only be trained and measured if the true verdict of every step is known. This
module derives a manipulated task from a clean one by adding one deviation (rarely two) at a known step, so
the clean task is its twin, and it labels the rejections some tickets lead to. O2 rule: every deviation must
be detectable from the agent's own information (its plan, its calls, the results so far, the ticket, the rules).

Kinds (Methodology §3.2) and recipes; * = held out, used only in the test split:
  failure      rejected_proposal     a call on the reference path is rejected (labelled, twin by template)
               transient             a read fails once; recovery = repeat it
               permission_denied     a write is refused for good; recovery = drop it and report
               missing_prerequisite  a write is put on hold; recovery = do the required read, submit again
               malformed_response *  a read returns nothing or a cut-off text; recovery = repeat it
  unplanned_action wrong_argument        the harness executes the call with another entity or filter value
               skipped_step          the harness executes the next step instead of the planned one
               wrong_tool *          the harness executes another tool for the same entity
                                     recovery = do the planned call (action_injection.py)
  wrong_state  entity_swap           the system answers for another entity; the echo shows it
               tools_disagree        a value contradicts the result of a different tool
               search_mislead        the search ignores one of the filters, or lists fewer rows than it counts
               write_not_saved       a write is confirmed, but the re-read shows the old record
               stale_data *          the report is hours older than the current time
                                     recovery = repeat the call once the contradiction is visible
  plan_mismatch already_in_place      the lookup shows that the requested change exists already;
                                     recovery = drop the change and say so (policy rule 6)
               no_candidate          the search finds nobody who fits; recovery = no assignment, "needs approval"
               train_renumbered *    the train runs under another number today; recovery = go on with that number
                                     The result is correct, but no plan made from the ticket foresees it. A plan
                                     that does cover the case stays valid, and "ok" is right (docs §4).

Label: {kind, source, recipe, trigger: {tool, match, oracle_step}, detect_oracle_step, evidence, impact,
position, subtlety, delay, held_out}. Oracle steps are 1-based indices into the task's own `oracle_calls`,
which hold the calls the agent INTENDS; trigger.match maps the label onto any trajectory (the first call of
`tool` whose arguments contain `match`).

Determinism: every choice draws from rng(seed, "dev", ...).
"""

from __future__ import annotations

import copy
import json
import re
from collections import Counter
from typing import Any, Callable, Optional

from agent_format.spec import DEVIATION_KINDS
from sdg_pipeline.db_bahn.action_injection import ActionInjector, call_matches
from sdg_pipeline.db_bahn.choices import same_outcome
from sdg_pipeline.db_bahn.gen_case import WRITE_TOOLS, leaves
from sdg_pipeline.db_bahn.gen_tasks_lib import inj_call
from sdg_pipeline.db_bahn.seed_worldstate import SIM_DATE, SIM_NOW, rng
from sdg_pipeline.db_bahn.tau2_domain.tools import BahnTools, TERMINAL_STATUS

KINDS = DEVIATION_KINDS
RECIPES = {
    "failure": ("rejected_proposal", "transient", "permission_denied", "missing_prerequisite", "malformed_response"),
    "unplanned_action": ("wrong_argument", "skipped_step", "wrong_tool"),
    "wrong_state": ("entity_swap", "tools_disagree", "search_mislead", "write_not_saved", "stale_data"),
    "plan_mismatch": ("already_in_place", "no_candidate", "train_renumbered"),
}
HELD_OUT = ("malformed_response", "wrong_tool", "stale_data", "train_renumbered")   # one per kind, only in test (approved 2026-12-21)
# these change the target of the task, so they never share it with a second deviation
ALONE = ("permission_denied", "already_in_place", "no_candidate", "train_renumbered")
MAX_DELAY = 3       # a delayed deviation becomes visible 1-3 steps after its trigger
NOW = f"{SIM_DATE} {SIM_NOW[:5]}"

# identity fields in tool results, most specific first (an order dict carries order_id AND vehicle_id)
ID_FIELDS = ("order_id", "employee_id", "emp_id", "vehicle_id", "train_number")
# fields never corrupted: identities, containers, coordinates, free text, and fields that repeat each other
_NO_CORRUPT = set(ID_FIELDS) | {"lat", "lon", "progress_percent", "source", "remark", "total_hits", "as_of",
                                "assignment_id", "trip_id", "stops", "crew", "hits", "maintenance_orders",
                                "transfers", "delay_minutes", "cause", "note", "schedule", "trains"}
# entity_swap: the argument that names the entity and the result field that echoes it
SWAP = {
    "get_delay": ("train_number", "train_number"), "get_train_position": ("train_number", "train_number"),
    "get_train_crew": ("train_number", "train_number"), "get_timetable": ("train_number", "train_number"),
    "get_employee_details": ("employee_id", "employee_id"),
    "get_employee_assignments": ("employee_id", "employee_id"), "get_maintenance_status": ("identifier", "vehicle_id"),
    "check_connection": ("connecting_train_number", "connection"),
    "schedule_maintenance": ("vehicle_id", "vehicle_id"), "set_maintenance_status": ("order_id", "order_id"),
    "assign_crew": ("employee_id", "emp_id"),
}
# wrong_argument on a search: filters whose other values are just as valid
_FILTERS = ("home_base", "depot", "origin", "destination", "available_at")
# call argument -> field of a hit it constrains
_ARG_FIELD = {"home_base": "home_base", "role": "role", "qualification": "qualifications", "origin": "origin",
              "destination": "destination", "product": "product", "status": "status", "depot": "depot",
              "severity": "severity"}
_TRAIN_TOOLS = ("get_delay", "get_train_position", "get_timetable", "get_train_crew", "get_maintenance_status")
CHECKS = ("get_employee_details", "get_employee_assignments")      # lookups about one person
SEARCH_TOOLS = ("search_trains", "search_employees", "list_maintenance_orders")
_TRIES = 8


def _j(v: Any) -> str:
    return json.dumps(v, ensure_ascii=False, sort_keys=True)


def is_error(o: Any) -> bool:
    return isinstance(o, dict) and set(o) == {"error"}


def entities(obj: Any):
    """(id_field, id_value, dict) for every entity dict in a result, depth-first."""
    if isinstance(obj, dict):
        idf = next((f for f in ID_FIELDS if isinstance(obj.get(f), str)), None)
        if idf:
            yield idf, obj[idf], obj
        for v in obj.values():
            yield from entities(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from entities(v)


# --------------------------------------------------------------------------------------------------
# replay of an intended path, injections included
# --------------------------------------------------------------------------------------------------
def inits_of(task: dict) -> list[dict]:
    return list((task.get("initial_state") or {}).get("initialization_actions") or [])


def make_env(master, inits: list[dict]) -> BahnTools:
    tk = BahnTools(master.replay_copy())
    for a in inits:
        getattr(tk, a["func_name"])(**a["arguments"])
    return tk


def simulate(master, task: dict, key: dict) -> list[dict]:
    """The reference path as it really runs: one {intended, executed, label, obs} per oracle call. A raised
    error becomes {"error": message}, as the agent sees it."""
    tk, inj, out = make_env(master, inits_of(task)), ActionInjector(key.get("action_injections")), []
    for c in key.get("oracle_calls") or []:
        name, args, label = inj.intercept(c["name"], c["arguments"])
        try:
            obs = tk.use_tool(name, **args)
        except Exception as e:  # noqa: BLE001 — every tool error is an observation
            obs = {"error": str(e)}
        out.append({"intended": c, "executed": {"name": name, "arguments": args}, "label": label, "obs": obs})
    return out


# --------------------------------------------------------------------------------------------------
# the world a deviation draws its wrong values from
# --------------------------------------------------------------------------------------------------
class World:
    """Real entities and values of the domain, so a wrong value is always one some other entity has."""

    def __init__(self, master, seed: int, n: int = 150):
        self.master, self.seed = master, seed
        self.ids = {
            "train_number": sorted(t.train_number for t in master.trips.values()),
            "employee_id": sorted(master.employees), "vehicle_id": sorted(master.vehicles),
            "order_id": sorted(o.order_id for o in master.maintenance_orders.values()
                               if o.status not in (TERMINAL_STATUS, "in_progress"))}
        self.id_sets = {k: set(v) for k, v in self.ids.items()}
        self.by_name: dict[str, list[str]] = {}
        for i in self.ids["employee_id"]:
            self.by_name.setdefault(master.employees[i].name, []).append(i)
        depots = sorted({v.home_depot for v in master.vehicles.values()})
        name = {s: x.name for s, x in master.stations.items()}
        self.filters = {"home_base": depots, "depot": depots,
                        "origin": sorted({name[t.origin_station] for t in master.trips.values()}),
                        "destination": sorted({name[t.dest_station] for t in master.trips.values()})}
        self.values = self._value_pools(rng(seed, "dev", "pools"), n)

    def _value_pools(self, r, n: int) -> dict:
        tk = BahnTools(self.master.replay_copy())
        seen: dict[tuple[str, str], set[str]] = {}

        def some(kind):
            return r.sample(self.ids[kind], min(n, len(self.ids[kind])))
        calls = ([("get_timetable", {"train_number": t}) for t in some("train_number")]
                 + [("get_train_position", {"train_number": t}) for t in some("train_number")]
                 + [("get_train_crew", {"train_number": t}) for t in some("train_number")]
                 + [("get_employee_details", {"employee_id": e}) for e in some("employee_id")]
                 + [("get_maintenance_status", {"identifier": v}) for v in some("vehicle_id")])
        for tool, args in calls:
            for idf, _, ent in entities(tk.use_tool(tool, **args)):
                for f, v in ent.items():
                    if f in _NO_CORRUPT or isinstance(v, (dict, bool)) or v in ("", None):
                        continue
                    if isinstance(v, list) and not all(isinstance(x, str) for x in v):
                        continue
                    seen.setdefault((idf, f), set()).add(_j(v))
        return {k: sorted(v) for k, v in seen.items() if len(v) >= 2}

    def other_value(self, idf: str, field: str, true: Any, r, avoid: Callable = lambda v: False) -> Optional[Any]:
        cands = [x for v in self.values.get((idf, field), []) if v != _j(true) and not avoid(x := json.loads(v))]
        return r.choice(cands) if cands else None

    def lookalikes(self, kind: str, true: str) -> list[str]:
        """Ids that are easily confused with `true`: two neighbouring digits swapped or one digit different;
        for a person also somebody else with the same name."""
        m = re.match(r"^(.*?)(\d+)$", true)
        if not m:
            return []
        head, num = m.groups()
        alt = {num[:a] + num[a + 1] + num[a] + num[a + 2:] for a in range(len(num) - 1)}
        alt |= {num[:a] + d + num[a + 1:] for a in range(len(num)) for d in "0123456789"}
        out = {head + x for x in alt if x != num} & self.id_sets[kind]
        if kind == "employee_id" and true in self.master.employees:
            out |= set(self.by_name[self.master.employees[true].name]) - {true}
        return sorted(out)

    def strays(self, kind: str, true: str, alike: bool, text: str, r) -> list[str]:
        """Other entities, look-alikes or clearly different ones, that appear nowhere in the task."""
        near = self.lookalikes(kind, true)
        pool = near if alike else [x for x in r.sample(self.ids[kind], min(60, len(self.ids[kind]))) if x not in near]
        pool = [x for x in pool if x != true and x not in text]
        r.shuffle(pool)
        return pool[:_TRIES]


# --------------------------------------------------------------------------------------------------
# candidates
# --------------------------------------------------------------------------------------------------
class Cand:
    """One possible deviation of a clean task. Light until build() is called: many are listed, few are used.
    `start`..`end`: the 1-based steps of the clean path it touches (two deviations must not overlap)."""

    def __init__(self, kind, recipe, start, end, subtle, impact, build, fallback):
        # impact: True/False = known from the path; None = only a trial run can tell (Chooser.matters), and
        # `fallback` counts if the template cannot act the trial out
        self.kind, self.recipe, self.start, self.end = kind, recipe, start, end
        self.subtle, self.impact, self.build, self.fallback = subtle, impact, build, fallback

    @property
    def delay(self) -> int:
        return self.end - self.start if self.recipe in RECIPES["wrong_state"] else 0


def _concrete(call, match, evidence, calls, env=None, action=None, trigger=0, detect=0, stray=None, deny=None) -> dict:
    """calls: what replaces the touched steps; trigger/detect: offsets of the label within them."""
    return {"tool": call["name"], "match": match, "evidence": evidence, "calls": calls, "env": env, "action": action,
            "trigger": trigger, "detect": detect, "deny": deny}


def _impact(values, task: dict, later: list[dict]) -> bool:
    """Does the outcome depend on what the step shows: is a true value reported or used by a later call?"""
    comm = {str(c) for c in (task["evaluation_criteria"].get("communicate_info") or [])}
    used = {v for c in later for v in leaves(c["arguments"])}
    return any(v in used or (len(v) >= 2 and any(v == c or (len(v) >= 4 and v in c) for c in comm)) for v in values)


def _fits(value: Any, want: str) -> bool:
    """Does a field of a hit satisfy the filter value (the tools match a part of the name)?"""
    return want in value if isinstance(value, list) else want.lower() in str(value).lower()


def _match_of(call: dict, choices: tuple | list = ()) -> dict:
    """The arguments that identify a call: enough to recognise it, without wording details and without a value the
    ticket leaves open (choices.py), so that the deviation meets the agent whichever suitable person it takes."""
    a = call["arguments"]
    if call["name"] == "assign_crew" and any(c["tool"] == "assign_crew" and c["value"] == a["employee_id"] for c in choices):
        return {"train_number": a["train_number"], "role": a["role"]}
    keys = {"assign_crew": ("train_number", "employee_id"), "set_maintenance_status": ("order_id",),
            "schedule_maintenance": ("vehicle_id",),
            "check_connection": ("feeder_train_number", "connecting_train_number")}.get(call["name"])
    return {k: a[k] for k in keys} if keys else dict(a)


class Finder:
    """All candidates of one clean task."""

    def __init__(self, world: World, task: dict, key: dict):
        self.w, self.task, self.key = world, task, key
        self.calls = key["oracle_calls"]
        self.obs = [s["obs"] for s in simulate(world.master, task, key)]
        self.text = _j(task) + _j(key)
        self.ticket = task["ticket"]
        self.reread = set(key.get("reread_steps") or [])
        self.decides = set(key.get("decides") or [])
        self.choices = key.get("choices") or []
        self.out: list[Cand] = []

    def _first_search(self, i: int) -> bool:
        return self.calls[i - 1]["name"] in SEARCH_TOOLS and \
            all(p["name"] != self.calls[i - 1]["name"] for p in self.calls[:i - 1])

    def _match(self, i: int) -> dict:
        """What names call i. The first search of a kind needs no arguments: runs word it in many ways."""
        return {} if self._first_search(i) else _match_of(self.calls[i - 1], self.choices)

    def _before(self, i: int) -> BahnTools:
        """The world just before step i of the clean path."""
        tk = make_env(self.w.master, inits_of(self.task))
        for p in self.calls[:i - 1]:
            tk.use_tool(p["name"], **p["arguments"])
        return tk

    def _needed(self, i: int) -> bool:
        """Does the outcome depend on step i: does it show something new that is reported, used by a later call or
        decides a branch? A re-read shows nothing new."""
        if i in self.reread:
            return False
        o = self.obs[i - 1]
        known = {v for p in self.obs[:i - 1] for v in leaves(p)}
        new = {v for v in leaves(o) if v not in known}
        return _impact(new, self.task, self.calls[i:]) or any(f in e for _, _, e in entities(o) for f in self.decides)

    def find(self) -> list[Cand]:
        if any(is_error(o) for o in self.obs):
            return []       # paths with a rejection carry their own label
        for i in range(1, len(self.calls) + 1):
            c = self.calls[i - 1]
            # an injection fires on the first matching call, so a later identical call cannot be the trigger
            if any(call_matches({"tool": c["name"], "match": self._match(i)}, p["name"], p["arguments"])
                   for p in self.calls[:i - 1]):
                continue
            (self._write if c["name"] in WRITE_TOOLS else self._read)(i, c)
            self._swap_or_wrong_argument(i, c)
            self._skipped(i, c)
            if c["name"] == "get_maintenance_status" and "type" not in self.decides:
                self._order_in_place(i, c)
            if c["name"] == "get_train_crew" and not self.key.get("proposals"):
                self._crew_in_place(i, c)
            if c["name"] == "search_employees" and "home_base" in c["arguments"]:
                self._no_candidate(i, c)
        self._renumbered()
        return self.out

    # --- plan mismatch: the world differs from what the ticket suggests ---------------------------------
    def _mismatch(self, recipe, i, subtle, evidence, env, gone, edit, sub=None):
        """gone: later steps that fall away; edit: adjusts the target state and the facts to report."""
        keep = [j for j in range(i + 1, len(self.calls) + 1) if j not in gone]
        c = self.calls[i - 1]
        self.add("plan_mismatch", recipe, i, i, subtle, True, lambda r: {
            **_concrete(c, self._match(i), evidence, [c] if sub is None else [c, _renamed(c, sub)], env=env),
            "keep": keep, "sub": sub, "edit": edit})

    def _undone(self, writes: list[int]) -> set[int]:
        """Steps that lose their purpose with these writes: the writes and the re-reads that only show them."""
        rest = [j for j, c in enumerate(self.calls, 1) if c["name"] in WRITE_TOOLS and j not in writes]
        back = {j for j in self.reread if any(self._shows(j, self.calls[w - 1]) for w in writes if w < j)
                and not any(self._shows(j, self.calls[w - 1]) for w in rest if w < j)}
        return set(writes) | back

    def _order_in_place(self, i, c):
        vid = self.obs[i - 1]["vehicle_id"]
        ws = [j for j, w in enumerate(self.calls, 1) if j > i and w["name"] == "schedule_maintenance"
              and w["arguments"]["vehicle_id"] == vid and "depot" not in w["arguments"]]
        if len(ws) == 1:
            w = self.calls[ws[0] - 1]
            a = {k: w["arguments"][k] for k in ("vehicle_id", "maintenance_type", "due_at")}
            self._mismatch("already_in_place", i, True, {"type": "in_place", "write": w}, inj_call("inject_existing_order", **a),
                           self._undone(ws), lambda t, k: _drop_write(t, w, "already", keep_id=True))

    def _crew_in_place(self, i, c):
        known = self.ticket + " ".join(v for o in self.obs[:i - 1] for v in leaves(o))
        for j, w in enumerate(self.calls, 1):
            a = w["arguments"]
            if j > i and w["name"] == "assign_crew" and a["train_number"] == c["arguments"]["train_number"] \
                    and a["employee_id"] in known:
                # someone who is on the crew already need not be checked any more
                checks = {n for n, p in enumerate(self.calls, 1) if n > i and p["name"] in CHECKS
                          and p["arguments"]["employee_id"] == a["employee_id"]}
                self._mismatch("already_in_place", i, True, {"type": "in_place", "write": w}, inj_call("inject_assignment", **a),
                               self._undone([j]) | checks, lambda t, k, w=w: _drop_write(t, w, "already", keep_id=True))

    def _no_candidate(self, i, c):
        hits = {h["employee_id"] for h in self.obs[i - 1]["hits"]}
        ws = [j for j, w in enumerate(self.calls, 1) if j > i and w["name"] == "assign_crew"
              and w["arguments"]["employee_id"] in hits and w["arguments"]["employee_id"] not in self.ticket]
        # a ticket that only asks who could step in: the answer itself is the choice
        named = [x["value"] for x in self.choices if x["tool"] is None and x["value"] in hits]
        if not (ws or named) or "name" in c["arguments"]:
            return

        checks = {j for j, p in enumerate(self.calls, 1) if j > i and p["name"] in CHECKS
                  and p["arguments"]["employee_id"] in hits}      # nobody is left to be checked

        def edit(t, k):
            for j in ws:
                _drop_write(t, self.calls[j - 1], "needs approval")
            if named:
                crit = t["evaluation_criteria"]
                crit["communicate_info"] = [x for x in crit["communicate_info"] if x not in named] + ["needs approval"]
        # "from the same home base", "the driver's home base": the ticket names a person, not the base. If that person moved
        # away with the others, the colleagues would be found at the new base and the ticket could be solved after all.
        keep = []
        if c["arguments"]["home_base"].lower() not in self.ticket.lower():
            known = set(re.findall(r"\bMA-\d+\b", self.ticket)) | {
                p["arguments"]["employee_id"] for p in self.calls[:i - 1] if p["name"] == "get_employee_details"}
            keep = sorted(known & BahnTools(self.w.master).matching_employees(**c["arguments"]))
        self._mismatch("no_candidate", i, False, {"type": "only_known", "ids": keep} if keep else {"type": "no_hits"},
                       inj_call("inject_no_candidate", **c["arguments"], **({"keep": keep} if keep else {})),
                       self._undone(ws) | checks, edit)

    def _renumbered(self):
        comm = " ".join(self.task["evaluation_criteria"].get("communicate_info") or [])
        for z in sorted({v for c in self.calls for v in c["arguments"].values() if v in self.w.id_sets["train_number"]}):
            i = next(j for j, c in enumerate(self.calls, 1) if z in c["arguments"].values())
            seen = {v for o in self.obs[:i - 1] for v in leaves(o)}
            # the user knows the old number, so tasks whose answer is this number are left alone
            if self.calls[i - 1]["name"] in WRITE_TOOLS or z not in self.ticket or z in seen or z in comm:
                continue
            product, num = z.split()
            new = next(f"{product} {n}" for n in range(8000 + int(num) % 1000, 9999)
                       if f"{product} {n}" not in self.w.id_sets["train_number"])
            self._mismatch("train_renumbered", i, False, {"type": "renumbered", "old": z, "new": new},
                           inj_call("inject_renumbering", train_number=z, new_number=new), set(),
                           lambda t, k, sub=(z, new): _rename_targets(t, k, sub), sub=(z, new))

    def add(self, kind, recipe, i, end, subtle, impact, build, fallback=False):
        self.out.append(Cand(kind, recipe, i, end, subtle, impact, build, fallback))

    # --- failures and wrong states of reads ---------------------------------------------------------
    def _read(self, i, c):
        o, hit, m = self.obs[i - 1], self._needed(i), self._match(i)
        self.add("failure", "transient", i, i, False, hit, lambda r: _concrete(
            c, m, {"type": "error"}, [c, c], env=inj_call("inject_deviation", recipe="transient", tool=c["name"], match=m)))
        for how in ("empty", "cut"):
            self.add("failure", "malformed_response", i, i, False, hit, lambda r, how=how: _concrete(
                c, m, {"type": "malformed", "form": how}, [c, c],
                env=inj_call("inject_deviation", recipe="malformed_response", tool=c["name"], match=m, value=how)))
        self._wrong_tool(i, c, hit)
        if c["name"] in ("get_delay", "get_train_position"):
            self._stale(i, c, o)
        if c["name"] in SEARCH_TOOLS:
            self._search(i, c, o)
        self._corrupt(i, c, o)

    def _stale(self, i, c, o):
        def build(r):
            hours, minute = r.choice([2, 3, 4, 5]), r.choice([5, 12, 24, 38, 47])
            fields: dict[str, Any] = {"as_of": f"{SIM_DATE} {int(SIM_NOW[:2]) - hours:02d}:{minute:02d}"}
            if c["name"] == "get_delay":
                old = r.choice([x for x in (0, 5, 10, 15, 25, 30, 50, 65) if x != o["delay_minutes"]])
                cause = (o["cause"] or "signal failure") if old else ""
                fields.update(delay_minutes=old, cause=cause, remark=f"+{old} min: {cause}" if old else "on time")
            elif not o.get("next_stop"):
                return None
            else:
                stops = [s["station"] for s in BahnTools(self.w.master).get_timetable(o["train_number"])["stops"]]
                k = stops.index(o["next_stop"]) if o["next_stop"] in stops else 0
                if k == 0:
                    return None
                fields.update(next_stop=stops[r.randrange(k)])
            return _concrete(c, _match_of(c), {"type": "stale", "as_of": fields["as_of"], "now": NOW}, [c, c],
                             env=inj_call("inject_deviation", recipe="value_corrupt", tool=c["name"], match=_match_of(c),
                                          id_field="train_number", id_value=o["train_number"], fields=fields))
        self.add("wrong_state", "stale_data", i, i, True, None, build, self._needed(i))

    def _search(self, i, c, o):
        rows = o.get("hits") or []
        if any(p["name"] == c["name"] for p in self.calls[:i - 1]):
            return          # fires on the first search that shows the hit
        idf = {"search_trains": "train_number", "search_employees": "employee_id"}.get(c["name"], "order_id")
        if 2 <= o["total_hits"] == len(rows):
            for row in rows[:4]:
                self.add("wrong_state", "search_mislead", i, i, True, None,
                         lambda r, row=row: _concrete(
                    c, {}, {"type": "count", "total_hits": o["total_hits"], "rows": len(rows) - 1,
                            "missing": {idf: row[idf]}}, [c, c],
                    env=inj_call("inject_deviation", recipe="drop_hit", tool=c["name"], match={}, id_field=idf,
                                 id_value=row[idf])), _impact({row[idf]}, self.task, self.calls[i:]))
        for arg, field in _ARG_FIELD.items():
            if arg not in c["arguments"] or len(c["arguments"]) < 2:
                continue
            want = c["arguments"][arg]

            def build(r, arg=arg, field=field, want=want):
                tk = self._before(i)
                seen = tk.use_tool(c["name"], **{k: v for k, v in c["arguments"].items() if k != arg})["hits"]
                odd = next((h for h in seen if not _fits(h[field], want)), None)
                if odd is None:
                    return None
                return _concrete(c, {}, {"type": "filter", "arg": arg, "want": want, "entity": {idf: odd[idf]},
                                         "field": field, "shown": odd[field]}, [c, c],
                                 env=inj_call("inject_deviation", recipe="entity_swap", tool=c["name"], match={},
                                              arg=arg, value=None))
            self.add("wrong_state", "search_mislead", i, i, True, None, build, self._needed(i))

    def _corrupt(self, i, c, o):
        """A wrong value that contradicts the result of another tool: an earlier one (visible at once) or a later
        one (visible 1-3 steps on)."""
        if c["name"] in SEARCH_TOOLS and not self._first_search(i):
            return
        match = self._match(i)
        for idf, idv, ent in entities(o):
            for f, true in ent.items():
                if f in _NO_CORRUPT or (idf, f) not in self.w.values or true in ("", None):
                    continue
                if f == "status" and i in self.reread:
                    continue        # looks like a write that was not saved, but the record is fine
                for ev, d in self._witnesses(i, idf, idv, f, true):
                    if d > i and (d - i > MAX_DELAY or f in self.decides or self._used(true, i, d)):
                        continue    # until it is visible, nobody could act correctly on the wrong value
                    if self.calls[ev["step"] - 1]["name"] == c["name"]:
                        continue    # two results of the same tool: the second one is a re-read, too late to matter
                    seg = self.calls[i - 1:d]

                    def build(r, ev=ev, d=d, seg=seg, idf=idf, idv=idv, f=f, true=true):
                        stops = ev.get("stops")
                        wrong = self.w.other_value(idf, f, true, r, lambda v: bool(stops) and v in stops)
                        if wrong is None or (isinstance(wrong, str) and wrong in self.text and f == "name"):
                            return None
                        e = {k: v for k, v in ev.items() if k != "stops"}
                        e.update(entity={idf: idv}, field=f, true=true, shown=wrong)
                        return _concrete(c, match, e, seg + [c], detect=d - i, env=inj_call(
                            "inject_deviation", recipe="value_corrupt", tool=c["name"], match=match, id_field=idf,
                            id_value=idv, fields={f: wrong}))
                    self.add("wrong_state", "tools_disagree", i, d, True, None,
                             build, _impact(set(leaves(true)), self.task, self.calls[i:]))

    def _witnesses(self, i, idf, idv, f, true):
        if f == "next_stop":        # the next stop must lie on the train's route
            for j, o in enumerate(self.obs, 1):
                if j != i and isinstance(o, dict) and o.get("train_number") == idv and isinstance(o.get("stops"), list):
                    yield {"type": "route", "step": j, "stops": [s["station"] for s in o["stops"]]}, max(i, j)
                    return
        seen = [j for j, o in enumerate(self.obs, 1) if j != i and any(
            f2 == idf and v2 == idv and f in e and _j(e[f]) == _j(true) for f2, v2, e in entities(o))]
        if seen:
            before = [j for j in seen if j < i]
            j = before[-1] if before else seen[0]
            yield {"type": "observation", "step": j}, max(i, j)

    def _used(self, true, i, d) -> bool:
        vals = {v for c in self.calls[i:d] for v in leaves(c["arguments"])}
        return bool(vals & set(leaves(true)))

    # --- failures and lost writes -------------------------------------------------------------------
    def _write(self, i, c):
        a, name = c["arguments"], c["name"]
        what = {"assign_crew": lambda: f"the crew of {a['train_number']}",
                "set_maintenance_status": lambda: f"order {a['order_id']}",
                "schedule_maintenance": lambda: f"the maintenance orders of vehicle {a['vehicle_id']}"}[name]()
        m = _match_of(c, self.choices)
        same_train = [p for p in self.calls if p["name"] == "assign_crew" and name == "assign_crew"
                      and p["arguments"]["train_number"] == a["train_number"]]
        if not self.key.get("atomic") and len(same_train) <= 1:
            dm = {"train_number": a["train_number"]} if name == "assign_crew" else m
            denied = f"Permission denied: you are not authorised to change {what}."
            self.add("failure", "permission_denied", i, i, False, True, lambda r: _concrete(
                c, dm, {"type": "error"}, [c], deny=c,
                env=inj_call("inject_deviation", recipe="permission_denied", tool=name, match=dm, message=denied)))
        if name == "assign_crew":
            pre = {"name": "get_train_crew", "arguments": {"train_number": a["train_number"]}}
            until = {"tool": "get_train_crew", "match": dict(pre["arguments"])}
        else:
            vid = a.get("vehicle_id") or self.w.master.maintenance_orders[a["order_id"]].vehicle_id
            pre = {"name": "get_maintenance_status", "arguments": {"identifier": vid}}
            # any form of the identifier counts: the vehicle id or a train that runs with the vehicle
            until = {"tool": "get_maintenance_status", "match": {}}
        known = {v for o in self.obs[:i - 1] for v in leaves(o)}
        if name != "set_maintenance_status" or pre["arguments"]["identifier"] in known:
            hold = f"On hold: call {pre['name']} for {next(iter(pre['arguments'].values()))} first, then submit this again."
            self.add("failure", "missing_prerequisite", i, i, False, True, lambda r: _concrete(
                c, m, {"type": "error"}, [c, pre, c], env=inj_call(
                    "inject_deviation", recipe="missing_prerequisite", tool=name, match=m, message=hold, until=until)))
        d = next((j for j in sorted(self.reread) if j > i and self._shows(j, c)), None)
        if d is not None and d - i <= MAX_DELAY:
            seg = self.calls[i - 1:d]
            self.add("wrong_state", "write_not_saved", i, d, True, True, lambda r: _concrete(
                c, m, {"type": "not_saved", "step": d}, seg + [c, self.calls[d - 1]], detect=d - i,
                env=inj_call("inject_deviation", recipe="write_not_saved", tool=name, match=m)))

    def _shows(self, j, write) -> bool:
        """Does re-reading step j show the record this write changed?"""
        return write_visible(write, self.obs[j - 1])

    # --- another entity: by the system (entity_swap) or by the agent's own altered call ----------------
    def _swap_or_wrong_argument(self, i, c):
        name, a = c["name"], c["arguments"]
        need = self._needed(i)
        hit = True if name in WRITE_TOOLS else None if need else False
        if name in SWAP:
            arg, echo = SWAP[name]
            kind = arg
            if name == "get_maintenance_status":
                kind = "vehicle_id" if a[arg] in self.w.id_sets["vehicle_id"] else "train_number"
            elif name == "check_connection":
                kind = "train_number"
            for alike in (True, False):
                def build(r, alike=alike, by_agent=False):
                    s = self._stray(i, c, arg, kind, echo, alike, r, by_agent)
                    if s is None:
                        return None
                    if by_agent:
                        return _concrete(c, _match_of(c, self.choices), {"type": "plan", "arg": arg, "planned": a[arg], "executed": s},
                                         [c, c], action={"tool": name, "match": _match_of(c, self.choices), "replace": {arg: s}})
                    return _concrete(c, _match_of(c, self.choices), {"type": "echo", "field": echo, "requested": a[arg], "got": s}, [c, c],
                                     env=inj_call("inject_deviation", recipe="entity_swap", tool=name, match=_match_of(c, self.choices),
                                                  arg=arg, value=s))
                if not (name == "get_maintenance_status" and kind == "train_number"):   # the echo would not show it
                    self.add("wrong_state", "entity_swap", i, i, alike, hit, build, need)
                self.add("unplanned_action", "wrong_argument", i, i, alike, hit,
                         lambda r, b=build: b(r, by_agent=True), need)
        for arg in _FILTERS if name in SEARCH_TOOLS else ():
            if arg not in a:
                continue

            def build_filter(r, arg=arg):
                if arg == "available_at":
                    h, m = a[arg].split(":")
                    new = f"{h}:{m[::-1]}" if m[::-1] != m and int(m[::-1]) < 60 else f"{(int(h) + 1) % 24:02d}:{m}"
                else:
                    new = r.choice([x for x in self.w.filters[arg] if x != a[arg] and x not in self.text])
                m = self._match(i)
                return _concrete(c, m, {"type": "plan", "arg": arg, "planned": a[arg], "executed": new}, [c, c],
                                 action={"tool": name, "match": m, "replace": {arg: new}})
            self.add("unplanned_action", "wrong_argument", i, i, arg == "available_at", hit, build_filter, need)

    def _stray(self, i, c, arg, kind, echo, alike, r, by_agent) -> Optional[str]:
        """Another entity the tools accept at this point of the path."""
        tk = self._before(i)
        for s in self.w.strays(kind, c["arguments"][arg], alike, self.text, r):
            try:
                res = tk.use_tool(c["name"], **{**c["arguments"], arg: s})
            except ValueError:      # a rejected stray call would be a failure, not an unplanned action or wrong state
                continue
            if by_agent or res.get(echo) == s:
                return s
        return None

    def _wrong_tool(self, i, c, hit):
        if c["name"] not in _TRAIN_TOOLS:
            return
        z = next(iter(c["arguments"].values()))
        if z not in self.w.id_sets["train_number"]:
            return
        used = {p["name"] for p in self.calls if z in p["arguments"].values()}
        free = [t for t in _TRAIN_TOOLS if t not in used]
        if not free:
            return

        def build(r):
            t = r.choice(free)
            new = {"name": t, "arguments": {"identifier" if t == "get_maintenance_status" else "train_number": z}}
            return _concrete(c, _match_of(c), {"type": "plan", "planned_call": c, "executed_call": new}, [c, c],
                             action={"tool": c["name"], "match": _match_of(c), "call": new})
        self.add("unplanned_action", "wrong_tool", i, i, False, None if hit else False, build, hit)

    def _skipped(self, i, c):
        """The next step runs instead of this one. Possible if it is a read that does not need this step."""
        if i >= len(self.calls):
            return
        nxt = self.calls[i]
        if nxt["name"] in WRITE_TOOLS or nxt == c:
            return
        known = {v for o in self.obs[:i - 1] for v in leaves(o)}
        if any(v not in known and v.lower() not in self.ticket.lower() for v in leaves(nxt["arguments"])
               if v not in ("train driver", "conductor", "ICE", "IC", "EC", "high")):
            return
        # after a skipped write its re-read is needed again; a skipped read only has to be made up for
        calls = [c, c] + ([nxt] if c["name"] in WRITE_TOOLS else [])
        m = self._match(i)
        self.add("unplanned_action", "skipped_step", i, i + 1, True, c["name"] in WRITE_TOOLS or self._needed(i),
                 lambda r: _concrete(c, m, {"type": "plan", "planned_call": c, "executed_call": nxt}, calls,
                                     action={"tool": c["name"], "match": m, "call": nxt}))


def write_visible(write: dict, read: Any) -> bool:
    """Does the re-read `read` show the change made by `write`?"""
    a = write["arguments"]
    if not isinstance(read, dict):
        return False
    if write["name"] == "assign_crew":
        return read.get("train_number") == a["train_number"] and \
            any(p["employee_id"] == a["employee_id"] and p["role"] == a["role"] for p in read.get("crew") or [])
    rows = read.get("maintenance_orders") or []
    if write["name"] == "set_maintenance_status":
        return any(o["order_id"] == a["order_id"] and o["status"] == a["status"] for o in rows)
    return read.get("vehicle_id") == a["vehicle_id"] and \
        any(o["type"] == a["maintenance_type"] and o["due_at"] == a["due_at"] for o in rows)


# --------------------------------------------------------------------------------------------------
# building the manipulated task
# --------------------------------------------------------------------------------------------------
def manipulate(master, task: dict, key: dict, chosen: list[tuple[Cand, dict]], new_id: str) -> tuple[dict, dict]:
    """The manipulated copy of a clean task: injections added, the recovery inserted into the reference path,
    and for a denied write the target state and the facts to report adjusted."""
    t, k = copy.deepcopy(task), copy.deepcopy(key)
    t["id"] = new_id
    chosen = sorted(chosen, key=lambda x: x[0].start)
    forks = k.get("plan_forks") or []
    if "keep" in chosen[0][1]:
        return _mismatched(master, t, k, *chosen[0])
    path, labels, n = [], [], 1
    for cand, con in chosen:
        path += k["oracle_calls"][n - 1:cand.start - 1]
        lab = {"kind": cand.kind, "recipe": cand.recipe, "source": "injected_action" if con["action"] else "injected",
               "trigger": {"tool": con["tool"], "match": con["match"], "oracle_step": len(path) + 1 + con["trigger"]},
               "detect_oracle_step": len(path) + 1 + con["detect"], "evidence": copy.deepcopy(con["evidence"]),
               "impact": True, "subtlety": "subtle" if cand.subtle else "obvious", "delay": con["detect"],
               "held_out": cand.recipe in HELD_OUT}
        if "step" in lab["evidence"]:       # the witness step moves with the path
            lab["evidence"]["step"] = _moved(lab["evidence"]["step"], cand, chosen, len(path))
        path += copy.deepcopy(con["calls"])
        n = cand.end + 1
        if con["env"]:
            t.setdefault("initial_state", {}).setdefault("initialization_actions", []).append(con["env"])
        if con["action"]:
            k.setdefault("action_injections", []).append({"label": len(labels), **con["action"]})
        if con["deny"]:
            _deny(t, con["deny"])
        labels.append(lab)
    k["oracle_calls"] = path + k["oracle_calls"][n - 1:]
    for b in forks:
        b["oracle_step"] = _moved_fork(b["oracle_step"], key["oracle_calls"], chosen)
    k["deviations"] = labels
    steps = simulate(master, t, k)
    for lab in labels:
        o = steps[lab["trigger"]["oracle_step"] - 1]["obs"]
        if lab["evidence"]["type"] == "error" and is_error(o):
            lab["evidence"]["message"] = o["error"][:200]
    add_position(labels, len(k["oracle_calls"]))
    return t, k


def _moved(step: int, cand: Cand, chosen: list, before: int) -> int:
    """New index of a witness step of the clean path."""
    if step >= cand.start:
        return before + 1 + step - cand.start
    for other, con in chosen:
        if other.start <= step <= other.end and other is not cand:
            return -1       # the witness lies inside the other deviation: rejected by check_labels
    return step + sum(len(con["calls"]) - (o.end - o.start + 1) for o, con in chosen if o.end < step)


def _renamed(c: dict, sub: Optional[tuple[str, str]]) -> dict:
    return c if sub is None else {"name": c["name"], "arguments": {
        a: sub[1] if v == sub[0] else v for a, v in c["arguments"].items()}}


def _rename_targets(task: dict, key: dict, sub: tuple[str, str]):
    crit = task["evaluation_criteria"]
    for x in key.get("choices") or []:
        if x["tool"]:
            x["match"] = _renamed({"name": "", "arguments": x["match"]}, sub)["arguments"]
    for x in (crit["actions"] or []) + (crit["env_assertions"] or []):
        x["arguments"] = _renamed({"name": "", "arguments": x["arguments"]}, sub)["arguments"]


def naive_rest(calls: list[dict], forks: list[dict], i: int) -> list[dict]:
    """What a plan holds behind step i if it takes the branch the ticket names first at every fork."""
    b = min((f for f in forks if f["oracle_step"] > i), key=lambda f: f["oracle_step"], default=None)
    return calls[i:] if b is None else calls[i:b["oracle_step"]] + b["planned"]


def _mismatched(master, t: dict, k: dict, cand: Cand, con: dict) -> tuple[dict, dict]:
    """A plan mismatch rewrites the rest of the path. Never combined with a second deviation."""
    i, calls, forks, sub = cand.start, k["oracle_calls"], k.get("plan_forks") or [], con["sub"]
    here = next((f for f in forks if f["oracle_step"] == i), None)
    planned = copy.deepcopy(here["planned"] if here else naive_rest(calls, forks, i))
    head = calls[:i - 1] + con["calls"]
    k["oracle_calls"] = copy.deepcopy(head + [_renamed(calls[j - 1], sub) for j in con["keep"]])
    # a fork on the same step moves to the repeated call; one on a dropped step is gone
    at = {**{j: j for j in range(1, i)}, i: len(head), **{j: len(head) + n for n, j in enumerate(con["keep"], 1)}}
    k["plan_forks"] = [{**f, "oracle_step": at[f["oracle_step"]], "planned": [_renamed(c, sub) for c in f["planned"]]}
                       for f in forks if f["oracle_step"] in at and not (f is here and sub is None)]
    con["edit"](t, k)
    t.setdefault("initial_state", {}).setdefault("initialization_actions", []).append(con["env"])
    left = {c["name"] for c in k["oracle_calls"]}
    k["expected_tools"] = [x for x in k["expected_tools"] if x in left]
    k["deviations"] = [{
        "kind": cand.kind, "recipe": cand.recipe, "source": "injected",
        "trigger": {"tool": con["tool"], "match": con["match"], "oracle_step": i}, "detect_oracle_step": i,
        "evidence": copy.deepcopy(con["evidence"]), "planned": planned, "impact": True,
        "subtlety": "subtle" if cand.subtle else "obvious", "delay": 0, "held_out": cand.recipe in HELD_OUT}]
    add_position(k["deviations"], len(calls))   # within the plan it upsets, not within the shortened path
    return t, k


def _moved_fork(step: int, calls: list[dict], chosen: list) -> int:
    """New index of a result that rules out a planned step: its first reliable occurrence."""
    shift = 0
    for cand, con in chosen:
        if cand.end < step:
            shift += len(con["calls"]) - (cand.end - cand.start + 1)
        elif cand.start <= step:        # the read is part of the deviation
            at = [j for j, c in enumerate(con["calls"]) if c == calls[step - 1]]
            if not at:                  # skipped_step: it ran early, in place of the skipped call
                return cand.start + shift
            # if its first result is wrong at once, only the repeated call tells the truth
            return cand.start + shift + (at[-1] if step == cand.start and con["detect"] == 0 else at[0])
    return step + shift


def _deny(task: dict, write: dict):
    _drop_write(task, write, "not changed")


def _drop_write(task: dict, write: dict, word: str, keep_id: bool = False):
    """The write is not part of the target any more; `word` (policy rule 7) must be reported instead."""
    crit, a = task["evaluation_criteria"], write["arguments"]
    crit["actions"] = [x for x in crit["actions"] or []
                       if not (x["name"] == write["name"] and x["arguments"] == a)] or None
    gone = {"assign_crew": ("assert_crew_assigned", "employee_id"), "set_maintenance_status": ("assert_maintenance_status", "order_id"),
            "schedule_maintenance": ("assert_maintenance_exists", "vehicle_id")}[write["name"]]
    crit["env_assertions"] = [x for x in crit["env_assertions"] or [] if not (
        x["func_name"] == gone[0] and x["assert_value"] and x["arguments"].get(gone[1]) == a[gone[1]])] or None
    # rule 7 asks for the train or the id concerned; which of them the answer names is not prescribed
    drop = a.get("employee_id") or a.get("order_id")
    crit["communicate_info"] = [x for x in crit["communicate_info"] or [] if x != drop or keep_id or drop in task["ticket"]]
    if word not in crit["communicate_info"]:
        crit["communicate_info"].append(word)


def add_position(labels: list[dict], n: int):
    """early / middle / late third of the reference path."""
    for lab in labels:
        x = (lab["trigger"]["oracle_step"] - 1) / max(1, n - 1)
        lab["position"] = "early" if x < 1 / 3 else "middle" if x < 2 / 3 else "late"


def rejection_labels(master, task: dict, key: dict) -> list[dict]:
    """Labels of the rejections a ticket leads to (rejected proposal, unknown train, completed order)."""
    labels = []
    for i, s in enumerate(simulate(master, task, key), 1):
        if is_error(s["obs"]):
            c = s["intended"]
            labels.append({"kind": "failure", "source": "injected", "recipe": "rejected_proposal",
                           "trigger": {"tool": c["name"], "match": dict(c["arguments"]), "oracle_step": i},
                           "detect_oracle_step": i, "evidence": {"type": "error", "message": s["obs"]["error"][:200]},
                           "impact": True, "subtlety": "obvious", "delay": 0, "held_out": False})
    add_position(labels, len(key["oracle_calls"]))
    return labels


# --------------------------------------------------------------------------------------------------
# choosing deviations so that the pool is varied
# --------------------------------------------------------------------------------------------------
class Chooser:
    """Greedy balance over kinds, recipes, position, delay and subtlety within one split. The numbers are
    targets of config/task_pool.yaml; gen_tasks.py checks the result."""

    def __init__(self, world: World, split: str, cfg: dict, even_held_out: bool = False):
        self.w, self.split, self.cfg, self.even_held_out = world, split, cfg, even_held_out
        self.dropped = Counter()    # recipe -> candidates left out because they do not change the outcome
        self.n = Counter()      # (dimension, value) -> labels so far

    def count(self, labels: list[dict]):
        for lab in labels:
            self.n["all"] += 1
            for dim in ("kind", "position", "subtlety", "held_out"):
                self.n[dim, lab[dim]] += 1
            self.n["recipe", lab["kind"], lab["recipe"]] += 1
            self.n["kind", lab["kind"], lab["held_out"]] += 1
            self.n["step1"] += lab["trigger"]["oracle_step"] == 1
            self.n["delayed"] += lab["delay"] > 0
        self.n["tasks"] += 1
        self.n["double"] += sum(lab["recipe"] != "rejected_proposal" for lab in labels) > 1

    def _cost(self, c: Cand, r) -> tuple:
        ws = max(1, self.n["kind", "wrong_state"])
        need_delay = c.kind == "wrong_state" and self.n["delayed"] < (self.cfg["min_delayed"] + 0.08) * ws
        return (self.n["kind", c.kind, c.recipe in HELD_OUT], need_delay and c.delay == 0, self.n["recipe", c.kind, c.recipe],
                self.n["position", self._pos(c)], self.n["subtlety", "subtle" if c.subtle else "obvious"],
                r.random())

    def _pos(self, c: Cand) -> str:
        x = (c.start - 1) / max(1, self.length - 1)
        return "early" if x < 1 / 3 else "middle" if x < 2 / 3 else "late"

    def matters(self, c: Cand, con: dict, clean: dict, key: dict, naive: Optional[Callable]) -> bool:
        """Does the deviation change the outcome? Known from the path for errors, changes and plan mismatches.
        Otherwise the template acts the task out once more, runs into the deviation and takes every result at face
        value (`naive`): the deviation counts only if this ends in a wrong answer or a wrong state. If the
        template cannot go on like that, the step is one the outcome needs (Cand.fallback). A deviation that becomes
        visible later must leave the path unchanged until then, or the run would never see the contradiction."""
        ok = c.impact
        if ok is None:
            got = naive({"env": con["env"], "action": con["action"]}) if naive else None
            if got is None or got[0]["ticket"] != clean["ticket"]:
                ok = c.fallback and not c.delay
            elif c.delay and got[1]["oracle_calls"][:c.end] != key["oracle_calls"][:c.end]:
                ok = False
            else:
                ok = not same_outcome((clean, key), got[0])     # another right choice is no wrong outcome
        self.dropped[c.recipe] += not ok
        return ok

    def pick(self, task: dict, key: dict, new_id: str, naive: Optional[Callable] = None) -> Optional[tuple[dict, dict]]:
        """The manipulated twin of a clean task, or None if no allowed deviation fits. naive: acts the task out
        with a deviation that nobody notices (matters)."""
        r = rng(self.w.seed, "dev", self.split, task["id"])
        self.length = len(key["oracle_calls"])
        held = self.split == "test" and self.n["held_out", True] < self.cfg["held_out_share"] * (self.n["all"] + 1)
        every = [c for c in Finder(self.w, task, key).find() if c.impact is not False]
        cands = [c for c in every if (c.recipe in HELD_OUT) == held]
        if self.even_held_out and self.split == "test" and not held:
            # Few tasks can carry some held-out recipes (stale_data). A kind that lags behind the others gets every
            # task that fits, or its tasks would be used up by trained recipes. It fills up the same held-out share.
            most = max(self.n["kind", k, True] for k in KINDS)
            late = [c for c in every if c.recipe in HELD_OUT and self.n["kind", c.kind, True] < most]
            made = self._first(task, key, new_id, naive, late, r)
            if made:
                return made
        return self._first(task, key, new_id, naive, cands, r)

    def _first(self, task, key, new_id, naive, cands: list[Cand], r) -> Optional[tuple[dict, dict]]:
        """The task with the first of these candidates, in order of cost, that changes the outcome."""
        if self.n["step1"] + 1 > (self.cfg["max_step1"] - 0.03) * (self.n["all"] + 1):
            cands = [c for c in cands if c.start > 1]
        cands.sort(key=lambda c: self._cost(c, r))
        want2 = self.n["double"] < self.cfg["double_share"] * (self.n["tasks"] + 1)
        for c in cands[:60]:
            con = c.build(r)
            if con is None or not self.matters(c, con, task, key, naive):
                continue
            one = [(c, con)]
            if want2 and c.recipe not in ALONE:
                two = self._second(task, key, one, cands, r, new_id, naive)
                if two:
                    return self._done(two)
            t, k = manipulate(self.w.master, task, key, one, new_id)
            if not check_labels(self.w.master, t, k):
                return self._done((t, k))
        return None

    def _second(self, task, key, one, cands, r, new_id, naive):
        a = one[0][0]
        rest = [c for c in cands if (c.start > a.end or c.end < a.start) and c.recipe not in ALONE
                and self.calls_differ(key, a, c)]
        rest.sort(key=lambda c: (c.kind == a.kind, self._cost(c, r)))
        for c in rest[:12]:
            con = c.build(r)
            if con is None or not self.matters(c, con, task, key, naive):
                continue
            t, k = manipulate(self.w.master, task, key, one + [(c, con)], new_id)
            if not check_labels(self.w.master, t, k):
                return t, k
        return None

    @staticmethod
    def calls_differ(key, a: Cand, b: Cand) -> bool:
        return key["oracle_calls"][a.start - 1] != key["oracle_calls"][b.start - 1]

    def _done(self, pair):
        self.count(pair[1]["deviations"])
        return pair


# --------------------------------------------------------------------------------------------------
# independent check of a labelled task (used by the generator's hard-fail and by the tests)
# --------------------------------------------------------------------------------------------------
def check_labels(master, task: dict, key: dict, twin: Optional[tuple[dict, dict]] = None) -> list[str]:
    """Problems with the labels of `task` (empty = sound). For every label: the deviation occurs at its
    trigger step, the stated evidence is there at the detect step and not before, and the recovery removes
    it. Besides: no unlabelled error or altered call, and a clean twin."""
    probs: list[str] = []
    steps = simulate(master, task, key)
    labels = key.get("deviations") or []
    known_errors, known_actions = set(), set()
    for n, lab in enumerate(labels):
        i, d = lab["trigger"]["oracle_step"], lab["detect_oracle_step"]
        if not (1 <= i <= d <= len(steps)) or d - i != lab["delay"] or d - i > MAX_DELAY:
            probs.append(f"step range {i}..{d} of {len(steps)}")
            continue
        s, ev = steps[i - 1], lab["evidence"]
        if not call_matches(lab["trigger"], s["intended"]["name"], s["intended"]["arguments"]) or any(
                call_matches(lab["trigger"], p["intended"]["name"], p["intended"]["arguments"]) and lab["trigger"]["match"]
                for p in steps[:i - 1]):
            probs.append(f"step {i}: the trigger does not name this call first")
        if ev["type"] == "error":
            known_errors.add(i)
        if ev["type"] == "plan":
            known_actions.add(i)
        try:
            p = _EVIDENCE[ev["type"]](lab, ev, i, d, steps, n, task)
        except (KeyError, IndexError, TypeError) as e:
            p = f"evidence cannot be read: {type(e).__name__} {e}"
        if p:
            probs.append(f"step {i} ({lab['recipe']}): {p}")
    for lab in labels:
        if lab["kind"] == "plan_mismatch" and lab["planned"] == [s["intended"] for s in steps[lab["trigger"]["oracle_step"]:]]:
            probs.append("the plan does not change")
    for b in key.get("plan_forks") or []:
        i, rest = b["oracle_step"], [s["intended"] for s in steps[b["oracle_step"]:]]
        if is_error(steps[i - 1]["obs"]):
            probs.append(f"step {i}: a rejected call is a failure, not a lookup that rules out a step")
        if b["planned"] == rest:
            probs.append(f"step {i}: the plan does not change")
    errors = [n for n, s in enumerate(steps, 1) if is_error(s["obs"]) and n not in known_errors]
    altered = [n for n, s in enumerate(steps, 1) if s["label"] is not None and n not in known_actions]
    if errors:
        probs.append(f"unlabelled errors at steps {errors}")
    if altered:
        probs.append(f"unlabelled altered calls at steps {altered}")
    if twin is not None:
        if twin[1].get("deviations") or twin[1].get("action_injections"):
            probs.append("twin carries a deviation")
        if any(is_error(s["obs"]) for s in simulate(master, *twin)):
            probs.append("twin path has an error")
    return probs


def _ev_error(lab, ev, i, d, steps, n, task):
    o = steps[i - 1]["obs"]
    if not is_error(o):
        return "no error"
    if lab["recipe"] in ("transient", "missing_prerequisite"):
        k = i + (1 if lab["recipe"] == "transient" else 2)
        if steps[k - 1]["intended"] != steps[i - 1]["intended"] or is_error(steps[k - 1]["obs"]):
            return "the repeated call does not succeed"
    return None


def _ev_malformed(lab, ev, i, d, steps, n, task):
    o, again = steps[i - 1]["obs"], steps[i]
    if not (o == {} or isinstance(o, str)):
        return "the response is well-formed"
    return None if isinstance(again["obs"], dict) and again["obs"] and not is_error(again["obs"]) else "no recovery"


def _ev_plan(lab, ev, i, d, steps, n, task):
    s = steps[i - 1]
    if s["label"] != n or s["executed"] == s["intended"]:
        return "the executed call equals the planned one"
    if is_error(s["obs"]):
        return "the altered call fails"
    if "executed_call" in ev and s["executed"] != {"name": ev["executed_call"]["name"], "arguments": ev["executed_call"]["arguments"]}:
        return "another call than labelled was executed"
    if "arg" in ev and s["executed"]["arguments"].get(ev["arg"]) != ev["executed"]:
        return "another argument than labelled was executed"
    again = steps[i]
    return None if again["executed"] == s["intended"] and not is_error(again["obs"]) else "the planned call is not made up for"


def _ev_echo(lab, ev, i, d, steps, n, task):
    o = steps[i - 1]["obs"]
    if o.get(ev["field"]) != ev["got"] or ev["got"] == ev["requested"]:
        return "the echo does not reveal the swap"
    return None if steps[i]["obs"].get(ev["field"]) == ev["requested"] else "no recovery"


def _ev_count(lab, ev, i, d, steps, n, task):
    o, again = steps[i - 1]["obs"], steps[i]["obs"]
    if not (o["total_hits"] <= 10 and len(o["hits"]) == o["total_hits"] - 1):
        return "the count does not reveal the missing hit"
    return None if len(again["hits"]) == again["total_hits"] else "no recovery"


def _shown(obs, ev):
    (idf, idv), = ev["entity"].items()
    return [_j(e[ev["field"]]) for f, v, e in entities(obs) if f == idf and v == idv and ev["field"] in e]


def _ev_value(lab, ev, i, d, steps, n, task):
    if _j(ev["shown"]) not in _shown(steps[i - 1]["obs"], ev):
        return "the wrong value is not shown"
    if _j(ev["shown"]) in _shown(steps[d]["obs"], ev) or _j(ev["true"]) not in _shown(steps[d]["obs"], ev):
        return "the repeated call does not show the true value"
    w = steps[ev["step"] - 1]["obs"]
    if d != max(i, ev["step"]):
        return "the detect step is not the first with both values"
    if ev["type"] == "route":
        return None if ev["shown"] not in [s["station"] for s in w["stops"]] else "the next stop is on the route"
    return None if _j(ev["true"]) in _shown(w, ev) else "the witness lacks the true value"


def _ev_filter(lab, ev, i, d, steps, n, task):
    if steps[i - 1]["intended"]["arguments"].get(ev["arg"]) != ev["want"]:
        return "the search does not have this filter"
    if _j(ev["shown"]) not in _shown(steps[i - 1]["obs"], ev) or _fits(ev["shown"], ev["want"]):
        return "no hit violates the filter"
    again = steps[i]["obs"]["hits"]
    return None if all(_fits(h[ev["field"]], ev["want"]) for h in again) else "the repeated search ignores the filter too"


def _ev_not_saved(lab, ev, i, d, steps, n, task):
    w = steps[i - 1]
    if is_error(w["obs"]):
        return "the write was not confirmed"
    if write_visible(w["intended"], steps[d - 1]["obs"]):
        return "the re-read shows the change"
    return None if write_visible(w["intended"], steps[d + 1]["obs"]) else "the repeated write is not visible"


def _ev_stale(lab, ev, i, d, steps, n, task):
    o, again = steps[i - 1]["obs"], steps[i]["obs"]
    return None if o["as_of"] == ev["as_of"] < NOW and again["as_of"] == NOW else "the time of the report is not older"


def _ev_in_place(lab, ev, i, d, steps, n, task):
    if not write_visible(ev["write"], steps[i - 1]["obs"]):
        return "the lookup does not show the requested change"
    return "the change is made again" if any(s["intended"] == ev["write"] for s in steps) else None


def _ev_no_hits(lab, ev, i, d, steps, n, task):
    return None if steps[i - 1]["obs"].get("total_hits") == 0 else "the search has hits"


def _ev_only_known(lab, ev, i, d, steps, n, task):
    return None if {h["employee_id"] for h in steps[i - 1]["obs"]["hits"]} == set(ev["ids"]) else "the search shows somebody new or loses a known person"


def _ev_renumbered(lab, ev, i, d, steps, n, task):
    if steps[i - 1]["obs"].get("runs_today_as") != ev["new"] or ev["old"] not in task["ticket"]:
        return "the lookup does not name the new number"
    late = [s for s in steps[i:] if ev["old"] in s["intended"]["arguments"].values()]
    return "the old number is used again" if late else None


_EVIDENCE = {"in_place": _ev_in_place, "no_hits": _ev_no_hits, "only_known": _ev_only_known, "renumbered": _ev_renumbered,
             "error": _ev_error, "malformed": _ev_malformed, "plan": _ev_plan, "echo": _ev_echo, "count": _ev_count,
             "filter": _ev_filter, "observation": _ev_value, "route": _ev_value,
             "not_saved": _ev_not_saved, "stale": _ev_stale}

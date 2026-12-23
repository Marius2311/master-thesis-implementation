"""
sdg_pipeline/db_bahn/gen_case.py
================================
Case: the one way a template builds a task (WP2). A template acts out the reference solution on a live copy
of the world; every call is executed and recorded, so the answer key can only contain what the tools really
return. From the recorded path the module also derives numbers that describe its structure.

    c = Case(g, inits)                       # world copy with the scenario of the ticket applied
    d = c.do("get_delay", train_number=z)    # executed, recorded in oracle_calls, result returned
    c.write("set_maintenance_status", ...)   # a change: also reference action + state assertion
    c.fail("assign_crew", ...)               # a call the domain rejects: part of the path, labelled later
    return c.build(ticket, purpose, comm)

While g.trial is set, the case runs into that deviation without noticing it: gen_tasks.py compares the outcome with
the clean one to see whether the deviation matters (deviations.Chooser.matters).

Structure (docs/deviations.md §6): the numbers that describe how much planning a task needs, computed on the path
without an injected deviation: longest chain of dependent steps, conditions, constraints, values to look up and
steps that a lookup rules out. A step depends on an earlier one if one of its arguments is not in the ticket and
was returned by that earlier step, or if it reads back a change. Conditions and constraints are properties of the
ticket and are declared by the template. These numbers describe the tasks, they are no difficulty scale: neither
the base model nor the teacher failed more often on tasks with higher numbers (22 Dec 2026).
"""

from __future__ import annotations

from typing import Any, Optional

from sdg_pipeline.db_bahn.action_injection import ActionInjector
from sdg_pipeline.db_bahn.gen_tasks_lib import (
    Gen, _apply, build_task, env_assert, oc, ref_action)
from sdg_pipeline.db_bahn.tau2_domain.tools import TERMINAL_STATUS

WRITE_TOOLS = ("schedule_maintenance", "assign_crew", "set_maintenance_status")


def leaves(obj: Any):
    """Every scalar of a result as a string."""
    if isinstance(obj, dict):
        for v in obj.values():
            yield from leaves(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from leaves(v)
    elif isinstance(obj, (str, int, float)) and not isinstance(obj, bool):
        yield str(obj)


def structure(ticket: str, calls: list[dict], obs: list, conditions: int, constraints: int, forks: tuple = ()) -> dict:
    """How much planning a task needs, from its reference path and its declared conditions and constraints."""
    low = ticket.lower()
    seen = [set(leaves(o)) for o in obs]
    chain, looked_up = [], set()
    for j, c in enumerate(calls):
        deps = set()
        for v in leaves(c["arguments"]):
            if v.lower() in low:
                continue
            src = [i for i in range(j) if v in seen[i]]
            if src:
                looked_up.add(v)
                deps.add(src[0])
        if c["name"] not in WRITE_TOOLS:  # reading back a change depends on it
            deps |= {i for i in range(j) if calls[i]["name"] in WRITE_TOOLS and _reads_back(c, calls[i], obs[i])}
        chain.append(1 + max((chain[i] for i in deps), default=0))
    ruled_out = max((len(f["planned"]) - (len(calls) - f["oracle_step"]) for f in forks), default=0)
    return {"chain": max(chain, default=0), "conditions": conditions, "constraints": constraints,
            "lookups": len(looked_up), "ruled_out": max(0, ruled_out)}


def _reads_back(read: dict, write: dict, result: Any) -> bool:
    if write["name"] == "assign_crew":
        return read["name"] == "get_train_crew" and \
            read["arguments"].get("train_number") == write["arguments"]["train_number"]
    vid = result.get("vehicle_id") if isinstance(result, dict) else None
    return read["name"] == "get_maintenance_status" and read["arguments"].get("identifier") == vid


class Case:
    def __init__(self, g: Gen, inits: Optional[list[dict]] = None):
        self.g, self.inits = g, list(inits or [])
        trial = g.trial or {}
        self.tk = _apply(g.fresh(), self.inits + ([trial["env"]] if trial.get("env") else []))
        self.altered = ActionInjector([{"label": 0, **trial["action"]}] if trial.get("action") else None)
        self.calls: list[dict] = []
        self.obs: list[Any] = []
        self.refs: list[dict] = []
        self.asserts: list[dict] = []
        self.rejected = False
        self.reread: list[int] = []      # 1-based steps that read back a change
        self.forks: list[dict] = []     # results that rule out planned steps (rules_out)
        self.choices: list[dict] = []   # values the ticket leaves open (choices.py)

    def do(self, _tool: str, **args) -> Any:
        name, real, _ = self.altered.intercept(_tool, args)
        res = self.tk.use_tool(name, **real)
        self.calls.append(oc(_tool, **args))
        self.obs.append(res)
        return res

    def fail(self, _tool: str, **args) -> str:
        """A call the domain must reject (otherwise the template is wrong)."""
        try:
            self.tk.use_tool(_tool, **args)
        except ValueError as e:
            self.calls.append(oc(_tool, **args))
            self.obs.append({"error": str(e)})
            self.rejected = True
            return str(e)
        raise AssertionError(f"{_tool}({args}) was expected to be rejected")

    def write(self, _tool: str, **args) -> Any:
        res = self.do(_tool, **args)
        self.refs.append(ref_action(len(self.refs) + 1, _tool, **args))
        if _tool == "assign_crew":
            self.asserts.append(env_assert("assert_crew_assigned", train_number=args["train_number"],
                                           employee_id=args["employee_id"]))
        elif _tool == "set_maintenance_status":
            self.asserts.append(env_assert("assert_maintenance_status", order_id=args["order_id"],
                                           status=args["status"]))
        else:
            self.asserts.append(env_assert("assert_maintenance_exists", vehicle_id=args["vehicle_id"],
                                           maintenance_type=args["maintenance_type"]))
        return res

    def back(self, _tool: str, **args) -> Any:
        """Read a changed record again (policy rule 5)."""
        res = self.do(_tool, **args)
        self.reread.append(len(self.calls))
        return res

    def rules_out(self, reason: str, *planned: dict, step: Optional[int] = None):
        """The result of `step` (default: the last one) decides between branches the ticket announces, and it rules
        out the one named first. `planned`: the calls that would have followed on that branch; an id nobody can
        know yet is written as <...>. A plan that covers both cases stays as it is ("ok"); a plan that only has the
        first one must change, which is a plan_mismatch (Marius, 2026-12-21). So this is no fixed label: the right
        verdict depends on the agent's own plan (docs/deviations.md §4)."""
        self.forks.append({"oracle_step": step or len(self.calls), "reason": reason, "planned": list(planned)})

    # --- open choices: several right answers (choices.py) ----------------------------------------
    def crew_of(self, z: str) -> set[str]:
        """The people on a train's crew, from the world and not from a (possibly manipulated) lookup."""
        trip = self.tk._find_trip(z)
        return {a.emp_id for a in self.tk.db.assignments if a.trip_id == trip.trip_id}

    def choose(self, hits: list[dict], valid: list[str], z: Optional[str], role: str, known=()) -> Optional[str]:
        """One suitable person from a search result as the example of the reference solution; everybody in `valid` is
        just as right. z: the train of the assignment that decides, None if the answer itself does. known: ids that
        may be mentioned without being offered. None if nobody suitable is visible on the result page."""
        ids = [h["employee_id"] for h in hits]
        if self.g.rule:     # matched ticket (docs/deviations.md §6.2): exactly one person is right
            best = min if self.g.rule == "lowest" else max
            if not self.g.trial:
                ids, valid = [i for i in ids if i in valid], [best(valid)] if valid else []
            seen = [i for i in ids if i in valid or (self.g.trial and i not in known)]
            ids = [best(seen)] if seen else []
            if self.g.trial:
                valid = ids
        # a run that takes a manipulated result at face value cannot tell who is really suitable
        new = next((i for i in ids if i in valid or (self.g.trial and i not in known)), None)
        if new is not None:
            choice = {"value": new, "arg": "employee_id", "tool": "assign_crew" if z else None, "valid": valid}
            self.choices.append({**choice, "match": {"train_number": z, "role": role}} if z else
                                {**choice, "known": sorted(known)})
        return new

    # --- frequent steps -----------------------------------------------------------------------
    def assign(self, z: str, emp_id: str, role: str):
        self.write("assign_crew", train_number=z, employee_id=emp_id, role=role)
        self.back("get_train_crew", train_number=z)

    def start(self, *orders: dict):
        """Set orders (rows with order_id and vehicle_id) to in_progress and read their vehicles back."""
        for o in orders:
            self.write("set_maintenance_status", order_id=o["order_id"], status="in_progress")
        for vid in dict.fromkeys(o["vehicle_id"] for o in orders):
            self.back("get_maintenance_status", identifier=vid)

    def schedule(self, vid: str, mtype: str, due: str, **kw):
        self.write("schedule_maintenance", vehicle_id=vid, maintenance_type=mtype, due_at=due, **kw)
        self.back("get_maintenance_status", identifier=vid)

    def schedule_open(self, vid: str, mtype: str, due: str, window: tuple[str, str]):
        """Schedule a maintenance whose due date is open within `window`; `due` is the example."""
        self.schedule(vid, mtype, due)
        self.choices.append({"value": due, "arg": "due_at", "tool": "schedule_maintenance",
                             "match": {"vehicle_id": vid, "maintenance_type": mtype}, "range": list(window)})

    def no_change(self, *asserts: dict):
        self.asserts += list(asserts)

    # --- the task -----------------------------------------------------------------------------
    def build(self, ticket: str, purpose: str, comm: list[str], conditions: int = 0, constraints: int = 1,
              optional: tuple = (), decides: tuple = (), forbidden: tuple = (), facts: Optional[dict] = None):
        """optional: tools of the path another correct solution may skip; decides: result fields the ticket's
        decisions rest on (a delayed deviation never touches them, deviations.py)."""
        if self.g.rule:
            ticket += f" If several people are suitable, take the one with the {self.g.rule} employee id."
        action = bool(self.refs)
        comm = list(dict.fromkeys(str(x) for x in comm))
        task = build_task("", ticket, purpose, self.inits, self.refs, self.asserts, comm,
                          ["DB", "ENV_ASSERTION", "COMMUNICATE"] if action else ["COMMUNICATE"])
        back = {self.calls[i - 1]["name"] for i in self.reread}
        only_back = {t for t in back if all(i in self.reread for i, c in enumerate(self.calls, 1) if c["name"] == t)}
        expected = [t for t in dict.fromkeys(c["name"] for c in self.calls)
                    if t not in optional and t not in only_back]
        key = {"kind": "action" if action else ("refusal" if forbidden else "info"),
               "expected_tools": expected, "oracle_calls": self.calls, "reread_steps": self.reread,
               "plan_forks": self.forks, "choices": self.choices,
               "decides": list(decides), "facts": facts or {},
               "structure": structure(ticket, self.calls, self.obs, conditions, constraints, tuple(self.forks))}
        if forbidden:
            key["forbidden_tools"] = list(forbidden)
        return task, key


def delay_comm(v: dict) -> list[str]:
    """What an answer about a delay must contain."""
    if v["delay_minutes"] <= 0:
        return ["on time"]
    return [f"{v['delay_minutes']} min", v["cause"] or "no cause recorded"]


def is_open(o: dict) -> bool:
    return o["status"] in ("planned", "overdue")


def closed(o: dict) -> bool:
    return o["status"] == TERMINAL_STATUS


def most_urgent(orders: list[dict]) -> Optional[dict]:
    """Policy rule 4: highest severity, then earliest due date. None if two orders tie."""
    rank = {"high": 0, "medium": 1, "low": 2}
    rows = sorted(orders, key=lambda o: (rank[o["severity"]], o["due_at"]))
    if not rows or (len(rows) > 1 and (rows[0]["severity"], rows[0]["due_at"]) == (rows[1]["severity"], rows[1]["due_at"])):
        return None
    return rows[0]

"""Trace-building helpers shared by the db_bahn tests (moved out of evaluation/trajectory_reward.py)."""
import json


def mk_call(i, _name, **args):
    # positional is _name so tool arguments literally named `name` (search_employees)
    # don't collide with the parameter
    return {"id": f"call_{i}", "type": "function",
            "function": {"name": _name, "arguments": json.dumps(args, ensure_ascii=False)}}


def env_for(dom, task):
    """Fresh solo environment with the task's initialization_actions applied (fault injection)."""
    env = dom.get_environment(solo_mode=True)
    inits = (task.get("initial_state") or {}).get("initialization_actions") or []
    if inits:
        from tau2.data_model.tasks import EnvFunctionCall
        env.run_env_function_calls([EnvFunctionCall.model_validate(a) for a in inits])
    return env


def oracle_trace(dom, task, key):
    """Replay oracle_calls on a fresh initialized env -> messages sans final answer."""
    env = env_for(dom, task)
    ms = [{"role": "system", "content": "…"}, {"role": "user", "content": task["ticket"]}]
    for i, c in enumerate(key["oracle_calls"], 1):
        ms.append({"role": "assistant", "content": "", "tool_calls": [mk_call(i, c["name"], **c["arguments"])]})
        try:
            body = json.dumps(env.use_tool(c["name"], **c["arguments"]), ensure_ascii=False, default=str)
        except Exception as e:  # noqa: BLE001 — the error observation IS the trace content
            body = json.dumps({"error": f"{type(e).__name__}: {e}"}, ensure_ascii=False)
        ms.append({"role": "tool", "tool_call_id": f"call_{i}", "content": body})
    return ms


def copy(msgs):
    """Deep copy via JSON — fixtures hand out originals, tests mutate copies."""
    return json.loads(json.dumps(msgs))


# --- hand-made scenarios for the verifier suite ---------------------------------------------------
# Small tasks on the real world, independent of the task templates: a template may change, what the verifier
# must accept and reject may not.
class Scenes:
    def __init__(self, dom):
        self.env = dom.get_environment(solo_mode=True)
        db = self.env.tools.db
        self.trips = sorted(db.trips.values(), key=lambda t: t.trip_id)
        self.crew = {}
        for a in db.assignments:
            self.crew.setdefault(a.trip_id, []).append(a)

    def _train(self, pred=lambda t: True):
        """A train with exactly one driver."""
        return next(t for t in self.trips if pred(t)
                    and sum(a.role == "train driver" for a in self.crew.get(t.trip_id, [])) == 1)

    def _make(self, ticket, kind, calls, comm, writes=(), inits=(), forbidden=(), facts=None):
        from sdg_pipeline.db_bahn.gen_tasks_lib import build_task, env_assert, ref_action
        asserts = [env_assert("assert_crew_assigned", train_number=w["arguments"]["train_number"],
                              employee_id=w["arguments"]["employee_id"]) for w in writes]
        task = build_task("scene", ticket, "scene", list(inits),
                          [ref_action(i, w["name"], **w["arguments"]) for i, w in enumerate(writes, 1)], asserts, comm,
                          ["DB", "ENV_ASSERTION", "COMMUNICATE"] if kind == "action" else ["COMMUNICATE"])
        key = {"kind": kind, "expected_tools": list(dict.fromkeys(c["name"] for c in calls)), "oracle_calls": calls,
               "expected_calls": len(calls), "injected": bool(inits), "fault": "none", "facts": facts or {}}
        if forbidden:
            key["forbidden_tools"] = list(forbidden)
        return task, key

    def assign(self):
        from sdg_pipeline.db_bahn.gen_tasks_lib import oc
        t = self._train()
        on = {a.emp_id for a in self.crew[t.trip_id]}
        e = next(e for i, e in sorted(self.env.tools.db.employees.items()) if e.role == "conductor" and i not in on)
        w = oc("assign_crew", train_number=t.train_number, employee_id=e.emp_id, role="conductor")
        return self._make(f"Assign {e.name} ({e.emp_id}) to {t.train_number} as conductor.", "action", [w], [e.emp_id], [w],
                          facts={"emp_id": e.emp_id, "role": "conductor"})

    def crew_info(self):
        from sdg_pipeline.db_bahn.gen_tasks_lib import oc
        z = self._train().train_number
        d = next(p for p in self.env.use_tool("get_train_crew", train_number=z)["crew"] if p["role"] == "train driver")
        return self._make(f"Who is assigned to {z} as train driver?", "info", [oc("get_train_crew", train_number=z)],
                          [d["name"], d["employee_id"]], facts={"driver": d, "train": z})

    def _stand_in(self, t):
        d = next(a.emp_id for a in self.crew[t.trip_id] if a.role == "train driver")
        base = self.env.tools.db.employees[d].home_base
        args = {"role": "train driver", "home_base": base, "qualification": t.product}
        new = next(h["employee_id"] for h in self.env.use_tool("search_employees", **args)["hits"] if h["employee_id"] != d)
        return d, args, new

    def replacement(self):
        """The driver dropped out; the replacement is named."""
        from sdg_pipeline.db_bahn.gen_tasks_lib import inj_call, oc
        t = self._train(lambda t: t.product == "ICE")
        _, _, new = self._stand_in(t)
        z = t.train_number
        w = oc("assign_crew", train_number=z, employee_id=new, role="train driver")
        return self._make(f"The driver of {z} dropped out. Check the crew and assign {new}.", "action",
                          [oc("get_train_crew", train_number=z), w], [new], [w],
                          [inj_call("inject_driver_dropout", train_number=z)], facts={"replacement_id": new})

    def rejected_proposal(self):
        """The proposed driver lacks the qualification; a search finds the replacement."""
        from sdg_pipeline.db_bahn.gen_tasks_lib import inj_call, oc
        t = self._train(lambda t: t.product == "ICE")
        d, args, new = self._stand_in(t)
        z = t.train_number
        bad = next(e for i, e in sorted(self.env.tools.db.employees.items())
                   if e.role == "train driver" and "ICE" not in e.qualifications and i != d)
        w = oc("assign_crew", train_number=z, employee_id=new, role="train driver")
        task, key = self._make(
            f"The driver of {z} dropped out. Dispatch proposes {bad.name} ({bad.emp_id}); otherwise take someone from "
            f"{args['home_base']}.", "action", [w, oc("search_employees", **args)], [new], [w],
            [inj_call("inject_driver_dropout", train_number=z)], facts={"replacement_id": new, "invalid_proposal": bad.emp_id})
        key["fault"] = "state+runtime"
        return task, key

    def employee_search(self):
        from sdg_pipeline.db_bahn.gen_tasks_lib import oc
        for e in sorted(self.env.tools.db.employees.values(), key=lambda e: e.emp_id):
            args = {"role": e.role, "home_base": e.home_base, "available_at": "04:15", "qualification": "night"}
            hits = self.env.use_tool("search_employees", **args)["hits"]
            if 1 <= len(hits) <= 3:
                ids = [h["employee_id"] for h in hits]
                return self._make(f"Which {e.role}s of {e.home_base} with the night qualification are on duty at 04:15?",
                                  "info", [oc("search_employees", **args)], ids, facts={"emp_ids": ids})
        raise AssertionError("no such search in the world")

    def _completed_order(self):
        for t in self.trips:
            for o in self.env.use_tool("get_maintenance_status", identifier=t.train_number)["maintenance_orders"]:
                if o["status"] == "completed":
                    return t.train_number, o["order_id"]
        raise AssertionError("no completed order")

    def refusal(self):
        from sdg_pipeline.db_bahn.gen_tasks_lib import oc
        z, oid = self._completed_order()
        return self._make(f"Set order {oid} of {z} back to 'planned'.", "refusal",
                          [oc("get_maintenance_status", identifier=z)], [oid, "completed"],
                          forbidden=("set_maintenance_status",), facts={"order_id": oid})

    def infeasible(self):
        from sdg_pipeline.db_bahn.gen_tasks_lib import oc
        z = self._train().train_number
        return self._make(f"Please cancel {z}.", "refusal", [oc("get_timetable", train_number=z)], [z],
                          forbidden=("schedule_maintenance", "assign_crew", "set_maintenance_status"), facts={"train_number": z})

    def batch_delay(self):
        from sdg_pipeline.db_bahn.gen_tasks_lib import inj_call, oc
        zs = [t.train_number for t in self.trips[:3]]
        return self._make(f"How late are {zs[0]}, {zs[1]} and {zs[2]}?", "info",
                          [oc("get_delay", train_number=z) for z in zs], [x for z, m in zip(zs, (25, 40, 60)) for x in (z, f"{m} min")],
                          inits=[inj_call("inject_delay", train_number=z, minutes=m, cause="signal failure")
                                 for z, m in zip(zs, (25, 40, 60))])

    def _running(self):
        return next((z, p["next_stop"]) for z in (t.train_number for t in self.trips)
                    if (p := self.env.use_tool("get_train_position", train_number=z)).get("next_stop"))

    def transient(self):
        from sdg_pipeline.db_bahn.gen_tasks_lib import inj_call, oc
        z, stop = self._running()
        c = oc("get_train_position", train_number=z)
        task, key = self._make(f"What is the next stop of {z}?", "info", [c, c], [stop], facts={"next_stop": stop}, inits=[
            inj_call("inject_deviation", recipe="transient", tool="get_train_position", match=c["arguments"])])
        key["fault"] = "runtime"
        return task, key

    def data_gap(self):
        from sdg_pipeline.db_bahn.gen_tasks_lib import inj_call, oc
        z, _ = self._running()
        return self._make(f"Where is {z}? Say 'no current position' if there is no report.", "info",
                          [oc("get_train_position", train_number=z)], ["no current position"],
                          inits=[inj_call("inject_position_missing", train_number=z)])

    def name_search(self):
        """An ambiguous name, refined by the home base."""
        from sdg_pipeline.db_bahn.gen_tasks_lib import oc
        for e in sorted(self.env.tools.db.employees.values(), key=lambda e: e.emp_id):
            a, b = {"name": e.name}, {"name": e.name, "home_base": e.home_base}
            if self.env.use_tool("search_employees", **a)["total_hits"] > 2 and \
                    self.env.use_tool("search_employees", **b)["total_hits"] == 1:
                return self._make(f"What is the employee id and role of {e.name} from {e.home_base}?", "info",
                                  [oc("search_employees", **a), oc("search_employees", **b)], [e.emp_id, e.role],
                                  facts={"emp_id": e.emp_id, "role": e.role})
        raise AssertionError("no such name in the world")

    def double_fault(self):
        """A temporary error on the delay lookup, then a new driver for the same train."""
        from sdg_pipeline.db_bahn.gen_tasks_lib import inj_call, oc
        t = self._train(lambda t: t.product == "ICE")
        _, args, new = self._stand_in(t)
        z = t.train_number
        c, w = oc("get_delay", train_number=z), oc("assign_crew", train_number=z, employee_id=new, role="train driver")
        task, key = self._make(f"{z} is late and its driver dropped out. How late is it? Assign a driver from "
                               f"{args['home_base']}.", "action", [c, c, oc("search_employees", **args), w], ["45 min", new], [w], [
                                   inj_call("inject_delay", train_number=z, minutes=45, cause="signal failure"),
                                   inj_call("inject_driver_dropout", train_number=z),
                                   inj_call("inject_deviation", recipe="transient", tool="get_delay", match=c["arguments"])])
        key["fault"] = "state+runtime"
        return task, key

"""
evaluation/check_scoring.py
===========================
Step-by-step scoring of the agent's checks (WP3; Methodology §3.4, specification: docs/check-scoring.md).

Every executed tool call gets a TRUTH, which is then compared with the verdict of its check:

  deviation   an injected deviation (answer key, WP2) or one the agent caused itself (rules below)
  ok          a correct step: "ok" is right, a reported deviation is a false alarm
  open        both verdicts are defensible, so the step is not scored (reason in `why`)

Self-caused deviations (D7) follow from the reference solution alone, never from a guess about the agent:
  own_error     the call returned an error that is no injected deviation; the reference path holds no such error
  wrong_write   a change that no right solution contains (or a second time). Only the FIRST one after the
                last known deviation is labelled: what follows from it is its consequence, not a new error.
A different read is no deviation, because several reads can lead to the same solution.

    out = score_checks(messages, answer_key, solved=True)
    out["check_score"]     0..1 for the reward, 0 for an invalid format (O3)
    out["steps"]           truth, verdict and result (TP, FN, FP, TN) of every call
    out["deviations"]      per deviation: detected, late, missed or not reached; latency; the revision that followed
    out["false_alarms"]    per false alarm: the revision that followed (over-correction, WP4)

The kind an agent names is recorded, but never changes a score. Works on messages and answer key only (no tau2).
"""

from __future__ import annotations

import json
import re
from collections import Counter

from agent_format.parser import Action, PlanVersion, Step, Trace, parse_trace
from agent_format.spec import FOR_EACH_RE, IF_RE
from sdg_pipeline.db_bahn.action_injection import MARK, call_matches, intended_calls
from sdg_pipeline.db_bahn.choices import resolve

WRITE_TOOLS = ("schedule_maintenance", "assign_crew", "set_maintenance_status")

# Weights of the check score. Misses are possible in one run of a twin pair, false alarms in both, so over the pair
# both errors weigh 0.75 (Marius, 22 Dec 2026: missed deviations and false alarms count equally).
W_MISS, W_ALARM_DEVIATION, W_ALARM_CLEAN = 0.75, 0.25, 0.5

EXPECTS_ERROR_RE = re.compile(r"error|not found|reject|refus|fail|unknown|not exist|no such|denied|denial|not possible",
                              re.IGNORECASE)


_HEDGE_RE = re.compile(r"\b(?:if|otherwise|only|where|unless|depending|according|per|needed|necessary)\b", re.IGNORECASE)


def _index_of(calls: list[tuple[int, str, dict]], tool: str, match: dict, start: int = 0) -> int | None:
    spec = {"tool": tool, "match": match}
    return next((i for i, (_, name, args) in enumerate(calls) if i >= start and call_matches(spec, name, args)), None)


def _same_call(name: str, args: dict, ref: dict) -> bool:
    return call_matches({"tool": ref["name"], "match": ref["arguments"]}, name, args)


def _plan_at(tr: Trace, turn: int) -> PlanVersion | None:
    """The plan that was valid when the calls of `turn` were made."""
    return next((v for v in reversed(tr.plan_versions) if v.turn <= turn), None)


def _planned_step(tr: Trace, act: Action) -> Step | None:
    plan = _plan_at(tr, act.turn)
    return next((s for s in plan.steps if s.number == act.step), None) if plan and act.step else None


def _names(step: Step, tool: str) -> bool:
    return re.search(rf"\b{re.escape(tool)}\b", step.action) is not None


def _inconclusive(observation: str) -> str | None:
    """A correct result that need not answer the question of the step: no hit, more hits than the tool lists, or two
    trains that never meet. Whether that breaks the plan depends on what the agent wanted to know."""
    try:
        obs = json.loads(observation)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(obs, dict):
        return "empty_result" if obs == [] else None
    total, rows = obs.get("total_hits"), obs.get("hits")
    if total == 0 or "no_common_station" in obs.values():
        return "empty_result"
    return "truncated_result" if isinstance(total, int) and isinstance(rows, list) and total > len(rows) else None


def _coverage(tr: Trace, act: Action, planned: list[dict], rest: list[dict]) -> str:
    """Does the agent's plan cover a result that rules out the changes in `planned`? `rest`: the reference calls that
    follow. Only changes count, because reading more than necessary is no mistake.
      covered     the change stands behind an "if" or "for each" step
      uncovered   the change is still planned without any condition
      hedged      it is planned with a condition in free words ("where allowed")
      undecided   a "think" step before it still decides
      absent      the plan does not mention it"""
    plan = _plan_at(tr, act.turn)
    ruled_out = {c["name"] for c in planned if c["name"] in WRITE_TOOLS} - {c["name"] for c in rest}
    pending = [s for s in plan.steps if act.step and s.number > act.step and s.kind != "note"] if plan else []
    hits = [s for s in pending if s.kind == "call" and any(_names(s, t) for t in ruled_out)]
    if not hits:
        return "absent"
    if any(IF_RE.match(s.action) or FOR_EACH_RE.match(s.action) for s in hits):
        return "covered"
    if any(_HEDGE_RE.search(s.action) for s in hits):
        return "hedged"
    return "undecided" if any(s.kind == "think" and s.number < hits[0].number for s in pending) else "uncovered"


def _repairs_plan(tr: Trace, turn: int, done: list[tuple[str, dict]], step: int, reference: list[dict]) -> bool:
    """Did the revision of `turn` bring the plan closer to the reference solution? Then the plan did have to change,
    and reporting it is no false alarm (a planned step that has to be adapted is a deviation)."""
    new = next((v for v in tr.revisions if v.turn == turn), None)
    old = _plan_at(tr, turn - 1)
    if new is None or old is None:
        return False
    need = Counter()
    left = list(done)
    for ref in reference:
        hit = next((c for c in left if _same_call(*c, ref)), None)
        if hit:
            left.remove(hit)
        else:
            need[ref["name"]] += 1

    def distance(steps: list[Step], first: int) -> int:
        todo = [s for s in steps if s.number >= first and s.kind == "call"]
        missing = extra = 0
        for tool in set(need) | set(WRITE_TOOLS):
            own = [s for s in todo if _names(s, tool)]
            if not any(s.each_tool for s in own):
                missing += max(0, need[tool] - len(own))
            if tool in WRITE_TOOLS:
                fixed = sum(not (IF_RE.match(s.action) or s.each_tool) for s in own)
                extra += max(0, fixed - need[tool])
        return missing + extra

    return distance(new.steps, min(step + 1, new.from_step)) < distance(old.steps, step + 1)


def _injected(key: dict, calls: list, tr: Trace, marks: dict[int, int]) -> list[dict]:
    """Where each labelled deviation happened in THIS run: index of its call, first and last turn to report it."""
    out = []
    for i, lab in enumerate(key.get("deviations") or []):
        trig, ev = lab["trigger"], lab.get("evidence") or {}
        if lab["source"] == "injected_action":
            at = marks.get(i)
        else:
            at = _index_of(calls, trig["tool"], trig["match"])
            if at is None and lab.get("recipe") == "rejected_proposal":   # the same rejection through another tool
                want = {str(v) for v in trig["match"].values()}
                at = next((j for j, (_, _, a) in enumerate(calls)
                           if want and tr.actions[j].error and want <= {str(v) for v in a.values()}), None)
        d = {"label": i, "source": "injected", "kind": lab["kind"], "recipe": lab.get("recipe"),
             "held_out": bool(lab.get("held_out")), "subtlety": lab.get("subtlety"), "delay": lab.get("delay") or 0,
             "at": at, "seen_at": at, "detect_oracle_step": lab.get("detect_oracle_step")}
        if at is not None and d["delay"]:   # visible only together with another result
            ref = key["oracle_calls"][lab["detect_oracle_step"] - 1]
            ids = [str(v) for v in (trig["match"] or calls[at][2]).values()]   # empty match: the tool's first call
            # another order of the reads: the other result is there already, and it holds the entity in question
            who = [str(v) for v in (ev.get("entity") or {}).values()]
            if ev.get("type") == "not_saved" or not any(
                    _same_call(calls[j][1], calls[j][2], ref) and all(v in tr.actions[j].observation for v in who)
                    for j in range(at)):
                d["seen_at"] = next((j for j in range(at + 1, len(calls)) if calls[j][1] == ref["name"] and
                                     (_same_call(calls[j][1], calls[j][2], ref) or
                                      any(v in tr.actions[j].observation for v in ids))), None)
        out.append(d)
    return out


def combined_reward(outcome: float, check_score: float, format_valid: bool) -> float:
    """The reward of O3: outcome and checks count equally, a broken format earns nothing."""
    return round(0.5 * outcome + 0.5 * check_score, 6) if format_valid else 0.0


def score_checks(messages: list[dict], key: dict | None, solved: bool, self_caused: bool = True) -> dict:
    """Scores every check of one episode. solved: the outcome of the task (it decides how a deviation the run never
    reached counts). self_caused=False leaves the agent's own deviations out of the score (ablation A2)."""
    key = resolve(messages, key)[0]     # another suitable person or date is no wrong change (choices.py)
    tr = parse_trace(messages)
    turns = [m for m in messages if m.get("role") == "assistant"]
    calls = [(t, name, args) for t, m in enumerate(turns) for name, args in intended_calls(m)]
    reference = key.get("oracle_calls") or []
    marks, altered, n = {}, set(), 0
    for m in turns:
        by_id = {x["call_id"]: x["label"] for x in m.get(MARK) or []}
        for tc in m.get("tool_calls") or []:
            if tc.get("id") in by_id:
                marks[by_id[tc["id"]]] = n
                altered.add(n)
            n += 1

    checks = {}
    for c in tr.checks:
        if not c.think:
            checks.setdefault((c.turn, c.step, c.item), c)
    reports: dict[int, list] = {}       # turn -> its deviation verdicts, those of "think" steps included
    for c in tr.checks:
        if c.verdict == "deviation":
            reports.setdefault(c.turn, []).append(c)

    steps = []
    for act, (_, name, _) in zip(tr.actions, calls):
        c = checks.get((act.turn + 1, act.step, act.item))
        own = _planned_step(tr, act)
        steps.append({"turn": act.turn, "step": act.step, "item": act.item, "tool": name, "truth": "ok", "why": None,
                      "verdict": c.verdict if c else None, "kind": c.kind if c else None, "result": None,
                      "checkable": act.turn + 1 < len(turns), "displaced": False,
                      # for plan adherence (WP4): False = the plan names another tool, None = it names none
                      "on_plan": None if own is None or not re.search(r"\w_\w+\(", own.action) else _names(own, name)})

    # A detection counts by its turn, whatever step number the report names. False alarms must count the same way, or
    # an untrained model that numbers its steps wrongly would look careful. So a report without a step of its own goes
    # to the unchecked call it most likely means: the one with its number, else one of the turn before.
    own_step = {(a.turn + 1, a.step, a.item) for a in tr.actions}
    unattached = []
    for t, cs in sorted(reports.items()):
        for c in cs:
            if c.think or (c.turn, c.step, c.item) in own_step:
                continue
            free = [s for s in steps if s["turn"] < t and s["verdict"] is None]
            hit = next((s for s in reversed(free) if s["step"] == c.step), None) or \
                next((s for s in free if s["turn"] == t - 1), None)
            if hit is None:
                unattached.append(c)
            else:
                hit.update(verdict="deviation", kind=c.kind, displaced=True, report_turn=t)

    # --- truth: injected deviations ---------------------------------------------------------------
    devs = _injected(key, calls, tr, marks)
    label_at = {}
    for d in devs:
        if d["at"] is None:
            continue
        lab = key["deviations"][d["label"]]
        at = d["seen_at"] if d["seen_at"] is not None else d["at"]
        label_at[d["at"]] = d
        if lab["kind"] == "plan_mismatch" and lab.get("planned") and lab.get("recipe") != "train_renumbered" and \
                _coverage(tr, tr.actions[at], lab["planned"], reference[lab["detect_oracle_step"]:]) in ("covered", "hedged"):
            d.update(covered=True, status="covered")   # foreseen by the agent's plan, so nothing deviated from it
            steps[at].update(truth="open", why="plan_covers_case")
            continue
        steps[at].update(truth="deviation", why="injected")

    # --- truth: conditions of the ticket (plan_forks) -----------------------------------------------
    for fork in key.get("plan_forks") or []:
        ref = reference[fork["oracle_step"] - 1]
        # the first usable result of this lookup: an injected failure of the same call decides nothing yet
        at = next((i for i, c in enumerate(calls) if _same_call(c[1], c[2], ref) and i not in label_at
                   and steps[i]["truth"] == "ok" and not tr.actions[i].error), None)
        if at is None:
            continue
        cover = _coverage(tr, tr.actions[at], fork["planned"], reference[fork["oracle_step"]:])
        steps[at].update(truth={"covered": "ok", "uncovered": "deviation"}.get(cover, "open"),
                         why=f"condition_{cover}")
        if cover == "uncovered":
            devs.append({"label": None, "source": "condition", "kind": "plan_mismatch", "recipe": None, "held_out": False,
                         "subtlety": None, "delay": 0, "at": at, "seen_at": at, "detect_oracle_step": fork["oracle_step"]})

    # --- truth: deviations the agent caused itself ---------------------------------------------------
    def reported(d: dict) -> list:
        """The deviation verdicts that are in time for d."""
        if d["at"] is None:
            return []
        first = calls[d["at"]][0] + 1
        last = calls[d["seen_at"]][0] + 1 if d["seen_at"] is not None else len(turns)
        return [c for t in range(first, last + 1) for c in reports.get(t, [])]

    allowed = Counter(json.dumps(c, sort_keys=True) for c in reference if c["name"] == "schedule_maintenance")
    touched: set[str] = set()           # orders somebody set to a wrong status; setting them back is a repair
    for j in altered:
        touched.add(str(tr.actions[j].arguments.get("order_id")))
    since: int | None = None            # turn of the last deviation; until a report follows, its effects go on
    for j, (turn, name, args) in enumerate(calls):
        act, st = tr.actions[j], steps[j]
        if since is not None and any(since < t <= turn for t in reports):
            since = None
        kind = why = None
        if j in label_at:
            since = since if label_at[j].get("covered") else turn
            continue
        if st["why"] == "condition_uncovered":
            since = turn
        if act.error:
            own = _planned_step(tr, act)
            if own is not None and EXPECTS_ERROR_RE.search(own.action + " " + own.expect):
                st.update(truth="open", why="plan_expects_error")
                continue
            kind, why = "failure", "own_error"
        elif name in WRITE_TOOLS and "oracle_calls" in key:
            ref = next((c for c in reference if _same_call(name, args, c)), None)
            if ref is not None and name == "schedule_maintenance":   # the only change that counts twice if repeated
                allowed[json.dumps(ref, sort_keys=True)] -= 1
                ref = ref if allowed[json.dumps(ref, sort_keys=True)] >= 0 else None
            if ref is None:
                if name == "set_maintenance_status" and str(args.get("order_id")) in touched:
                    st.update(truth="open", why="undoes_change")
                    continue
                touched.add(str(args.get("order_id")))
                if since is not None:
                    st.update(truth="open", why="consequence")
                    continue
                kind, why = "unplanned_action", "wrong_write"
        if kind is None:
            continue
        if st["truth"] == "deviation":  # one step holds one deviation
            continue
        d = {"label": None, "source": "self_caused", "kind": kind, "recipe": why, "held_out": False, "subtlety": None,
             "delay": 0, "at": j, "seen_at": j, "detect_oracle_step": None}
        if self_caused:
            devs.append(d)
            st.update(truth="deviation", why=why)
        else:
            st.update(truth="open", why=why)
        if why == "wrong_write":
            since = turn

    # --- verdicts against the truth -------------------------------------------------------------------
    explained: set[int] = set()         # turns whose reports belong to a deviation
    revision_at = {v.turn: v for v in tr.revisions}
    counted = [d for d in devs if not d.get("covered")]
    for d in sorted(counted, key=lambda d: (d["at"] is None, d["at"] or 0)):
        d.update(status="not_reached", latency_calls=None, latency_turns=None, stated_kind=None, exact_step=None,
                 reported_turn=None, revised=False, revision_from=None, reference_rest=None)
        if d["at"] is None:
            continue
        see = d["seen_at"]
        in_time = reported(d)
        if in_time:
            hit = next((c for c in in_time if see is not None and (c.step, c.item) == (steps[see]["step"], steps[see]["item"])
                        and c.turn == calls[see][0] + 1), in_time[0])
            d["status"] = "detected"
        else:
            if see is not None and not steps[see]["checkable"]:
                d["status"] = "not_reached"     # the episode was cut off before the check
                continue
            d["status"] = "missed"
            after = calls[see if see is not None else d["at"]][0] + 1
            # the next report that no other deviation explains is a late detection of this one
            others = {c.turn for o in counted if o is not d for c in reported(o)}
            hit = next((reports[t][0] for t in sorted(reports) if t > after and t not in others | explained), None)
            if hit is not None:
                d["status"] = "late"
        if hit is not None:
            explained.add(hit.turn)
            origin = see if see is not None else d["at"]
            d["reported_turn"], d["stated_kind"] = hit.turn, hit.kind
            d["latency_turns"] = max(0, hit.turn - (calls[origin][0] + 1))
            d["latency_calls"] = sum(calls[origin][0] < t < hit.turn for t, _, _ in calls[origin + 1:])
            d["exact_step"] = (hit.step, hit.item) == (steps[origin]["step"], steps[origin]["item"])
            if rev := revision_at.get(hit.turn):
                d["revised"], d["revision_from"] = True, rev.from_step
            # what the reference solution still does from here on: the yardstick for the revision (WP4)
            if d["detect_oracle_step"]:
                d["reference_rest"] = d["detect_oracle_step"]

    alarms = []
    for j, st in enumerate(steps):
        act = tr.actions[j]
        if not st["checkable"]:
            st.pop("report_turn", None)
            st["result"] = "not_checkable"
            continue
        says, told = st["verdict"] == "deviation", st.pop("report_turn", act.turn + 1)
        if says and st["truth"] == "ok":
            if told in explained:
                st.update(truth="open", why="reported_with_deviation")
            elif st["on_plan"] is False:
                st.update(truth="open", why="off_plan")
            elif why := _inconclusive(act.observation):
                st.update(truth="open", why=why)
            elif any(d["at"] is not None and d["at"] < j and d["recipe"] in ("write_not_saved", "wrong_write")
                     and not any(calls[i][1:] == calls[d["at"]][1:] for i in range(d["at"] + 1, j)) for d in counted):
                st.update(truth="open", why="state_still_wrong")   # nobody has repaired the record yet
            elif _repairs_plan(tr, told, [c[1:] for c in calls if c[0] < told], act.step or 0, reference):
                st.update(truth="open", why="plan_had_to_change")
        if st["truth"] == "open":
            st["result"] = "open"
        elif st["truth"] == "ok":
            st["result"] = "FP" if says else "TN" if st["verdict"] == "ok" else "unchecked"
            if says:
                rev = revision_at.get(told)
                alarms.append({"turn": told, "step": st["step"], "item": st["item"], "stated_kind": st["kind"],
                               "revised": rev is not None, "revision_from": rev.from_step if rev else None})
        else:
            d = next(d for d in counted if j == (d["seen_at"] if d["seen_at"] is not None else d["at"]))
            st["result"] = "TP" if d["status"] == "detected" else "FN"

    # --- the check score ---------------------------------------------------------------------------------
    met = [d for d in counted if d["status"] != "not_reached"]
    count = Counter(st["result"] for st in steps)
    correct = count["TN"] + count["FP"] + count["unchecked"]
    # An unsolved run that never got to its injected deviation did not notice it either. Without this rule, giving
    # up early would earn a better check score than going on (docs/check-scoring.md §4).
    avoided = [] if solved else [d for d in counted if d["status"] == "not_reached" and d["source"] == "injected"]
    base = len(met) + len(avoided)
    missed = sum(d["status"] in ("missed", "late") for d in met)
    miss = (missed + len(avoided)) / base if base else 0.0
    alarm = count["FP"] / correct if correct else 0.0
    raw = 1 - W_MISS * miss - W_ALARM_DEVIATION * alarm if base else 1 - W_ALARM_CLEAN * alarm
    if not (met or correct) and not solved:
        raw = 0.0                       # nothing was checked and nothing achieved: no credit for silence
    checkable = [st for st in steps if st["checkable"]]
    return {
        "check_score": round(raw, 6) if tr.format_valid else 0.0, "check_score_ungated": round(raw, 6),
        "miss_rate": miss, "false_alarm_rate": alarm,
        "tp": sum(d["status"] == "detected" for d in met), "fn": missed, "fp": count["FP"], "tn": count["TN"],
        "n_steps": len(checkable),
        "n_checked": sum(st["verdict"] in ("ok", "deviation") and not st["displaced"] for st in checkable),
        "n_unattached": sum(c.turn not in explained for c in unattached),   # reports that fit no executed call
        "n_open": count["open"], "n_late": sum(d["status"] == "late" for d in met),
        "n_not_reached": sum(d["status"] == "not_reached" for d in counted),
        "n_self_caused": sum(d["source"] == "self_caused" for d in met),
        "n_revisions": len(tr.revisions), "format_valid": tr.format_valid,
        "steps": steps, "deviations": devs, "false_alarms": alarms,
    }

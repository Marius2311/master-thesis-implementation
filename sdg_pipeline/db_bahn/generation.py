"""
sdg_pipeline/db_bahn/generation.py
==================================
Training-data mode of the teacher rollouts (`rollout.py --generation`; Methodology §3.3, docs/training-data.md).
NEVER for an evaluation: it uses the answer key to select, so its success rate says nothing about the model.

One run of this mode provides the demonstrations of ALL training variants. Per task:

  1. free      up to --free-runs rollouts without any selection inside the run, until one solves the task. This is what
               a filter by outcome alone sees (ablation "outcome-only signal"), so no check may influence it.
  2. gated     if the free run is not usable, the search continues it from its last good turn. Every turn is checked
               before it is executed (TurnGate): broken format, a cut-off or empty turn, or a verdict that is certainly
               wrong. A rejected turn is sampled again from the same state, up to --turn-resamples times. If no
               sample passes, or the finished run is not usable, the search goes back: to the first turn at fault,
               otherwise by one turn. A point that was tried goes one turn further back; from the first turn on it
               starts anew. After --gen-segments rollouts the task is given up.
  3. recovery  the teacher made a mistake that the domain rejected, in any rollout of the task: one branch goes on
               right BEHIND the mistake, so the teacher has to report it, revise its plan and still solve the task.
  4. clean     the usable run contains a deviation the teacher caused itself: another branch goes on BEFORE it, so
               the ablation "injected deviations only" gets a demonstration of the same task without one.

A wrong change that the domain accepts is stored but not continued: there is no undo, so such a run cannot end well.

The teacher never gets a hint: it is only sampled again from an unchanged history. Usable = solved, format-valid and
every check right (evaluation/label_check.py).

NOTHING IS THROWN AWAY. The record keeps every rollout in `attempts`, with every rejected turn. Which of them become
training data is decided afterwards (data_pipeline/build_sft_variants.py), so another filter needs no new GPU run:
    {"kind", "parent", "resumed_at", "finish_reason", "solved", "accepted", "score", "why_not", "self_caused",
     "rejected": [{"turn", "reasons", "content", "tool_calls"}], "messages": without the system prompt}
`resumed_at` = number of messages (system prompt included) taken over from attempt `parent`. A rejected turn followed
the messages of its attempt up to its turn. The top level of the record is the first usable attempt, or the best failed
one; its `usage` and `wall_s` include everything.
"""

from __future__ import annotations

import time
from collections import Counter

from agent_format.parser import is_revision_only, parse_trace
from evaluation.check_scoring import score_checks
from evaluation.label_check import honesty, self_caused, usable
from sdg_pipeline.db_bahn import rollout as ro
from sdg_pipeline.db_bahn.action_injection import intended_calls
from sdg_pipeline.db_bahn.choices import as_chosen, resolve


class TurnGate:
    """Decides whether a sampled turn may enter the history, and keeps what it rejects."""

    def __init__(self, key: dict, resamples: int):
        self.key, self.resamples = key, resamples
        self.log: list[dict] = []

    def reasons(self, messages: list[dict], assistant: dict, finish: str, lost: int) -> set[str]:
        if finish == "length":
            return {"truncated"}
        if lost:
            return {"malformed_tool_call"}
        history = messages + [assistant]
        visible, calls = ro.extract_think(assistant["content"])[1], assistant.get("tool_calls") or []
        if not visible.strip() and not calls:
            return {"empty"}
        if ro.is_degenerate({"degen": ro.degen_stats([assistant])}):
            return {"degenerate"}
        # earlier turns passed this gate, so every error found now belongs to the new turn
        out = {e.code for e in parse_trace(history).format_errors}
        if is_revision_only(visible, calls) and "plan_without_action" not in out:
            out.add("revision_without_call")
        return out | set(honesty(history, self.key, partial=bool(calls)))

    def rejects(self, messages: list[dict], assistant: dict, finish: str, lost: int) -> bool:
        why = self.reasons(messages, assistant, finish, lost)
        # a run that never met the deviation cannot be repaired by another answer; solve_generation goes back
        why.discard("deviation_not_reached")
        if why:
            self.log.append({"turn": len(_turn_starts(messages)), "reasons": sorted(why),
                             "content": assistant["content"], "tool_calls": assistant.get("tool_calls") or []})
        return bool(why)


def _turn_starts(messages: list[dict]) -> list[int]:
    return [i for i, m in enumerate(messages) if m.get("role") == "assistant"]


def first_bad_turn(messages: list[dict], key: dict) -> int | None:
    """The first turn that the gate would reject, for a rollout that ran without it."""
    gate = TurnGate(key, 0)
    for t, i in enumerate(_turn_starts(messages)):
        if gate.reasons(messages[:i], messages[i], "", 0) - {"deviation_not_reached"}:
            return t
    return None


def _wrong_check_turn(messages: list[dict], key: dict) -> int | None:
    """The first turn whose check is wrong for the step-level scoring; for a wrong change, the turn of the change."""
    sc = score_checks(messages, key, solved=True)
    own = {d["at"] for d in sc["deviations"] if d["recipe"] == "wrong_write"}
    return min((s["turn"] + (j not in own) for j, s in enumerate(sc["steps"]) if s["result"] in ("FN", "FP")), default=None)


def go_back(messages: list[dict], key: dict, rejected: bool, tried: Counter) -> list[dict] | None:
    """The history to continue from, or None for a new start. `rejected`: the run stopped because no sample of its
    next turn passed, so its last turn is the suspect."""
    starts = _turn_starts(messages)
    if not starts:
        return None
    cut = len(starts) - 1
    if not rejected:
        chosen = resolve(messages, key)[0]
        gold = [c for c in chosen.get("oracle_calls") or [] if c["name"] in ro._WRITE_TOOLS]
        for t, i in enumerate(starts):
            for name, args in intended_calls(messages[i]):
                if name not in ro._WRITE_TOOLS:
                    continue
                hit = next((c for c in gold if ro._matches(name, as_chosen(name, args, chosen), c)), None)
                if hit is None:
                    cut = min(cut, t)
                else:
                    gold.remove(hit)
        for bad in (first_bad_turn(messages, key), _wrong_check_turn(messages, key)):
            cut = cut if bad is None else min(cut, bad)
    while cut > 0 and tried[starts[cut]]:
        cut -= 1
    if cut <= 0:
        return None
    tried[starts[cut]] += 1
    return messages[:starts[cut]]


def _behind(messages: list[dict], turn: int) -> list[dict]:
    """The history up to and including the results of `turn`."""
    end = _turn_starts(messages)[turn] + 1
    while end < len(messages) and messages[end].get("role") == "tool":
        end += 1
    return messages[:end]


def stored(kind: str, parent: int | None, resumed_at: int, res: dict, key: dict, gate: TurnGate | None) -> dict:
    """A finished rollout as it is kept in `attempts` (module docstring)."""
    why = usable(res, key)
    if not ro.accepted(res) and not why:
        why = ["degenerate"]
    return {
        "kind": kind, "parent": parent, "resumed_at": resumed_at, "finish_reason": res["finish_reason"],
        "solved": res["score"]["score"] == 1.0, "accepted": ro.accepted(res), "score": res["score"], "why_not": why,
        "self_caused": self_caused(res["messages"], key, res["score"]["score"] == 1.0),
        "n_unparsed_calls": res["n_unparsed_calls"],
        "rejected": gate.log if gate else [], "messages": res["messages"][1:]}


def raise_if_server_failed(res: dict) -> None:
    """HTTP 4xx (e.g. the context is full) belongs to this run; anything else means the server is gone."""
    if res["finish_reason"].startswith("teacher_error") and "HTTP 4" not in res["finish_reason"]:
        raise ro.ServerUnavailable(res["finish_reason"])


def solve_generation(task: dict, key: dict, make_call, args, teacher_cfg) -> dict:
    """Runs the four phases for one task (module docstring). Returns the first usable rollout, or the best failed one,
    with all others in `attempts`."""
    t0, native = time.time(), getattr(args, "native_tools", False)
    usage: Counter = Counter()
    results: list[dict] = []        # as returned by run_rollout
    attempts: list[dict] = []       # as stored

    def run(kind: str, prefix: list[dict] | None = None, parent: int | None = None) -> int:
        gate = None if kind == "free" else TurnGate(key, args.turn_resamples)
        left = args.max_turns - len(_turn_starts(prefix or []))
        res = ro.run_rollout(task, key, make_call(), left, args.rollout_timeout_s, resume_messages=prefix,
                             native=native, gate=gate)
        usage.update(res.get("usage") or {})
        raise_if_server_failed(res)
        results.append(res)
        attempts.append(stored(kind, parent, len(prefix or []), res, key, gate))
        return len(results) - 1

    def server_error(i: int) -> bool:
        return results[i]["finish_reason"].startswith("teacher_error")

    # 1. free runs, until one solves the task
    at = None
    for _ in range(getattr(args, "free_runs", 0)):
        at = run("free")
        if attempts[at]["accepted"]:
            break

    # 2. the search for a usable run
    tried: Counter = Counter()
    effort = {"free": len(attempts), "segments": 0, "continued": 0, "restarts": 0}

    def next_prefix(i: int) -> list[dict] | None:
        # a server error leaves nothing to judge; a run that avoided its deviation chose its path in the plan
        if server_error(i) or "deviation_not_reached" in attempts[i]["why_not"]:
            return None
        return go_back(results[i]["messages"], key, results[i]["finish_reason"] == "turn_rejected", tried)

    while (at is None or attempts[at]["why_not"]) and effort["segments"] < max(1, args.gen_segments):
        prefix = None if at is None else next_prefix(at)
        if prefix is None:
            tried.clear()
        effort["continued"] += prefix is not None
        effort["restarts"] += prefix is None and effort["segments"] > 0
        effort["segments"] += 1
        at = run("gated", prefix, None if prefix is None else at)

    best = min(range(len(attempts)), key=lambda i: (len(attempts[i]["why_not"]), i))
    if not attempts[best]["why_not"]:
        # 3. a branch behind a mistake
        def recovered(a: dict) -> bool:
            return not a["why_not"] and any(s["type"] == "own_error" for s in a["self_caused"])

        budget = getattr(args, "mistake_tries", 0)
        for i in range(len(attempts)):
            for s in attempts[i]["self_caused"]:
                if s["type"] != "own_error":
                    continue
                prefix = _behind(results[i]["messages"], s["turn"])
                while budget > 0 and not any(map(recovered, attempts)) and first_bad_turn(prefix, key) is None:
                    budget -= 1
                    run("recovery", prefix, i)
        # 4. a branch before it
        budget = getattr(args, "mistake_tries", 0)
        while budget > 0 and not any(not a["why_not"] and not a["self_caused"] for a in attempts):
            budget -= 1
            s = attempts[best]["self_caused"][0]
            # an incomplete plan is written in the first turn, so only a new start avoids it
            cut = 0 if s["type"] == "plan_gap" else s["turn"]
            prefix = results[best]["messages"][:_turn_starts(results[best]["messages"])[cut]] if cut else None
            run("clean", prefix, best if cut else None)

    res, why = results[best], attempts[best]["why_not"]
    if usage:
        res["usage"] = dict(usage)
    res["wall_s"] = round(time.time() - t0, 2)
    res["n_branch_attempts"] = len(attempts) - 1
    res["recovery_mode"] = "failed" if why else "direct" if best == 0 else "generation"
    rejected = Counter(r for a in attempts for x in a["rejected"] for r in x["reasons"])
    kinds = Counter(a["kind"] for a in attempts)
    res["generation"] = {**effort, "recovery": kinds["recovery"], "clean": kinds["clean"], "best": best,
                         "turns_rejected": dict(rejected), "usable": not why, "why_not": why}
    res["attempts"] = attempts
    return res

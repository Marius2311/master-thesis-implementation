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
  3. clean     the usable run still contains a mistake of the teacher, e.g. a call the domain rejected: a branch goes on
               BEFORE it, up to --clean-tries times, until the task is solved without one.

So every mistake is replaced and none stays visible in a demonstration (decided by Marius, 23 Dec 2026; reasons in
docs/training-data.md §2). A wrong change that the domain accepts is found by comparison with the reference solution;
the search goes back before it.

With --solve-only there is only phase 1 and a rollout is a demonstration as soon as it solves the task: the data of the
comparison models without plans and checks (docs/training-data.md §6).

The aids of the harness (--harness, agent_format/harness.py) are the same as in every evaluation. With `final_check` a first
answer that did not solve the task is a mistake as well (`early_answer`): a demonstration must not need the question.

The teacher never gets a hint about the task: it is only sampled again from an unchanged history. With --format-help-from N (second
try only, ops/fill_gaps.sh) a turn whose first N samples broke the format is sampled with FORMAT_HELP behind the system prompt: one
fixed text with more examples of the same format rules, for every task the same and without anything about the domain. With
--plan-help every sample of the first message, the one with the plan, sees it. It is not
stored in the history; `helped` lists the turns that were accepted this way. Usable = solved, format-valid and
every check right (evaluation/label_check.py). A demonstration is usable and holds no mistake
of the teacher. A plan that a correct result forces the teacher to revise is no mistake (label_check.MISTAKES).

NOTHING IS THROWN AWAY. The record keeps every rollout in `attempts`, with every rejected turn. Which of them become
training data is decided afterwards (data_pipeline/build_sft_variants.py), so another filter needs no new GPU run:
    {"kind", "parent", "resumed_at", "finish_reason", "solved", "accepted", "score", "why_not", "self_caused",
     "rejected": [{"turn", "reasons", "content", "tool_calls"}], "messages": without the system prompt}
`resumed_at` = number of messages (system prompt included) taken over from attempt `parent`. A rejected turn followed
the messages of its attempt up to its turn. The top level of the record is the demonstration, or the best other attempt;
its `usage` and `wall_s` include everything.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from functools import lru_cache

from agent_format.harness import FINAL_CHECK
from agent_format.parser import is_revision_only, parse_trace
from evaluation.check_scoring import score_checks
from evaluation.label_check import honesty, mistakes, self_caused, usable
from evaluation.trajectory_reward import score_trajectory
from sdg_pipeline.db_bahn import rollout as ro
from sdg_pipeline.db_bahn.action_injection import intended_calls
from sdg_pipeline.db_bahn.choices import as_chosen, resolve


# Restates the rules of agent_format/prompt.py for the mistakes that cost the most turns (27B, 6,360 tickets, 26 Dec 2026): two calls in
# one step, an "if" without "otherwise", checks for steps that did not run. It adds no rule; tests/test_generation.py parses the examples.
FORMAT_HELP = """## More examples of plan steps and checks

They follow the rules above. The tools are placeholders.

Two reads for each candidate are two steps. Make all calls of the first one before the first call of the second:
   5. for each candidate from step 4: get_profile(id) | expect: the profile fits
   6. for each candidate that passed step 5: get_calendar(id) | expect: free at that time
Reading two records again at the end is two steps, also if you issue the calls together:
   9. get_item("X") | expect: the item with the new store
   10. get_store("S2") | expect: one place less
One of two changes, depending on a result, is one "if" step with one call per case and the word "otherwise":
   6. if step 2 shows an open order: update_order(id from step 2, "done"), otherwise: create_order("X") | expect: the order
   7. if the store is full: list_stores("Y"), otherwise if it is closed: open_store("S2"), otherwise: nothing | expect: a store
More than two cases stay one step, each case after the first with "otherwise if". Never start a second "if" behind a semicolon.
A step without "otherwise" is not finished, also if one case is "nothing".
One of two changes for each of several items is one step per kind of change. Never put an "if" inside "for each":
   7. for each item from step 5 with an open order: update_order(id, "done") | expect: the order with status done
   8. for each item from step 5 without an order: create_order(item) | expect: a new order
Every step ends with "| expect: ...", think steps and "if" steps too.

Checks belong to the calls of your previous message, one per call, with the number of the step that the call carried out. The next call
always carries out the next open step. A step that has not run yet, or whose case was "nothing", gets no check."""

# rejections that this text can help with; the others are about the content of a check, or about length
_NOT_FORMAT = {"wrong_arguments", "deviation_not_reported", "deviation_not_reached", "false_alarm", "error_marked_ok", "truncated", "empty", "degenerate"}


@lru_cache(maxsize=1)
def _signatures() -> dict[str, tuple[frozenset[str], frozenset[str]]]:
    """{tool: (its arguments, the required ones)}, as the teacher is told them."""
    env = ro.get_environment(solo_mode=True)
    specs = [t["function"] for t in ro.openai_tools(env)]
    return {f["name"]: (frozenset(f["parameters"].get("properties") or {}), frozenset(f["parameters"].get("required") or [])) for f in specs}


def wrong_arguments(calls: list[dict]) -> bool:
    """A call of a tool that does not exist, or with an argument name it does not have, or without a required one. Such a call can only
    end in an error of the teacher's own, which no demonstration may hold (label_check.MISTAKES), so the turn is sampled again before the
    call runs. Values are not judged: a wrong id or a refused change is part of the work and is handled after the run."""
    for c in calls:
        args = c["function"].get("arguments") or "{}"
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                return True
        known, required = _signatures().get(c["function"].get("name"), (None, None))
        if known is None or not isinstance(args, dict) or not required <= set(args) <= known:
            return True
    return False


class TurnGate:
    """Decides whether a sampled turn may enter the history, and keeps what it rejects."""

    def __init__(self, key: dict, resamples: int, help_from: int = 0, plan_help: bool = False, plan_resamples: int | None = None):
        self.key, self.resamples, self.help_from, self.plan_help = key, resamples, help_from, plan_help      # help_from 0: never
        self.plan_resamples = resamples if plan_resamples is None else plan_resamples
        self.log: list[dict] = []
        self.helped: set[int] = set()       # turns accepted after a look at FORMAT_HELP

    def limit(self, messages: list[dict]) -> int:
        """How often the next turn may be sampled again."""
        return self.resamples if _turn_starts(messages) else self.plan_resamples

    def view(self, messages: list[dict], attempt: int) -> list[dict]:
        """What the teacher sees for sample number `attempt` (from 0) of the next turn; the history itself never changes."""
        late = self.help_from and attempt >= self.help_from and not set(self.log[-1]["reasons"]) <= _NOT_FORMAT
        if not late and not (self.plan_help and not _turn_starts(messages)):
            return messages
        self.helped.add(len(_turn_starts(messages)))
        return [{**messages[0], "content": messages[0]["content"] + "\n\n" + FORMAT_HELP}, *messages[1:]]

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
        if wrong_arguments(calls):
            out.add("wrong_arguments")
        return out | set(honesty(history, self.key, partial=bool(calls)))

    def rejects(self, messages: list[dict], assistant: dict, finish: str, lost: int) -> bool:
        why = self.reasons(messages, assistant, finish, lost)
        # a run that never met the deviation cannot be repaired by another answer; solve_generation goes back
        why.discard("deviation_not_reached")
        if why:
            self.helped.discard(len(_turn_starts(messages)))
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


def _final_check_at(messages: list[dict]) -> int | None:
    return next((i for i, m in enumerate(messages) if m.get("role") == "user" and m.get("content") == FINAL_CHECK), None)


def early_answer(messages: list[dict], task: dict, key: dict) -> list[dict]:
    """The turn of the first final answer, if the task was not solved there and the harness's question had to repair it."""
    at = _final_check_at(messages)
    if at is None or score_trajectory(task, messages[:at], key)["score"] == 1.0:
        return []
    return [{"turn": len(_turn_starts(messages[:at])) - 1, "type": "early_answer", "reported": False, "revised": False}]


def go_back(messages: list[dict], key: dict, rejected: bool, tried: Counter) -> list[dict] | None:
    """The history to continue from, or None for a new start. `rejected`: the run stopped because no sample of its
    next turn passed, so its last turn is the suspect."""
    starts = _turn_starts(messages)
    if not starts:
        return None
    cut = len(starts) - 1
    if not rejected:
        # the answer after the final check mostly repeats the first one, so that one is sampled again
        cut -= bool(cut and _final_check_at(messages) == starts[cut] - 1)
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


def solve_generation(task: dict, key: dict, make_call, args, teacher_cfg) -> dict:
    """Runs the three phases for one task (module docstring). Returns the demonstration, or the best other rollout, with
    all others in `attempts`."""
    t0, native = time.time(), getattr(args, "native_tools", False)
    harness = getattr(args, "harness_aids", ())
    usage: Counter = Counter()
    results: list[dict] = []        # as returned by run_rollout
    attempts: list[dict] = []       # as stored

    def run(kind: str, prefix: list[dict] | None = None, parent: int | None = None) -> int:
        gate = None if kind == "free" else TurnGate(
            key, args.turn_resamples, getattr(args, "format_help_from", 0), getattr(args, "plan_help", False), getattr(args, "plan_resamples", None))
        left = args.max_turns - len(_turn_starts(prefix or []))
        res = ro.run_rollout(task, key, make_call(), left, args.rollout_timeout_s, resume_messages=prefix,
                             native=native, gate=gate, harness=harness)
        usage.update(res.get("usage") or {})
        # HTTP 4xx (e.g. the context is full) belongs to this run; anything else means the server is gone
        if res["finish_reason"].startswith("teacher_error") and "HTTP 4" not in res["finish_reason"]:
            raise ro.ServerUnavailable(res["finish_reason"])
        why = usable(res, key)
        if not ro.accepted(res) and not why:
            why = ["degenerate"]
        solved = res["score"]["score"] == 1.0
        caused = self_caused(res["messages"], key, solved)
        if solved:
            caused = sorted(caused + early_answer(res["messages"], task, key), key=lambda s: s["turn"])
        results.append(res)
        attempts.append({
            "kind": kind, "parent": parent, "resumed_at": len(prefix or []), "finish_reason": res["finish_reason"],
            "solved": solved, "accepted": ro.accepted(res), "score": res["score"], "why_not": why,
            "self_caused": caused,
            "n_unparsed_calls": res["n_unparsed_calls"],
            **({"helped": sorted(gate.helped)} if gate and (gate.help_from or gate.plan_help) else {}),
            "rejected": gate.log if gate else [], "messages": res["messages"][1:]})
        return len(results) - 1

    def server_error(i: int) -> bool:
        return results[i]["finish_reason"].startswith("teacher_error")

    # 1. free runs, until one solves the task
    at = None
    for _ in range(getattr(args, "free_runs", 0)):
        at = run("free")
        if attempts[at]["accepted"]:
            break

    if getattr(args, "solve_only", False):
        best = next((i for i, a in enumerate(attempts) if a["accepted"]), len(attempts) - 1)
        ok, res = attempts[best]["accepted"], results[best]
        if server_error(best):
            raise ro.ServerUnavailable(res["finish_reason"])
        if usage:
            res["usage"] = dict(usage)
        return {**res, "wall_s": round(time.time() - t0, 2), "n_branch_attempts": len(attempts) - 1, "attempts": attempts,
                "recovery_mode": "failed" if not ok else "direct" if best == 0 else "generation",
                "generation": {"free": len(attempts), "best": best, "solve_only": True, "turns_rejected": {}, "usable": ok,
                               "why_not": [] if ok else ["not_solved"]}}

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
        # 3. a branch before the teacher's first mistake
        budget = getattr(args, "clean_tries", 0)
        while budget > 0 and not any(not a["why_not"] and not mistakes(a) for a in attempts):
            budget -= 1
            cut = mistakes(attempts[best])[0]["turn"]
            prefix = results[best]["messages"][:_turn_starts(results[best]["messages"])[cut]] if cut else None
            run("clean", prefix, best if cut else None)

        best = next((i for i, a in enumerate(attempts) if not a["why_not"] and not mistakes(a)), best)

    res = results[best]
    why = attempts[best]["why_not"] or (["mistake_not_replaced"] if mistakes(attempts[best]) else [])
    if usage:
        res["usage"] = dict(usage)
    res["wall_s"] = round(time.time() - t0, 2)
    res["n_branch_attempts"] = len(attempts) - 1
    res["recovery_mode"] = "failed" if why else "direct" if best == 0 else "generation"
    rejected = Counter(r for a in attempts for x in a["rejected"] for r in x["reasons"])
    kinds = Counter(a["kind"] for a in attempts)
    res["generation"] = {**effort, "clean": kinds["clean"], "best": best,
                         "turns_rejected": dict(rejected), "usable": not why, "why_not": why}
    res["attempts"] = attempts
    return res

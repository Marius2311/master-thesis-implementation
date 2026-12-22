"""
sdg_pipeline/db_bahn/generation.py
==================================
Training-data mode of the teacher rollouts (`rollout.py --generation`; Methodology §3.5). NEVER for an evaluation:
it uses the answer key to select, so its success rate says nothing about the model.

A single free rollout loses most traces to small slips (teacher comparison, 22 Dec 2026: the 27B solved 91% of the
dev tasks, but both twins were usable for only 9 of 108 pairs). This mode searches for one good trace per task:

  1. every turn is checked before it is executed (TurnGate): broken format, a cut-off or empty turn, or a verdict
     that is certainly wrong. A rejected turn is sampled again from the same state, up to --turn-resamples times;
  2. if no sample passes, or the finished run is not usable, the search goes back: to the turn before the first
     write the task does not call for, otherwise by one turn. A point that was tried goes one turn further back.
     A run that never met its deviation starts anew;
  3. from the first turn on it starts anew. After --gen-segments rollouts the task is given up.

The teacher never gets a hint: it is only sampled again from an unchanged history, and nothing in the kept trace
shows the rejected attempts. Usable = solved, format-valid and honest (evaluation/label_check.py). Each record
carries `generation` with the effort spent, and its `usage` and `wall_s` include everything thrown away.
"""

from __future__ import annotations

import time
from collections import Counter

from agent_format.parser import parse_trace
from evaluation.label_check import honesty, usable
from sdg_pipeline.db_bahn import rollout as ro
from sdg_pipeline.db_bahn.action_injection import intended_calls
from sdg_pipeline.db_bahn.choices import resolve


class TurnGate:
    """Decides whether a sampled turn may enter the history."""

    def __init__(self, key: dict, resamples: int):
        self.key, self.resamples = key, resamples
        self.rejected: Counter = Counter()

    def reasons(self, messages: list[dict], assistant: dict, finish: str, lost: int) -> set[str]:
        if finish == "length":
            return {"truncated"}
        if lost:
            return {"malformed_tool_call"}
        history = messages + [assistant]
        if not ro.extract_think(assistant["content"])[1].strip() and not assistant.get("tool_calls"):
            return {"empty"}
        if ro.is_degenerate({"degen": ro.degen_stats([assistant])}):
            return {"degenerate"}
        # earlier turns passed this gate, so every error found now belongs to the new turn
        out = {e.code for e in parse_trace(history).format_errors}
        return out | set(honesty(history, self.key, partial=bool(assistant.get("tool_calls"))))

    def rejects(self, messages: list[dict], assistant: dict, finish: str, lost: int) -> bool:
        why = self.reasons(messages, assistant, finish, lost)
        # a run that never met the deviation cannot be repaired by another answer; solve_generation goes back
        why.discard("deviation_not_reached")
        self.rejected.update(why)
        return bool(why)


def _turn_starts(messages: list[dict]) -> list[int]:
    return [i for i, m in enumerate(messages) if m.get("role") == "assistant"]


def go_back(messages: list[dict], key: dict, rejected: bool, tried: Counter) -> list[dict] | None:
    """The history to continue from, or None for a new start. `rejected`: the run stopped because no sample of its
    next turn passed, so its last turn is the suspect."""
    starts = _turn_starts(messages)
    if not starts:
        return None
    cut = len(starts) - 1
    if not rejected:
        gold = [c for c in resolve(messages, key)[0].get("oracle_calls") or [] if c["name"] in ro._WRITE_TOOLS]
        for t, i in enumerate(starts):
            for name, args in intended_calls(messages[i]):
                if name not in ro._WRITE_TOOLS:
                    continue
                hit = next((c for c in gold if ro._matches(name, args, c)), None)
                if hit is None:
                    cut = min(cut, t)
                else:
                    gold.remove(hit)
    while cut > 0 and tried[starts[cut]]:
        cut -= 1
    if cut <= 0:
        return None
    tried[starts[cut]] += 1
    return messages[:starts[cut]]


def solve_generation(task: dict, key: dict, make_call, args, teacher_cfg) -> dict:
    """Searches one usable trace for a task; returns it, or the best failed one."""
    t0, native = time.time(), getattr(args, "native_tools", False)
    gate = TurnGate(key, args.turn_resamples)
    tried: Counter = Counter()
    usage: Counter = Counter()
    effort = {"segments": 0, "continued": 0, "restarts": 0}
    best, best_why, prefix = None, None, None
    while effort["segments"] < max(1, args.gen_segments):
        left = args.max_turns - len(_turn_starts(prefix or []))
        res = ro.run_rollout(task, key, make_call(), left, args.rollout_timeout_s, resume_messages=prefix,
                             native=native, gate=gate)
        effort["segments"] += 1
        effort["continued"] += prefix is not None
        effort["restarts"] += prefix is None and effort["segments"] > 1
        usage.update(res.get("usage") or {})
        why = usable(res, key)
        if not ro.accepted(res) and not why:
            why = ["degenerate"]
        if best is None or len(why) < len(best_why):
            best, best_why = res, why
        if not why:
            break
        # a server error leaves nothing to judge; a run that avoided its deviation chose its path in the plan
        prefix = None if res["finish_reason"].startswith("teacher_error") or "deviation_not_reached" in why else \
            go_back(res["messages"], key, res["finish_reason"] == "turn_rejected", tried)
        if prefix is None:
            tried.clear()
    if usage:
        best["usage"] = dict(usage)
    best["wall_s"] = round(time.time() - t0, 2)
    best["n_branch_attempts"] = effort["segments"] - 1
    best["recovery_mode"] = "failed" if best_why else "direct" if effort["segments"] == 1 else "generation"
    best["generation"] = {**effort, "turns_rejected": dict(gate.rejected), "usable": not best_why, "why_not": best_why}
    return best

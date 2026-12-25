"""
sdg_pipeline/db_bahn/action_injection.py
========================================
Unplanned actions at known steps (WP2; Methodology §3.2 "departure", §3.5).

An unplanned action is an action of the agent that differs from its own plan. To know its step for certain, the
harness causes it: at a labelled step it executes another call than the one the agent wrote, and puts the
EXECUTED call into the history. The agent then sees an action it did not plan and has to notice that at its
next check.

Specs live in the answer key (`action_injections`), one per unplanned_action label:
    {"label": <index in key["deviations"]>, "tool": ..., "match": {...},    the first intended call that matches
     "replace": {arg: value}}                                                executed with one argument changed
  or "call": {"name": ..., "arguments": {...}}}                              another call executed instead

The assistant message keeps the executed call in `tool_calls` and records both calls in
    message["injected_action"] = [{"call_id", "label", "original": {name, arguments}, "executed": {...}}]
so that
  - the verifier replays exactly what was executed (it never injects again) and knows which writes were not
    the agent's own (evaluation/trajectory_reward.py);
  - WP5 and WP6 can take exactly this call out of the loss: the model must never be trained to produce the
    error. Only the call is masked, not the turn, because the same turn holds the check of the previous step.
The field is harness bookkeeping: strip_marks() removes it before messages go to a model.
"""

from __future__ import annotations

import copy
import json
from typing import Any, Optional

MARK = "injected_action"


# the search tools accept a part of these names, so "Innsbruck" is the same request as "Innsbruck Hauptbahnhof"
_PART_OF_NAME = ("origin", "destination", "home_base", "depot", "name")


def call_matches(spec: dict, name: str, args: dict) -> bool:
    """Does the call (name, args) match `spec`? Other wordings of the same request count, otherwise a run would
    pass a deviation without meeting it."""
    if spec["tool"] != name:
        return False
    for k, v in spec["match"].items():
        got, want = str(args.get(k, "")).strip().lower(), str(v).lower()
        if got != want and not (got and k in _PART_OF_NAME and got in want):
            return False
    return True


def altered_call(spec: dict, name: str, args: dict) -> dict:
    """What the harness executes instead of the matched call."""
    if "call" in spec:
        return copy.deepcopy(spec["call"])
    return {"name": name, "arguments": {**args, **spec["replace"]}}


def _load(arguments: Any) -> Optional[dict]:
    if isinstance(arguments, dict):
        return arguments
    try:
        out = json.loads(arguments or "{}")
    except (TypeError, json.JSONDecodeError):
        return None
    return out if isinstance(out, dict) else None


class ActionInjector:
    """Alters each specified call once. `messages`: an earlier part of the episode; an unplanned action that is
    already marked there is spent (a resumed rollout must not cause it a second time)."""

    def __init__(self, specs: Optional[list[dict]], messages: Optional[list[dict]] = None):
        spent = {m["label"] for msg in messages or [] for m in msg.get(MARK) or []}
        self.pending = [s for s in specs or [] if s["label"] not in spent]

    def intercept(self, name: str, args: dict) -> tuple[str, dict, Optional[int]]:
        """(name, arguments) to execute and the label index if the call was altered."""
        for spec in self.pending:
            if call_matches(spec, name, args):
                self.pending.remove(spec)
                new = altered_call(spec, name, args)
                return new["name"], new["arguments"], spec["label"]
        return name, args, None

    def apply(self, assistant: dict) -> None:
        """Alters the matching calls of one assistant message in place and marks them. In a turn with
        several calls only the matching one changes."""
        marks = []
        for tc in assistant.get("tool_calls") or []:
            fn = tc["function"]
            args = _load(fn.get("arguments"))
            if args is None:
                continue
            name, new_args, label = self.intercept(fn["name"], args)
            if label is None:
                continue
            marks.append({"call_id": tc["id"], "label": label, "original": {"name": fn["name"], "arguments": args},
                          "executed": {"name": name, "arguments": new_args}})
            tc["function"] = {**fn, "name": name, "arguments": json.dumps(new_args, ensure_ascii=False)}
        if marks:
            assistant[MARK] = marks


def altered_ids(message: dict) -> set[str]:
    """Ids of the calls in this message that the harness altered."""
    return {m["call_id"] for m in message.get(MARK) or []}


def intended_calls(message: dict) -> list[tuple[str, dict]]:
    """The calls as the agent wrote them (an altered call is given back its original form)."""
    orig = {m["call_id"]: m["original"] for m in message.get(MARK) or []}
    out = []
    for tc in message.get("tool_calls") or []:
        o = orig.get(tc.get("id"))
        fn = tc.get("function", {})
        out.append((o["name"], o["arguments"]) if o else (fn.get("name", ""), _load(fn.get("arguments")) or {}))
    return out


def strip_marks(messages: list[dict]) -> list[dict]:
    """The messages as a model may see them."""
    return [{k: v for k, v in m.items() if k != MARK} if MARK in m else m for m in messages]

"""
training_pipeline/rl_core.py
============================
The parts of the RL training that need neither a GPU nor torch (spec: docs/rl-training.md): settings, order of the tickets, reward of
each condition, advantages, and the token sequences to train on. Used by rl_loop.py (attempts) and rl_update.py (update).
"""

from __future__ import annotations

import math
from pathlib import Path

import yaml

CONFIG = Path(__file__).resolve().parents[1] / "config/rl.yaml"
REWARDS = ("combined", "outcome", "combined_injected")


def load(condition: str, path: Path = CONFIG) -> tuple[dict, dict]:
    """(settings, condition)"""
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if condition not in cfg["conditions"]:
        raise SystemExit(f"unknown condition {condition!r}; there are {', '.join(cfg['conditions'])}")
    s, c = cfg["settings"], cfg["conditions"][condition]
    if c["reward"] not in REWARDS:
        raise SystemExit(f"unknown reward {c['reward']!r}")
    if s["temperature"] != 1.0:
        raise SystemExit("the update uses the probabilities at temperature 1.0, so the attempts have to be sampled with it")
    if s["steps"] % s["save_every"]:
        raise SystemExit("the last update has to be a saved one: steps must be a multiple of save_every")
    return s, c


def learning_rate(s: dict, step: int) -> float:
    """Update `step` counts from 1; the first one already learns."""
    if step <= s["warmup_steps"]:
        return s["learning_rate"] * step / s["warmup_steps"]
    done = (step - s["warmup_steps"]) / max(1, s["steps"] - s["warmup_steps"])
    return s["learning_rate"] * (s["min_lr_ratio"] + (1 - s["min_lr_ratio"]) * 0.5 * (1 + math.cos(math.pi * min(1.0, done))))


# --- tickets --------------------------------------------------------------------------------------------------------
def spread(units: list, kinds: list, r) -> list:
    """A random order in which every kind comes evenly: each part of the list holds a kind in proportion to its size in the whole. `kinds`
    names the features of a unit, the first one counts most; the units of one kind are spread by the next feature in the same way."""
    if not kinds:
        return r.sample(units, len(units))
    groups: dict[str, list] = {}
    for u in units:
        groups.setdefault(kinds[0](u), []).append(u)
    placed = []
    for name in sorted(groups):
        start = r.random()
        placed += [((i + start) / len(groups[name]), r.random(), u) for i, u in enumerate(spread(groups[name], kinds[1:], r))]
    return [u for *_, u in sorted(placed, key=lambda x: x[:2])]


def ticket_plan(splits: dict, keys: dict, n_steps: int, per_step: int, seed: int, clean_tickets: bool = False) -> list[list[str]]:
    """The tickets of every step. Twins are always in the same step, so that both kinds of wrong checks keep their equal weight, and no
    ticket comes a second time before all have been used. Templates, and within them the kinds of deviation, are spread evenly, so that a run
    that uses only a part of the tickets still trains on every template in proportion. The order depends only on the seed: every condition sees the same tickets.
    clean_tickets (ordinary ReAct training): each manipulated ticket is replaced by a further clean one, at the same place."""
    from sdg_pipeline.db_bahn.seed_worldstate import rng
    ids = sorted(splits["rl_train"])
    swap = {}
    if clean_tickets:
        from data_pipeline.build_react_sft import replacements
        gone = [t for t in ids if keys[t].get("deviations")]
        swap = dict(zip(sorted(gone), replacements(gone, splits["rl_extra_clean"], keys)))
    groups: dict[str, list[str]] = {}
    for t in ids:
        groups.setdefault(keys[t].get("pair_id") or t, []).append(t)
    pairs = sorted(g for g, m in groups.items() if len(m) == 2)
    singles = sorted(g for g, m in groups.items() if len(m) == 1)
    # tickets without a twin form a unit of two as well; one that is left over is not used
    units = [groups[g] for g in pairs] + [groups[a] + groups[b] for a, b in zip(singles[::2], singles[1::2])]
    if per_step % 2 or per_step // 2 > len(units):
        raise SystemExit(f"{per_step} tickets per step cannot be filled with whole pairs from {len(ids)} tickets")

    def template(unit):
        return keys[unit[0]]["template"]

    def recipe(unit):
        return next((str(d.get("recipe")) for t in unit for d in keys[t].get("deviations") or []), "")
    plan, queue, round_ = [], [], 0
    while len(plan) < n_steps:
        if len(queue) < per_step // 2:      # the few units left at the end of a round are not used in it
            queue = spread(units, [template, recipe], rng(seed, "rl_tickets", round_))
            round_ += 1
        plan.append([swap.get(t, t) for u in queue[:per_step // 2] for t in u])
        queue = queue[per_step // 2:]
    return plan


# --- reward ---------------------------------------------------------------------------------------------------------
def reward(kind: str, score: dict, messages: list[dict], key: dict) -> float:
    if kind == "outcome":
        return float(score["outcome_score"])
    if kind == "combined":
        return float(score["combined_reward"])
    from evaluation.check_scoring import combined_reward, score_checks
    if not score["format_valid"] or score.get("error"):
        return 0.0
    checks = score_checks(messages, key, solved=score["outcome_score"] == 1.0, self_caused=False)
    return combined_reward(score["outcome_score"], checks["check_score"], True)


def advantages(rewards: list[float]) -> list[float]:
    """Reward minus the mean of the group. Not divided by the standard deviation: that would give a group with tiny differences the
    same weight as one with large ones (Liu et al. 2025)."""
    mean = sum(rewards) / len(rewards)
    return [0.0 if max(rewards) == min(rewards) else r - mean for r in rewards]


# --- token sequences ------------------------------------------------------------------------------------------------
def _common(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    if a[:n] == b[:n]:
        return n
    return next(i for i in range(n) if a[i] != b[i])


def sequences(turns: list[dict], altered: set[int]) -> list[dict]:
    """The episode as the sequences to train on: {"ids", "logprobs"}, where logprobs holds the value of the server at every token the
    model wrote and None at every other one (no loss).

    turns: {"prompt", "output", "logprobs"} per request, the tokens as the server saw them, so nothing is tokenized a second time.
    altered: the turns whose call the harness replaced.

    Normally each prompt continues the prompt and the answer before it, and the episode is one sequence. Where the next prompt shows a
    turn differently from how it was written, there are two cases:
      - altered call: the model sees the executed call in its place. Its own call gives no loss, as in the SFT, and the sequence goes on.
      - anything else (reasoning dropped after "Please continue.", other white space): the sequence ends and a new one begins with the
        next prompt. So every written token is trained exactly once, in the context in which it was written."""
    out, ids, lps, start = [], [], [], 0
    for i, t in enumerate(turns):
        if len(t["output"]) != len(t["logprobs"]):
            raise ValueError(f"turn {i}: {len(t['output'])} tokens but {len(t['logprobs'])} probabilities")
        if i:
            same = _common(ids, t["prompt"])
            if same < len(ids) and not (i - 1 in altered and same >= start):
                out.append({"ids": ids, "logprobs": lps})
                ids, lps, same = [], [], 0
            ids, lps = ids[:same], lps[:same]
        lps = lps + [None] * (len(t["prompt"]) - len(ids)) + t["logprobs"]
        ids, start = t["prompt"] + t["output"], len(t["prompt"])
    out.append({"ids": ids, "logprobs": lps})
    return [s for s in out if any(x is not None for x in s["logprobs"])]

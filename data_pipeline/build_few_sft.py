"""
data_pipeline/build_few_sft.py
==============================
Small training sets for the question whether the format with plans and checks needs fewer demonstrations than plain ReAct
(spec: docs/few-examples.md). From the finished sets of the full method and of react_twins it writes, for every seed and size,

  OUT/n<tickets>_s<seed>/full_{train,val}.jsonl          the demonstrations of the full method
  OUT/n<tickets>_s<seed>/react_twins_{train,val}.jsonl   the ReAct demonstrations of the SAME tickets, in the same order
  OUT/n<tickets>_s<seed>/manifest.json                   tickets, templates, kinds of deviation

  - Only whole twin pairs whose two tickets stand in the training part of BOTH sets.
  - Every set has the mix of templates of all shared pairs (largest remainder), so a small set is a small picture of the large one.
  - The smaller set of a seed is part of its larger one. The sets of different seeds share no ticket.
  - The validation part (loss curve only) holds the shared pairs of the two validation parts, the same for every set.

Deterministic: rng("few_sft", ...) decides, the input order does not matter. Refuses a ticket with several rows, because then the number of
updates would no longer be the same, and a ticket whose text differs between the two sets.

Usage (tau2 venv):
    PYTHONPATH=. python data_pipeline/build_few_sft.py --full SFT/full_s42/data --react COMPARE/react_twins/sft --keys POOL/answer_keys.json --out OUT
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from data_pipeline.common import write_jsonl
from data_pipeline.follow_up_runs import NOTE_HEAD
from sdg_pipeline.db_bahn.seed_worldstate import rng

VARIANTS = ("full", "react_twins")
SIZES = (256, 1024)          # tickets; multiples of the 16 examples of a step, so that an epoch has no smaller last step
SEEDS = (42, 43, 44)


def by_ticket(rows: list[dict], name: str) -> dict[str, dict]:
    out = {}
    for r in rows:
        t = r["_meta"]["task_id"]
        if t in out or r["_meta"].get("parts", 1) != 1:
            raise SystemExit(f"{name}: ticket {t} has more than one row")
        out[t] = r
    return out


def ticket_text(row: dict) -> str:
    """Without the note of the harness, which asks for a plan and therefore stands only in the set of the full method."""
    return next(m["content"] for m in row["messages"] if m["role"] == "user").split(NOTE_HEAD)[0].strip()


def shared_pairs(full: dict[str, dict], react: dict[str, dict]) -> dict[str, tuple[str, str]]:
    """pair_id -> (ticket with the deviation, its twin), both in both sets and with the same text in both."""
    sides: dict[str, dict[str, str]] = defaultdict(dict)
    for t in sorted(full.keys() & react.keys()):
        m = full[t]["_meta"]
        for k in ("pair_id", "twin_role", "template"):
            if m.get(k) != react[t]["_meta"].get(k):
                raise SystemExit(f"{t}: {k} differs between the two sets")
        if ticket_text(full[t]) != ticket_text(react[t]):
            raise SystemExit(f"{t}: the two sets show another ticket")
        if m.get("pair_id"):
            sides[m["pair_id"]][m["twin_role"]] = t
    return {p: (s["manipulated"], s["twin"]) for p, s in sides.items() if {"manipulated", "twin"} <= s.keys()}


def quota(available: dict[str, int], n: int) -> dict[str, int]:
    """n pairs over the templates in proportion to what is there: largest remainder, a tie by name."""
    total = sum(available.values())
    exact = {t: n * c / total for t, c in available.items()}
    out = {t: int(x) for t, x in exact.items()}
    for t in sorted(exact, key=lambda t: (out[t] - exact[t], t))[:n - sum(out.values())]:
        out[t] += 1
    return out


def draw(pairs: dict[str, str], sizes=SIZES, seeds=SEEDS) -> dict[tuple[int, int], list[str]]:
    """pairs: pair_id -> template. Result: (tickets, seed) -> pair ids."""
    if any(n % 16 for n in sizes):
        raise SystemExit("the sizes must be multiples of 16 tickets")
    left: dict[str, list[str]] = defaultdict(list)
    for p in sorted(pairs):
        left[pairs[p]].append(p)
    available = {t: len(ps) for t, ps in left.items()}
    for t, ps in left.items():
        rng("few_sft", "order", t).shuffle(ps)
    big = quota(available, max(sizes) // 2)
    if short := [t for t, n in big.items() if n * len(seeds) > available[t]]:
        raise SystemExit(f"too few shared pairs for {len(seeds)} separate sets: {', '.join(sorted(short))}")
    out = {}
    for i, s in enumerate(seeds):
        mine = {t: left[t][i * big[t]:(i + 1) * big[t]] for t in sorted(big)}
        for n in sizes:
            small = quota(available, n // 2)
            if short := [t for t in small if small[t] > len(mine[t])]:      # rounding could give a template more in the small set
                raise SystemExit(f"the small set is no part of the large one: {', '.join(short)}")
            out[n, s] = sorted(p for t in mine for p in mine[t][:small[t]])
    return out


def build(parts: dict[str, dict[str, list[dict]]], keys: dict, sizes=SIZES, seeds=SEEDS) -> tuple[dict, dict]:
    """parts: {variant: {"train": rows, "val": rows}} -> ({folder: {variant: {"train": rows, "val": rows}}}, {folder: manifest})"""
    rows = {v: {p: by_ticket(parts[v][p], f"{v}_{p}") for p in ("train", "val")} for v in VARIANTS}
    pairs, val = (shared_pairs(rows["full"][p], rows["react_twins"][p]) for p in ("train", "val"))
    if not val:
        raise SystemExit("no shared pair for the validation loss")
    val_ids = sorted(t for p in val.values() for t in p)
    sets, manifests = {}, {}
    for (n, s), chosen in draw({p: rows["full"]["train"][t]["_meta"]["template"] for p, (t, _) in pairs.items()}, sizes, seeds).items():
        ids = sorted(t for p in chosen for t in pairs[p])
        assert len(ids) == len(set(ids)) == n
        name = f"n{n}_s{s}"
        sets[name] = {v: {"train": [rows[v]["train"][t] for t in ids], "val": [rows[v]["val"][t] for t in val_ids]} for v in VARIANTS}
        manifests[name] = {
            "tickets": n, "seed": s, "pairs": len(chosen), "shared_pairs_to_choose_from": len(pairs), "validation_tickets": len(val_ids),
            "templates": dict(sorted(Counter(rows["full"]["train"][t]["_meta"]["template"] for t in ids).items())),
            "deviation_kinds": dict(sorted(Counter(d["kind"] for t in ids for d in keys[t].get("deviations") or []).items())),
            "goal_only": sum(bool(keys[t].get("goal_only")) for t in ids), "ids": ids}
    return sets, manifests


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", required=True, type=Path, help="folder with full_{train,val}.jsonl")
    ap.add_argument("--react", required=True, type=Path, help="folder with react_twins_{train,val}.jsonl")
    ap.add_argument("--keys", required=True, type=Path, help="answer_keys.json of a pool that holds these tickets")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    def lines(path):
        with open(path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    parts = {v: {p: lines(d / f"{v}_{p}.jsonl") for p in ("train", "val")} for v, d in zip(VARIANTS, (args.full, args.react))}
    sets, manifests = build(parts, json.loads(args.keys.read_text(encoding="utf-8")))
    for name, variants in sets.items():
        for v, ps in variants.items():
            for p, rows in ps.items():
                write_jsonl(rows, args.out / name / f"{v}_{p}.jsonl")
        m = manifests[name]
        (args.out / name / "manifest.json").write_text(json.dumps(m, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"{name}: {m['tickets']} tickets in {m['pairs']} pairs out of {m['shared_pairs_to_choose_from']} shared ones, {len(m['templates'])} templates, "
              f"deviations {m['deviation_kinds']}, {m['goal_only']} goal-only")


if __name__ == "__main__":
    main()

"""
sdg_pipeline/db_bahn/gen_new_test.py
====================================
Adds the test group `test_new` to a finished pool: twin pairs from the 10 templates of gen_templates_new.py, which occur in no
other split (docs/new-templates.md).

    PYTHONPATH=. python sdg_pipeline/db_bahn/gen_new_test.py --pool POOL --out NEW_POOL

POOL is the frozen full pool and is only read. NEW_POOL holds the same tasks, answer keys and splits plus `test_new`. `check_unchanged`
proves before anything is written that taking `test_new` out again gives the bytes of POOL, so the frozen hash still identifies
everything else. The tickets go through the generator and the label checks of the pool (gen_tasks.template_groups,
deviations.check_labels). Deviations use the TRAINED recipes only: a template and a recipe that are both new could not be
told apart. Every task belongs to a pair. Deterministic: the same pool gives the same bytes.

    ... --pilot --pool FOLDER_WITH_db.json --out PILOT_POOL

builds other tickets of the same templates (split `new_pilot`, a pool of its own). An untrained model solves them before the group
is frozen, to find unclear wording and wrong answer keys (ops/new_templates_check.sh). They share no ticket with `test_new`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import yaml

from sdg_pipeline.db_bahn import deviations as dv
from sdg_pipeline.db_bahn import gen_tasks as gt
from sdg_pipeline.db_bahn import gen_templates_new as N
from sdg_pipeline.db_bahn.seed_worldstate import rng

SPLIT = "test_new"
PILOT, PILOT_SEED, PILOT_PAIRS = "new_pilot", 43, 5
DRAFT_SHA = "3bcbe42628f72bf3738fbfea2baf8d3029804d3e2d2940e27e3def71ccf223dd"     # of `test_new`, see digest()
PAIRS = 15          # pairs per template (docs/new-templates.md, "How many tickets")
SPARE = 3           # eligible tickets generated per wanted pair: not every ticket can carry the deviation that is due
SPECS = [gt.Spec(getattr(N, name), pool) for name, pool in N.POOLS.items()]
FILES = ("tasks", "answer_keys", "split_tasks")


def dump(name: str, obj) -> bytes:
    """As gen_tasks.main writes it."""
    return json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=name != "split_tasks").encode("utf-8")


def new_pairs(seed: int, db: Path, cfg: dict, pairs: int = PAIRS, split: str = SPLIT, without: dict | None = None) -> tuple[dict, dict]:
    """({task id: (task, key, role, pair)}, numbers per template). without: tasks whose ids and tickets may not come again"""
    without = without or {}
    used = {t["ticket"] for t, *_ in without.values()}
    g, stats, made = N.NewGen(db, seed), {}, {}
    world = dv.World(g.master, seed)
    chooser = dv.Chooser(world, split, cfg["deviations"])
    left = {}
    for spec in SPECS:
        name = spec.fn.__name__
        xs = [x for x in gt.template_groups(g, spec, pairs * SPARE + len(without) // (2 * len(SPECS)), stats)
              if x.usable and x.gid not in without and x.task["ticket"] not in used]
        rng(seed, "new test order", name).shuffle(xs)
        left[name] = gt.spread(xs, seed)
    got: Counter = Counter()
    while open_ := [n for n in sorted(left) if got[n] < pairs]:
        for name in open_:      # templates take turns, so the kinds of deviations spread over all of them
            assert left[name], f"HARD-FAIL: {name} gives only {got[name]} of {pairs} pairs"
            x = left[name].pop(0)
            man = chooser.pick(x.task, x.key, f"{x.gid}__dev", x.naive)
            if man is None:
                continue
            twin = (x.task, x.key)
            probs = dv.check_labels(world.master, *man, twin=twin)
            assert not probs, f"HARD-FAIL: labels of {man[0]['id']}: {probs}"
            made[man[0]["id"]] = (*man, "manipulated", x.gid)
            made[x.gid] = (*twin, "twin", x.gid)
            got[name] += 1
    return made, stats


def finish(made: dict) -> dict[str, tuple[dict, dict]]:
    out = {}
    for tid, (task, key, role, pair) in made.items():
        k = gt.finish_key(task, key, role, pair)
        k["goal_only"] = key["template"] in N.GOAL_ONLY
        out[tid] = task, k
    return out


def digest(new: dict[str, tuple[dict, dict]]) -> str:
    return hashlib.sha256(dump("tasks", [t for t, _ in new.values()]) + dump("answer_keys", {i: k for i, (_, k) in new.items()})).hexdigest()


def pilot(db: Path, cfg: dict, out: Path) -> None:
    test, _ = new_pairs(42, db, cfg)
    assert digest(finish(test)) == DRAFT_SHA, "HARD-FAIL: this version does not give the group that was looked over"
    new = finish(new_pairs(PILOT_SEED, db, cfg, PILOT_PAIRS, PILOT, test)[0])
    assert not set(new) & set(test) and not {t["ticket"] for t, _ in new.values()} & {t["ticket"] for t, *_ in test.values()}
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(db, out / "db.json")
    for name, obj in {"tasks": [t for _, (t, _) in sorted(new.items())], "answer_keys": {i: k for i, (_, k) in new.items()},
                      "split_tasks": {PILOT: sorted(new)}}.items():
        (out / f"{name}.json").write_bytes(dump(name, obj))
    print(f"{PILOT}: {len(new)} tasks, {len(new) // 2} pairs, sha256 {digest(new)}")


def merge(pool: dict, new: dict[str, tuple[dict, dict]]) -> dict:
    tickets = {t["ticket"] for t in pool["tasks"]}
    assert SPLIT not in pool["split_tasks"], f"HARD-FAIL: the pool has a split {SPLIT} already"
    assert not set(new) & set(pool["answer_keys"]), "HARD-FAIL: an id exists already"
    assert not {t["ticket"] for t, _ in new.values()} & tickets, "HARD-FAIL: a ticket exists already"
    assert not {k["template"] for _, k in new.values()} & {k["template"] for k in pool["answer_keys"].values()}, \
        "HARD-FAIL: a template is not new"
    return {"tasks": sorted(pool["tasks"] + [t for t, _ in new.values()], key=lambda t: t["id"]),
            "answer_keys": {**pool["answer_keys"], **{i: k for i, (_, k) in new.items()}},
            "split_tasks": {**pool["split_tasks"], SPLIT: sorted(new)}}


def without_new(pool: dict) -> dict:
    ids = set(pool["split_tasks"][SPLIT])
    return {"tasks": [t for t in pool["tasks"] if t["id"] not in ids],
            "answer_keys": {i: k for i, k in pool["answer_keys"].items() if i not in ids},
            "split_tasks": {s: v for s, v in pool["split_tasks"].items() if s != SPLIT}}


def check_unchanged(pool_dir: Path, merged: dict):
    for name, obj in without_new(merged).items():
        assert dump(name, obj) == (pool_dir / f"{name}.json").read_bytes(), f"HARD-FAIL: {name}.json of the pool would change"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--pairs", type=int, default=PAIRS)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pilot", action="store_true", help="other tickets of the same templates, as a pool of their own")
    args = ap.parse_args()
    if args.out.resolve() == args.pool.resolve():
        raise SystemExit("--out must be a new folder")
    if args.pilot:
        return pilot(args.pool / "db.json", yaml.safe_load(gt.CONFIG.read_text(encoding="utf-8")), args.out)
    pool = {n: json.loads((args.pool / f"{n}.json").read_text(encoding="utf-8")) for n in FILES}
    made, stats = new_pairs(args.seed, args.pool / "db.json", yaml.safe_load(gt.CONFIG.read_text(encoding="utf-8")), args.pairs)
    new = finish(made)
    merged = merge(pool, new)
    check_unchanged(args.pool, merged)
    args.out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.pool / "db.json", args.out / "db.json")
    for name, obj in merged.items():
        (args.out / f"{name}.json").write_bytes(dump(name, obj))
    labs = [d for _, k in new.values() for d in k["deviations"]]
    print(f"{SPLIT}: {len(new)} tasks, {len(new) // 2} pairs, {len(SPECS)} templates, sha256 {digest(new)}; the {len(pool['tasks'])} tasks of the pool are unchanged")
    print("  kinds:", dict(Counter(d["kind"] for d in labs)))
    print("  recipes:", dict(Counter(d["recipe"] for d in labs)))
    for name, st in stats.items():
        print(f"  {name:34s} {st}")


if __name__ == "__main__":
    main()

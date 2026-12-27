"""
sdg_pipeline/db_bahn/gen_spare.py
=================================
Replacement pairs for training pairs that the teacher does not solve (docs/training-data.md §9): new tickets of the same template
with the same kind of deviation. They come from the tickets that no split uses. A template that is used up there continues with
its tickets in `sft_extra_clean`, the reserve of the ReAct comparison (docs/training-data.md §6): such a ticket MOVES, so it stands
in one split only. That reserve is larger than needed as soon as the main set misses pairs.

    PYTHONPATH=. DB_BAHN_DATA=POOL python sdg_pipeline/db_bahn/gen_spare.py --pool POOL --gaps gaps.json --out NEW_POOL --ids ids.txt

POOL is a full pool (or the output of an earlier round). NEW_POOL holds the same files with one more split, `sft_spare`; test,
dev, RL and sft_train stay as they are. A new ticket has another id and another text than every ticket in POOL. It goes through the same generator and the same label checks
(gen_tasks.template_groups, deviations.check_labels). A few templates have no ticket left at all, so a gap may stay open.
Deterministic: the same pool and gaps give the same bytes.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Optional

import yaml

from sdg_pipeline.db_bahn import deviations as dv
from sdg_pipeline.db_bahn import gen_tasks as gt
from sdg_pipeline.db_bahn.gen_tasks_lib import Gen
from sdg_pipeline.db_bahn.seed_worldstate import rng

LIMIT = 5000        # no template has that many different tickets: take all there are


class Wanted(dv.Chooser):
    """The Chooser of the pool, restricted to given recipes. Position, delay and subtlety stay balanced with the pairs there are;
    the limit for deviations at step 1 is left out, because the lost pair kept it already."""

    def pick_recipes(self, task: dict, key: dict, new_id: str, naive, recipes: tuple[str, ...]) -> Optional[tuple[dict, dict]]:
        self.length = len(key["oracle_calls"])
        self.cfg = {**self.cfg, "max_step1": 2.0, "double_share": 2.0 if len(recipes) > 1 else 0.0}
        before = self.n.copy()
        cands = [c for c in dv.Finder(self.w, task, key).find() if c.impact is not False and c.recipe in recipes]
        made = self._first(task, key, new_id, naive, cands, rng(self.w.seed, "spare", task["id"]))
        if made and tuple(sorted(d["recipe"] for d in made[1]["deviations"])) != recipes:
            self.n, made = before, None
        return made


def spare_pairs(seed: int, db: Path, gaps: list[dict], keys: dict, tickets: set[str], labels: list[list[dict]], cfg: dict,
                extra: frozenset[str] = frozenset()) -> tuple[dict, Counter]:
    """({task id: (task, key, role, pair)}, what is still missing per template and recipes)"""
    g = Gen(db, seed)
    world = dv.World(g.master, seed)
    chooser = Wanted(world, "sft_train", dict(cfg["deviations"]))
    for x in labels:
        chooser.count(x)
    specs = {s.fn.__name__: s for s in gt.TEMPLATES}
    want: dict[str, Counter] = {}
    for x in gaps:
        want.setdefault(x["template"], Counter())[tuple(x["recipes"])] += x["n"]
    out: dict = {}
    for name in sorted(want):
        need, stats = want[name], {}
        every = [x for x in gt.template_groups(g, specs[name], LIMIT, stats, 0.0, cfg.get("departed_share", 0.0)) if x.usable]
        free = [x for x in every if not any(i in keys for i in (x.gid, f"{x.gid}__twin", f"{x.gid}__dev", f"{x.gid}__rule"))
                and x.task["ticket"] not in tickets and (x.twin is None or x.twin[0]["ticket"] not in tickets)]
        reserve = [x for x in every if x.gid in extra and x.twin is None]
        for xs in (free, reserve):
            rng(seed, "spare order", name).shuffle(xs)
        for x in free + reserve:
            if not +need:
                break
            made = clean = None
            if x.twin is not None:
                x.key["deviations"] = dv.rejection_labels(world.master, x.task, x.key)
                got = tuple(sorted(d["recipe"] for d in x.key["deviations"]))
                if need[got] > 0:
                    chooser.count(x.key["deviations"])
                    made, clean, recipes = (x.task, x.key), x.twin, got
            else:
                for recipes, _ in sorted((+need).items(), key=lambda kv: (-kv[1], kv[0])):
                    if made := chooser.pick_recipes(x.task, x.key, f"{x.gid}__dev", x.naive, recipes):
                        clean = (x.task, x.key)
                        break
            if made is None:
                continue
            probs = dv.check_labels(world.master, *made, twin=clean)
            assert not probs, f"HARD-FAIL: labels of {made[0]['id']}: {probs}"
            for (task, key), role in ((made, "manipulated"), (clean, "twin")):
                assert (task["id"] not in keys or task["id"] in extra) and task["id"] not in out, f"HARD-FAIL: {task['id']} is not new"
                out[task["id"]] = (task, key, role, x.gid)
            need[recipes] -= 1
        print(f"  {name:40s} {len(free):4d} unused tickets, {len(reserve):3d} in the reserve, open gaps {sum((+need).values())}", file=sys.stderr, flush=True)
    return out, Counter({(t, r): n for t, c in want.items() for r, n in (+c).items()})


def capped(gaps: list[dict], cap: int) -> list[dict]:
    """At most `cap` pairs per template, spread over its kinds of deviation, the largest gaps first. 0: no limit."""
    if not cap:
        return gaps
    out = []
    for name in sorted({x["template"] for x in gaps}):
        cells = sorted((x for x in gaps if x["template"] == name), key=lambda x: (-x["n"], x["recipes"]))
        take: Counter = Counter()
        while sum(take.values()) < min(cap, sum(x["n"] for x in cells)):
            for i, x in enumerate(cells):
                if take[i] < x["n"] and sum(take.values()) < cap:
                    take[i] += 1
        out += [{**x, "n": take[i]} for i, x in enumerate(cells) if take[i]]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True, type=Path)
    ap.add_argument("--gaps", required=True, type=Path, help="output of evaluation/coverage.py --gaps")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--ids", required=True, type=Path, help="write the ids of the NEW tickets here")
    ap.add_argument("--per-template", type=int, default=0, metavar="N", help="at most N new pairs per template; 0 = as many as are missing")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.out.resolve() == args.pool.resolve():
        raise SystemExit("--out must be a new folder")
    load = lambda n: json.loads((args.pool / f"{n}.json").read_text(encoding="utf-8"))      # noqa: E731
    tasks, keys, splits, gaps = load("tasks"), load("answer_keys"), load("split_tasks"), json.loads(args.gaps.read_text(encoding="utf-8"))
    missing = sum(x["n"] for x in gaps)
    gaps = capped(gaps, args.per_template)
    labels = [keys[t]["deviations"] for t in splits["sft_train"] if keys[t]["twin_role"] == "manipulated"]
    cfg = yaml.safe_load(gt.CONFIG.read_text(encoding="utf-8"))
    made, left = spare_pairs(args.seed, args.pool / "db.json", gaps, keys, {t["ticket"] for t in tasks}, labels, cfg,
                             frozenset(splits.get("sft_extra_clean", ())))

    splits["sft_spare"] = sorted(splits.get("sft_spare", []) + list(made))
    moved = [t for t in splits.get("sft_extra_clean", ()) if t in made]
    if moved:
        splits["sft_extra_clean"] = [t for t in splits["sft_extra_clean"] if t not in made]
    known = {t["id"]: t for t in tasks}
    for tid, (task, key, role, pair) in made.items():
        assert known.get(tid, task) == task, f"HARD-FAIL: the ticket {tid} changed"
        keys[tid], known[tid] = gt.finish_key(task, key, role, pair), task
    tasks = list(known.values())
    tasks.sort(key=lambda t: t["id"])
    args.out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.pool / "db.json", args.out / "db.json")
    for name, obj in (("tasks", tasks), ("answer_keys", keys), ("split_tasks", splits)):      # written as gen_tasks.py does
        (args.out / f"{name}.json").write_text(json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=name != "split_tasks"), encoding="utf-8")
    args.ids.write_text("".join(t + "\n" for t in sorted(made)), encoding="utf-8")
    print(f"{len(made) // 2} new pairs for {missing} missing ones{f', at most {args.per_template} per template' if args.per_template else ''}, {len(moved)} of them from sft_extra_clean; no ticket for {sum(left.values())}")
    for (t, r), n in left.most_common():
        print(f"  {n}  {t}: {', '.join(r)}")


if __name__ == "__main__":
    main()

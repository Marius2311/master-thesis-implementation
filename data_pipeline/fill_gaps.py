"""
data_pipeline/fill_gaps.py
==========================
A second try for the training pairs that the main generation lost (docs/training-data.md §9). Two steps around the teacher run of
ops/fill_gaps.sh; no quality rule changes, only the number of attempts:

  retry   writes the tickets to try again. The good side of a pair is kept, only the side without a demonstration runs again.
          Exception: if the wording of the ticket was corrected after the main run, both sides run again, because the two sides
          of a pair must show the same ticket. If only the world or the answer key of one side was corrected, that side has no
          attempts any more (regrade.py --new) and runs again like every other lost side.
  rest    of these tickets, the ones without a demonstration after the second try, in the order of the third one: always a pair
          of the template with the smallest share of complete pairs, so that an early end costs the least; tickets the second
          try has already failed on come last.
  merge   puts everything into one file with one record per ticket, as rollout.py --generation writes it. The attempts of the
          later tries follow those of the first ("round": 2, 3), so the selection of build_sft_variants.py works as before.
          A reworded pair is taken from the second try as a whole, or it stays as it was. Records of replacement
          tickets (gen_spare.py) are added at the end.

    PYTHONPATH=. python data_pipeline/fill_gaps.py retry --main MAIN.jsonl --old OLD_POOL --new NEW_POOL --out ids.txt
    PYTHONPATH=. python data_pipeline/fill_gaps.py merge --main MAIN.jsonl --old OLD_POOL --new NEW_POOL --retry RETRY.jsonl [THIRD.jsonl] \
        [--spare SPARE1.jsonl ...] --out ALL.jsonl
MAIN.jsonl must have been graded with the current checks (evaluation/regrade.py --new NEW_POOL).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from data_pipeline.build_sft_variants import select
from evaluation.coverage import from_pool, pairs_of, read
from evaluation.regrade import corrected_worlds
from sdg_pipeline.db_bahn.seed_worldstate import rng


def _tickets(data: str) -> dict[str, str]:
    return {t["id"]: t["ticket"] for t in json.loads((Path(data) / "tasks.json").read_text(encoding="utf-8"))}


def reworded(old: dict[str, str], new: dict[str, str], ids: list[str]) -> set[str]:
    return {t for t in ids if old[t] != new[t]}


def retry_ids(demo: dict[str, bool], ids: list[str], keys: dict, changed: set[str]) -> list[str]:
    """The tickets to run again. A ticket that the main run never finished counts as one without a demonstration."""
    pairs = pairs_of(ids, keys)
    paired = {t for p in pairs.values() for t in p}
    out = [t for t in ids if t not in paired and not demo.get(t)]
    for sides in pairs.values():
        lost = [t for t in sides if not demo.get(t)]
        if lost:
            out += sides if changed & set(sides) else lost
    return sorted(out)


def retried(paths: list[str]) -> dict[str, dict]:
    """The records of the tries after the main run, one per ticket; their attempts know their round."""
    out: dict[str, dict] = {}
    for number, path in enumerate(paths, 2):
        for r in read(path):
            r["attempts"] = [{**a, "round": number} for a in r.get("attempts") or []]
            out[r["task_id"]] = joined(out[r["task_id"]], r) if r["task_id"] in out else r
    return out


def rest(ids: list[str], keys: dict, tried: dict[str, bool], demo: dict[str, bool], again: list[str]) -> list[str]:
    """Module docstring. `tried`: the tickets of the second try that are finished, and whether they got a demonstration;
    `demo`: has a demonstration in the merged data; `again`: the tickets of the second try."""
    open_ = {t for t in again if not tried.get(t)}
    pairs = pairs_of(ids, keys)
    planned = Counter(keys[a]["template"] for a, _ in pairs.values())
    complete = Counter(keys[a]["template"] for a, b in pairs.values() if demo.get(a) and demo.get(b))
    todo: dict[str, list] = {}
    for p in sorted(pairs, key=lambda p: (any(t in tried and t in open_ for t in pairs[p]), rng(0, "third_try", p).random(), p)):
        if sides := [t for t in pairs[p] if t in open_]:
            todo.setdefault(keys[sides[0]]["template"], []).append(sides)
    out: list[str] = []
    late = []
    while todo:
        t = min(todo, key=lambda t: (complete[t] / planned[t], t))
        sides = todo[t].pop(0)
        if not todo[t]:
            del todo[t]
        (late if any(x in tried for x in sides) else out).extend(sides)
        complete[t] += 1
    return out + late + sorted(open_ - set(out) - set(late))


def joined(first: dict, second: dict) -> dict:
    """One record with the attempts of both tries."""
    a, b = first.get("attempts") or [], second.get("attempts") or []
    if not b:
        return first
    if not a:
        return second
    late = [{"round": 2, **x, "parent": None if x["parent"] is None else x["parent"] + len(a)} for x in b]
    base = first if select(a, "full") is not None else second
    best = select(a + late, "full")
    gen = {**base["generation"], "usable": best is not None}
    if best is not None:
        gen.update(best=best, why_not=[])
    else:
        gen["best"] = base["generation"]["best"] + (len(a) if base is second else 0)
    usage = Counter(first.get("usage") or {})
    usage.update(second.get("usage") or {})
    return {**base, "attempts": a + late, "generation": gen, "n_branch_attempts": len(a) + len(late) - 1,
            "wall_s": round(first["wall_s"] + second["wall_s"], 2), **({"usage": dict(usage)} if usage else {})}


def merge(main, retry: dict[str, dict], spare, keys: dict, ids: list[str], changed: set[str]):
    """Yields the merged records (module docstring)."""
    good = {t: select(r.get("attempts") or [], "full") is not None for t, r in retry.items()}
    whole = {t for sides in pairs_of(ids, keys).values() if changed & set(sides) and all(good.get(t) for t in sides) for t in sides}
    # a single ticket has no partner that must match
    whole |= {t for t in changed if not keys[t].get("pair_id") and good.get(t)}
    seen = set()
    for r in main:
        t = r["task_id"]
        seen.add(t)
        if t in whole:
            yield retry[t]
        elif t in retry and t not in changed:
            yield joined(r, retry[t])
        else:
            yield r
    for t in sorted(set(retry) - seen):          # never finished in the main run
        yield retry[t]
    yield from spare


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("retry", "rest", "merge"))
    ap.add_argument("--main", required=True)
    ap.add_argument("--old", required=True, help="pool of the main run")
    ap.add_argument("--new", required=True, help="pool with the corrected wording")
    ap.add_argument("--retry", nargs="*", default=[], help="records of the second try, and of the third")
    ap.add_argument("--ids", help="rest: the tickets of the second try")
    ap.add_argument("--spare", nargs="*", default=[], help="records of the replacement tickets")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if Path(args.out).resolve() in {Path(p).resolve() for p in (args.main, *args.retry, *args.spare)}:
        raise SystemExit("--out must not be one of the inputs")
    (keys, splits), (old_keys, old_splits) = from_pool(args.new), from_pool(args.old)
    ids = splits["sft_train"]
    void = corrected_worlds(args.old, args.new) & set(ids)
    if ids != old_splits["sft_train"] or any((keys[t]["template"], keys[t].get("pair_id")) != (old_keys[t]["template"], old_keys[t].get("pair_id")) for t in ids):
        raise SystemExit("the two pools do not hold the same tickets")
    if wrong := [r["task_id"] for r in read(args.main) if r["task_id"] in void and r.get("attempts")]:
        raise SystemExit(f"{len(wrong)} tickets with a corrected world still hold old attempts; grade with regrade.py --new first")
    changed = reworded(_tickets(args.old), _tickets(args.new), ids)
    if args.what == "retry":
        demo, minutes = {}, {}
        for r in read(args.main):
            demo[r["task_id"]] = select(r.get("attempts") or [], "full") is not None
            minutes[r["task_id"]] = (r.get("wall_s") or 0) / 60
        if open_ := len(set(ids) - set(demo)):
            print(f"NOTE: {open_} tickets of the main run are not finished")
        again = retry_ids(demo, ids, keys, changed)
        Path(args.out).write_text("".join(t + "\n" for t in again), encoding="utf-8")
        print(f"{len(again)} tickets to try again, {len(changed & set(again))} of them with corrected wording; their first try took "
              f"{sum(minutes.get(t, 0) for t in again) / 60:.0f} hours of slot time, about {sum(minutes.get(t, 0) for t in again) / 60 / 48:.1f} h with 48 at a time")
        return
    retry = retried(args.retry)
    if args.what == "rest":
        again = Path(args.ids).read_text(encoding="utf-8").split()
        good = lambda r: select(r.get("attempts") or [], "full") is not None      # noqa: E731
        todo = rest(ids, keys, {t: good(r) for t, r in retry.items()},
                    {r["task_id"]: good(r) for r in merge(read(args.main), retry, [], keys, ids, changed)}, again)
        Path(args.out).write_text("".join(t + "\n" for t in todo), encoding="utf-8")
        print(f"{len(todo)} of {len(again)} tickets still without a demonstration, {sum(t in retry for t in todo)} of them already tried twice")
        return
    n = Counter()
    with open(args.out, "w", encoding="utf-8") as f:
        for r in merge(read(args.main), retry, (r for p in args.spare for r in read(p)), keys, ids, changed):
            if r["task_id"] in n:
                raise SystemExit(f"task {r['task_id']} appears twice")
            n[r["task_id"]] = 1
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(n)} records")


if __name__ == "__main__":
    main()

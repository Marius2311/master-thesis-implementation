"""
evaluation/coverage.py
======================
Does the finished training set still hold every kind of task that was planned? Counts the twin pairs of the main training set
(plans and checks) against the plan, per template, per recipe of the deviation and per combination of both.

    PYTHONPATH=. python evaluation/coverage.py --traces traces.jsonl --data POOL_DIR [--gaps gaps.json]

A pair counts if both sides have a demonstration, the rule of data_pipeline/build_sft_variants.py. The plan is the split
`sft_train`; pairs of the split `sft_spare` (sdg_pipeline/db_bahn/gen_spare.py) count as kept, never as planned. While a
generation is still running, only pairs with both sides finished are planned.

The TARGET is always the plan, never the test: the columns about the test only show how much of it a gap concerns. No ticket
is generated because of the test (hard rule 1). Marks, fixed on 25 Dec 2026 before the generation was finished:
    MISSING   planned, but no pair is left
    LOW       less than LOW_GROUP of the plan for a template or recipe, less than LOW_CELL for a combination
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Iterator

from data_pipeline.build_sft_variants import select

LOW_GROUP, LOW_CELL = 0.75, 0.50
Cell = tuple[str, tuple[str, ...]]


def cell(key: dict) -> Cell:
    """Template and recipes of a manipulated ticket. Two deviations are a combination of their own."""
    return key["template"], tuple(sorted(d["recipe"] for d in key["deviations"]))


def read(path: str | Path) -> Iterator[dict]:
    """The records one by one: a full generation is too large to hold at once."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.endswith("\n") and line.strip():        # a running generation may be in the middle of a line
                yield json.loads(line)


def demonstrated(path: str | Path) -> dict[str, bool]:
    """{task: has a demonstration} for every finished task."""
    return {r["task_id"]: select(r.get("attempts") or [], "full") is not None for r in read(path)}


def pairs_of(ids: list[str], keys: dict) -> dict[str, tuple[str, str]]:
    """{pair: (manipulated side, clean side)}"""
    out: dict[str, dict] = {}
    for t in ids:
        if p := keys[t].get("pair_id"):
            out.setdefault(p, {})[keys[t]["twin_role"]] = t
    return {p: (x["manipulated"], x["twin"]) for p, x in out.items()}


def count(demo: dict[str, bool], keys: dict, splits: dict) -> tuple[Counter, Counter]:
    """(planned, kept) pairs per cell."""
    planned, kept = Counter(), Counter()
    for split in ("sft_train", "sft_spare"):
        for a, b in pairs_of(splits.get(split, []), keys).values():
            if a in demo and b in demo:
                planned[cell(keys[a])] += split == "sft_train"
                kept[cell(keys[a])] += demo[a] and demo[b]
    return +planned, +kept


def gaps(planned: Counter, kept: Counter) -> list[dict]:
    """What is missing up to the plan, one entry per cell."""
    return [{"template": t, "recipes": list(r), "n": n - kept[t, r]} for (t, r), n in sorted(planned.items()) if n > kept[t, r]]


def _mark(planned: int, kept: int, low: float) -> str:
    return "MISSING" if planned and not kept else "LOW" if kept < low * planned else ""


def _single(cells: Counter, how) -> Counter:
    out: Counter = Counter()
    for c, n in cells.items():
        for name in how(c):
            out[name] += n
    return out


def report(planned: Counter, kept: Counter, test: Counter, untrained: set[str], pool: Counter) -> str:
    """`test`: manipulated test tickets per cell; `untrained`: recipes kept for the test on purpose; `pool`: the whole plan, also
    pairs that are not finished yet."""
    n, k = sum(planned.values()), sum(kept.values())
    if not n:
        return "no finished pair yet"
    out = [f"{k} of {n} planned pairs in the main training set ({k / n:.1%}), {n - k} missing"]
    for title, how in (("template", lambda c: [c[0]]), ("recipe of the deviation", lambda c: sorted(set(c[1])))):
        a, b, t = (_single(x, how) for x in (planned, kept, test))
        out += [f"\nby {title}, the least complete first", f"  {'':38s}{'planned':>8s}{'kept':>6s}{'':>6s}{'test tickets':>14s}"]
        for name in sorted(a, key=lambda x: (b[x] / a[x], x)):
            out.append(f"  {name[:37]:38s}{a[name]:8d}{b[name]:6d}{b[name] / a[name]:6.0%}{t[name]:14d}  {_mark(a[name], b[name], LOW_GROUP)}".rstrip())
    pair = lambda c: [(c[0], r) for r in sorted(set(c[1]))]      # noqa: E731
    a, b, t = (_single(x, pair) for x in (planned, kept, test))
    marked = [(c, _mark(a[c], b[c], LOW_CELL)) for c in a]
    marked = sorted((m != "MISSING", -t[c], c, m) for c, m in marked if m)
    out.append(f"\ncombinations of template and recipe: {len(a)} planned, {sum(m == 'MISSING' for *_, m in marked)} missing, "
               f"{sum(m == 'LOW' for *_, m in marked)} low; the test holds {sum(1 for c in t if a[c])} of the planned ones")
    for _, _, c, m in marked:
        out.append(f"  {c[0] + ' + ' + c[1]:60s} planned {a[c]:3d} kept {b[c]:3d} test {t[c]:3d}  {m}")
    whole = _single(pool, pair)
    never = sorted(c for c in t if not whole[c] and c[1] not in untrained)
    out.append(f"\nin the test, but never planned for training: {sum(t[c] for c in never)} tickets in {len(never)} combinations "
               f"(template and recipe are both trained, only not together){': ' if never else ''}" + ", ".join(" + ".join(c) for c in never))
    out.append(f"kept out of training on purpose: {', '.join(sorted(untrained))} ({sum(n for c, n in t.items() if c[1] in untrained)} test tickets)")
    return "\n".join(out)


def from_pool(data: str | Path) -> tuple[dict, dict]:
    keys, splits = (json.loads((Path(data) / f"{n}.json").read_text(encoding="utf-8")) for n in ("answer_keys", "split_tasks"))
    return keys, splits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True)
    ap.add_argument("--data", required=True, help="folder of the task pool")
    ap.add_argument("--gaps", help="write the missing pairs per template and recipes here (input of gen_spare.py)")
    args = ap.parse_args()
    keys, splits = from_pool(args.data)
    planned, kept = count(demonstrated(args.traces), keys, splits)
    test = Counter(cell(keys[t]) for t in splits["test"] if keys[t]["twin_role"] == "manipulated")
    untrained = {d["recipe"] for t in splits["test"] for d in keys[t].get("deviations") or [] if d["held_out"]}
    pool = Counter(cell(keys[t]) for t in splits["sft_train"] if keys[t]["twin_role"] == "manipulated")
    if sum(planned.values()) < sum(pool.values()):
        print(f"NOTE: only {sum(planned.values())} of {sum(pool.values())} pairs are finished; the plan below counts these")
    print(report(planned, kept, test, untrained, pool))
    if args.gaps:
        Path(args.gaps).write_text(json.dumps(gaps(planned, kept), indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

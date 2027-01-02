"""
ops/lib/few_stats.py
====================
Tables for ops/few_examples.sh (docs/few-examples.md):
    few_stats.py tokens SETS                             examples and tokens of every small set, both formats next to each other
    few_stats.py result --pool POOL --sft SFT --sets SETS
                                                         task success on dev of the finished runs: both formats per size, every seed, the
                                                         verdict by the rule below, the same at equal trained tokens, and the runs with all data

The rule was fixed on 2 Jan 2027, before the first run (docs/few-examples.md, section 4). For one size, over the three seeds:
    a format is better        its mean lead is at least 5 points, the 95% interval excludes 0, and it leads with every seed
    no relevant difference    the 95% interval lies completely between -5 and +5 points
    open                      everything else
The interval resamples the tickets of dev (twins together) and not the seeds, so the lead with every seed is asked for as well.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from ops.lib.rl_stats import chosen, interval, paired, scores

SIZES, SEEDS, VARIANTS = (256, 1024), (42, 43, 44), ("full", "react_twins")
NAMES = {"full": "plans and checks", "react_twins": "ReAct"}
WITHIN = {"full": 0.01, "react_twins": 0.0}      # the rule for the checkpoint, as in ops/sft_run.sh
LIMIT = 0.05


def verdict(mean: float, low: float, high: float, each: list[float]) -> str:
    """Leads of the format with plans and checks over ReAct, as shares."""
    eps = 1e-9
    if mean >= LIMIT - eps and low > 0 and min(each) > 0:
        return "PLANS AND CHECKS BETTER"
    if mean <= -LIMIT + eps and high < 0 and max(each) < 0:
        return "REACT BETTER"
    if low > -LIMIT and high < LIMIT:
        return "NO RELEVANT DIFFERENCE"
    return "OPEN"


def groups(keys: dict, tasks: list[str]) -> list[tuple[str, list[str]]]:
    return [("all tickets", tasks), ("with a deviation", [t for t in tasks if keys[t].get("deviations")]),
            ("their twins without it", [t for t in tasks if keys[t].get("twin_role") == "twin"])]


def at_tokens(points: list[tuple[float, float]], x: float) -> float | None:
    """Success of ReAct at x trained tokens, on the line between its two sizes (tokens on a log scale). None outside of them."""
    (x0, y0), (x1, y1) = sorted(points)
    return y0 + (y1 - y0) * math.log(x / x0) / math.log(x1 / x0) if x0 <= x <= x1 and x0 < x1 else None


def tokens(sets: Path) -> dict[tuple[str, int, int], dict]:
    return {(v, n, s): json.loads((sets / f"n{n}_s{s}/tokens.json").read_text(encoding="utf-8"))[f"{v}_train"]
            for n in SIZES for s in SEEDS for v in VARIANTS}


def show_tokens(sets: Path) -> None:
    for (v, n, s), r in (ts := tokens(sets)).items():
        if r["length_max"] >= 32768:
            sys.exit(f"n{n}_s{s}: an example of {v} is too long for the training")
        print(f"n{n}_s{s} {NAMES[v]:>16}: {r['traces']} examples, {r['tokens'] / 1e6:.2f} million tokens, {r['trained_tokens'] / 1e6:.3f} million with loss, "
              f"median {r['length_median']}, longest {r['length_max']}")
    for k in ("tokens", "trained_tokens"):
        a, b = (sum(r[k] for (v, _, _), r in ts.items() if v == w) for w in VARIANTS)
        print(f"{k}: plans and checks have {a / b:.2f} times as many as ReAct on the same tickets")


def cut_off(file: Path) -> float:
    with open(file, encoding="utf-8") as f:
        rs = [bool(json.loads(x).get("truncated")) for x in f if x.strip()]
    return sum(rs) / len(rs)


def result(pool: Path, sft: Path, sets: Path) -> None:
    keys = json.loads((pool / "answer_keys.json").read_text(encoding="utf-8"))
    dev = sorted(json.loads((pool / "split_tasks.json").read_text(encoding="utf-8"))["dev"])

    def load(v, tag, s):
        name = f"{v}{tag}_s{s}"
        summary = sft / f"summary_{name}.txt"
        if not summary.exists() or not any(x.startswith("finished") for x in summary.read_text(encoding="utf-8").splitlines()):
            return None
        f = chosen(sft / name, WITHIN[v])
        sc = scores(f)
        if missing := set(dev) - set(sc):
            sys.exit(f"{f}: {len(missing)} dev tickets have no score")
        return f, sc
    solved = lambda sc, tasks: sum(sc[t].get("score") or 0 for t in tasks) / len(tasks)      # noqa: E731
    print("Task success on dev of the chosen checkpoint. The checkpoint was chosen on the same tickets; the numbers for the thesis come from test.")
    means, done = {}, {}
    for n, tag in [*((n, f"_n{n}") for n in SIZES), (None, "")]:
        runs = {(v, s): r for v in VARIANTS for s in SEEDS if (r := load(v, tag, s))}
        both = [s for s in SEEDS if all((v, s) in runs for v in VARIANTS)]
        print(f"\n== {n or 'all'} tickets for training; seeds with both formats: {', '.join(map(str, both)) or 'none yet'}")
        for (v, s), (f, sc) in runs.items():
            print(f"  {NAMES[v]:>16} seed {s}: {solved(sc, dev):.1%} solved, {f.stem.replace('dev_ep', 'epoch ')}, cut off at the token limit {cut_off(f):.1%}")
        if not both:
            continue
        mean = {v: {t: {"score": sum(runs[v, s][1][t].get("score") or 0 for s in both) / len(both)} for t in dev} for v in VARIANTS}
        done[n] = len(both) == len(SEEDS)
        for v in VARIANTS:
            means[v, n] = solved(mean[v], dev)
        for name, tasks in groups(keys, dev):
            m, low, high = interval(paired(tasks, keys), mean["react_twins"], mean["full"], "score")
            each = [solved(runs["full", s][1], tasks) - solved(runs["react_twins", s][1], tasks) for s in both]
            print(f"  {name} ({len(tasks)}): plans and checks {solved(mean['full'], tasks):.1%}, ReAct {solved(mean['react_twins'], tasks):.1%}, lead {100 * m:+.1f} points "
                  f"[{100 * low:+.1f}, {100 * high:+.1f}], per seed {', '.join(f'{100 * x:+.1f}' for x in each)}")
            if name == "all tickets" and n:
                print("  -> " + (verdict(m, low, high, each) if done[n] else f"no verdict before all {len(SEEDS)} seeds are finished"))
    if all(done.get(n) for n in SIZES):
        ts = tokens(sets)
        mean_tokens = {(v, n): sum(ts[v, n, s]["trained_tokens"] for s in SEEDS) / len(SEEDS) for v in VARIANTS for n in SIZES}
        at = at_tokens([(mean_tokens["react_twins", n], means["react_twins", n]) for n in SIZES], x := mean_tokens["full", SIZES[0]])
        print(f"\n== the same number of trained tokens instead of tickets\n  plans and checks with {SIZES[0]} tickets ({x / 1e6:.3f} million): {means['full', SIZES[0]]:.1%}; ReAct with as many tokens: "
              + (f"{at:.1%}, read off the line between its two sizes" if at is not None else "outside its two sizes, not calculated"))


if __name__ == "__main__":
    if sys.argv[1] == "tokens":
        show_tokens(Path(sys.argv[2]))
    else:
        ap = argparse.ArgumentParser()
        for n in ("--pool", "--sft", "--sets"):
            ap.add_argument(n, type=Path, required=True)
        a = ap.parse_args(sys.argv[2:])
        result(a.pool, a.sft, a.sets)

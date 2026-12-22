"""
evaluation/metrics/stats.py
===========================
Estimates with confidence intervals (WP4; Methodology §3.6, Experimental Setup "Statistical comparison").

A metric is a ratio of sums over runs. The uncertainty comes from a cluster bootstrap: tasks are drawn with
replacement, and all runs of a task and both tasks of a twin pair stay together. To compare two conditions the same
draw is used for both, which makes the comparison paired. Interval: the 2.5 and 97.5 percentiles.

No interval is given where every task has the same value (0% or 100%), because resampling cannot show how far the true
value may lie from it. A group with fewer than MIN_CLUSTERS tasks gets none either, because a bootstrap over a handful of tasks suggests a
precision that is not there.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

N_BOOT = 10_000
MIN_CLUSTERS = 10


def collect(rows: list[tuple[str, dict[str, tuple[float, float]]]]) -> dict[str, dict[str, tuple[float, float]]]:
    """(cluster, measures) of many runs -> metric -> cluster -> summed (numerator, denominator)."""
    out: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(lambda: [0.0, 0.0]))
    for cluster, pairs in rows:
        for name, (num, den) in pairs.items():
            cell = out[name][cluster]
            cell[0] += float(num)
            cell[1] += float(den)
    return {n: {c: (v[0], v[1]) for c, v in by.items()} for n, by in out.items()}


def _weights(n: int, n_boot: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=n_boot).astype(float)


def _ratio(cells: dict[str, tuple[float, float]], clusters: list[str], w: np.ndarray) -> tuple[float | None, np.ndarray]:
    num, den = np.array([cells.get(c, (0.0, 0.0)) for c in clusters], dtype=float).T
    total = den.sum()
    d = w @ den
    with np.errstate(divide="ignore", invalid="ignore"):
        draws = np.where(d > 0, (w @ num) / d, np.nan)
    return (float(num.sum() / total) if total else None), draws


def _interval(draws: np.ndarray) -> list[float] | None:
    ok = draws[~np.isnan(draws)]
    # draws without a single case say nothing; if they are frequent, the metric rests on too few tasks
    if len(ok) < 0.95 * len(draws):
        return None
    low, high = (float(x) for x in np.percentile(ok, [2.5, 97.5]))
    # if every task gives the same value (0 of 40), all draws are equal: that is no evidence of a certain result
    return [low, high] if high > low else None


def estimate(rows: list, n_boot: int = N_BOOT, seed: int = 0) -> dict[str, dict]:
    """metric -> {value, ci95, n (sum of the denominators), tasks (clusters that contribute)}."""
    table = collect(rows)
    clusters = sorted({c for c, _ in rows})
    if not clusters:
        return {}
    w = _weights(len(clusters), n_boot, seed)
    out = {}
    for name, cells in table.items():
        value, draws = _ratio(cells, clusters, w)
        tasks = sum(den > 0 for _, den in cells.values())
        out[name] = {"value": value, "n": sum(den for _, den in cells.values()), "tasks": tasks,
                     "ci95": _interval(draws) if value is not None and tasks >= MIN_CLUSTERS else None}
    return out


def difference(base: list, cand: list, n_boot: int = N_BOOT, seed: int = 0) -> dict[str, dict]:
    """metric -> {base, cand, diff, ci95, reliable}; both sides must hold the same clusters."""
    clusters = sorted({c for c, _ in base})
    if clusters != sorted({c for c, _ in cand}):
        raise ValueError("a paired comparison needs the same tasks on both sides")
    if not clusters:
        return {}
    tb, tc, w = collect(base), collect(cand), _weights(len(clusters), n_boot, seed)
    out = {}
    for name in tb:
        vb, db = _ratio(tb[name], clusters, w)
        vc, dc = _ratio(tc[name], clusters, w)
        if vb is None or vc is None:
            out[name] = {"base": vb, "cand": vc, "diff": None, "ci95": None, "reliable": None}
            continue
        few = min(sum(den > 0 for _, den in t[name].values()) for t in (tb, tc)) < MIN_CLUSTERS
        ci = None if few else _interval(dc - db)
        out[name] = {"base": vb, "cand": vc, "diff": vc - vb, "ci95": ci,
                     "reliable": None if ci is None else bool(ci[0] > 0 or ci[1] < 0)}
    return out

"""
evaluation/harness_selection.py
===============================
Which harness aids and which sampling all experiments use: the rules of the selection and its report
(docs/harness-selection.md; Experimental Setup, "Selection of the harness and the test-time computation").

The rules were fixed before the first run. They only read development runs of UNTRAINED models. ops/harness_selection.py
produces the runs and calls these functions; everything here is CPU only and can be repeated from the stored rows.

    python evaluation/harness_selection.py --work WORK      # rules and report again from WORK/rows/*.json

Rules
  sampling   0.6 stays unless another setting solves reliably more (95% interval of the paired difference above 0).
  adopt      a change is adopted if it solves at least MIN_GAIN more and the interval is above 0, and it keeps the limits:
             false alarms on tickets without a deviation rise by at most MAX_ALARMS, the detection of injected deviations
             is not reliably lower, and a run needs at most MAX_TOKENS times the generated tokens.
  combine    all adopted changes together, then backward elimination: while removing a change costs less than KEEP_COST
             (or the set breaks a limit), the change whose removal costs least goes. So the simpler harness wins a tie.
  teacher    the chosen setup must not harm the large model: interval of its difference above TEACHER_MARGIN. A failure
             is reported for a decision by hand, it changes nothing by itself.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.metrics.stats import N_BOOT, difference, estimate  # noqa: E402

MIN_GAIN, MAX_ALARMS, MAX_TOKENS, KEEP_COST, TEACHER_MARGIN = 0.03, 0.05, 2.0, 0.02, -0.05

SAMPLINGS = {   # top_p 0.95 and top_k 20 everywhere (model card of Qwen3)
    "t0.6": {"temperature": 0.6, "presence_penalty": 0.0},
    "t1.0": {"temperature": 1.0, "presence_penalty": 0.0},
    "t1.0p1.5": {"temperature": 1.0, "presence_penalty": 1.5},   # what the runs of December 2026 used
}
DEFAULT_SAMPLING = "t0.6"
NO_THINKING = "no_thinking"   # a switch of the chat template, handled like an aid
CANDIDATES = (NO_THINKING, "drop_thinking", "reminder", "plan_status", "format_fix", "final_check", "examples")
REFERENCES = ("verifier", "vote", "react")   # measured for the discussion, can never be adopted
SHOWN = ("task_success", "format_valid", "detection_injected", "revision_success", "tokens")


# --- one run as compact rows -----------------------------------------------------------------------------------------
def load_run(path: str | Path, keys: dict) -> list[dict]:
    """The runs of one setting: what the rules need, small enough to send back. `m` = measures() of the metrics."""
    from evaluation.metrics.episode import measures
    from evaluation.metrics.report import load_rows
    records = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    if any(r.get("split") != "dev" for r in records):
        raise SystemExit(f"{path}: the selection may only use dev tasks")
    out = []
    for r, row in zip(records, load_rows([str(path)], keys, {}), strict=True):
        m = {k: [float(a), float(b)] for k, (a, b) in measures(row).items()}
        # the calls of the verifier are part of what this setting costs
        m["tokens"][0] += (r.get("verifier_usage") or {}).get("completion_tokens", 0)
        log = r.get("harness_log") or {}
        out.append({"task_id": r["task_id"], "sample": r.get("sample_idx") or 0, "cluster": row["cluster"],
                    "clean": not row["kinds"], "solved": bool(row["solved"]), "finish": r["finish_reason"], "m": m,
                    "fixes": log.get("fixes", 0), "final_check": bool(log.get("final_check")),
                    "votes": log.get("votes") or [], "verdicts": dict(Counter(v["verdict"] for v in log.get("verdicts") or []))})
    return out


def _pairs(rows: list[dict], *names: str) -> list[tuple[str, dict]]:
    return [(r["cluster"], {n: tuple(r["m"][n]) for n in names}) for r in rows]


def first_samples(rows: list[dict], k: int) -> list[dict]:
    return [r for r in rows if r["sample"] < k]


# --- comparison and rules ---------------------------------------------------------------------------------------------
def compare(base: list[dict], cand: list[dict], n_boot: int = N_BOOT) -> dict:
    """CAND - BASE on the same tickets. If one side has fewer runs per ticket, only the same runs of the other count
    (they share their random seeds)."""
    k = min(max(r["sample"] for r in rows) + 1 for rows in (base, cand))
    base, cand = first_samples(base, k), first_samples(cand, k)
    if Counter(r["task_id"] for r in base) != Counter(r["task_id"] for r in cand):
        raise ValueError("a paired comparison needs the same tickets and runs on both sides")
    out = difference(_pairs(base, *SHOWN), _pairs(cand, *SHOWN), n_boot)
    clean = [[r for r in rows if r["clean"]] for rows in (base, cand)]
    out["false_alarms_clean"] = difference(*(_pairs(rows, "runs_with_false_alarm") for rows in clean), n_boot).get(
        "runs_with_false_alarm", {"base": None, "cand": None, "diff": None, "ci95": None, "reliable": None})
    t = out["tokens"]
    out["token_ratio"] = t["cand"] / t["base"] if t["base"] and t["cand"] is not None else None
    out["k"] = k
    return out


def broken_limits(c: dict) -> list[str]:
    """The limits a setting breaks compared with the plain harness."""
    out = []
    alarms, detection = c["false_alarms_clean"], c["detection_injected"]
    if alarms["diff"] is not None and alarms["diff"] > MAX_ALARMS + 1e-9:
        out.append(f"false alarms {alarms['diff'] * 100:+.1f} points")
    if detection["reliable"] and detection["diff"] < 0:
        out.append(f"detection reliably lower ({detection['diff'] * 100:+.1f} points)")
    if c["token_ratio"] is not None and c["token_ratio"] > MAX_TOKENS:
        out.append(f"{c['token_ratio']:.1f} times the tokens")
    return out


def adopt(c: dict) -> tuple[bool, str]:
    s = c["task_success"]
    why = []
    if s["diff"] < MIN_GAIN - 1e-9:
        why.append(f"gain {s['diff'] * 100:+.1f} points, needed {MIN_GAIN * 100:+.0f}")
    if not (s["ci95"] and s["ci95"][0] > 0):
        why.append("reliably worse" if s["ci95"] and s["ci95"][1] < 0 else "the interval contains 0")
    why += broken_limits(c)
    return not why, "; ".join(why) or "gain large enough and reliable, all limits kept"


def choose_sampling(against_default: dict[str, dict]) -> tuple[str, str]:
    """against_default: sampling -> compare(default, sampling)."""
    better = {n: c for n, c in against_default.items() if c["task_success"]["ci95"] and c["task_success"]["ci95"][0] > 0}
    if not better:
        return DEFAULT_SAMPLING, "no other setting solves reliably more"
    best = max(better, key=lambda n: better[n]["task_success"]["cand"])
    return best, f"solves reliably more than {DEFAULT_SAMPLING}"


def combine(adopted: list[str], run: Callable[[tuple[str, ...]], list[dict]], base: list[dict],
            n_boot: int = N_BOOT) -> tuple[tuple[str, ...], list[dict]]:
    """Backward elimination. run(set of changes) -> rows; it is only called for sets the elimination needs.
    Returns the chosen set and every step with the numbers behind it."""
    current = tuple(c for c in CANDIDATES if c in adopted)
    steps = []
    if NO_THINKING in current and "drop_thinking" in current:   # without thinking there is nothing to drop
        current = tuple(c for c in current if c != "drop_thinking")
        steps.append({"set": list(current), "dropped": "drop_thinking", "why": "has no effect without thinking"})

    def solved(rows):
        return sum(r["solved"] for r in rows) / len(rows)
    while len(current) > 1:
        rows = run(current)
        limits = broken_limits(compare(base, rows, n_boot))
        without = {c: tuple(x for x in current if x != c) for c in current}
        cost, breaks = {}, {}
        for c, rest in without.items():
            other = run(rest)
            cost[c], breaks[c] = solved(rows) - solved(other), broken_limits(compare(base, other, n_boot))
        step = {"set": list(current), "solved": solved(rows), "limits_broken": limits, "cost_of_removal": cost}
        # with a broken limit a removal that repairs it comes first
        least = min(current, key=lambda c: (bool(limits and breaks[c]), cost[c], -current.index(c)))
        steps.append(step)
        if not limits and cost[least] >= KEEP_COST - 1e-9:
            step.update(dropped=None, why=f"every removal costs at least {KEEP_COST * 100:.0f} points")
            return current, steps
        step.update(dropped=least, why="a limit is broken" if limits else
                    f"its removal costs {cost[least] * 100:+.1f} points, less than {KEEP_COST * 100:.0f}")
        current = without[least]
    return current, steps


def teacher_check(c: dict) -> tuple[bool, str]:
    ci = c["task_success"]["ci95"]
    low = ci[0] if ci else c["task_success"]["diff"]
    return low > TEACHER_MARGIN, (f"difference {c['task_success']['diff'] * 100:+.1f} points, lower end {low * 100:+.1f}, "
                                  f"limit {TEACHER_MARGIN * 100:+.0f}")


# --- what else the runs tell -------------------------------------------------------------------------------------------
def upper_limits(rows: list[dict]) -> dict[str, float]:
    """Solved in every run of a ticket, on average, in at least one: the last is what the best choice among K complete
    runs could reach at most, so no best-of-N method needs a run of its own."""
    by = defaultdict(list)
    for r in rows:
        by[r["task_id"]].append(r["solved"])
    n = len(by)
    return {"k": max(len(v) for v in by.values()), "all": sum(all(v) for v in by.values()) / n,
            "mean": sum(sum(v) / len(v) for v in by.values()) / n, "any": sum(any(v) for v in by.values()) / n}


def vote_cost(rows: list[dict]) -> dict | None:
    """Votes of all turns: how often the candidates differ, and how many would do if voting stopped at a clear majority."""
    turns = [v["keys"] for r in rows for v in r["votes"]]
    if not turns:
        return None
    need = []
    for keys in turns:
        majority, count = len(keys) // 2 + 1, Counter()
        for i, k in enumerate(keys, 1):
            count[k] += 1
            if count[k] == majority:
                break
        need.append(i)
    return {"turns": len(turns), "candidates": len(turns[0]), "unanimous": sum(len(set(k)) == 1 for k in turns) / len(turns),
            "needed_on_average": sum(need) / len(need)}


# --- report --------------------------------------------------------------------------------------------------------------
def _pct(x, signed=False):
    return "–" if x is None else f"{x * 100:{'+' if signed else ''}.1f}"


def _diff(d):
    ci = d.get("ci95")
    return _pct(d["diff"], True) + (f" [{_pct(ci[0], True)}, {_pct(ci[1], True)}]" if ci else "")


def table(runs: dict[str, list[dict]], lines: list[tuple[str, str, str | None, str]], n_boot: int = N_BOOT) -> str:
    """lines: (label, run, run to compare with or None, verdict)."""
    out = ["| Setting | Solved | Difference (95%) | Format valid | Detected | False alarms, clean tickets | Tokens per run | Verdict |",
           "|---|---|---|---|---|---|---|---|"]
    for label, name, base, verdict in lines:
        rows = runs[name]
        e = estimate(_pairs(rows, *SHOWN), n_boot)
        alarms = estimate(_pairs([r for r in rows if r["clean"]], "runs_with_false_alarm"), n_boot).get("runs_with_false_alarm", {})
        d = _diff(compare(runs[base], rows, n_boot)["task_success"]) if base else "–"
        out.append(f"| {label} | {_pct(e['task_success']['value'])} | {d} | {_pct(e['format_valid']['value'])} | "
                   f"{_pct(e['detection_injected']['value'])} | {_pct(alarms.get('value'))} | {e['tokens']['value'] or 0:.0f} | {verdict} |")
    return "\n".join(out)


def rollout_flags(sampling: str, changes: tuple[str, ...] | list[str]) -> list[str]:
    """The flags of sdg_pipeline/db_bahn/rollout.py for one setting."""
    s = SAMPLINGS[sampling]
    out = ["--temperature", str(s["temperature"]), "--top-p", "0.95", "--top-k", "20", "--presence-penalty", str(s["presence_penalty"])]
    if NO_THINKING in changes:
        out.append("--no-enable-thinking")
    if aids := [c for c in changes if c != NO_THINKING]:
        out += ["--harness", ",".join(aids)]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True, help="work folder of ops/harness_selection.py (needs only rows/ and settings.json)")
    a = ap.parse_args()
    from ops.harness_selection import replay
    replay(Path(a.work))


if __name__ == "__main__":
    main()

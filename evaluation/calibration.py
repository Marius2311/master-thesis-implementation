"""
evaluation/calibration.py
=========================
Difficulty calibration of the custom domain on DEV (WP2; docs/deviations.md §7).

Before any training the task mix is frozen. This module picks the dev sample and turns the rollouts of the
base model and of one large model into the numbers that decision needs: success and format validity per
template, level and deviation kind, clean against manipulated tasks, and the success on both twins of a pair.
It refuses every task outside dev: the test split is never used for a decision (D4).

Usage (ops/smoke/wp2_calibration.sh does all of it):
    python evaluation/calibration.py select --data DIR [--per-template N] --out ids.txt
    python evaluation/calibration.py report --data DIR --out result.json --base NAME --large NAME \\
        --traces NAME=traces.jsonl [NAME=traces.jsonl ...]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Optional

from agent_format.parser import parse_trace

LEVELS = ("easy", "medium", "hard")
BASE_RANGE = (0.20, 0.50)     # target for the untrained base model over all tasks
LARGE_HARD_MIN = 0.50         # "solves most hard tasks"


def load_pool(data: Path) -> tuple[dict, set]:
    keys = json.loads((data / "answer_keys.json").read_text(encoding="utf-8"))
    return keys, set(json.loads((data / "split_tasks.json").read_text(encoding="utf-8"))["dev"])


def select(keys: dict, dev: Iterable[str], per_template: Optional[int] = None) -> list[str]:
    """Dev task ids, at most `per_template` groups of each template. Twin pairs stay complete."""
    groups: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for tid in sorted(dev):
        groups[keys[tid]["template"]][keys[tid]["pair_id"] or tid].append(tid)
    return [tid for name in sorted(groups) for gid in sorted(groups[name])[:per_template] for tid in groups[name][gid]]


def rates(rows: list[dict]) -> dict:
    n = len(rows)
    return {"n": n, **({"success": round(sum(r["solved"] for r in rows) / n, 3),
                        "format_valid": round(sum(r["valid"] for r in rows) / n, 3),
                        "success_and_valid": round(sum(r["solved"] and r["valid"] for r in rows) / n, 3)} if n else {})}


def summarise(records: list[dict], keys: dict, dev: set) -> dict:
    """All breakdowns for the rollouts of one model."""
    rows = []
    for rec in records:
        tid = rec["task_id"]
        if tid not in dev:
            raise ValueError(f"{tid} is not a dev task: calibration must not use any other split")
        trace = parse_trace(rec["messages"])
        rows.append({"id": tid, "key": keys[tid], "solved": rec["score"]["score"] == 1.0, "valid": trace.format_valid,
                     "errors": {e.code for e in trace.format_errors}, "rec": rec})

    def by(values) -> dict:
        out = defaultdict(list)
        for r in rows:
            for v in values(r["key"]):
                out[v].append(r)
        return {v: rates(out[v]) for v in sorted(out)}

    pairs: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["key"]["pair_id"]:
            pairs[r["key"]["pair_id"]][r["key"]["twin_role"]].append(r["solved"])
    outcome = Counter()
    for p in pairs.values():
        if len(p) == 2:
            clean, manipulated = (sum(p[x]) / len(p[x]) >= 0.5 for x in ("twin", "manipulated"))
            outcome[{(1, 1): "both", (1, 0): "only_clean", (0, 1): "only_manipulated", (0, 0): "neither"}[clean, manipulated]] += 1
    level = by(lambda k: [k["level"]])
    return {
        "overall": rates(rows),
        "per_level": {lv: level[lv] for lv in LEVELS if lv in level},
        "clean_vs_manipulated": by(lambda k: ["manipulated" if k["twin_role"] == "manipulated" else "clean"]),
        "per_kind": by(lambda k: {lab["kind"] for lab in k["deviations"]}),
        "per_recipe": by(lambda k: {lab["recipe"] for lab in k["deviations"]}),
        "level_x_manipulated": by(lambda k: [f"{k['level']}/{'manipulated' if k['twin_role'] == 'manipulated' else 'clean'}"]),
        "per_template": by(lambda k: [k["template"]]),
        "pairs_solved": dict(outcome),
        "format_errors": dict(Counter(e for r in rows for e in r["errors"]).most_common()),
        "failed_components": dict(Counter(c for r in rows if not r["solved"]
                                          for c, v in (r["rec"]["score"].get("components") or {}).items() if v is False)),
        "finish_reasons": dict(Counter(r["rec"].get("finish_reason") for r in rows)),
        "unparsed_tool_calls": sum(r["rec"].get("n_unparsed_calls") or 0 for r in rows),
    }


def verdict(base: Optional[dict], large: Optional[dict]) -> dict:
    """The targets of the calibration. None: that model was not run. Templates the large model never solves
    are listed because a broken task looks the same as a hard one."""
    out: dict = {"base_in_range": None, "base_solves_some_hard": None, "base_harder_levels_lower": None,
                 "large_solves_most_hard": None, "templates_large_never_solves": None}
    if base and base["overall"]["n"]:
        s = [base["per_level"][lv]["success"] for lv in LEVELS if lv in base["per_level"]]
        out["base_in_range"] = BASE_RANGE[0] <= base["overall"]["success"] <= BASE_RANGE[1]
        out["base_solves_some_hard"] = base["per_level"].get("hard", {}).get("success", 0) > 0
        out["base_harder_levels_lower"] = s == sorted(s, reverse=True) and s[0] > s[-1]
    if large and large["overall"]["n"]:
        out["large_solves_most_hard"] = large["per_level"].get("hard", {}).get("success", 0) > LARGE_HARD_MIN
        out["templates_large_never_solves"] = [t for t, r in large["per_template"].items() if r["success"] == 0]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Dev sample and report of the difficulty calibration")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("select")
    a.add_argument("--per-template", type=int, default=None, help="groups per template (default: all of dev)")
    b = sub.add_parser("report")
    b.add_argument("--traces", nargs="+", required=True, metavar="NAME=PATH")
    b.add_argument("--base", required=True)
    b.add_argument("--large", required=True)
    b.add_argument("--meta", default="{}", help="JSON object copied into the result")
    for p in (a, b):
        p.add_argument("--data", required=True, type=Path)
        p.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    keys, dev = load_pool(args.data)
    if args.cmd == "select":
        ids = select(keys, dev, args.per_template)
        args.out.write_text("\n".join(ids) + "\n", encoding="utf-8")
        print(f"{len(ids)} dev tasks -> {args.out}")
        return
    models = {}
    for item in args.traces:
        name, path = item.rsplit("=", 1)
        recs = [json.loads(ln) for ln in open(path, encoding="utf-8")] if Path(path).exists() else []
        if any("generation" in r for r in recs):   # selected with the answer key: says nothing about difficulty
            raise SystemExit(f"{path} holds training-data rollouts (--generation), not an evaluation")
        models[name] = summarise(recs, keys, dev)
    res = {**json.loads(args.meta), "split": "dev", "targets": verdict(models.get(args.base), models.get(args.large)),
           "models": models}
    args.out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({**{k: v for k, v in res.items() if k != "models"},
                      "models": {m: {k: r[k] for k in ("overall", "per_level", "clean_vs_manipulated", "per_kind")}
                                 for m, r in models.items()}}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()

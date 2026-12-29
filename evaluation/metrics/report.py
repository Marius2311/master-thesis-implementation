"""
evaluation/metrics/report.py
============================
The evaluation report: all metrics of Methodology Table "Measures" for one or more runs, and paired comparisons
(WP4; specification: docs/metrics.md).

    python evaluation/metrics/report.py --data POOL --runs base=a.jsonl sft=b.jsonl [--judge decisions.jsonl] \\
        [--compare base:sft] --out report.json

  --runs     NAME=rollouts.jsonl; several files of one condition (training seeds) are joined with commas. They are
             pooled, and the value of each file is listed as well.
  --judge    answers of the LM judge (judge.py). Without them the undecided cases are shown as such, not guessed.
  --compare  BASE:CAND, difference CAND - BASE on the same tasks with the same number of runs per task

Writes report.json and report.md. CPU only, no tau2 needed: outcome and tokens come from the records, everything about
plans and checks is computed again from the messages.

Two guards: test tasks need --final-eval (hard rule 1), and rollouts of the training-data mode (retries that use the
answer key) need --training-data, which labels the report, because they do not measure the model.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.metrics.episode import CAUSES, analyse, analyse_plan, measures  # noqa: E402
from evaluation.metrics.stats import N_BOOT, difference, estimate  # noqa: E402

# metric -> (level, label, format); the order of the report
METRICS = {
    "task_success": ("Outcome", "Task success", "share"),
    "reliability": ("Outcome", "Reliability (all runs of a task solved)", "share"),
    "tool_calls": ("Outcome", "Tool calls per run", "number"),
    "tokens": ("Outcome", "Generated tokens per run", "number"),
    "format_valid": ("Format", "Format-valid runs", "share"),
    "plan_quality": ("Planning", "Plan quality", "share"),
    "adherence": ("Planning", "Plan adherence", "share"),
    "revision_quality": ("Planning", "Revision quality", "share"),
    "revision_missing": ("Planning", "– no revision although necessary", "share"),
    "revision_other_form": ("Planning", "– revision written in a wrong form", "share"),
    "checked_steps": ("Self-reflection", "Checked steps", "share"),
    "detection": ("Self-reflection", "Detection rate", "share"),
    "detection_injected": ("Self-reflection", "– injected deviations", "share"),
    "detection_self_caused": ("Self-reflection", "– self-caused deviations", "share"),
    "detection_delay": ("Self-reflection", "Detection delay (calls)", "number"),
    "reported_late": ("Self-reflection", "Reported too late", "share"),
    "not_reached": ("Self-reflection", "Injected deviations never reached", "share"),
    "false_alarm_rate": ("Self-reflection", "False alarm rate (steps)", "share"),
    "runs_with_false_alarm": ("Self-reflection", "Runs with a false alarm", "share"),
    "stopped_after_report": ("Self-reflection", "Run ended right after a report with steps still open", "share"),
    "revision_success": ("Self-reflection", "Revision success", "share"),
    "over_correction": ("Self-reflection", "Over-correction", "share"),
    "kind_accuracy": ("Diagnostic", "Kind named correctly", "share"),
}
OPEN = {"plan_quality": "plan_quality_open", "adherence": "adherence_open", "revision_quality": "revision_quality_open"}
DECIDED = ("rules_confirmed", "rules_refuted", "judge_confirmed", "judge_refuted", "undecided")
PER_KIND = ("task_success", "detection_injected", "detection_delay", "not_reached", "kind_accuracy")
PER_GROUP = ("task_success", "plan_quality", "adherence", "detection", "false_alarm_rate", "revision_success")


def load_rows(paths: list[str], keys: dict, decisions: dict[str, str], final_eval: bool = False,
              training_data: bool = False, decided: list | None = None) -> list[dict]:
    """All runs of one condition, `file` = index of the file (a training seed)."""
    twins = {k["pair_id"]: k for k in keys.values() if k.get("twin_role") == "twin"}
    rows, seen = [], set()
    for f, path in enumerate(paths):
        with open(path, encoding="utf-8") as lines:
            records = [json.loads(line) for line in lines if line.strip()]
        for r in records:
            if r["task_id"] not in keys:
                raise SystemExit(f"{path}: {r['task_id']} is not in the answer keys; use the pool the run was made with")
            if str(r.get("split")).startswith("test") and not final_eval:
                raise SystemExit(f"{path} holds test tasks: they are used once, in the final evaluation (--final-eval)")
            if "generation" in r and not training_data:
                raise SystemExit(f"{path} holds training-data rollouts (retries with the answer key), which do not "
                                 "measure the model; --training-data reports them with a warning")
            if r.get("plan_test"):
                raise SystemExit(f"{path} is a planning test: give it to --plan-test")
            if (at := (f, r["task_id"], r.get("sample_idx") or 0)) in seen:
                raise SystemExit(f"{path}: task {at[1]}, sample {at[2]} occurs twice")
            seen.add(at)
            key = keys[r["task_id"]]
            twin = twins.get(key.get("pair_id")) if key.get("twin_role") == "manipulated" else None
            rows.append({**analyse(r, key, twin, decisions, decided), "file": f})
    return rows


def load_plan_test(paths: list[str], keys: dict, decisions: dict[str, str], final_eval: bool = False,
                   decided: list | None = None) -> list[dict]:
    """The isolated planning test: one answer per ticket, only the plan is assessed."""
    twins = {k["pair_id"]: k for k in keys.values() if k.get("twin_role") == "twin"}
    rows = []
    for r in (json.loads(line) for path in paths for line in open(path, encoding="utf-8") if line.strip()):
        if not r.get("plan_test"):
            raise SystemExit("--plan-test needs the output of evaluation/metrics/plan_test.py")
        if str(r.get("split")).startswith("test") and not final_eval:
            raise SystemExit("the planning test holds test tasks: only with --final-eval")
        key = keys[r["task_id"]]
        twin = twins.get(key.get("pair_id")) if key.get("twin_role") == "manipulated" else None
        rows.append(analyse_plan(r, key, twin, decisions, decided))
    return rows


def plan_measures(row: dict) -> dict[str, tuple[float, float]]:
    return {"plan_quality": (row["plan"][0] == "yes", 1), "plan_quality_open": (row["plan"][0] == "unclear", 1),
            "format_valid": (row["plan_readable"], 1), "tokens": (row["tokens"] or 0, row["tokens"] is not None)}


def runs_per_task(rows: list[dict]) -> int | None:
    """K, or None if the tasks have different numbers of runs."""
    n = set(Counter((r["file"], r["task_id"]) for r in rows).values())
    return n.pop() if len(n) == 1 else None


def reliability(rows: list[dict]) -> list[tuple[str, dict]]:
    """Per task: solved in all of its K runs? Empty for a single run per task, where it equals the task success."""
    k = runs_per_task(rows)
    if not k or k < 2:
        return []
    tasks = defaultdict(list)
    for r in rows:
        tasks[r["file"], r["task_id"], r["cluster"]].append(r["solved"])
    return [(cluster, {"reliability": (all(v), 1)}) for (_, _, cluster), v in sorted(tasks.items())]


def pairs_of(rows: list[dict], **restrict) -> list[tuple[str, dict]]:
    return [(r["cluster"], measures(r, **restrict)) for r in rows] + reliability(rows)


def matched(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Runs of the matched tickets (docs/deviations.md §6.2) without a deviation: (any suitable person is right, exactly
    one is). Only tickets with both versions among the rows, so the two sides differ in nothing but the rule."""
    rs = [r for r in rows if r["selection"] and not r["kinds"]]
    open_ = {r["cluster"] for r in rs if r["selection"] == "any"}
    both = open_ & {r["cluster"] for r in rs if r["selection"] != "any"}
    return tuple([r for r in rs if r["cluster"] in both and (r["selection"] == "any") == flag] for flag in (True, False))


def groups(rows: list[dict]) -> dict[str, dict[str, tuple[list[dict], dict]]]:
    """Breakdown -> group -> (rows, restriction of the deviation metrics)."""
    kinds = sorted({k for r in rows for k in r["kinds"]})
    any_, one = matched(rows)
    out = {
        "domain": {d: ([r for r in rows if r["domain"] == d], {}) for d in sorted({r["domain"] for r in rows})},
        "tasks": {"without deviation": ([r for r in rows if not r["kinds"]], {}),
                  "with deviation": ([r for r in rows if r["kinds"]], {})},
        "family": {f: ([r for r in rows if r["family"] == f], {}) for f in sorted({r["family"] for r in rows})},
        "kind": {k: ([r for r in rows if k in r["kinds"]], {"kind": k}) for k in kinds},
        "recipes": {name: ([r for r in rows if r["kinds"] and r["held_out"] == flag], {"held_out": flag})
                    for name, flag in (("trained", False), ("held out", True))},
        "matched": {"any suitable person": (any_, {}), "exactly one person": (one, {}),
                    **{f"exactly one: {s} id": ([r for r in one if r["selection"] == s], {}) for s in ("lowest", "highest")}},
    }
    return {b: {g: v for g, v in by.items() if v[0]} for b, by in out.items()}


def decided_by(rows: list[dict]) -> dict:
    """Per planning measure: how many cases the rules confirm or refute, the judge answers, or nobody has decided."""
    out = {}
    for name, verdicts in (("plan quality", [r["plan"] for r in rows]),
                           ("plan adherence", [v for r in rows for v in r["adherence"]]),
                           ("revision quality", [d["quality"] for r in rows for d in r["deviations"] if d["quality"]])):
        c = Counter("undecided" if v == "unclear" else
                    f"{'judge' if why == 'judge' else 'rules'}_{'confirmed' if v == 'yes' else 'refuted'}" for v, why in verdicts)
        out[name] = {k: c[k] for k in DECIDED}
    return out


def failure_causes(rows: list[dict]) -> dict:
    """Failed runs by the first point at which the behaviour broke down, and by every breakdown they contain."""
    failed = [r for r in rows if not r["solved"]]
    first = Counter(r["causes"][0][1] for r in failed)
    every = Counter(c for r in failed for c in {c for _, c in r["causes"]})
    return {"failed": len(failed), "first": {c: first[c] for c in CAUSES if first[c]},
            "any": {c: every[c] for c in CAUSES if every[c]},
            # an undecided plan or revision could have come first, so these attributions may still move
            "undecided": sum(r["plan"][0] == "unclear" or any(d["quality"] and d["quality"][0] == "unclear"
                                                              for d in r["deviations"]) for r in failed)}


def summarise(rows: list[dict], n_boot: int = N_BOOT) -> dict:
    items = {i.id: i for r in rows for i in r["items"]}
    out = {
        "runs": len(rows), "tasks": len({r["task_id"] for r in rows}), "runs_per_task": runs_per_task(rows),
        "splits": sorted({str(r["split"]) for r in rows}),
        "verifier_errors": sum(r["error"].startswith(("verifier_exception", "gold_replay_failed")) for r in rows),
        "judge_items": dict(Counter(i.type for i in items.values())),
        "self_caused_rejected_by_judge": sum(r["self_caused_rejected"] for r in rows),
        "metrics": estimate(pairs_of(rows), n_boot),
        "by": {b: {g: {"runs": len(rs), "metrics": estimate(pairs_of(rs, **how), n_boot)} for g, (rs, how) in by.items()}
               for b, by in groups(rows).items()},
        "one_vs_any": difference(*(pairs_of(rs) for rs in matched(rows)), n_boot),
        "templates": {t: {"runs": len(rs), "solved": sum(r["solved"] for r in rs)} for t in sorted({r["template"] for r in rows})
                      if (rs := [r for r in rows if r["template"] == t])},
        "failures": failure_causes(rows),
        "decided_by": decided_by(rows),
    }
    files = sorted({r["file"] for r in rows})
    if len(files) > 1:
        out["per_file"] = [{n: m["value"] for n, m in estimate(pairs_of([r for r in rows if r["file"] == f]), 2).items()}
                           for f in files]
    return out


def compare(base: list[dict], cand: list[dict], n_boot: int = N_BOOT) -> dict:
    """Paired differences over all tasks and per kind of deviation."""
    if {r["task_id"] for r in base} != {r["task_id"] for r in cand}:
        raise SystemExit("the two runs hold different tasks: only the same tasks can be compared in pairs")
    kb, kc = runs_per_task(base), runs_per_task(cand)
    if kb is None or kb != kc:
        raise SystemExit(f"the two runs need the same number of runs per task, got {kb} and {kc}")
    gb, gc = groups(base), groups(cand)
    return {"metrics": difference(pairs_of(base), pairs_of(cand), n_boot),
            "by": {b: {g: difference(pairs_of(gb[b][g][0], **gb[b][g][1]), pairs_of(gc[b][g][0], **gc[b][g][1]), n_boot)
                       for g in gb[b]} for b in ("kind", "recipes", "family")}}


# --- the readable report ----------------------------------------------------------------------------------------
def _num(x: float | None, how: str, sign: bool = False) -> str:
    if x is None:
        return "–"
    s = "+" if sign else ""
    return f"{100 * x:{s}.1f}" if how == "share" else f"{x:{s},.0f}" if abs(x) >= 100 else f"{x:{s}.2f}"


def _cell(m: dict | None, how: str, open_: dict | None = None) -> str:
    if not m or m["value"] is None:
        return "–"
    ci = f" [{_num(m['ci95'][0], how)}, {_num(m['ci95'][1], how)}]" if m["ci95"] else ""
    left = f" (+{_num(open_['value'], how)} undecided)" if open_ and open_["value"] else ""
    return f"{_num(m['value'], how)}{ci}{left}, n={m['n']:g}"


def _diff(d: dict, m: str) -> list[str]:
    """Difference, interval and reliability of a paired comparison as table cells."""
    how = METRICS[m][2]
    return [_num(d["diff"], how, True), f"[{_num(d['ci95'][0], how, True)}, {_num(d['ci95'][1], how, True)}]" if d["ci95"] else "–",
            {True: "yes", False: "no", None: "–"}[d["reliable"]]]


def _table(head: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(r) + " |" for r in rows), ""]


def to_markdown(res: dict) -> str:
    names = list(res["runs"])
    test = [[n, str(p["plans"]), _cell(p["metrics"]["plan_quality"], "share", p["metrics"]["plan_quality_open"]),
             _cell(p["metrics"]["format_valid"], "share"), _cell(p["metrics"]["tokens"], "number")]
            for n, p in res["plan_test"].items()]
    out = ["# Evaluation report", "", *(f"**{w}**\n" for w in res["warnings"]),
           "Shares in percent, 95% confidence intervals from a bootstrap over tasks in brackets, n = number of cases "
           "(runs, steps or deviations). “undecided” = cases that the rules can neither confirm nor refute and no judge has answered.", ""]
    if test:
        out += ["## Isolated planning test", "", "The models only write a plan; nothing is executed.", "",
                *_table(["Model", "Plans", "Plan quality", "Readable plans", "Generated tokens"], test)]
    if not names:
        return "\n".join(out)
    rows = [["Runs / tasks / runs per task"] + [f"{r['runs']} / {r['tasks']} / {r['runs_per_task'] or 'uneven'}"
                                               for r in res["runs"].values()]]
    level = None
    for m, (lv, label, how) in METRICS.items():
        if lv != level:
            rows.append([f"**{lv}**"] + [""] * len(names))
            level = lv
        rows.append([label] + [_cell(r["metrics"].get(m), how, r["metrics"].get(OPEN.get(m, ""))) for r in res["runs"].values()])
    out += ["## All tasks", "", *_table(["Metric", *names], rows)]
    rows = [[name, n, *(str(r["decided_by"][name][k]) for k in DECIDED)]
            for name in ("plan quality", "plan adherence", "revision quality") for n, r in res["runs"].items()]
    out += ["## Who decided the planning measures", "", "Number of plans, calls and answered deviations.", "",
            *_table(["Measure", "Run", *(k.replace("_", ": ") for k in DECIDED)], rows)]
    for title, by, metrics in (("Per kind of injected deviation", "kind", PER_KIND), ("Trained and held-out recipes", "recipes", PER_KIND),
                               ("With and without an injected deviation", "tasks", PER_GROUP),
                               ("Per task family", "family", PER_GROUP), ("Per domain", "domain", PER_GROUP)):
        gs = sorted({g for r in res["runs"].values() for g in r["by"][by]})
        if len(gs) < 2:
            continue
        rows = [[g, n, *(_cell(r["by"][by][g]["metrics"].get(m), METRICS[m][2]) for m in metrics)]
                for g in gs for n, r in res["runs"].items() if g in r["by"][by]]
        out += [f"## {title}", "", *_table(["Group", "Run", *(METRICS[m][1].lstrip("– ") for m in metrics)], rows)]
    rows = [[METRICS[m][1].lstrip("– "), n, _num(d["base"], METRICS[m][2]), _num(d["cand"], METRICS[m][2]), *_diff(d, m)]
            for m in PER_GROUP for n, r in res["runs"].items() if (d := r["one_vs_any"].get(m))]
    if rows:
        out += ["## Matched tickets: any suitable person or exactly one", "",
                "The same tickets without a deviation, once with several right answers and once with a rule that leaves one. "
                "Compared in pairs; reliable = the interval does not include zero.", "",
                *_table(["Metric", "Run", "Any suitable", "Exactly one", "Difference", "95% interval", "Reliable"], rows)]
        gs = [f"exactly one: {s} id" for s in ("lowest", "highest")]
        out += ["By rule (search results start with the lowest id, so whoever takes the first hit fails only for the highest):", "",
                *_table(["Rule", *names], [[g, *(_cell(r["by"]["matched"].get(g, {"metrics": {}})["metrics"].get("task_success"), "share")
                                                 for r in res["runs"].values())] for g in gs])]
    rows = [[c.replace("_", " "), *(f"{r['failures']['first'].get(c, 0)} / {r['failures']['any'].get(c, 0)}"
                                    for r in res["runs"].values())]
            for c in CAUSES if any(c in r["failures"]["any"] for r in res["runs"].values())]
    rows += [["failed runs", *(str(r["failures"]["failed"]) for r in res["runs"].values())],
             ["of these with an undecided plan or revision", *(str(r["failures"]["undecided"]) for r in res["runs"].values())]]
    out += ["## Why runs fail", "", "First point at which the behaviour broke down / runs that contain this breakdown at all.", "",
            *_table(["Cause", *names], rows)]
    for name, c in res["comparisons"].items():
        rows = [[METRICS[m][1], _num(d["base"], METRICS[m][2]), _num(d["cand"], METRICS[m][2]), *_diff(d, m)]
                for m in METRICS if (d := c["metrics"].get(m))]
        out += [f"## Comparison {name}", "", "Paired on the same tasks; reliable = the interval does not include zero.", "",
                *_table(["Metric", "Base", "Candidate", "Difference", "95% interval", "Reliable"], rows)]
    return "\n".join(out)


def write_items(path: Path, items: list) -> None:
    """One line per different question, with the run it comes from (for the sampling, never shown)."""
    unique = {i.id: {**i.to_dict(), "run": n} for n, i in items}
    path.write_text("".join(json.dumps(unique[k], ensure_ascii=False) + "\n" for k in sorted(unique)), encoding="utf-8")


def load_decisions(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    with open(path, encoding="utf-8") as f:
        return {d["id"]: d["verdict"] for d in map(json.loads, f) if d.get("verdict") in ("yes", "no")}


def parse_runs(specs: list[str]) -> dict[str, list[str]]:
    out = {}
    for spec in specs:
        name, _, paths = spec.partition("=")
        if not paths or name in out:
            raise SystemExit(f"--runs needs distinct NAME=file[,file], got {spec!r}")
        out[name] = paths.split(",")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="All metrics of the thesis for one or more runs")
    ap.add_argument("--data", required=True, type=Path, help="the pool the runs were made with (answer_keys.json)")
    ap.add_argument("--runs", nargs="*", default=[], metavar="NAME=FILE[,FILE]")
    ap.add_argument("--judge", type=Path, default=None, help="answers of evaluation/metrics/judge.py")
    ap.add_argument("--items-out", type=Path, default=None, help="write the undecided cases of all runs as questions for the judge")
    ap.add_argument("--decided-out", type=Path, default=None, help="write the cases the rules decided, for the validation (labels.py)")
    ap.add_argument("--plan-test", nargs="*", default=[], metavar="NAME=FILE", help="output of evaluation/metrics/plan_test.py")
    ap.add_argument("--compare", nargs="*", default=[], metavar="BASE:CAND")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--final-eval", action="store_true", help="allow test tasks (only the final evaluation)")
    ap.add_argument("--training-data", action="store_true", help="allow rollouts with retries (no evaluation result)")
    ap.add_argument("--boot", type=int, default=N_BOOT)
    args = ap.parse_args()
    keys = json.loads((args.data / "answer_keys.json").read_text(encoding="utf-8"))
    decisions = load_decisions(args.judge)
    runs, tests = parse_runs(args.runs), parse_runs(args.plan_test)
    decided = {n: [] if args.decided_out else None for n in (*runs, *tests)}
    rows = {n: load_rows(p, keys, decisions, args.final_eval, args.training_data, decided[n]) for n, p in runs.items()}
    warnings = []
    if args.training_data:
        warnings.append("Contains runs of the training-data mode: retries were chosen with the answer key, so these "
                        "numbers describe the data and not the model.")
    if not args.judge:
        warnings.append("Without LM judge: plan, revision and adherence are lower bounds, and self-caused deviations are not confirmed.")
    plans = {n: load_plan_test(p, keys, decisions, args.final_eval, decided[n]) for n, p in tests.items()}
    if not rows and not plans:
        raise SystemExit("nothing to report: give --runs or --plan-test")
    if args.items_out:
        write_items(args.items_out, [(n, i) for part in (rows, plans) for n, rs in part.items() for r in rs for i in r["items"]])
    if args.decided_out:
        write_items(args.decided_out, [(n, i) for n, found in decided.items() for i in found])
    res = {"warnings": warnings, "runs": {n: summarise(r, args.boot) for n, r in rows.items()}, "comparisons": {},
           "plan_test": {n: {"plans": len(rs), "judge_items": len({i.id for r in rs for i in r["items"]}),
                             "why": dict(Counter(f"{r['plan'][0]}: {r['plan'][1].split(':')[0]}" for r in rs).most_common()),
                             "metrics": estimate([(r["cluster"], plan_measures(r)) for r in rs], args.boot)}
                         for n, rs in plans.items()}}
    for pair in args.compare:
        base, _, cand = pair.partition(":")
        if base not in rows or cand not in rows:
            raise SystemExit(f"--compare {pair}: unknown run")
        res["comparisons"][f"{cand} against {base}"] = compare(rows[base], rows[cand], args.boot)
    args.out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    md = to_markdown(res)
    args.out.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()

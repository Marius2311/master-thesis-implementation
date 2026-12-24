"""
ops/plan_check.py
=================
Is prompt_B the better system prompt? (docs/harness-selection.md, §5a). Started by ops/smoke/plan_check.sh.

The prompt round chose prompt_C by its rules, but they had no limit for plans: with prompt_C the untrained 4B acts without a plan
in 99% of its runs (old prompt 73%), and the 27B follows the format less often. prompt_B keeps the old working instructions and
only adds the section on the domain. The rules below were fixed on 24.12.2026, before the plans of prompt_B were counted.

    python ops/plan_check.py --round ROUND --work WORK --data POOL --student M --teacher M --vllm .../bin/vllm

  1. stored runs (CPU)  how often is there no plan, where did it go, are runs with a plan solved less often? Goes on only if
                        prompt_B leaves out the plan at most MORE_MISSING more often than the old prompt.
  2. large model        prompt_B, 2 runs per ticket, against its plain runs: the interval of solved tickets stays above -5 points, and
                        neither the format validity is reliably lower nor missing plans reliably more frequent.
  3. small model        prompt_B, 8 runs per ticket with the seeds of the cells of the prompt round, against the old prompt: the
                        unchanged adoption rule, and missing plans not reliably more frequent.
If 1 to 3 hold, prompt_B is the prompt (chosen.json). If one fails, nothing is chosen and it is decided by hand.
Reported as well: prompt_B against prompt_C and against react with the same section on the domain (the cost of plan and checks).

Only reads ROUND. Continues when started again. WORK/progress.txt, WORK/report.md, WORK/chosen.json
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from agent_format.spec import strip_think  # noqa: E402
from evaluation import harness_selection as S  # noqa: E402
from ops.harness_selection import K_TEACHER, SEED, Stop, arguments, start, version, write_atomic  # noqa: E402
from ops.prompt_round import CELL_SEED, K_CELL, PromptLab  # noqa: E402
from ops.round_numbers import format_findings  # noqa: E402

PROMPT, MORE_MISSING = "prompt_B", 0.05
OLD, LARGE_OLD = "4B_t0.6_plain", "27B_t0.6_plain"


def plan_facts(line: str) -> dict:
    """What a stored run says about its plan. `opening`: the first message, for reading."""
    r = json.loads(line)
    codes, *_, ended, unreadable = format_findings(line)
    turns = [m.get("content") or "" for m in r["messages"] if m["role"] == "assistant"]
    seen = [strip_think(t) for t in turns]
    first = seen[0] if seen else ""
    return {"task_id": r["task_id"], "sample": r.get("sample_idx") or 0, "codes": codes, "ended": ended, "unreadable": unreadable,
            "missing": "missing_plan" in codes, "in_reasoning": any("<plan" in t for t in turns) and not any("<plan" in t for t in seen),
            "untagged": "<plan" not in first and "expect:" in first,
            "opening": " ".join(first.split())[:300] or f"(empty) end of the reasoning: {' '.join(turns[0].split())[-300:] if turns else ''}"}


def with_plans(rows: list[dict], facts: list[dict]) -> list[dict]:
    """The rows with the measure `missing_plan`."""
    by = {(f["task_id"], f["sample"]): f for f in facts}
    if len(by) != len(rows):
        raise ValueError(f"{len(rows)} rows, but {len(by)} runs")
    return [{**r, "m": {**r["m"], "missing_plan": [by[r["task_id"], r["sample"]]["missing"], 1]}} for r in rows]


def missing(rows: list[dict]) -> float:
    return sum(r["m"]["missing_plan"][0] for r in rows) / len(rows)


def more_missing(old: list[dict], new: list[dict], n_boot: int) -> dict:
    """Difference of the missing plans on the same tickets and runs."""
    k = min(max(r["sample"] for r in rows) + 1 for rows in (old, new))
    return S.difference(*(S._pairs(S.first_samples(rows, k), "missing_plan") for rows in (old, new)), n_boot)["missing_plan"]


def plan_or_not(rows: list[dict]) -> dict:
    """Solved with and without a plan. `within`: mean difference (with - without) inside the tickets that have both kinds of runs,
    because plans may be more frequent on tickets that are easier anyway."""
    groups: dict[str, dict[bool, list[bool]]] = defaultdict(lambda: {True: [], False: []})
    for r in rows:
        groups[r["task_id"]][not r["m"]["missing_plan"][0]].append(r["solved"])

    def mean(x):
        return sum(x) / len(x) if x else None
    diffs = [mean(g[True]) - mean(g[False]) for g in groups.values() if g[True] and g[False]]
    return {"with": mean([s for g in groups.values() for s in g[True]]), "without": mean([s for g in groups.values() for s in g[False]]),
            "within": mean(diffs), "tickets": len(diffs)}


def large_rule(old: list[dict], new: list[dict], n_boot: int) -> tuple[bool, str, dict]:
    c = S.compare(old, new, n_boot)
    c["missing_plan"] = more_missing(old, new, n_boot)
    ok, why = S.teacher_check(c)
    reasons = [] if ok else [why]
    if c["format_valid"]["reliable"] and c["format_valid"]["diff"] < 0:
        reasons.append(f"format validity reliably lower ({100 * c['format_valid']['diff']:+.1f} points)")
    if c["missing_plan"]["reliable"] and c["missing_plan"]["diff"] > 0:
        reasons.append(f"plans missing reliably more often ({100 * c['missing_plan']['diff']:+.1f} points)")
    return not reasons, "; ".join(reasons) or "no harm, format and plans kept", c


def small_rule(old: list[dict], new: list[dict], n_boot: int) -> tuple[bool, str, dict]:
    c = S.compare(old, new, n_boot)
    c["missing_plan"] = more_missing(old, new, n_boot)
    ok, why = S.adopt(c)
    reasons = [] if ok else [why]
    if c["missing_plan"]["reliable"] and c["missing_plan"]["diff"] > 0:
        reasons.append(f"plans missing reliably more often ({100 * c['missing_plan']['diff']:+.1f} points)")
    return not reasons, "; ".join(reasons) or why, c


class Runs:
    """Rows and plan facts of stored runs, by a short label."""
    def __init__(self, pool):
        self.pool, self.rows, self.facts = pool, {}, {}

    def add(self, label: str, rows: list[dict], runs: Path) -> None:
        with open(runs, encoding="utf-8") as f:
            self.facts[label] = list(self.pool.imap(plan_facts, (x for x in f if x.strip()), chunksize=16))
        self.rows[label] = with_plans(rows, self.facts[label])


def pct(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.1f}"


def report(runs: Runs, goal: dict[str, bool], verdicts: list[tuple[str, bool, str, dict | None]], outcome: str, n_boot: int, stamp: str) -> str:
    md = ["# Plans with the new prompts", "", f"Version: {stamp}", "", f"**{outcome}**", ""]
    for title, ok, why, c in verdicts:
        md.append(f"- {title}: {'passed' if ok else 'FAILED'} ({why})")
        if c:
            md += [f"  - {m}: {S._diff(c[m])}" for m in ("task_success", "format_valid", "missing_plan", "detection_injected", "false_alarms_clean")]
            md.append(f"  - tokens per run: x{c['token_ratio']:.2f}")
    md += ["", "| Setting, percent | Runs | Solved | Detailed | Goal only | Format valid | No plan | Plan only in the reasoning | Steps without tag | "
           "Solved with plan | Solved without | Within tickets |", "|" + "---|" * 12]
    for n, rows in runs.rows.items():
        f, p = runs.facts[n], plan_or_not(rows)
        part = [pct(sum(r["solved"] for r in x) / len(x)) if x else "-" for x in
                (rows, [r for r in rows if not goal[r["task_id"]]], [r for r in rows if goal[r["task_id"]]])]
        within = f"{100 * p['within']:+.1f} ({p['tickets']} tickets)" if p["within"] is not None else "-"
        md.append(f"| {n} | {len(rows)} | {' | '.join(part)} | {pct(sum(r['m']['format_valid'][0] for r in rows) / len(rows))} | {pct(missing(rows))} | "
                  f"{pct(sum(x['in_reasoning'] for x in f) / len(f))} | {pct(sum(x['untagged'] for x in f) / len(f))} | {pct(p['with'])} | "
                  f"{pct(p['without'])} | {within} |")
    md += ["", "Within tickets: runs with a plan minus runs without, inside the tickets that have both.", ""]
    small = {n: r for n, r in runs.rows.items() if n.startswith("4B")}
    for title, x, y in (("prompt_B minus prompt_C", "4B prompt_C", f"4B {PROMPT}"), ("prompt_B minus react with the same domain section", "4B react", f"4B {PROMPT}")):
        if x in small and y in small:
            c = S.compare(small[x], small[y], n_boot)
            md.append(f"- {title}: solved {S._diff(c['task_success'])}, detected {S._diff(c['detection_injected'])}, format valid {S._diff(c['format_valid'])}")
    md += ["", "## Errors and ends"]
    for n, f in runs.facts.items():
        codes = Counter(c for x in f for c in x["codes"]).most_common(6)
        md.append(f"- {n}: " + ", ".join(f"{c} {100 * k / len(f):.0f}%" for c, k in codes) + f"; unreadable calls in {sum(x['unreadable'] for x in f)} runs; ended "
                  + ", ".join(f"{e} {k}" for e, k in Counter(x["ended"] for x in f).most_common(5)))
    md += ["", "## First messages without a plan"]
    for n, f in runs.facts.items():
        without = sorted((x for x in f if x["missing"]), key=lambda x: (x["task_id"], x["sample"]))
        md += [f"- {n}, {x['task_id']}: {x['opening'].encode('ascii', 'replace').decode()}" for x in without[::max(1, len(without) // 3)][:3]]
    return "\n".join(md) + "\n"


def main() -> int:
    ap = arguments(__doc__)
    ap.add_argument("--round", required=True, help="work folder of the prompt round; it is only read")
    ap.add_argument("--main", required=True, help="work folder of the main run; it is only read")
    ap.add_argument("--k", type=int, default=K_CELL)
    a = ap.parse_args()
    source, main_run, work = Path(a.round).resolve(), Path(a.main).resolve(), Path(a.work).resolve()
    if work in (source, main_run):
        ap.error("--work must be another folder")
    stamp = f"{version(Path(a.data), a)} runs {a.k}"
    if f" pool {stamp.split(' pool ')[1].split()[0]} " not in (source / "version.txt").read_text():
        print("the task pool is not the one of the prompt round")
        return 1
    work.mkdir(parents=True, exist_ok=True)
    lab = start(a, work, stamp, PromptLab)
    if lab is None:
        return 1
    goal, verdicts = {t: k["goal_only"] for t, k in lab.keys.items()}, []

    def finish(outcome: str, code: int) -> int:
        text = report(runs, goal, verdicts, outcome, a.n_boot, stamp)
        write_atomic(work / "report.md", text)
        print(text, flush=True)
        lab.stage = "finished"
        lab.progress(f"result: {work / 'report.md'}")
        lab.say(f"ALL DONE - copy {work / 'report.md'}")
        return code

    def stored(label: str, folder: Path, name: str, rows: Path | None = None) -> None:
        path = rows or folder / "rows" / f"{name}.json"
        runs.add(label, json.loads(path.read_text(encoding="utf-8")), folder / "runs" / f"{name}.jsonl")
    try:
        with Pool(4) as pool:
            runs = Runs(pool)
            lab.stage = "step 1: plans in the stored runs (CPU)"
            lab.progress("reading")
            for label, name in (("4B old prompt", OLD), ("4B prompt_A, choice", "4B_t0.6_prompt_A_choice"), ("4B prompt_B, choice", "4B_t0.6_prompt_B_choice"),
                                ("4B prompt_C, choice", "4B_t0.6_prompt_C_choice"), ("4B prompt_C", "4B_t0.6_prompt_C"), ("4B react", "4B_t0.6_prompt_B+react"),
                                ("27B prompt_C", "27B_t0.6_prompt_C")):
                stored(label, source, name)
            stored("27B old prompt", main_run, LARGE_OLD, source / "main_rows" / f"{LARGE_OLD}.json")
            old, new = missing(runs.rows["4B old prompt"]), missing(runs.rows["4B prompt_B, choice"])
            ok = new - old <= MORE_MISSING + 1e-9
            verdicts.append(("stored runs", ok, f"no plan in {pct(new)}% of the runs with {PROMPT}, {pct(old)}% with the old prompt", None))
            lab.say(f"no plan: {PROMPT} {pct(new)}%, old prompt {pct(old)}%")
            if not ok:
                return finish(f"Stopped before the GPU: {PROMPT} also leaves out plans. To decide by hand.", 0)

            lab.stage, lab.seed = f"step 2 of 3: the large model with {PROMPT}", SEED
            rows = lab.run(a.teacher, S.DEFAULT_SAMPLING, (PROMPT,), K_TEACHER)
            runs.add(f"27B {PROMPT}", rows, work / "runs" / f"{lab.name(a.teacher, S.DEFAULT_SAMPLING, (PROMPT,))}.jsonl")
            ok, why, c = large_rule(runs.rows["27B old prompt"], runs.rows[f"27B {PROMPT}"], a.n_boot)
            verdicts.append(("large model", ok, why, c))
            lab.say(f"large model: {'passed' if ok else 'FAILED'} ({why})")
            if not ok:
                return finish(f"Stopped after the large model: {PROMPT} does not keep the limits. To decide by hand.", 0)

            lab.stage, lab.seed = f"step 3 of 3: the small model with {PROMPT}", CELL_SEED
            rows = lab.run(a.student, S.DEFAULT_SAMPLING, (PROMPT,), a.k)
            runs.add(f"4B {PROMPT}", rows, work / "runs" / f"{lab.name(a.student, S.DEFAULT_SAMPLING, (PROMPT,))}.jsonl")
            ok, why, c = small_rule(runs.rows["4B old prompt"], runs.rows[f"4B {PROMPT}"], a.n_boot)
            verdicts.append(("small model", ok, why, c))
            lab.say(f"small model: {'passed' if ok else 'FAILED'} ({why})")
            if not ok:
                return finish(f"{PROMPT} does not pass on the small model. To decide by hand.", 0)
            write_atomic(work / "chosen.json", json.dumps(
                {"sampling": S.DEFAULT_SAMPLING, **S.SAMPLINGS[S.DEFAULT_SAMPLING], "top_p": 0.95, "top_k": 20, "changes": [PROMPT],
                 "rollout_flags": S.rollout_flags(S.DEFAULT_SAMPLING, (PROMPT,))}, indent=1))
            return finish(f"Chosen: {PROMPT}, sampling {S.DEFAULT_SAMPLING}, no aids.", 0)
    except Stop as e:
        lab.progress(f"STOPPED: {e}")
        lab.say(f"STOPPED: {e}. Start the same command again to continue")
        return 1
    finally:
        lab.stop_server()


if __name__ == "__main__":
    sys.exit(main())

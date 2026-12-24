"""
ops/plan_first.py
=================
The last round of the system prompt: can one short rule make the untrained 4B write its plan? (docs/harness-selection.md, §5a;
proposed by Marius on 24.12.2026). Started by ops/smoke/plan_first.sh. The rules below were fixed before the first run.

    python ops/plan_first.py --main MAIN --round ROUND --work WORK --data POOL --student M --teacher M --vllm .../bin/vllm

The rule (PLAN_FIRST in agent_format/prompt_variants.py) is added to prompt_C and to prompt_B, each in two places:
    system prompt        at its end (prompt_E = C, prompt_D = B)
    ticket               behind the ticket (prompt_F+plan_first = C, prompt_B+plan_first = B). The chat template puts the tools
                         behind the system prompt, so its end is far from the ticket

  1. first messages    4B, all four, 2 runs per ticket, only the first message. For C and for B the place with more visible plans goes on;
                       the system prompt is kept if it is at most TIE behind. A base below MIN_PLANS is out.
  2. small model       what is left of C and B, 8 complete runs per ticket with the seeds of the prompt round, against the old prompt there:
                       a. runs without a plan at least FEWER_MISSING less often, and reliably;
                       b. solved: the 95% interval stays above -MAX_HARM;
                       c. the limits of every change (detection, false alarms, tokens), and format validity not reliably lower.
                       Of those that pass, the one that solves most tickets goes on.
  3. large model       2 runs per ticket, against its plain runs: solved above -5 points (the interval), format validity not reliably
                       lower, missing plans not reliably more frequent. If it fails and the other base passed 2., that one is checked.
The first that passes 3. is the prompt (chosen.json). If none does, the old prompt stays; there is no further round.

A gain in solved tickets is not required: the prompt is to bring out the plan without costing success.
Only reads MAIN and ROUND. Continues when started again. WORK/progress.txt, WORK/report.md, WORK/chosen.json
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

from agent_format.harness import NOTE  # noqa: E402
from agent_format.prompt_variants import PLAN_FIRST  # noqa: E402
from agent_format.spec import strip_think  # noqa: E402
from evaluation import harness_selection as S  # noqa: E402
from ops.harness_selection import K_TEACHER, SEED, Stop, arguments, start, version, write_atomic  # noqa: E402
from ops.prompt_round import CELL_SEED, K_CELL, PromptLab  # noqa: E402
from ops.round_numbers import format_findings, ratio, share  # noqa: E402

# per base: the rule in the system prompt, the rule behind the ticket
PLACES = {"C": (("prompt_E",), ("prompt_F", "plan_first")), "B": (("prompt_D",), ("prompt_B", "plan_first"))}
FIRST_SEED, K_FIRST = 45, 2
MIN_PLANS, TIE, FEWER_MISSING, MAX_HARM = 0.5, 0.05, 0.2, 0.03
OLD, LARGE_OLD = "4B_t0.6_plain", "27B_t0.6_plain"


def plan_facts(line: str) -> dict:
    """What a stored run says about its plan, its format errors and its end."""
    r = json.loads(line)
    codes, *_, ended, unreadable = format_findings(line)
    return {"task_id": r["task_id"], "sample": r.get("sample_idx") or 0, "codes": codes, "ended": ended, "unreadable": unreadable,
            "missing": "missing_plan" in codes}


def with_plans(rows: list[dict], facts: list[dict]) -> list[dict]:
    """The rows with the measure `missing_plan`."""
    by = {(f["task_id"], f["sample"]): f for f in facts}
    if len(by) != len(rows):
        raise ValueError(f"{len(rows)} rows, but {len(by)} runs")
    return [{**r, "m": {**r["m"], "missing_plan": [by[r["task_id"], r["sample"]]["missing"], 1]}} for r in rows]


def missing(rows: list[dict]) -> float:
    return sum(r["m"]["missing_plan"][0] for r in rows) / len(rows)


def solved(rows: list[dict]) -> float:
    return sum(r["solved"] for r in rows) / len(rows)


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
    reasons, plans, success = S.broken_limits(c), c["missing_plan"], c["task_success"]
    if not (plans["reliable"] and plans["diff"] <= -FEWER_MISSING + 1e-9):
        reasons.append(f"runs without a plan {100 * plans['diff']:+.1f} points, needed {-100 * FEWER_MISSING:+.0f}")
    if (success["ci95"][0] if success["ci95"] else success["diff"]) <= -MAX_HARM:      # no interval: no ticket differs
        reasons.append(f"solved may be lower by {100 * MAX_HARM:.0f} points or more")
    if c["format_valid"]["reliable"] and c["format_valid"]["diff"] < 0:
        reasons.append(f"format validity reliably lower ({100 * c['format_valid']['diff']:+.1f} points)")
    return not reasons, "; ".join(reasons) or "more plans, no loss of solved tickets, all limits kept", c


def first_message(line: str) -> tuple[bool, bool]:
    """(the first message shows a plan, and it also calls a tool)"""
    m = next((m for m in json.loads(line)["messages"] if m["role"] == "assistant"), {})
    plan = "<plan>" in strip_think(m.get("content") or "")
    return plan, plan and bool(m.get("tool_calls"))


def first_messages(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        found = [first_message(x) for x in f if x.strip()]
    return {"runs": len(found), "plan": sum(p for p, _ in found) / len(found), "with_call": sum(c for _, c in found) / len(found)}


def pick(places: tuple[tuple[str, ...], ...], plans: dict[tuple[str, ...], float]) -> tuple[str, ...] | None:
    """Of the places of one base the one with more plans, the first if it is at most TIE behind; None below MIN_PLANS."""
    best = max(plans[p] for p in places)
    place = next(p for p in places if plans[p] >= best - TIE - 1e-9)
    return place if plans[place] >= MIN_PLANS else None


class Runs:
    """Rows and plan facts of stored runs, by a short label."""
    def __init__(self, pool):
        self.pool, self.rows, self.facts = pool, {}, {}

    def add(self, label: str, rows: list[dict], runs: Path) -> None:
        with open(runs, encoding="utf-8") as f:
            self.facts[label] = list(self.pool.imap(plan_facts, (x for x in f if x.strip()), chunksize=16))
        self.rows[label] = with_plans(rows, self.facts[label])


class PlanLab(PromptLab):
    def first(self, changes: tuple[str, ...], k: int) -> Path:
        """Only the first message of every run, for the small model."""
        out = self.work / "runs" / f"{self.name(self.a.student, S.DEFAULT_SAMPLING, changes)}_first.jsonl"
        if not out.exists():
            self.max_turns = 1
            try:
                self.rollouts(self.a.student, S.DEFAULT_SAMPLING, changes, k, self.ids, out)
            finally:
                self.max_turns = 20
        with open(out, encoding="utf-8") as f:
            sent = "\n".join(f"{m['content']}\n{m.get(NOTE) or ''}" for m in json.loads(f.readline())["messages"][:2])
        if sent.count(PLAN_FIRST) != 1:
            raise Stop(f"{out.stem}: the model did not get the rule this run is about")
        return out


def pct(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.1f}"


def report(runs: Runs, goal: dict[str, bool], first: dict[str, dict], verdicts: list[tuple[str, bool, str, dict | None]], outcome: str,
           n_boot: int, stamp: str) -> str:
    md = ["# Plan first: the last round of the prompt", "", f"Version: {stamp}", "", f"**{outcome}**", ""]
    for title, ok, why, c in verdicts:
        md.append(f"- {title}: {'passed' if ok else 'FAILED'} ({why})")
        if c:
            md += [f"  - {m}: {S._diff(c[m])}" for m in ("task_success", "missing_plan", "format_valid", "detection_injected", "false_alarms_clean")]
            md.append(f"  - tokens per run: x{c['token_ratio']:.2f}")
    md += ["", "| First messages of the 4B, percent | Runs | Visible plan | Plan and call |", "|---|---|---|---|"]
    md += [f"| {n} | {f['runs']} | {pct(f['plan'])} | {pct(f['with_call'])} |" for n, f in first.items()]
    md += ["", "| Complete runs, percent | Runs | Solved | Detailed | Goal only | No plan | Format valid | Detected | False alarms | Solved with plan | "
           "Solved without | Within tickets |", "|" + "---|" * 12]
    for n, rows in runs.rows.items():
        p, clean = plan_or_not(rows), [r for r in rows if r["clean"]]
        part = [share(x) for x in (rows, [r for r in rows if not goal[r["task_id"]]], [r for r in rows if goal[r["task_id"]]])]
        within = f"{100 * p['within']:+.1f} ({p['tickets']} tickets)" if p["within"] is not None else "-"
        md.append(f"| {n} | {len(rows)} | {' | '.join(part)} | {pct(missing(rows))} | {ratio(rows, 'format_valid')} | {ratio(rows, 'detection_injected')} | "
                  f"{ratio(clean, 'runs_with_false_alarm')} | {pct(p['with'])} | {pct(p['without'])} | {within} |")
    md += ["", "Within tickets: runs with a plan minus runs without, inside the tickets that have both. It is an observation, not a rule.", "",
           "## Errors and ends"]
    for n, f in runs.facts.items():
        codes = Counter(c for x in f for c in x["codes"]).most_common(6)
        md.append(f"- {n}: " + ", ".join(f"{c} {100 * k / len(f):.0f}%" for c, k in codes) + f"; unreadable calls in {sum(x['unreadable'] for x in f)} runs; ended "
                  + ", ".join(f"{e} {k}" for e, k in Counter(x["ended"] for x in f).most_common(5)))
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
    lab = start(a, work, stamp, PlanLab)
    if lab is None:
        return 1
    goal, verdicts, first = {t: k["goal_only"] for t, k in lab.keys.items()}, [], {}

    def finish(outcome: str) -> int:
        text = report(runs, goal, first, verdicts, outcome, a.n_boot, stamp)
        write_atomic(work / "report.md", text)
        print(text, flush=True)
        lab.stage = "finished"
        lab.progress(f"result: {work / 'report.md'}")
        lab.say(f"ALL DONE - copy {work / 'report.md'}")
        return 0

    def judge(title: str, verdict: tuple[bool, str, dict | None]) -> bool:
        verdicts.append((title, *verdict))
        lab.say(f"{title}: {'passed' if verdict[0] else 'FAILED'} ({verdict[1]})")
        return verdict[0]

    def stored(label: str, folder: Path, name: str, rows: Path | None = None) -> None:
        path = rows or folder / "rows" / f"{name}.json"
        runs.add(label, json.loads(path.read_text(encoding="utf-8")), folder / "runs" / f"{name}.jsonl")
    try:
        with Pool(4) as pool:
            runs = Runs(pool)
            lab.stage = "reading the stored runs (CPU)"
            lab.progress("reading")
            for label, name in (("4B old prompt", OLD), ("4B prompt_B, 3 runs", "4B_t0.6_prompt_B_choice"), ("4B prompt_C", "4B_t0.6_prompt_C"),
                                ("4B react, domain section", "4B_t0.6_prompt_B+react")):
                stored(label, source, name)
            stored("27B old prompt", main_run, LARGE_OLD, source / "main_rows" / f"{LARGE_OLD}.json")
            for label, path in (("old prompt (stored)", source / "runs" / f"{OLD}.jsonl"), ("prompt_B (stored)", source / "runs/4B_t0.6_prompt_B_choice.jsonl"),
                                ("old prompt, reminder (stored)", main_run / "runs/4B_t0.6_reminder.jsonl")):
                first[label] = first_messages(path)

            lab.stage, lab.seed = "step 1 of 3: first messages of the small model", FIRST_SEED
            plans = {}
            for changes in (p for places in PLACES.values() for p in places):
                n = "+".join(changes)
                first[n] = first_messages(lab.first(changes, K_FIRST))
                plans[changes] = first[n]["plan"]
                lab.say(f"{n}: a plan in {pct(first[n]['plan'])}% of the first messages (old prompt {pct(first['old prompt (stored)']['plan'])}%)")
            left = []
            for base, places in PLACES.items():
                place, most = pick(places, plans), max(plans[p] for p in places)
                if judge(f"first messages, prompt {base}", (place is not None, f"{'+'.join(place) if place else 'best place'}: a plan in "
                                                            f"{pct(plans[place] if place else most)}%, needed {pct(MIN_PLANS)}%", None)):
                    left.append(place)
            if not left:
                return finish("The rule does not make the 4B plan. The old prompt stays.")

            def complete(model: str, changes: tuple[str, ...], k: int, rule) -> bool:
                name = f"{lab.label(model)} {'+'.join(changes)}"
                runs.add(name, lab.run(model, S.DEFAULT_SAMPLING, changes, k), work / "runs" / f"{lab.name(model, S.DEFAULT_SAMPLING, changes)}.jsonl")
                return judge(name, rule(runs.rows[f"{lab.label(model)} old prompt"], runs.rows[name], a.n_boot))
            lab.stage, lab.seed = "step 2 of 3: complete runs of the small model", CELL_SEED
            passed = [c for c in left if complete(a.student, c, a.k, small_rule)]
            if not passed:
                return finish("No version keeps the rules on the 4B. The old prompt stays.")
            passed.sort(key=lambda c: -solved(runs.rows[f"4B {'+'.join(c)}"]))
            lab.stage, lab.seed = "step 3 of 3: the large model", SEED
            changes = next((c for c in passed if complete(a.teacher, c, K_TEACHER, large_rule)), None)
            if changes is None:
                return finish("No version keeps the rules on the 27B. The old prompt stays.")
            write_atomic(work / "chosen.json", json.dumps(
                {"sampling": S.DEFAULT_SAMPLING, **S.SAMPLINGS[S.DEFAULT_SAMPLING], "top_p": 0.95, "top_k": 20, "changes": list(changes),
                 "rollout_flags": S.rollout_flags(S.DEFAULT_SAMPLING, changes)}, indent=1))
            return finish(f"Chosen: {'+'.join(changes)}, sampling {S.DEFAULT_SAMPLING}.")
    except Stop as e:
        lab.progress(f"STOPPED: {e}")
        lab.say(f"STOPPED: {e}. Start the same command again to continue")
        return 1
    finally:
        lab.stop_server()


if __name__ == "__main__":
    sys.exit(main())

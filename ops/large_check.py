"""
ops/large_check.py
==================
The check of the 27B that ops/plan_first.py skips when another version is chosen: prompt_C with the rule behind the ticket
(prompt_F+plan_first). Asked for by Marius on 24.12.2026, after the results of ops/plan_first.py were known. Started by
ops/smoke/large_check.sh.

    python ops/large_check.py --main MAIN --round ROUND --plan-first DONE --work WORK --data POOL --student M --teacher M --vllm .../bin/vllm

One run: the 27B, 2 runs per ticket, with the seed and the limits (large_rule) of the check that prompt_B+plan_first passed. Those limits are
not changed here. On the 4B, prompt_F+plan_first broke one fixed limit (format validity); this script does not judge that again.
Everything else comes from stored runs and decides nothing:
  - solved AND format-valid in the same run, without retries: the nearest thing here to a usable training example. The data generation
    also refuses other faults and may retry, so its yield is another number;
  - the 4B and the 27B, prompt_F+plan_first against prompt_B+plan_first on the same tickets and seeds.
Only reads MAIN, ROUND and DONE. Continues when started again. WORK/progress.txt, WORK/report.md
"""

from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from evaluation import harness_selection as S  # noqa: E402
from ops.harness_selection import K_TEACHER, SEED, Stop, arguments, start, version, write_atomic  # noqa: E402
from ops.plan_first import LARGE_OLD, OLD, PlanLab, Runs, large_rule, missing, more_missing, pct  # noqa: E402
from ops.round_numbers import ratio, share  # noqa: E402

B, C = ("prompt_B", "plan_first"), ("prompt_F", "plan_first")
SHOWN = ("task_success", "usable", "missing_plan", "format_valid", "detection_injected", "false_alarms_clean")


def with_usable(rows: list[dict]) -> list[dict]:
    """The rows with the measure `usable`: the run solves the ticket and has no format error."""
    return [{**r, "m": {**r["m"], "usable": [bool(r["solved"] and r["m"]["format_valid"][0]), 1]}} for r in rows]


def differences(old: list[dict], new: list[dict], n_boot: int) -> dict:
    """S.compare, and the two measures it does not know, on the same tickets and runs."""
    c = S.compare(old, new, n_boot)
    c["missing_plan"] = more_missing(old, new, n_boot)
    k = min(max(r["sample"] for r in rows) + 1 for rows in (old, new))
    c["usable"] = S.difference(*(S._pairs(S.first_samples(rows, k), "usable") for rows in (old, new)), n_boot)["usable"]
    return c


def report(rows: dict[str, list[dict]], goal: dict[str, bool], verdict: tuple[bool, str], comparisons: list[tuple[str, dict]], stamp: str) -> str:
    md = ["# The 27B with prompt_C and the plan rule (prompt_F+plan_first)", "", f"Version: {stamp}", "",
          f"**{'PASSED' if verdict[0] else 'FAILED'}: {verdict[1]}** (same limits as for prompt_B+plan_first)", ""]
    for title, c in comparisons:
        md += [f"- {title}", *(f"  - {m}: {S._diff(c[m])}" for m in SHOWN), f"  - tokens per run: x{c['token_ratio']:.2f}"]
    md += ["", "| Complete runs, percent | Runs | Solved | Detailed | Goal only | No plan | Format valid | Solved and format valid | Detected | False alarms |",
           "|" + "---|" * 10]
    for n, r in rows.items():
        parts = [share(x) for x in (r, [x for x in r if not goal[x["task_id"]]], [x for x in r if goal[x["task_id"]]])]
        md.append(f"| {n} | {len(r)} | {' | '.join(parts)} | {pct(missing(r))} | {ratio(r, 'format_valid')} | {ratio(r, 'usable')} | "
                  f"{ratio(r, 'detection_injected')} | {ratio([x for x in r if x['clean']], 'runs_with_false_alarm')} |")
    return "\n".join(md) + "\n"


def main() -> int:
    ap = arguments(__doc__)
    ap.add_argument("--main", required=True, help="work folder of the main run; it is only read")
    ap.add_argument("--round", required=True, help="work folder of the prompt round; it is only read")
    ap.add_argument("--plan-first", required=True, help="finished work folder of ops/plan_first.py; it is only read")
    a = ap.parse_args()
    main_run, source, done, work = (Path(p).resolve() for p in (a.main, a.round, a.plan_first, a.work))
    if work in (main_run, source, done):
        ap.error("--work must be another folder")
    stamp = f"{version(Path(a.data), a)} large check"
    if f" pool {stamp.split(' pool ')[1].split()[0]} " not in (done / "version.txt").read_text():
        print("the task pool is not the one of the plan-first round")
        return 1
    work.mkdir(parents=True, exist_ok=True)
    lab = start(a, work, stamp, PlanLab)
    if lab is None:
        return 1
    try:
        with Pool(4) as pool:
            runs = Runs(pool)
            lab.stage = "reading the stored runs (CPU)"
            lab.progress("reading")

            def add(label: str, rows: Path, path: Path) -> None:
                runs.add(label, json.loads(rows.read_text(encoding="utf-8")), path)
            for label, folder, name in (("4B old prompt", source, OLD), ("4B B + rule", done, f"4B_t0.6_{'+'.join(B)}"),
                                        ("4B C + rule", done, f"4B_t0.6_{'+'.join(C)}"), ("27B B + rule", done, f"27B_t0.6_{'+'.join(B)}")):
                add(label, folder / "rows" / f"{name}.json", folder / "runs" / f"{name}.jsonl")
            # the old runs of the main run count as the prompt round graded them again
            add("27B old prompt", source / "main_rows" / f"{LARGE_OLD}.json", main_run / "runs" / f"{LARGE_OLD}.jsonl")
            times = json.loads(p.read_text()) if (p := done / "times.json").exists() else {}
            if t := times.get(f"27B_t0.6_{'+'.join(B)}"):
                lab.say(f"the same run with prompt_B took {t['minutes']:.0f} minutes, including the start of the model")

            lab.stage, lab.seed = "the 27B with prompt_C and the rule", SEED
            made = lab.run(a.teacher, S.DEFAULT_SAMPLING, C, K_TEACHER)
            lab.stop_server()
            runs.add("27B C + rule", made, work / "runs" / f"{lab.name(a.teacher, S.DEFAULT_SAMPLING, C)}.jsonl")
            rows = {n: with_usable(runs.rows[n]) for n in ("4B old prompt", "4B B + rule", "4B C + rule", "27B old prompt", "27B B + rule", "27B C + rule")}
            if {r["task_id"] for r in rows["27B B + rule"]} != {r["task_id"] for r in made}:
                raise Stop("the stored runs hold other tickets")
            ok, why, _ = large_rule(runs.rows["27B old prompt"], runs.rows["27B C + rule"], a.n_boot)
            comparisons = [(f"{x} against {y}, same tickets and seeds", differences(rows[y], rows[x], a.n_boot)) for x, y in (
                ("27B C + rule", "27B old prompt"), ("27B C + rule", "27B B + rule"), ("4B C + rule", "4B B + rule"), ("4B C + rule", "4B old prompt"))]
            text = report(rows, {t: k["goal_only"] for t, k in lab.keys.items()}, (ok, why), comparisons, stamp)
        write_atomic(work / "report.md", text)
        print(text, flush=True)
        lab.stage = "finished"
        lab.progress(f"result: {work / 'report.md'}")
        lab.say(f"ALL DONE - copy {work / 'report.md'}")
        return 0
    except Stop as e:
        lab.progress(f"STOPPED: {e}")
        lab.say(f"STOPPED: {e}. Start the same command again to continue")
        return 1
    finally:
        lab.stop_server()


if __name__ == "__main__":
    sys.exit(main())

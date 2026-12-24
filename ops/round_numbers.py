"""
ops/round_numbers.py
====================
What report.md of the prompt round leaves out and the freeze of the prompt needs (docs/harness-selection.md, §5). CPU only, only
reads the two work folders, prints to the terminal, and decides nothing.

    python ops/round_numbers.py --main /data/msc/harness_selection --round /data/msc/prompt_round

  1. every run of the prompt round and the large model of the main run, graded with the current answer check: solved (also for
     detailed and goal-only tickets, with and without a deviation), format-valid, deviations detected, false alarms;
  2. the large model with the chosen setup against its plain run;
  3. the format errors that occur in most runs, old and new prompt;
  4. checks of a plan step that was passed over because its case is "nothing". The old prompt says in a sentence of its own that
     such a step gets no check, the shorter one only says "no other check";
  5. how the runs ended (turn limit, context limit, cut off) and in how many a tool call could not be read.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from agent_format.parser import parse_trace  # noqa: E402
from evaluation import harness_selection as rules  # noqa: E402

SMALL_OLD, LARGE_OLD, LARGE_WARM = "4B_t0.6_plain", "27B_t0.6_plain", "27B_t1.0_plain"


def format_findings(line: str) -> tuple[list[str], bool, bool, str, bool]:
    """(codes of the format errors of a run, its plan has a step that may be passed over, such a step was checked anyway,
    how the run ended, a call of it could not be read)."""
    record = json.loads(line)
    trace = parse_trace(record["messages"])
    checked = False
    for e in trace.format_errors:
        if e.code == "check_wrong_step" and (step := re.match(r"step (\d+)", e.detail)):
            valid = [v for v in trace.plan_versions if v.turn < e.turn]       # a check is about the plan before its message
            checked |= bool(valid and any(s.number == int(step[1]) and s.skip_unless for s in valid[-1].steps))
    return (sorted({e.code for e in trace.format_errors}), any(s.skip_unless for v in trace.plan_versions for s in v.steps), checked,
            str(record.get("finish_reason"))[:70], bool(record.get("n_unparsed_calls")))


def share(rows: list[dict]) -> str:
    return f"{100 * sum(r['solved'] for r in rows) / len(rows):.1f}" if rows else "-"


def ratio(rows: list[dict], measure: str) -> str:
    a, b = (sum(r["m"][measure][i] for r in rows) for i in (0, 1))
    return f"{100 * a / b:.1f}" if b else "-"


def overview(rows: dict[str, list[dict]], goal: dict[str, bool]) -> list[str]:
    head = ("runs", "solved", "detail", "goal", "clean", "deviat", "valid", "detect", "alarms")
    out = [f"{'percent':<38}" + "".join(f"{h:>8}" for h in head)]
    for n, rs in rows.items():
        clean = [r for r in rs if r["clean"]]
        cells = (str(len(rs)), share(rs), share([r for r in rs if not goal[r["task_id"]]]), share([r for r in rs if goal[r["task_id"]]]),
                 share(clean), share([r for r in rs if not r["clean"]]), ratio(rs, "format_valid"), ratio(rs, "detection_injected"),
                 ratio(clean, "runs_with_false_alarm"))
        out.append(f"{n:<38}" + "".join(f"{c:>8}" for c in cells))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--main", required=True)
    ap.add_argument("--round", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    from ops.regrade_runs import _load, regrade_run
    first, second = Path(a.main).resolve(), Path(a.round).resolve()
    settings = json.loads((second / "settings.json").read_text(encoding="utf-8"))
    data = str(Path(settings["data"]).resolve())
    keys = json.loads((Path(data) / "answer_keys.json").read_text(encoding="utf-8"))
    chosen = json.loads((second / "chosen.json").read_text(encoding="utf-8"))
    setup = f"{chosen['sampling']}_{'+'.join(chosen['changes']) or 'plain'}"
    rows = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted((second / "rows").glob("*.json"))}
    with Pool(a.workers, _load, (data,)) as pool:
        for n in (LARGE_OLD, LARGE_WARM):
            if (first / "runs" / f"{n}.jsonl").exists():
                rows[f"main run: {n}"] = regrade_run(first, n, pool, keys)[1]
        print("\n".join(overview(rows, {t: k["goal_only"] for t, k in keys.items()})))
        large = rows.get(f"27B_{setup}")
        if large and f"main run: {LARGE_OLD}" in rows:
            c = rules.compare(rows[f"main run: {LARGE_OLD}"], large, settings["n_boot"])
            print(f"\nlarge model, chosen setup against plain ({c['k']} runs per ticket)")
            for m in ("task_success", "format_valid", "detection_injected", "revision_success", "false_alarms_clean"):
                print(f"  {m:<22}{rules._diff(c[m])}")
            print(f"  {'tokens per run':<22}x{c['token_ratio']:.2f}")
        for label, folder, n in (("4B, old prompt", second, SMALL_OLD), ("4B, chosen", second, f"4B_{setup}"),
                                 ("27B, old prompt", first, LARGE_OLD), ("27B, chosen", second, f"27B_{setup}")):
            path = folder / "runs" / f"{n}.jsonl"
            if not path.exists():
                continue
            with open(path, encoding="utf-8") as f:
                found = list(pool.imap(format_findings, (x for x in f if x.strip()), chunksize=16))
            passable = sum(x[1] for x in found)
            print(f"\n{label}: {len(found)} runs; the plan has a step that may be passed over in {passable}, "
                  f"and such a step was checked anyway in {sum(x[2] for x in found)}")
            print("  " + ", ".join(f"{c} {100 * k / len(found):.0f}%" for c, k in Counter(c for x in found for c in x[0]).most_common(8)))
            print(f"  a call could not be read in {sum(x[4] for x in found)} runs; ended: "
                  + ", ".join(f"{e} {k}" for e, k in Counter(x[3] for x in found).most_common(8)))
    return 0


if __name__ == "__main__":
    sys.exit(main())

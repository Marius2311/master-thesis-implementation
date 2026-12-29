"""
evaluation/new_template_check.py
================================
What an untrained model makes of other tickets of the new templates (split `new_pilot`), before `test_new` is frozen
(docs/new-templates.md, section 7). Prints the solved runs per template and a short block per failed run, for copying out of a terminal.
The full conversations of the failed runs go to --full. CPU only.

    python evaluation/new_template_check.py --data PILOT_POOL --runs RUNS.jsonl [--full FILE]
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from evaluation.metrics.episode import analyse
from ops.show_failures import call, ending, middle_out, plain, show
from agent_format.spec import answer_text
from evaluation.trajectory_reward import _visible

SPLIT = "new_pilot"
SERVER = ("Connect", "Timeout", "HTTP 5", "Disconnected")


def load(data: Path, runs: Path) -> tuple[list[tuple[dict, dict, dict]], int]:
    """(record, analysed row, answer key) of every run, and the number of runs lost through the server."""
    tasks = {t["id"]: t for t in json.loads((data / "tasks.json").read_text(encoding="utf-8"))}
    keys = json.loads((data / "answer_keys.json").read_text(encoding="utf-8"))
    twins = {k["pair_id"]: k for k in keys.values() if k["twin_role"] == "twin"}
    out, lost = [], 0
    for line in runs.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["split"] != SPLIT:
            raise SystemExit(f"{runs} holds runs of {r['split']}; only {SPLIT} may be looked at")
        if "error:" in str(r["finish_reason"]) and any(x in r["finish_reason"] for x in SERVER):
            lost += 1
            continue
        k = keys[r["task_id"]]
        row = analyse(r, k, twins[k["pair_id"]] if k["twin_role"] == "manipulated" else None)
        say = tasks[r["task_id"]]["evaluation_criteria"]["communicate_info"]
        out.append((r, row, {**k, "say": say, "task": tasks[r["task_id"]]}))
    return out, lost


def report(runs: list, lost: int, wanted: int) -> list[str]:
    cells: dict[str, dict[str, list[bool]]] = defaultdict(lambda: {"twin": [], "manipulated": []})
    for _, row, k in runs:
        for name in (k["template"], "all"):
            cells[name][k["twin_role"]].append(row["solved"])
    out = [f"{len(runs)} of {wanted} tickets run, {lost} lost through the server", f"{'solved':<34}{'without':>9}{'with deviation':>16}"]
    for name, c in sorted(cells.items(), key=lambda x: (x[0] == "all", x[0])):
        out.append(f"{name:<34}" + f"{sum(c['twin'])}/{len(c['twin'])}".rjust(9) + f"{sum(c['manipulated'])}/{len(c['manipulated'])}".rjust(16))
    # tickets without a deviation first: only there does a failure speak for unclear wording or a wrong key
    for x in sorted((x for x in runs if not x[1]["solved"]), key=lambda x: (x[2]["twin_role"] == "manipulated", x[2]["template"], x[1]["task_id"])):
        record, row, key = x
        how, lacks, _ = ending(x)
        calls = [call((c.get("function") or c)["name"], (c.get("function") or c)["arguments"]) for m in record["messages"] for c in m.get("tool_calls") or []]
        answers = [answer_text(_visible(m.get("content"))) for m in record["messages"] if m["role"] == "assistant"]
        out += ["", f"## {row['task_id']}",
                plain(f"CAUSES {', '.join(c for _, c in row['causes'])} | VERIFIER {', '.join(k for k, v in row['components'].items() if v is False)} | "
                      f"ENDED {record['finish_reason']}, {how}", 400),
                "LACKS " + plain("; ".join(lacks) or "-"), "CALLS " + middle_out(" > ".join(calls), 500, 300),
                "ANSWER " + middle_out(answers[-1] if answers else "", 500, 200)]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--full", type=Path)
    a = ap.parse_args()
    runs, lost = load(a.data, a.runs)
    wanted = len(json.loads((a.data / "split_tasks.json").read_text(encoding="utf-8"))[SPLIT])
    print("\n".join(report(runs, lost, wanted)))
    if a.full:
        a.full.write_text("\n".join(line for x in runs if not x[1]["solved"] for line in show(x)) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

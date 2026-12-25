"""
evaluation/generation_report.py
===============================
What a run of ops/generate_sft.sh produced: $WORK/result.json and a short table. It describes the training data, not
the teacher: the runs were selected with the answer key.

    PYTHONPATH=. python evaluation/generation_report.py --work WORK --data POOL_DIR
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter
from pathlib import Path


def _share(a: int, b: int) -> float | None:
    return round(a / b, 3) if b else None


def report(records: list[dict], keys: dict, seconds: float) -> dict:
    att = [a for r in records for a in r.get("attempts") or []]
    ok = [r for r in records if (r.get("generation") or {}).get("usable")]
    free = [next((a for a in r.get("attempts") or [] if a["kind"] == "free"), None) for r in records]
    free = [a for a in free if a]
    tokens = sum((r.get("usage") or {}).get("completion_tokens", 0) for r in records)

    def has(r, ty):
        return any(s["type"] == ty for a in r.get("attempts") or [] for s in a["self_caused"])

    dev = [r for r in records if keys[r["task_id"]].get("deviations")]
    kinds = {}
    for r in dev:
        for k in {d["kind"] for d in keys[r["task_id"]]["deviations"]}:
            c = kinds.setdefault(k, [0, 0])
            c[0] += (r.get("generation") or {}).get("usable", False)
            c[1] += 1
    return {
        "tasks": len(records), "usable": len(ok), "usable_share": _share(len(ok), len(records)),
        "usable_with_deviation": f"{sum((r.get('generation') or {}).get('usable', False) for r in dev)}/{len(dev)}",
        "usable_by_kind": {k: f"{a}/{b}" for k, (a, b) in sorted(kinds.items())},
        "first_free_run": {"n": len(free), "solved": sum(a["solved"] for a in free),
                           "usable": sum(not a["why_not"] for a in free)},
        "why_not_usable": dict(Counter(w for r in records if r not in ok
                                       for w in (r.get("generation") or {}).get("why_not", ["harness_error"])).most_common()),
        "attempts": dict(Counter(a["kind"] for a in att)), "attempts_per_task": _share(len(att), len(records)),
        "turns_rejected": dict(Counter(x for a in att for t in a["rejected"] for x in t["reasons"]).most_common()),
        # in any rollout, and how often the task still got a demonstration (a plan gap may stay in it, a mistake never)
        "tasks_with_self_caused": {ty: {"seen": sum(has(r, ty) for r in records),
                                        "demonstration": sum(has(r, ty) and r in ok for r in records)}
                                   for ty in ("own_error", "wrong_write", "plan_gap", "unknown_tool", "early_answer")},
        "completion_tokens": tokens, "tokens_per_task": _share(tokens, len(records)),
        "hours": round(seconds / 3600, 2), "tokens_per_second": round(tokens / seconds) if seconds else None,
    }


def server_load(log: Path) -> dict:
    """The highest cache use and the number of preemption messages in the vLLM log."""
    if not log.exists():
        return {}
    text = log.read_text(encoding="utf-8", errors="replace")
    use = [float(x) for x in re.findall(r"KV cache usage: ([\d.]+)%", text)]
    return {"kv_cache_max_percent": max(use, default=None), "preemption_messages": len(re.findall(r"preempt", text, re.I))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--data", required=True)
    args = ap.parse_args()
    work, load = Path(args.work), lambda p: json.loads(p.read_text(encoding="utf-8")) if p.exists() else None   # noqa: E731
    with open(work / "traces_sft.jsonl", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    times = [line.split() for line in (work / "generation_times.txt").read_text().splitlines()]
    res = report(records, load(Path(args.data) / "answer_keys.json"), sum(int(b) - int(a) for a, b, _ in times))
    # rough: the last tasks of a short run leave slots empty, so a long run is a little faster per task
    res["hours_per_1000_tasks"] = round(1000 * res["hours"] / len(records), 2) if records else None
    res = {"version": (work / "version.txt").read_text().strip(), "trial": os.environ.get("TRIAL") == "1",
           "gpu": os.environ.get("HW_GPU"), "concurrency": os.environ.get("CONCURRENCY"), **res,
           "server": server_load(work / "vllm_teacher.log"),
           "training_sets": load(work / "sft" / "manifest.json"), "token_check": load(work / "sft_check.json")}
    (work / "result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")

    sets = res["training_sets"] or {}
    print(f"tasks {res['tasks']}, usable {res['usable']} ({res['usable_share']:.0%}), with a deviation {res['usable_with_deviation']}")
    print(f"training sets: {sets.get('tasks_kept')} tasks in the main set, {sets.get('pairs_kept')}/{sets.get('pairs_in')} pairs complete; "
          f"{len(sets.get('outcome_only_missing') or [])} of them lack a run for the outcome-only set")
    print(f"self-caused deviations of the teacher (tasks): {json.dumps(res['tasks_with_self_caused'])}")
    print(f"{res['hours']} h, {res['tokens_per_second']} tokens/s, {res['hours_per_1000_tasks']} h per 1,000 tasks, "
          f"cache {res['server'].get('kv_cache_max_percent')}%")


if __name__ == "__main__":
    main()

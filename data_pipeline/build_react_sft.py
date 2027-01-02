"""
data_pipeline/build_react_sft.py
================================
The SFT data of the two comparison models that never see a plan or a check (spec: docs/training-data.md §6):

  react_twins   plain ReAct demonstrations on the tickets of the full method, twin pairs included
  react_clean   "ordinary fine-tuning": the same clean tickets, and a further clean ticket for every manipulated one

Both hold the same number of traces. The clean traces they share are the same ones, so the two models differ only in the
tickets that carry a deviation. A ticket is used if the full method kept it AND the teacher solved it without plans and
checks (rollout.py --generation --solve-only --harness react); a twin without its partner goes, as in build_sft_variants.py.
The replacements come from the split sft_extra_clean: the same template if one is left, else the same class (goal-only
or detailed), else any.

Deterministic. The validation share is the one of build_sft_variants.py: a ticket is in the same part everywhere.

Usage (tau2 venv):
    PYTHONPATH=. python data_pipeline/build_react_sft.py --main MAIN_OUT_DIR --input react.jsonl [more.jsonl] \\
        --data POOL_DIR --out OUT_DIR
    # only the first model, without extra clean tickets (ops/teacher_runs.sh): --variants react_twins
MAIN_OUT_DIR is the output of build_sft_variants.py. Output: OUT_DIR/<variant>_{train,val}.jsonl and manifest.json.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from agent_format.harness import training_views
from data_pipeline.build_sft_variants import _in_val, select, to_messages
from data_pipeline.common import write_jsonl
from data_pipeline.follow_up_runs import check_texts, tickets

VARIANTS = ("react_twins", "react_clean")


def replacements(gone: list[str], extra: list[str], keys: dict, may_miss: float = 0.0) -> list[str]:
    """One solved extra ticket for every manipulated ticket: the closest kind first. may_miss: share that may stay without one."""
    left, out = sorted(extra), []
    open_ = sorted(gone)
    for same in (lambda a, b: a["template"] == b["template"], lambda a, b: a["goal_only"] == b["goal_only"], lambda a, b: True):
        rest = []
        for t in open_:
            hit = next((x for x in left if same(keys[t], keys[x])), None)
            if hit is None:
                rest.append(t)
            else:
                left.remove(hit)
                out.append(hit)
        open_ = rest
    if len(open_) > may_miss * len(gone):
        raise SystemExit(f"{len(open_)} clean tickets are missing: the teacher solved {len(extra)} extra ones, {len(gone)} are needed")
    return sorted(out)


def build(main_ids: set[str], records: list[dict], keys: dict, extra_ids: set[str], tools: list[dict],
          val_share: float, variants: tuple[str, ...] = VARIANTS, partial: bool = False,
          may_miss: float = 0.0) -> tuple[dict, dict]:
    """({variant: {"train": rows, "val": rows}}, manifest). variants: react_twins alone needs no extra tickets. partial (trial only): the
    tickets that were not run yet are left out instead of refused."""
    by_task: dict[str, dict] = {}
    for r in records:
        t = r["task_id"]
        if t in by_task:
            raise SystemExit(f"task {t} appears twice in the input")
        if "react" not in (r.get("harness") or []) and not str(r.get("finish_reason")).startswith("error:"):
            raise SystemExit(f"task {t} was not solved with --harness react")
        by_task[t] = r
    if partial:
        main_ids = main_ids & set(by_task)
    if missing := main_ids - set(by_task):
        raise SystemExit(f"{len(missing)} tickets of the full method were not run, e.g. {sorted(missing)[0]}")
    chosen = {t: i for t, r in by_task.items() if (i := select(r.get("attempts") or [], "outcome_only")) is not None}

    group = {t: keys[t].get("pair_id") or t for t in by_task}
    size = Counter(k["pair_id"] for k in keys.values() if k.get("pair_id"))
    have = Counter(group[t] for t in main_ids if t in chosen)
    kept = sorted(t for t in main_ids if t in chosen and have[group[t]] == size.get(keys[t].get("pair_id"), 1))
    gone = [t for t in kept if keys[t].get("deviations")]
    clean = [t for t in kept if not keys[t].get("deviations")]
    new = replacements(gone, [t for t in extra_ids if t in chosen], keys, may_miss) if "react_clean" in variants else []

    out = {}
    for v, ids in (("react_twins", kept), ("react_clean", sorted(clean + new))):
        if v not in variants:
            continue
        out[v] = {"train": [], "val": []}
        for t in ids:
            r = by_task[t]
            views = training_views(to_messages(r["messages"][0], r["attempts"][chosen[t]]))
            out[v]["val" if _in_val(group[t], val_share) else "train"] += [
                {"messages": m, "tools": tools, "_meta": {
                    "task_id": t, "part": n + 1, "parts": len(views), "template": keys[t]["template"],
                    "pair_id": keys[t].get("pair_id"), "twin_role": keys[t].get("twin_role"), "teacher": r["teacher"],
                    "variant": v, "attempt": chosen[t], "mix_source": v}} for n, m in enumerate(views)]
    same = sum((Counter(keys[t]["template"] for t in gone) & Counter(keys[t]["template"] for t in new)).values())
    return out, {
        "tasks_of_the_full_method": len(main_ids), "solved_without_plans": sum(t in chosen for t in main_ids),
        "lost_with_deviation": sum(bool(keys[t].get("deviations")) for t in main_ids) - len(gone),
        "traces_per_variant": len(kept), "shared_clean_traces": len(clean), "manipulated": len(gone),
        "not_replaced": len(gone) - len(new) if "react_clean" in variants else 0,
        "replaced_by_the_same_template": same, "extra_run": sum(t in by_task for t in extra_ids),
        "extra_solved": sum(t in chosen for t in extra_ids),
        "rows": {v: {p: len(rows) for p, rows in parts.items()} for v, parts in out.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True, help="output folder of build_sft_variants.py")
    ap.add_argument("--input", required=True, nargs="+", help="records of rollout.py --generation --solve-only --harness react")
    ap.add_argument("--data", required=True, help="folder of the task pool")
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-share", type=float, default=0.02, help="as in build_sft_variants.py")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    ap.add_argument("--may-miss", type=float, default=0.0, help="react_clean: this share of the tickets with a deviation may stay without a clean replacement")
    ap.add_argument("--partial", action="store_true", help="trial only: use the tickets that were run so far")
    args = ap.parse_args()

    def lines(path):
        with open(path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    pool = Path(args.data)
    keys = json.loads((pool / "answer_keys.json").read_text(encoding="utf-8"))
    splits = json.loads((pool / "split_tasks.json").read_text(encoding="utf-8"))
    records = [r for p in args.input for r in lines(p)]
    if off := {r["task_id"] for r in records} - set(splits["sft_train"]) - set(splits.get("sft_spare", ())) - set(splits["sft_extra_clean"]):
        raise SystemExit(f"{len(off)} records are neither from sft_train nor from sft_extra_clean, e.g. {sorted(off)[0]}")
    seen = tickets(Path(args.main))
    main_ids = set(seen)

    from sdg_pipeline.db_bahn.rollout import openai_tools
    from sdg_pipeline.db_bahn.tau2_domain import get_environment
    out, manifest = build(main_ids, records, keys, set(splits["sft_extra_clean"]), openai_tools(get_environment(solo_mode=True)),
                          args.val_share, tuple(args.variants), args.partial, args.may_miss)
    for v, parts in out.items():
        for part, rows in parts.items():
            check_texts(seen, rows)
            write_jsonl(rows, Path(args.out) / f"{v}_{part}.jsonl")
    (Path(args.out) / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

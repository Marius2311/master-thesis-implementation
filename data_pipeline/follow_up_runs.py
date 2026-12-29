"""
data_pipeline/follow_up_runs.py
===============================
Further runs of the teacher on the tickets of the main training set (docs/training-data.md, sections 3 and 6), for ops/teacher_runs.sh:

  react_twins    every ticket of the main set, solved again without plans and checks (--harness react)
  react_clean    the further clean tickets that take the place of the tickets with a deviation (split sft_extra_clean), without plans and checks
  outcome_only   only the tickets of the main set for which no free run solved the task yet, with the prompt of the main set (ablation A1)

    PYTHONPATH=. python data_pipeline/follow_up_runs.py ids --kind KIND --main MAIN --fill FILL --out IDS      -> prints the folder of the pool
    PYTHONPATH=. python data_pipeline/follow_up_runs.py outcome_only --traces TRACES --extra EXTRA --main MAIN --data POOL --out OUT
MAIN: the data the main model was trained on (full_{train,val}.jsonl, manifest.json); the SFT keeps a copy of them. FILL: folder with pool_0,
pool_1, ... of ops/fill_gaps.sh; the replaced tickets exist only in the later pools.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from data_pipeline.common import write_jsonl

FORBIDDEN = ("dev", "test", "rl_train", "rl_extra_clean")


def lines(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def tickets(main: Path) -> dict[str, str]:
    """{task: the ticket as the main model saw it}"""
    return {r["_meta"]["task_id"]: next(m["content"] for m in r["messages"] if m["role"] == "user")
            for part in ("train", "val") for r in lines(main / f"full_{part}.jsonl")}


def fits(seen: dict[str, str], tasks: list[dict], splits: dict) -> str:
    """"" if the pool holds every ticket with the same text (a note of the harness may follow it), else what is wrong."""
    text = {t["id"]: t["ticket"] for t in tasks}
    if missing := [t for t in seen if t not in text]:
        return f"{len(missing)} tickets are missing, e.g. {min(missing)}"
    if other := [t for t in seen if not seen[t].startswith(text[t])]:
        return f"{len(other)} tickets have another text, e.g. {min(other)}"
    if bad := set(seen) & {t for s in FORBIDDEN for t in splits.get(s, ())}:
        return f"{len(bad)} tickets belong to dev, test or RL, e.g. {min(bad)}"
    return ""


def find_pool(seen: dict[str, str], fill: Path) -> Path:
    why = []
    for pool in sorted((p for p in fill.glob("pool_*") if p.name[5:].isdigit()), key=lambda p: int(p.name[5:])):
        problem = fits(seen, json.loads((pool / "tasks.json").read_text(encoding="utf-8")),
                       json.loads((pool / "split_tasks.json").read_text(encoding="utf-8")))
        if not problem:
            return pool
        why.append(f"{pool.name}: {problem}")
    raise SystemExit("no pool holds the tickets of the main set; " + ("; ".join(why) or f"no pool in {fill}"))


def with_extra(records: list[dict], extra: list[dict]) -> list[dict]:
    """The further free runs behind the attempts of the main generation. The main set takes the first usable attempt, so it cannot change."""
    more = {}
    for r in extra:
        if r["task_id"] in more:
            raise SystemExit(f"task {r['task_id']} appears twice in the further runs")
        if any(a["kind"] != "free" for a in r.get("attempts") or []):
            raise SystemExit(f"task {r['task_id']}: a further run was steered by the checks")
        more[r["task_id"]] = r
    if unknown := set(more) - {r["task_id"] for r in records}:
        raise SystemExit(f"{len(unknown)} further tasks are not in the main generation, e.g. {min(unknown)}")
    return [{**r, "attempts": (r.get("attempts") or []) + (more[r["task_id"]].get("attempts") or [])} if r["task_id"] in more else r for r in records]


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ids")
    a.add_argument("--kind", required=True, choices=("react_twins", "react_clean", "outcome_only"))
    a.add_argument("--fill", required=True, type=Path)
    b = sub.add_parser("outcome_only")
    b.add_argument("--traces", required=True, type=Path, help="all records of the main generation (final/traces_sft.jsonl)")
    b.add_argument("--extra", required=True, type=Path)
    b.add_argument("--data", required=True, type=Path)
    b.add_argument("--val-share", type=float, default=0.02)
    for x in (a, b):
        x.add_argument("--main", required=True, type=Path)
        x.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    if args.cmd == "ids":
        seen = tickets(args.main)
        pool = find_pool(seen, args.fill)
        if args.kind == "react_clean":
            splits = json.loads((pool / "split_tasks.json").read_text(encoding="utf-8"))
            ids = sorted(splits["sft_extra_clean"])
            if set(ids) & (set(seen) | {t for s in FORBIDDEN for t in splits.get(s, ())}):
                raise SystemExit("the further clean tickets are not new ones")
        elif args.kind == "react_twins":
            ids = sorted(seen)
        else:
            ids = sorted(json.loads((args.main / "manifest.json").read_text(encoding="utf-8"))["outcome_only_missing"])
            if set(ids) - set(seen):
                raise SystemExit("the manifest does not belong to these data")
        args.out.write_text("".join(t + "\n" for t in ids), encoding="utf-8")
        print(pool)
        return

    from data_pipeline.build_sft_variants import build
    from sdg_pipeline.db_bahn.rollout import openai_tools
    from sdg_pipeline.db_bahn.tau2_domain import get_environment
    keys = json.loads((args.data / "answer_keys.json").read_text(encoding="utf-8"))
    out, manifest = build(with_extra(lines(args.traces), lines(args.extra)), keys, openai_tools(get_environment(solo_mode=True)), args.val_share)
    for part in ("train", "val"):       # proof that these are the records and the code the main set was made with
        if out["full"][part] != lines(args.main / f"full_{part}.jsonl"):
            raise SystemExit(f"the main set built from {args.traces} is not the one the main model was trained on ({part})")
        write_jsonl(out["outcome_only"][part], args.out / f"outcome_only_{part}.jsonl")
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    n = len({r["_meta"]["task_id"] for part in out["outcome_only"].values() for r in part})
    print(f"outcome only: {n} of the {manifest['tasks_kept']} tickets of the main set, {len(manifest['outcome_only_missing'])} still without a solved free run")


if __name__ == "__main__":
    main()

"""
data_pipeline/follow_up_runs.py
===============================
Further runs of the teacher on the tickets of the main training set (docs/training-data.md, sections 3 and 6), for ops/teacher_runs.sh:

  react_twins    every ticket of the main set, solved again without plans and checks (--harness react)
  react_clean    the further clean tickets that take the place of the tickets with a deviation (split sft_extra_clean), without plans and checks
  outcome_only   only the tickets of the main set for which no free run solved the task yet, with the prompt of the main set (ablation A1)

    PYTHONPATH=. python data_pipeline/follow_up_runs.py ids --kind KIND --main MAIN --fill FILL --old OLD_POOL --pool POOL --out IDS
    PYTHONPATH=. python data_pipeline/follow_up_runs.py outcome_only --traces TRACES --extra EXTRA --main MAIN --data POOL --out OUT
MAIN: the data the main model was trained on (full_{train,val}.jsonl, manifest.json); the SFT keeps a copy of them. FILL: folder with pool_0,
pool_1, ... of ops/fill_gaps.sh; OLD_POOL: the one of the main generation. POOL is written: the tickets exactly as the main model saw them (main_pool).
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

from data_pipeline.common import write_jsonl

NOTE_HEAD = "\n\n[Note of the system, not part of the text above]"
FORBIDDEN = ("dev", "test", "rl_train", "rl_extra_clean")


def lines(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def tickets(main: Path) -> dict[str, str]:
    """{task: the ticket as the main model saw it}"""
    return {r["_meta"]["task_id"]: next(m["content"] for m in r["messages"] if m["role"] == "user")
            for part in ("train", "val") for r in lines(main / f"full_{part}.jsonl")}


def _read(pool: Path) -> tuple[dict, dict, dict]:
    load = lambda n: json.loads((pool / f"{n}.json").read_text(encoding="utf-8"))      # noqa: E731
    return {t["id"]: t for t in load("tasks")}, load("answer_keys"), load("split_tasks")


def _world(task: dict, key: dict) -> tuple:
    """What evaluation/regrade.py (corrected_worlds) compares: injections, expected result, answer key."""
    return task.get("initial_state"), task["evaluation_criteria"], key


def same_text(seen: str, ticket: str) -> bool:
    """Apart from a note the harness may have put behind the ticket (agent_format.harness.wire_view)."""
    return seen.split(NOTE_HEAD)[0].strip() == ticket.strip()


def check_texts(seen: dict[str, str], rows: list[dict]) -> None:
    """Every example made from a new run must show the ticket the main model was trained with; tickets outside the main set are not concerned."""
    for r in rows:
        t = r["_meta"]["task_id"]
        text = next(m["content"] for m in r["messages"] if m["role"] == "user")
        if t in seen and text.split(NOTE_HEAD)[0].strip() != seen[t].split(NOTE_HEAD)[0].strip():
            raise SystemExit(f"the new run of {t} was made with another text than the one in the main set")


def numbered(fill: Path) -> list[Path]:
    return sorted((p for p in fill.glob("pool_*") if p.name[5:].isdigit()), key=lambda p: int(p.name[5:]))


def main_pool(seen: dict[str, str], pools: list[Path], out: Path) -> str:
    """Writes the pool of the main set to `out`: the last pool, which also holds the replacement tickets, with every ticket of the main set in
    the wording the main model saw. No single pool is that: ops/fill_gaps.sh corrected the wording of some templates after the main generation,
    but kept a pair whose two sides were good already, in its earlier wording (data_pipeline/fill_gaps.py, merge). An earlier wording is taken
    only from a pool in which the world, the expected result and the answer key of the ticket are the same, so the ticket differs in nothing
    but its text. Stops if one ticket has no source. Returns a short report."""
    base = pools[-1]
    tasks, keys, splits = _read(base)
    if missing := sorted(set(seen) - set(tasks)):
        raise SystemExit(f"{len(missing)} tickets of the main set are missing in {base}, e.g. {missing[0]}")
    if bad := set(seen) & {t for s in FORBIDDEN for t in splits.get(s, ())}:
        raise SystemExit(f"{len(bad)} tickets of the main set belong to dev, test or RL, e.g. {min(bad)}")
    open_ = {t for t in seen if not same_text(seen[t], tasks[t]["ticket"])}
    world, taken, unlike = (base / "db.json").read_bytes(), {}, set()
    for pool in reversed(pools[:-1]):
        if not open_:
            break
        if (pool / "db.json").read_bytes() != world:
            continue
        old, old_keys, _ = _read(pool)
        for t in sorted(open_ & set(old)):
            if same_text(seen[t], old[t]["ticket"]):
                if _world(old[t], old_keys[t]) != _world(tasks[t], keys[t]):
                    unlike.add(t)
                    continue
                tasks[t] = old[t]
                taken.setdefault(pool, []).append(t)
        open_ -= {t for ts in taken.values() for t in ts}
    if open_:
        raise SystemExit(f"{len(open_)} tickets of the main set have a wording that no pool holds with the same world and answer key "
                         f"({len(unlike & open_)} of them only with another key), e.g. {min(open_)}")
    part = out.with_name(out.name + ".part")
    shutil.rmtree(part, ignore_errors=True)
    part.mkdir(parents=True)
    (part / "db.json").write_bytes(world)
    for name, obj in (("tasks", [tasks[t] for t in sorted(tasks)]), ("answer_keys", keys), ("split_tasks", splits)):      # as gen_spare.py writes them
        (part / f"{name}.json").write_text(json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=name != "split_tasks"), encoding="utf-8")
    shutil.rmtree(out, ignore_errors=True)
    part.rename(out)
    n = sum(map(len, taken.values()))
    report = f"{len(seen)} tickets of the main set, each with the text and the answer key the main model was trained with: {len(seen) - n} as in {base}"
    for pool, ts in taken.items():
        kinds = Counter(keys[t]["template"] for t in ts)
        report += f", {len(ts)} in their earlier wording from {pool} (" + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items())) + ")"
    return report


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
    a.add_argument("--old", required=True, type=Path)
    a.add_argument("--pool", required=True, type=Path)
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
        if not (later := numbered(args.fill)):
            raise SystemExit(f"no pool in {args.fill}")
        report = main_pool(seen, [args.old, *later], args.pool)
        if args.kind == "react_clean":
            splits = _read(args.pool)[2]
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
        print(report)
        return

    from data_pipeline.build_sft_variants import build
    from sdg_pipeline.db_bahn.rollout import openai_tools
    from sdg_pipeline.db_bahn.tau2_domain import get_environment
    keys = json.loads((args.data / "answer_keys.json").read_text(encoding="utf-8"))
    out, manifest = build(with_extra(lines(args.traces), lines(args.extra)), keys, openai_tools(get_environment(solo_mode=True)), args.val_share)
    for part in ("train", "val"):       # proof that these are the records and the code the main set was made with
        if out["full"][part] != lines(args.main / f"full_{part}.jsonl"):
            raise SystemExit(f"the main set built from {args.traces} is not the one the main model was trained on ({part})")
        check_texts(tickets(args.main), out["outcome_only"][part])
        write_jsonl(out["outcome_only"][part], args.out / f"outcome_only_{part}.jsonl")
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    n = len({r["_meta"]["task_id"] for part in out["outcome_only"].values() for r in part})
    print(f"outcome only: {n} of the {manifest['tasks_kept']} tickets of the main set, {len(manifest['outcome_only_missing'])} still without a solved free run")


if __name__ == "__main__":
    main()

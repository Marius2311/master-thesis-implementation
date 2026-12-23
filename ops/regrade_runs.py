"""
ops/regrade_runs.py
===================
Grades the stored runs of a harness selection or its follow-up again with the current verifier and repeats the comparisons
and the adoption decisions, old and new side by side. CPU only, no model. Only reads WORK, so it can run next to a selection
that is still going; everything goes to the terminal.

    python ops/regrade_runs.py --work /data/msc/harness_selection            # print only
    python ops/regrade_runs.py --work ... --out FOLDER                       # also store the new rows in FOLDER/rows

Only `communicate` changed (23.12.2026: equivalent forms of a required fact, evaluation/trajectory_reward.py). So this
component is computed for every run from its stored messages, and a run is graded completely again where it differs. A
regraded run must agree with its stored grade in every other component, otherwise the script stops: the pool or another
part of the verifier would be a different one, and the comparison would mix two changes.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from evaluation import harness_selection as rules  # noqa: E402
from ops.harness_selection import Lab, write_atomic  # noqa: E402

_TASKS: dict = {}
_KEYS: dict = {}


class Missing(Exception):
    """A decision needs a run that is not there yet."""


def _load(data: str) -> None:
    global _TASKS, _KEYS
    os.environ["DB_BAHN_DATA"] = data
    _TASKS = {t["id"]: t for t in json.loads((Path(data) / "tasks.json").read_text(encoding="utf-8"))}
    _KEYS = json.loads((Path(data) / "answer_keys.json").read_text(encoding="utf-8"))


def regrade(line: str) -> tuple[str, list[str], list[str], str] | None:
    """(record with its new score, facts missing before, facts missing now, answer), or None if `communicate` is as before."""
    from evaluation.trajectory_reward import _answer_text, _flat, missing_facts, score_trajectory
    from sdg_pipeline.db_bahn.choices import resolve
    r = json.loads(line)
    if r.get("split") != "dev":
        raise ValueError("only dev runs may be graded here")      # a SystemExit would hang the pool
    old = r["score"].get("components") or {}
    if "communicate" not in old:           # the verifier could not judge this run at all
        return None
    task, key = _TASKS[r["task_id"]], _KEYS[r["task_id"]]
    need = (resolve(r["messages"], key, task)[1].get("evaluation_criteria") or {}).get("communicate_info") or []
    text = _answer_text(r["messages"])
    now = missing_facts(need, text)
    if old["communicate"] == (not now):
        return None
    new = score_trajectory(task, r["messages"], key, cut_off=bool(r.get("truncated")))
    other = {k for k in {*old, *new["components"]} - {"communicate"} if old.get(k) != new["components"].get(k)}
    if other or new["components"]["communicate"] != (not now):
        raise ValueError(f"{r['task_id']}: also differs in {sorted(other)}. Is this the pool and the version of the runs?")
    before = [f for f in need if _flat(f) not in _flat(text)]
    r["score"] = new
    return json.dumps(r, ensure_ascii=False), before, now, text


def regrade_run(work: Path, name: str, pool, keys: dict) -> tuple[list[dict], list[dict], list[tuple]]:
    """(stored rows, new rows, what changed) of one setting."""
    old = json.loads((work / "rows" / f"{name}.json").read_text(encoding="utf-8"))
    with open(work / "runs" / f"{name}.jsonl", encoding="utf-8") as f:
        changed = [x for x in pool.imap(regrade, (line for line in f if line.strip()), chunksize=8) if x]
    if not changed:
        return old, old, []
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "changed.jsonl"
        p.write_text("".join(x[0] + "\n" for x in changed), encoding="utf-8")
        new = {(r["task_id"], r["sample"]): r for r in rules.load_run(p, keys)}
    rows = [new.get((r["task_id"], r["sample"]), r) for r in old]
    was = {(r["task_id"], r["sample"]): r["solved"] for r in old}
    return old, rows, [(i, was[i], new[i]["solved"], *x[1:]) for i, x in zip(new, changed, strict=True)]


def plain_of(name: str) -> str:
    model, sampling, _ = name.split("_", 2)
    return f"{model}_{sampling}_plain" if not name.endswith("_plain") else f"{model}_{rules.DEFAULT_SAMPLING}_plain"


def comparisons(both: dict[str, dict[str, list[dict]]], goal: dict[str, bool], n_boot: int) -> list[str]:
    out = [f"{'solved, percent':<36}{'runs':>6}{'old':>7}{'new':>7}"]
    for n in both["new"]:
        old, new = (100 * sum(r["solved"] for r in both[w][n]) / len(both[w][n]) for w in ("old", "new"))
        out.append(f"{n:<36}{len(both['new'][n]):>6}{old:>7.1f}{new:>7.1f}")
    out += ["", "difference to the plain harness, same tickets and seeds (other temperatures: to plain at 0.6)"]
    for n in both["new"]:
        base = plain_of(n)
        if base == n or base not in both["new"]:
            continue
        for w in ("old", "new"):
            c = rules.compare(both[w][base], both[w][n], n_boot)
            ok, why = rules.adopt(c)
            reference = n.split("_", 2)[2] in rules.REFERENCES
            verdict = ("reference run, cannot be adopted" if reference else "a sampling, own rule below" if n.endswith("_plain")
                       else "rule met" if ok else f"rule not met: {why}")
            out.append(f"{n if w == 'old' else '':<36}{w}  {rules._diff(c['task_success']):<22}{c['k']} runs  {verdict}")
        for label, keep in (("detailed tickets", False), ("goal-only tickets", True)):
            a, b = ([r for r in both["new"][x] if goal[r["task_id"]] == keep] for x in (base, n))
            if a and b:
                out.append(f"{'':<36}new  {rules._diff(rules.compare(a, b, n_boot)['task_success']):<22}{label} only")
    return out


def decisions(a: argparse.Namespace, rows: dict[str, list[dict]], folder: Path) -> list[str]:
    """What the script of the main run decides from these rows, as far as the runs it needs are there."""
    lab, out = object.__new__(Lab), []
    lab.a, lab.work, lab.stage, lab.ids, lab.rows = a, folder, "", [], {}

    def run(model, sampling, changes=(), k=0):
        name = lab.name(model, sampling, tuple(changes))
        if name not in rows:
            raise Missing(name)
        return rows[name]
    lab.run, lab.say = run, out.append
    try:
        lab.select()
    except Missing as e:
        out.append(f"open: the next step needs the run {e}, which is not there")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True, help="work folder of the selection or the follow-up; it is only read")
    ap.add_argument("--out", help="also write the new rows here (another folder)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--examples", type=int, default=6, help="changed answers to print, picked by position")
    a = ap.parse_args()
    work = Path(a.work).resolve()
    if a.out and Path(a.out).resolve() == work:
        ap.error("--out must be another folder than --work")
    settings = argparse.Namespace(**json.loads((work / "settings.json").read_text(encoding="utf-8")))
    os.environ["DB_BAHN_DATA"] = data = str(Path(settings.data).resolve())
    keys = json.loads((Path(data) / "answer_keys.json").read_text(encoding="utf-8"))
    names = [p.stem for p in sorted((work / "rows").glob("*.json")) if (work / "runs" / f"{p.stem}.jsonl").exists()]
    both: dict[str, dict] = {"old": {}, "new": {}}
    changes = []
    with Pool(a.workers, _load, (data,)) as pool:
        for n in names:
            print(f"grading {n}", file=sys.stderr, flush=True)
            both["old"][n], both["new"][n], changed = regrade_run(work, n, pool, keys)
            changes += [(n, *c) for c in changed]
    print(f"regraded {work}: {sum(map(len, both['new'].values()))} runs, the answer check changed in {len(changes)}")
    print("\n".join(["", *comparisons(both, {k: v["goal_only"] for k, v in keys.items()}, settings.n_boot)]))

    # c: name, (ticket, run), solved before, solved now, facts missing before, facts missing now, answer
    gained = [c for c in changes if not c[5]]
    lost = [c for c in changes if c[5]]
    print(f"\nanswers accepted now: {len(gained)}, of these solved now {sum(c[3] for c in gained)}"
          f"\nanswers rejected now: {len(lost)}, of these solved before {sum(c[2] for c in lost)}")
    for title, group, at in (("accepted now, fact", gained, 4), ("rejected now, fact", lost, 5)):
        count = Counter(re.sub(r"\d+", "N", f) for c in group for f in c[at])
        print("\n".join(f"  {title:<20}{f:<32}{n:>5}" for f, n in count.most_common(12)))
        for c in group[::max(1, len(group) // a.examples)][:a.examples]:
            answer = " ".join(c[6].split()).encode("ascii", "replace").decode()
            print(f"  e.g. {c[0]} {c[1][0]} run {c[1][1]}: {'; '.join(c[at])} | {answer[-300:]}")

    if any(n.endswith(f"_{rules.NO_THINKING}") for n in names):        # the main run; the follow-up has no stages of its own here
        for w in ("old", "new"):
            with tempfile.TemporaryDirectory() as tmp:
                print("\n".join([f"\ndecisions of the main run, {w} answer check", *(f"  {x}" for x in decisions(settings, both[w], Path(tmp)))]))
    if a.out:
        out = Path(a.out).resolve()
        (out / "rows").mkdir(parents=True, exist_ok=True)
        for n, rows in both["new"].items():
            write_atomic(out / "rows" / f"{n}.json", json.dumps(rows, ensure_ascii=False))
        print(f"\nnew rows: {out / 'rows'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

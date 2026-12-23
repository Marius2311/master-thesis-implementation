"""
ops/harness_followup.py
=======================
One follow-up to the harness selection (docs/harness-selection.md, §5): two changes that each missed the bar, but looked
helpful, are tested together. Started by ops/smoke/harness_followup.sh.

    python ops/harness_followup.py --main MAIN_WORK --work WORK --data POOL --student M --teacher M --vllm .../bin/vllm

Waits until the main run in MAIN_WORK is finished; only reads there. Then:
  1. reference = the setup the main run chose (possibly the plain harness), and the same with both changes, K_FOLLOWUP fresh
     runs per ticket each. Fresh seeds, because the two changes were picked for their results under the old ones.
  2. the unchanged adoption rule on the two together. Not adopted: finished.
  3. adopted: each of the two alone, and the unchanged elimination rule. A change that is left alone must pass the
     adoption rule itself, otherwise both stay.
  4. the large model with the new setup, compared with its plain runs of the main run (same seeds as there).

Continues when started again. WORK/progress.txt, WORK/report.md, WORK/chosen.json; send back WORK/harness_results.tgz
"""

from __future__ import annotations

import fcntl
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from evaluation import harness_selection as S  # noqa: E402
from ops.harness_selection import K_TEACHER, SEED, Lab, Stop, arguments, start, version, write_atomic  # noqa: E402

PAIR = ("plan_status", "final_check")
K_FOLLOWUP = 8            # simulated: a true gain of 4 points is found in about 85% of cases, 5 points in 97%
FOLLOWUP_SEED = 43


def finished(main: Path) -> bool:
    """The main run has written its result and holds its lock no longer (it has stopped its server)."""
    if not (main / "result.json").exists() or not (main / "chosen.json").exists() or not (main / ".lock").exists():
        return False
    with open(main / ".lock") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except OSError:
            return False
    return True


def ordered(changes) -> tuple[str, ...]:
    return tuple(c for c in S.CANDIDATES if c in changes)


def follow_up(lab: Lab, main: Path, k: int) -> dict:
    a, chosen = lab.a, json.loads((main / "chosen.json").read_text(encoding="utf-8"))
    sampling, before = chosen["sampling"], ordered(chosen["changes"])
    pair = tuple(c for c in PAIR if c not in before)
    if len(pair) < 2:
        raise Stop(f"the main run already adopted one of {PAIR}, so there is nothing left to test together")
    lab.stage = f"follow-up 1 of 2: {' + '.join(pair)} against the chosen setup"
    lab.seed = FOLLOWUP_SEED

    def run(changes):
        return lab.run(a.student, sampling, ordered(before + tuple(changes)), k)
    base, both = run(()), run(pair)
    cmp = S.compare(base, both, a.n_boot)
    ok, why = S.adopt(cmp)
    lab.say(f"{' + '.join(pair)}: {'ADOPTED' if ok else 'not adopted'} ({why})")
    out = {"reference": {"sampling": sampling, "changes": list(before)}, "pair": list(pair), "k": k, "adopted": ok, "why": why,
           "against_reference": cmp, "combination": [], "singles": {}, "teacher": None}
    added: tuple[str, ...] = ()
    if ok:
        added, out["combination"] = S.combine(list(pair), run, base, a.n_boot)
        out["singles"] = {c: S.compare(base, run((c,)), a.n_boot) for c in pair}
        if len(added) < len(pair) and not S.adopt(out["singles"][added[0]])[0]:
            out["combination"].append({"set": list(pair), "dropped": None, "why": f"{added[0]} alone misses the adoption rule, so both stay"})
            added = pair
    final = ordered(before + added)
    out["chosen"] = {"sampling": sampling, **S.SAMPLINGS[sampling], "top_p": 0.95, "top_k": 20, "changes": list(final),
                     "rollout_flags": S.rollout_flags(sampling, final)}
    write_atomic(lab.work / "chosen.json", json.dumps(out["chosen"], indent=1))
    lab.say(f"chosen setup: sampling {sampling}, changes: {', '.join(final) or 'none'}")
    if added:
        lab.stage, lab.seed = "follow-up 2 of 2: the large model", SEED
        plain = json.loads((main / "rows" / f"{lab.name(a.teacher, S.DEFAULT_SAMPLING, ())}.json").read_text(encoding="utf-8"))
        cmp = S.compare(plain, lab.run(a.teacher, sampling, final, K_TEACHER), a.n_boot)
        passed, why = S.teacher_check(cmp)
        out["teacher"] = {"passed": passed, "why": why, "against_plain": cmp}
        lab.say(f"large model: {'no harm' if passed else 'TO DECIDE BY HAND'} ({why})")
    return out


def report(lab: Lab, res: dict) -> None:
    s, before = res["reference"]["sampling"], res["reference"]["changes"]

    def name(extra=()):
        return lab.name(lab.a.student, s, ordered(tuple(before) + tuple(extra)))
    lines = [("reference: " + (", ".join(before) or "plain harness"), name(), None, ""),
             (" + ".join(res["pair"]), name(res["pair"]), name(), "adopted" if res["adopted"] else res["why"])]
    lines += [(f"{c} alone", name((c,)), name(), "") for c in res["singles"]]
    md = ["# Follow-up of the harness selection", "", f"Version: {(lab.work / 'version.txt').read_text().strip()}", "",
          f"**Chosen:** sampling {s}; changes: {', '.join(res['chosen']['changes']) or 'none'}."]
    if res["teacher"]:
        md.append(f"**Large model:** {'no harm' if res['teacher']['passed'] else 'to decide by hand'} ({res['teacher']['why']}).")
    md += ["", f"A second test of two changes that missed the bar alone, with {res['k']} fresh runs per ticket on the same dev tickets.",
           "", S.table(lab.rows, lines, lab.a.n_boot), ""]
    md += [f"- {', '.join(x['set'])}: " + (f"dropped {x['dropped']}" if x["dropped"] else "kept") + f" ({x['why']})" for x in res["combination"]]
    write_atomic(lab.work / "result.json", json.dumps(res, indent=1, ensure_ascii=False))
    write_atomic(lab.work / "report.md", "\n".join(md) + "\n")


def main() -> int:
    ap = arguments(__doc__)
    ap.add_argument("--main", required=True, help="work folder of the main run; it is only read")
    ap.add_argument("--k", type=int, default=K_FOLLOWUP)
    a = ap.parse_args()
    main_work, work = Path(a.main).resolve(), Path(a.work).resolve()
    if main_work == work:
        ap.error("--work must be another folder than --main")
    work.mkdir(parents=True, exist_ok=True)
    now = f"{version(Path(a.data), a)} runs {a.k}"
    pool = now.split(" pool ")[1].split()[0]
    if f" pool {pool} " not in (main_work / "version.txt").read_text():
        print("the task pool is not the one of the main run")
        return 1
    lab = start(a, work, now)
    if lab is None:
        return 1
    lab.say(f"start: {now}; waiting for the main run in {main_work}")
    lab.stage = "waiting for the main run"
    while not finished(main_work):
        lab.progress("the follow-up starts by itself when the main run is finished")
        time.sleep(max(a.poll, 1) * 4)
    try:
        res = follow_up(lab, main_work, a.k)
        report(lab, res)
        lab.pack()
        lab.stage = "finished"
        lab.progress(f"send back {work / 'harness_results.tgz'}")
        lab.say(f"ALL DONE - send back {work / 'harness_results.tgz'}")
        return 0
    except Stop as e:
        lab.stop_server()
        lab.pack()
        lab.progress(f"STOPPED: {e}")
        lab.say(f"STOPPED: {e}. Start the same command again to continue; if it stops again, send back {work / 'harness_results.tgz'}")
        return 1
    finally:
        lab.stop_server()


if __name__ == "__main__":
    sys.exit(main())

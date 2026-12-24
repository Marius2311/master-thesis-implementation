"""
ops/prompt_round.py
===================
The one round of new system prompts, crossed with two aids that each missed the bar in the main run but looked helpful
(docs/harness-selection.md, §5; decided by Marius on 23.12.2026). Started by ops/smoke/prompt_round.sh. The rules below were
fixed before the first run.

    python ops/prompt_round.py --main MAIN --work WORK --data POOL --student M --teacher M --vllm .../bin/vllm

Waits until the main run is finished (or has stopped after its decisions on the small model); only reads there. Its runs are
graded again with the current answer check, so every number here comes from the same verifier. "Old" is the setup the main run
chose. Then, the most important runs first:
  1. choice        each variant of agent_format/prompt_variants.py, 3 runs per ticket with seeds of its own. A variant that breaks
                   a limit (false alarms, detection, tokens) against the old prompt is out. The one that solves most goes on.
  2. two by two    the old and the chosen prompt, each without and with plan_status + final_check, 8 runs per ticket, the same
                   fresh seeds in all four cells. Rules:
                   a. the prompt is adopted under the unchanged adoption rule, new against old, both without the two aids;
                   b. the two aids are judged within the prompt that a. leaves, under the same rule. If adopted, each also
                      runs alone, and one whose removal costs less than 2 points goes. The one that is left must pass the
                      adoption rule alone, otherwise both stay;
                   c. if neither a. nor b. adopts anything, prompt and aids together are judged once against old.
  3. large model   the final setup against its plain runs of the main run.
  4. reference     the plain loop without plan and checks (react), with the environment section if the final prompt has it.
                   It decides nothing; --no-react leaves it out. Report and chosen setup are complete before it starts.

Continues when started again. WORK/progress.txt, WORK/report.md, WORK/chosen.json; send back WORK/harness_results.tgz
"""

from __future__ import annotations

import fcntl
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from agent_format.prompt_variants import ENVIRONMENT_BLOCK, VARIANTS, WORK_BLOCK  # noqa: E402
from evaluation import harness_selection as S  # noqa: E402
from ops.harness_selection import K, K_TEACHER, SEED, Lab, Stop, arguments, start, version, write_atomic  # noqa: E402

PAIR = ("plan_status", "final_check")
K_CELL = 8                # simulated: a true gain of 4 points is found in about 90% of cases, 5 points in 99%
ROUND = ("prompt_A", "prompt_B", "prompt_C")      # the others came later (ops/plan_first.py)
CELL_SEED, CHOICE_SEED = 43, 44      # not the seeds of the main run: prompts and aids were picked for their results there


def ready(main: Path) -> bool:
    """The main run has chosen for the small model and holds its lock no longer (its server is stopped then). If it stopped
    during the large model, nothing here needs what is missing."""
    if not (main / "chosen.json").exists() or not (main / ".lock").exists():
        return False
    with open(main / ".lock") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except OSError:
            return False
    return True


def ordered(changes) -> tuple[str, ...]:
    return tuple(c for c in (*VARIANTS, *S.CANDIDATES) if c in changes)


def judge_pair(run, pair: tuple[str, ...], n_boot: int, say) -> dict:
    """Two changes together under the adoption rule, then the elimination; run(extra changes) -> rows. `added` = what stays."""
    base, both = run(()), run(pair)
    cmp = S.compare(base, both, n_boot)
    ok, why = S.adopt(cmp)
    say(f"{' + '.join(pair)}: {'ADOPTED' if ok else 'not adopted'} ({why})")
    out = {"pair": list(pair), "adopted": ok, "why": why, "against_reference": cmp, "combination": [], "singles": {}, "added": ()}
    if ok:
        out["added"], out["combination"] = S.combine(list(pair), run, base, n_boot)
        out["singles"] = {c: S.compare(base, run((c,)), n_boot) for c in pair}
        if len(out["added"]) < len(pair) and not S.adopt(out["singles"][out["added"][0]])[0]:
            out["combination"].append({"set": list(pair), "dropped": None,
                                       "why": f"{out['added'][0]} alone misses the adoption rule, so both stay"})
            out["added"] = pair
    return out


class PromptLab(Lab):
    """The runs of the choice carry `_choice` in their name, because the chosen variant runs again with other seeds."""
    choosing = False

    def name(self, model, sampling, changes):
        return super().name(model, sampling, changes) + ("_choice" if self.choosing else "")

    def run(self, model, sampling, changes=(), k=K):
        rows, runs = super().run(model, sampling, changes, k), self.work / "runs" / f"{self.name(model, sampling, changes)}.jsonl"
        if runs.exists():       # the regraded runs of the main run lie elsewhere
            with open(runs, encoding="utf-8") as f:
                prompt = json.loads(f.readline())["messages"][0]["content"]
            parts = {p for v in changes for p in VARIANTS.get(v, ())}
            if (WORK_BLOCK in prompt, ENVIRONMENT_BLOCK in prompt) != ("work" in parts, "environment" in parts):
                raise Stop(f"{runs.stem}: the model did not get the prompt this run is about")
        return rows


def regraded(source: Path, names: list[str], target: Path, data: Path, keys: dict) -> None:
    """Rows of finished runs of another folder under the current verifier, stored in `target`."""
    from ops.regrade_runs import _load, regrade_run
    target.mkdir(parents=True, exist_ok=True)
    with Pool(4, _load, (str(data),)) as pool:
        for n in names:
            if not (target / f"{n}.json").exists():
                write_atomic(target / f"{n}.json", json.dumps(regrade_run(source, n, pool, keys)[1], ensure_ascii=False))


def choose(old: list[dict], runs: dict[str, list[dict]], n_boot: int) -> tuple[str, dict]:
    """The variant that solves most among those that keep the limits; if none does, among all. At a tie the first one."""
    out = {}
    for v, rows in runs.items():
        c = S.compare(old, rows, n_boot)
        out[v] = {"solved": c["task_success"]["cand"], "limits_broken": S.broken_limits(c)}
    allowed = [v for v in runs if not out[v]["limits_broken"]] or list(runs)
    return max(allowed, key=lambda v: out[v]["solved"]), out


def interaction(cells: dict[str, list[dict]], n_boot: int) -> dict:
    """How much more the two aids gain with the new prompt than with the old one, in shares of solved runs. The mean of two
    cells against the mean of the other two is half of it."""
    d = S.difference(S._pairs(cells["old+aids"] + cells["new"], "task_success"),
                     S._pairs(cells["new+aids"] + cells["old"], "task_success"), n_boot)["task_success"]
    return {"diff": 2 * d["diff"], "ci95": [2 * x for x in d["ci95"]] if d["ci95"] else None}


def prompt_round(lab: Lab, reference: dict, main_old: list[dict], main_large: list[dict] | None, k: int) -> dict:
    a, sampling, before = lab.a, reference["sampling"], tuple(reference["changes"])

    def run(changes=(), runs=k):
        return lab.run(a.student, sampling, ordered((*before, *changes)), runs)
    lab.stage, lab.seed, lab.choosing = "stage 1: the best of the new prompts", CHOICE_SEED, True
    best, choice = choose(main_old, {v: run((v,), K) for v in ROUND}, a.n_boot)
    lab.choosing = False
    lab.say(f"goes on: {best} (" + ", ".join(f"{v} {c['solved']:.1%}" for v, c in choice.items()) + ")")

    lab.stage, lab.seed = f"stage 2: {best} and the old prompt, each without and with {' + '.join(PAIR)}", CELL_SEED
    cells = {"old": run(), "new": run((best,))}
    cmp = S.compare(cells["old"], cells["new"], a.n_boot)
    ok, why = S.adopt(cmp)
    lab.say(f"{best}: {'ADOPTED' if ok else 'not adopted'} ({why})")
    prompt = (best,) if ok else ()
    cells |= {"new+aids": run((best, *PAIR)), "old+aids": run(PAIR)}
    lab.stage += "; the two aids alone, if needed"
    pair = judge_pair(lambda changes: run((*prompt, *changes)), PAIR, a.n_boot, lab.say)
    added = (*prompt, *pair.pop("added"))
    together = None
    if not added:
        c = S.compare(cells["old"], cells["new+aids"], a.n_boot)
        both, reason = S.adopt(c)
        together = {"adopted": both, "why": reason, "against_old": c}
        added = (best, *PAIR) if both else ()
        lab.say(f"{best} and both aids together: {'ADOPTED' if both else 'not adopted'} ({reason})")
    final = ordered((*before, *added))
    out = {"reference": reference, "k": k, "choice": choice, "best": best, "prompt": {"adopted": ok, "why": why, "against_old": cmp},
           "pair_within": best if ok else "old prompt", "pair": pair, "together": together, "interaction": interaction(cells, a.n_boot),
           "large_model": None, "chosen": {"sampling": sampling, **S.SAMPLINGS[sampling], "top_p": 0.95, "top_k": 20,
                                           "changes": list(final), "rollout_flags": S.rollout_flags(sampling, final)}}
    lab.say(f"chosen setup: sampling {sampling}, changes: {', '.join(final) or 'none'}")
    if added:
        lab.stage, lab.seed = "stage 3: the large model", SEED
        main_large = main_large or lab.run(a.teacher, S.DEFAULT_SAMPLING, (), K_TEACHER)
        c = S.compare(main_large, lab.run(a.teacher, sampling, final, K_TEACHER), a.n_boot)
        passed, why = S.teacher_check(c)
        out["large_model"] = {"passed": passed, "why": why, "against_plain": c}
        lab.say(f"large model: {'no harm' if passed else 'TO DECIDE BY HAND'} ({why})")
    write_atomic(lab.work / "chosen.json", json.dumps(out["chosen"], indent=1))
    return out


def react_changes(chosen: list[str]) -> tuple[str, ...]:
    """The plain loop knows the environment if the final prompt explains it, so only planning and checking differ."""
    return ("prompt_B", "react") if any("environment" in VARIANTS.get(c, ()) for c in chosen) else ("react",)


def report(lab: Lab, res: dict, goal: dict[str, bool], react: str | None) -> str:
    s, before, best, a = res["reference"]["sampling"], tuple(res["reference"]["changes"]), res["best"], lab.a

    def name(*changes):
        return lab.name(a.student, s, ordered((*before, *changes)))
    old, new = name(), name(best)
    lines = [("old prompt", old, None, ""), ("old prompt, both aids", name(*PAIR), old, ""),
             (best, new, old, "adopted" if res["prompt"]["adopted"] else res["prompt"]["why"]), (f"{best}, both aids", name(best, *PAIR), old, "")]
    within = (best,) if res["prompt"]["adopted"] else ()
    lines += [(f"{', '.join((*within, c))} alone", name(*within, c), old, "") for c in res["pair"]["singles"]]
    if react:
        lines.append((react.split("_", 2)[2] + " (reference)", react, old, "cannot be adopted"))
    chosen = res["chosen"]["changes"]
    md = ["# Prompt round", "", f"Version: {(lab.work / 'version.txt').read_text().strip()}", "",
          f"**Chosen:** sampling {s}; changes: {', '.join(chosen) or 'none, the old prompt and the plain harness stay'}."]
    if res["large_model"]:
        md.append(f"**Large model:** {'no harm' if res['large_model']['passed'] else 'to decide by hand'} ({res['large_model']['why']}).")
    md += ["", f"## Choice of the prompt ({K} runs per ticket, own seeds)", "", "| Prompt | Solved | Limits broken |", "|---|---|---|"]
    md += [f"| {v} | {c['solved']:.1%} | {'; '.join(c['limits_broken']) or 'none'} |" for v, c in res["choice"].items()]
    md += ["", f"## Prompt and aids ({res['k']} runs per ticket, same seeds; differences to the old prompt without aids)", "",
           S.table(lab.rows, lines, a.n_boot), "", "| Comparison, points solved | All tickets | Detailed | Goal only |", "|---|---|---|---|"]
    pairs = [("new prompt, without aids", old, new), ("new prompt, with both aids", name(*PAIR), name(best, *PAIR)),
             ("both aids, old prompt", old, name(*PAIR)), ("both aids, new prompt", new, name(best, *PAIR))]
    if react:
        pairs += [("chosen setup minus react", react, name(*chosen))]
    for label, x, y in pairs:
        cells = [S._diff(S.compare(*([r for r in lab.rows[n] if keep is None or goal[r["task_id"]] == keep] for n in (x, y)),
                                   a.n_boot)["task_success"]) for keep in (None, False, True)]
        md.append(f"| {label} | {' | '.join(cells)} |")
    md += ["", f"The aids gain {S._diff(res['interaction'])} points more with the new prompt than with the old one.", "",
           f"Both aids within {res['pair_within']}: {'adopted' if res['pair']['adopted'] else 'not adopted'} ({res['pair']['why']})."]
    md += [f"- {', '.join(x['set'])}: " + (f"dropped {x['dropped']}" if x["dropped"] else "kept") + f" ({x['why']})" for x in res["pair"]["combination"]]
    if res["together"]:
        md.append(f"Prompt and aids together: {'adopted' if res['together']['adopted'] else 'not adopted'} ({res['together']['why']}).")
    write_atomic(lab.work / "result.json", json.dumps(res, indent=1, ensure_ascii=False))
    write_atomic(lab.work / "report.md", "\n".join(md) + "\n")
    return "\n".join(md)


def main() -> int:
    ap = arguments(__doc__)
    ap.add_argument("--main", required=True, help="work folder of the main run; it is only read")
    ap.add_argument("--k", type=int, default=K_CELL, help="runs per ticket in the four cells and the reference run")
    ap.add_argument("--no-react", action="store_true", help="leave out the last stage, the reference run")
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
    lab = start(a, work, now, PromptLab)
    if lab is None:
        return 1
    lab.say(f"start: {now}; waiting for the main run in {main_work}")
    lab.stage = "waiting for the main run"
    while not ready(main_work):
        lab.progress("the prompt round starts by itself when the main run is finished")
        time.sleep(max(a.poll, 1) * 4)
    try:
        chosen = json.loads((main_work / "chosen.json").read_text(encoding="utf-8"))
        reference = {"sampling": chosen["sampling"], "changes": chosen["changes"]}
        if set(PAIR) & set(reference["changes"]):
            raise Stop(f"the main run already adopted one of {PAIR}, so the plan has to change")
        old = lab.name(a.student, reference["sampling"], ordered(reference["changes"]))
        large = lab.name(a.teacher, S.DEFAULT_SAMPLING, ())
        there = [n for n in (old, large) if (main_work / "rows" / f"{n}.json").exists()]
        lab.say(f"grading runs of the main run again: {', '.join(there)}")
        regraded(main_work, there, work / "main_rows", lab.data, lab.keys)
        from_main = {n: json.loads((work / "main_rows" / f"{n}.json").read_text(encoding="utf-8")) for n in there}
        res = prompt_round(lab, reference, from_main[old], from_main.get(large), a.k)
        goal = {t: key["goal_only"] for t, key in lab.keys.items()}
        report(lab, res, goal, None)
        lab.pack()
        lab.say("the decisions are made; what follows is only a reference run" if not a.no_react else "the decisions are made")
        react = None
        if not a.no_react:
            lab.stage, lab.seed = "stage 4: reference run without plan and checks (decides nothing)", CELL_SEED
            changes = react_changes(res["chosen"]["changes"])
            lab.run(a.student, reference["sampling"], changes, a.k)
            react = lab.name(a.student, reference["sampling"], changes)
        print(report(lab, res, goal, react), flush=True)
        lab.pack()
        lab.stage = "finished"
        lab.progress(f"result: {work / 'report.md'}")
        lab.say(f"ALL DONE - copy {work / 'report.md'}")
        return 0
    except Stop as e:
        lab.stop_server()
        lab.pack()
        lab.progress(f"STOPPED: {e}")
        lab.say(f"STOPPED: {e}. Start the same command again to continue")
        return 1
    finally:
        lab.stop_server()


if __name__ == "__main__":
    sys.exit(main())

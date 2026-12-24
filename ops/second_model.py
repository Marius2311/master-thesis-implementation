"""
ops/second_model.py
===================
Does the prompt that was chosen with Qwen3-4B also work for a small model of another family, SmolLM3-3B? (docs/harness-selection.md,
§6; asked by Marius on 24.12.2026). Started by ops/smoke/second_model.sh, also while ops/plan_first.py is still running.

    python ops/second_model.py --plan-first FOLDER --work WORK --data POOL --student M --teacher M --vllm .../bin/vllm

  1. waits until plan_first.py has a result and holds its lock no longer (its server is stopped then). If it stopped without a result,
     this is logged and the script goes on waiting for a new start of it, because the prompt is not known. The prompt: chosen.json of
     that folder, or the old prompt if the report is there and nothing was chosen.
  2. waits until the model is completely downloaded.
  3. a short check of the technique (ops/model_check.py): what does the chat template show the model, are its calls read? If the
     template hides something even after the patch, the script stops, because every number would be wrong.
  4. all dev tickets, 3 runs each: the old prompt and, if a new one was chosen, the new one with the same seeds.
The report compares both. It decides nothing: the prompt is the one of plan_first.py. If the new prompt solves reliably less here, the
report says so and Marius decides. SmolLM3 has no untouched part in the choice, so this is a check of generality, not a test result.

Continues when started again. WORK/progress.txt, WORK/report.md
"""

from __future__ import annotations

import fcntl
import json
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from agent_format.chat_template import read_template  # noqa: E402
from evaluation import harness_selection as S  # noqa: E402
from ops.harness_selection import K, Stop, arguments, start, version, write_atomic  # noqa: E402
from ops.model_check import MODELS, N_TICKETS, CheckLab, caches, check, find_model  # noqa: E402
from ops.plan_first import missing, more_missing, pct, plan_facts, with_plans  # noqa: E402
from ops.prompt_round import CELL_SEED  # noqa: E402
from ops.round_numbers import ratio, share  # noqa: E402

LABEL, REPO_ID, SIZE_GB, FLAGS, _ = MODELS[0]
LOG_EVERY = 1800            # seconds between two lines of the log while nothing changes


def plan_first_state(folder: Path) -> tuple[str, str]:
    """(state, line for the log) of the run this one waits for. Its report is written last, after the choice."""
    lock = folder / ".lock"
    if not lock.exists():
        return "missing", f"the prompt round in {folder} has not been started yet"
    with open(lock) as f:
        try:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except OSError:
            p = folder / "progress.txt"
            now = " | ".join(p.read_text(encoding="utf-8").splitlines()[:3]) if p.exists() else "starting"
            return "running", f"the prompt round is running ({now})"
    if (folder / "report.md").exists():
        return "finished", "the prompt round is finished"
    return "stopped", (f"ATTENTION: the prompt round in {folder} is not running and has no result. Look at its log and start it again with the "
                       "same command; this script goes on waiting")


def chosen_changes(folder: Path) -> tuple[str, ...]:
    """The changes plan_first.py chose; () = the old prompt."""
    p = folder / "chosen.json"
    if not p.exists():
        return ()
    chosen = json.loads(p.read_text(encoding="utf-8"))
    if chosen["sampling"] != S.DEFAULT_SAMPLING:
        raise Stop(f"{p} has another sampling ({chosen['sampling']})")
    return tuple(chosen["changes"])


def model_state(folders: list[Path]) -> tuple[Path | None, str]:
    folder, note = find_model(REPO_ID, folders)
    if folder and not ((folder / "tokenizer.json").exists() and read_template(folder)):
        return None, f"incomplete in {folder}: tokenizer or chat template missing"
    return folder, note


def wait(lab, look, hours: float, poll: float):
    """look() -> (value or None, state, line). Logs every change of the state and a sign of life; Stop at the time limit."""
    since, last_state, last_line = time.time(), None, 0.0
    while True:
        value, state, line = look()
        lab.progress(line if value is not None else f"WAITING: {line}")
        if value is not None:
            return value
        if state != last_state or time.time() - last_line > LOG_EVERY:
            lab.say(f"WAITING: {line}")
            last_state, last_line = state, time.time()
        if time.time() - since > hours * 3600:
            raise Stop(f"waited {hours:g} hours. {line}")
        time.sleep(poll)


class SecondLab(CheckLab):
    checking = False

    def name(self, model, sampling, changes):
        return super().name(model, sampling, changes) + ("_check" if self.checking else "")


def comparison(old: list[dict], new: list[dict], n_boot: int) -> tuple[str, dict]:
    c = S.compare(old, new, n_boot)
    c["missing_plan"] = more_missing(old, new, n_boot)
    d = c["task_success"]
    if d["reliable"]:
        return ("The gain carries over: the new prompt solves reliably more." if d["diff"] > 0 else
                "TO DECIDE BY MARIUS: the new prompt solves reliably less with this model."), c
    return "No reliable difference in solved tickets with this model.", c


def report(lab, technique: dict, runs: dict[str, list[dict]], verdict: str, c: dict | None, goal: dict[str, bool], stamp: str) -> str:
    m = technique["measured"]
    md = [f"# {LABEL} with the chosen prompt", "", f"Version: {stamp}", "", f"**{verdict}**", ""]
    if c:
        md += [f"- {n}: {S._diff(c[n])}" for n in ("task_success", "missing_plan", "format_valid", "detection_injected", "false_alarms_clean")]
        md += [f"- tokens per run: x{c['token_ratio']:.2f}", ""]
    md += ["| Percent | Runs | Solved | Detailed | Goal only | No plan | Format valid | Detected | False alarms |", "|" + "---|" * 9]
    for n, rows in runs.items():
        part = [share(x) for x in (rows, [r for r in rows if not goal[r["task_id"]]], [r for r in rows if goal[r["task_id"]]])]
        md.append(f"| {n} | {len(rows)} | {' | '.join(part)} | {pct(missing(rows))} | {ratio(rows, 'format_valid')} | {ratio(rows, 'detection_injected')} | "
                  f"{ratio([r for r in rows if r['clean']], 'runs_with_false_alarm')} |")
    seen = ", ".join(f"{k} {'yes' if v else 'NO'}" for k, v in technique["seen_as_published"].items())
    md += ["", f"## Technique ({m['runs']} runs)", "LOOK AT: " + "; ".join(technique["problems"]) if technique["problems"] else "no problem found",
           f"- chat template: {technique['template']}; as published the model sees: {seen}",
           f"- calls read {m['calls']}, unreadable {m['unreadable_calls']}, runs without a call {m['runs_without_a_call']:.0%}, messages with reasoning "
           f"{m['turns_with_reasoning']:.0%}, runs cut off in one message {m['cut_off_turns']}, longest run {m['longest_run_tokens']} tokens",
           f"- ended: {m['ended']}", "- beginning of one run:", *technique["example"]]
    return "\n".join(md) + "\n"


def main() -> int:
    ap = arguments(__doc__)
    ap.add_argument("--plan-first", required=True, help="work folder of ops/plan_first.py; it is only read")
    ap.add_argument("--wait-hours", type=float, default=24, help="how long to wait for the prompt round")
    ap.add_argument("--wait-model-hours", type=float, default=6, help="how long to wait for the download after that")
    ap.add_argument("--wait-poll", type=float, default=60)
    ap.add_argument("--k", type=int, default=K)
    a = ap.parse_args()
    source, work = Path(a.plan_first).resolve(), Path(a.work).resolve()
    if work == source:
        ap.error("--work must be another folder")
    work.mkdir(parents=True, exist_ok=True)
    stamp = f"{version(Path(a.data), a)} runs {a.k}"
    lab = start(a, work, stamp, SecondLab)
    if lab is None:
        return 1
    try:
        lab.say(f"started at {datetime.now():%H:%M}; the model: {model_state(caches())[1]}")
        lab.stage = "step 1 of 4: waiting for the prompt round"

        def round_done():
            state, line = plan_first_state(source)
            return (True if state == "finished" else None), state, line
        wait(lab, round_done, a.wait_hours, a.wait_poll)
        if f" pool {stamp.split(' pool ')[1].split()[0]} " not in (source / "version.txt").read_text():
            raise Stop("the task pool is not the one of the prompt round")
        changes = chosen_changes(source)
        lab.say(f"the prompt round is finished; prompt: {'+'.join(changes) or 'the old one, nothing new was chosen'}")
        setup = work / "setup.json"
        if setup.exists() and json.loads(setup.read_text()) != list(changes):
            raise Stop(f"this folder was started with {setup.read_text()}; use a new WORK")
        write_atomic(setup, json.dumps(changes))

        lab.stage = f"step 2 of 4: waiting for {LABEL}"

        def model_there():
            folder, note = model_state(caches())
            return folder, note[:40], f"{LABEL}: {note}. Download, about {SIZE_GB} GB: HF_HOME={caches()[-1]} {Path(a.vllm).parent}/hf download {REPO_ID}"
        folder = str(wait(lab, model_there, a.wait_model_hours, a.wait_poll))
        lab.models[folder] = (LABEL, FLAGS)

        from sdg_pipeline.db_bahn.rollout import mixed_order
        every, sampling = lab.ids, S.DEFAULT_SAMPLING
        lab.ids, lab.seed, lab.checking = mixed_order(every, lab.keys, min(N_TICKETS, len(every))), CELL_SEED, True
        technique = check(lab, folder, sampling, changes)
        lab.ids, lab.checking = every, False
        lab.say(f"technique: {'; '.join(technique['problems']) or 'no problem found'}")
        if technique["template"].startswith("patched"):         # after a restart the check is only read
            lab.templates[folder] = work / f"{LABEL}_chat_template.jinja"
        if hidden := [k for k, v in technique["seen"].items() if not v]:
            raise Stop(f"the chat template hides {', '.join(hidden)} from the model, so its runs would mean nothing")

        runs = {}
        for name, c in [("old prompt", ()), *([("+".join(changes), changes)] if changes else [])]:
            lab.stage = f"step 4 of 4: {LABEL}, {name}"
            rows = lab.run(folder, sampling, c, a.k)
            with open(work / "runs" / f"{lab.name(folder, sampling, c)}.jsonl", encoding="utf-8") as f:
                runs[name] = with_plans(rows, [plan_facts(x) for x in f if x.strip()])
        verdict, c = comparison(*runs.values(), a.n_boot) if changes else ("The old prompt stays, so only that one was run.", None)
        text = report(lab, technique, runs, verdict, c, {t: k["goal_only"] for t, k in lab.keys.items()}, stamp)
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

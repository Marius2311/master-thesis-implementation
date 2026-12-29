"""
ops/lib/rl_stats.py
===================
Short tables for ops/rl_run.sh:
    rl_stats.py steps RUN                 reward, solved, format, signal, KL, memory and time over the steps of a run
    rl_stats.py memory RUN                result of rl_loop.py --stress
    rl_stats.py served RUN                do the attempts of step 2 and later come from the updated model? Fails if not
    rl_stats.py compare POOL BEFORE AFTER two runs on the same dev tasks: difference with a 95% interval (paired, twins kept together)
    rl_stats.py versus POOL A B [--within-a X --within-b X]
                                          two finished models (folders with dev_ep*.jsonl, the epoch or step chosen by the rule): task success on
                                          the tickets with a deviation, on their twins without it, and on all
    rl_stats.py rl_only POOL OUT SEED     may this seed of RL only still run? Prints the reason. Exit code 0 = run it, 10 = leave it out
    rl_stats.py speed RUN [RUN...]        the same step with several numbers of attempts at a time (folders end with it) -> last line: the one to use
    rl_stats.py load FILE                 GPU load from the log of nvidia-smi
    rl_stats.py estimate RUN RUN --dev-seconds S --dev-runs N --pool POOL        hours of one real run, from the first step of each test run
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ops.lib.sft_stats import pick
from training_pipeline.rl_core import load


def rows(run: Path) -> list[dict]:
    return [json.loads(x) for x in (run / "stats.jsonl").read_text(encoding="utf-8").splitlines()]


def steps(run: Path) -> None:
    rs = rows(run)
    shown = rs if len(rs) <= 6 else [r for r in rs if r["step"] == 1 or r["step"] % 4 == 0]
    print("  step  reward  solved  format  zero-reward  misses  false-alarms  groups-with-signal     KL  seconds")
    for r in shown:
        print(f"  {r['step']:4d}  {r['reward']:6.3f}  {r['solved']:6.1%}  {r['format_valid']:6.1%}  {r['zero_reward']:11.1%}  {r['miss_rate']:6.1%}  "
              f"{r['false_alarm_rate']:12.1%}  {r['informative_groups']:18.0%}  {r.get('kl', 0):5.3f}  {r['attempt_seconds']:.0f} + {r['update_seconds']:.0f}")
    worst = lambda k: max(r.get(k) or 0 for r in rs)      # noqa: E731
    print(f"  largest: memory of an update {worst('peak_gib')} GiB, attempt {worst('longest')} tokens, difference of log p server/training {worst('gap'):.3f}; "
          f"attempts cut off {worst('cut_off'):.1%}, context full {worst('context_full'):.1%}, errors of the verifier {sum(r['verifier_errors'] for r in rs)}")
    if any(r["verifier_errors"] for r in rs):
        print("  WARNING: the verifier failed on some attempts, they got no reward; look at them before the results are used")


def memory(run: Path) -> None:
    r = json.loads((run / "stress.json").read_text(encoding="utf-8"))
    if not r["ok"]:
        sys.exit(f"an attempt of {r['tokens']} tokens does not fit" + (" next to the sleeping server" if r["server_slept"] else ""))
    print(f"  attempt of {r['tokens']} tokens: {r['peak_gib']} GiB, " + ("next to the sleeping server" if r["server_slept"] else
          "but the server could not sleep and is restarted for every step (slower, same result)"))


def served(run: Path) -> None:
    """The learning rate of the test is so high that the updated model differs visibly from the starting model. If the server used the updated
    model, its probabilities agree with the training (gap) and not with the starting model (gap_start)."""
    for r in rows(run)[1:]:
        if "gap" not in r:
            sys.exit(f"step {r['step']}: no group with different rewards, so nothing could be compared")
        print(f"  step {r['step']}: difference of log p to the updated model {r['gap']:.4f}, to the starting model {r['gap_start']:.4f}")
        if not r["gap"] < 0.5 * r["gap_start"]:
            sys.exit("the server does not clearly use the updated model")


def scores(file: Path) -> dict[str, dict]:
    with open(file, encoding="utf-8") as f:
        return {r["task_id"]: r["score"] for r in map(json.loads, f) if r.get("score")}


def interval(units: list[list[str]], a: dict, b: dict, k: str, draws: int = 10_000) -> tuple[float, float, float]:
    """Mean difference b - a over the tasks and its 95% interval (bootstrap over the units, as in the evaluation of the thesis)."""
    from sdg_pipeline.db_bahn.seed_worldstate import rng
    d = [(sum((b[t].get(k) or 0) - (a[t].get(k) or 0) for t in u), len(u)) for u in units]
    r, means = rng(42, "rl_compare", k), []
    for _ in range(draws):
        s = r.choices(d, k=len(d))
        means.append(sum(x for x, _ in s) / sum(n for _, n in s))
    means.sort()
    return sum(x for x, _ in d) / sum(n for _, n in d), means[int(0.025 * draws)], means[int(0.975 * draws) - 1]


def paired(tasks: list[str], keys: dict) -> list[list[str]]:
    units: dict[str, list[str]] = {}
    for t in tasks:
        units.setdefault(keys[t].get("pair_id") or t, []).append(t)
    return list(units.values())


def compare(pool: Path, before: Path, after: Path) -> None:
    """The step was chosen on the same tasks, so the gain is slightly too high."""
    keys = json.loads((pool / "answer_keys.json").read_text(encoding="utf-8"))
    a, b = scores(before), scores(after)
    both = sorted(a.keys() & b.keys())
    units = paired(both, keys)
    print(f"  compared with the starting model on {len(both)} dev tasks:")
    for name, k in (("solved", "score"), ("format-valid", "format_valid"), ("check score", "check_score"), ("reward", "combined_reward")):
        mean, low, high = interval(units, a, b, k)
        print(f"    {name}: {100 * mean:+.1f} points [{100 * low:+.1f}, {100 * high:+.1f}]")


def chosen(folder: Path, within: float) -> Path:
    files = sorted(folder.glob("dev_ep*.jsonl"))
    if not files or any(not Path(f"{f}.done").exists() for f in files):
        sys.exit(f"the dev runs in {folder} are not complete")
    return folder / f"{pick(files, within)}.jsonl"


def versus(a: argparse.Namespace) -> None:
    """Only task success: a model without plans and checks has no other number that means the same for both."""
    keys = json.loads((a.pool / "answer_keys.json").read_text(encoding="utf-8"))
    fa, fb = chosen(a.a, a.within_a), chosen(a.b, a.within_b)
    x, y = scores(fa), scores(fb)
    both = sorted(x.keys() & y.keys())
    print(f"  {a.b.name} ({fb.stem}) against {a.a.name} ({fa.stem}), solved on dev:")
    for name, tasks in (("with a deviation", [t for t in both if keys[t].get("deviations")]),
                        ("their twins without it", [t for t in both if keys[t].get("twin_role") == "twin"]), ("all tasks", both)):
        if tasks:
            solved = [sum(s[t].get("score") or 0 for t in tasks) / len(tasks) for s in (x, y)]
            mean, low, high = interval(paired(tasks, keys), x, y, "score")
            print(f"    {name} ({len(tasks)}): {solved[1]:.1%} against {solved[0]:.1%}, {100 * mean:+.1f} points [{100 * low:+.1f}, {100 * high:+.1f}]")


def rl_only(pool: Path, out: Path, seed: int, gap: float = 0.20) -> int:
    """The rule for fewer seeds of RL only (docs/rl-training.md, section 1), on dev:
      - no further seed if the first one is not reliably better than the untrained model (95% interval of the difference in task success)
      - no third seed if both finished ones solve more than 20 points less than SFT + RL with the same seed (limit set by Marius, 29 Dec 2026,
        before any RL result: a model that is closer may still be interesting on the public benchmarks)
    If a number is missing, the rule does not apply and the seed runs."""
    if seed == 42:
        return 0
    keys = json.loads((pool / "answer_keys.json").read_text(encoding="utf-8"))
    base, first = out / "base/dev_ep0.jsonl", out / "rl_only_s42"
    done = lambda name: any(x.startswith("finished") for x in (      # noqa: E731
        (out / f"summary_{name}.txt").read_text(encoding="utf-8").splitlines() if (out / f"summary_{name}.txt").exists() else []))
    if not done("base") or not done("rl_only_s42"):
        print("runs: the untrained model or seed 42 is not finished, so the rule cannot be applied")
        return 0
    a, b = scores(base), scores(chosen(first, 0.01))
    mean, low, high = interval(paired(sorted(a.keys() & b.keys()), keys), a, b, "score")
    said = f"seed 42 against the untrained model {100 * mean:+.1f} points [{100 * low:+.1f}, {100 * high:+.1f}]"
    if low <= 0:
        print(f"left out: {said}, not reliably better")
        return 10
    if seed != 44:
        print(f"runs: {said}")
        return 0
    if not all(done(f"{c}_s{s}") for c in ("rl_only", "sft_rl") for s in (42, 43)):
        print("runs: not all runs with seeds 42 and 43 are finished, so the rule cannot be applied")
        return 0
    solved = lambda name: sum((s.get("score") or 0) for s in scores(chosen(out / name, 0.01)).values()) / len(scores(chosen(out / name, 0.01)))      # noqa: E731
    behind = [solved(f"sft_rl_s{s}") - solved(f"rl_only_s{s}") for s in (42, 43)]
    said = "RL only is " + " and ".join(f"{100 * x:.1f}" for x in behind) + " points below SFT + RL (seeds 42 and 43)"
    if min(behind) > gap + 1e-9:
        print(f"left out: {said}, both more than {100 * gap:.0f}")
        return 10
    print(f"runs: {said}")
    return 0


def speed(runs: list[Path], gain: float = 0.10) -> None:
    """More attempts at a time do not change what is computed. The first run is the setting so far; another one must be clearly faster."""
    sec = {}
    for run in runs:
        r = rows(run)[0]
        sec[int(run.name.rsplit("_", 1)[1])] = r["attempt_seconds"]
        print(f"  {run.name.rsplit('_', 1)[1]} attempts at a time: {r['attempt_seconds']:.0f} s for the attempts, {r['update_seconds']:.0f} s for the update, "
              f"solved {r['solved']:.1%}")
    first, fastest = next(iter(sec)), min(sec, key=sec.get)
    print(fastest if sec[fastest] <= (1 - gain) * sec[first] else first)


def load_of_gpu(file: Path) -> None:
    """The server holds most of the memory while it is awake, so the memory tells attempts and update apart."""
    rs = []
    for line in file.read_text(encoding="utf-8").splitlines():
        try:
            _, load_, watt, mib = line.split(",")
            rs.append([float(load_), float(watt), float(mib)])
        except ValueError:
            pass
    for name, part in (("server awake (attempts, dev)", [r for r in rs if r[2] >= 50_000]), ("update, loading", [r for r in rs if r[2] < 50_000])):
        if part:
            mean = [sum(c) / len(part) for c in zip(*part)]
            print(f"  GPU, {name}: {len(part) / len(rs):.0%} of the time, load {mean[0]:.0f}%, {mean[1]:.0f} W")


def estimate(a: argparse.Namespace) -> None:
    s = load("sft_rl")[0]
    n_dev = len(json.loads((a.pool / "split_tasks.json").read_text(encoding="utf-8"))["dev"])
    n_saved = s["steps"] // s["save_every"]
    dev_h = n_saved * (a.dev_seconds / a.dev_runs * n_dev / 3600 + 0.1)      # 0.1 h: merging and starting the server
    for run in a.runs:
        r, used = rows(run)[0], json.loads((run / "run.json").read_text(encoding="utf-8"))["settings"]["tickets_per_step"]
        h = s["steps"] * (r["attempt_seconds"] + r["update_seconds"]) * s["tickets_per_step"] / used / 3600
        print(f"  {run.name}: {s['steps']} steps about {h:.1f} h, dev runs of {n_saved} saved models about {dev_h:.1f} h (upper estimate) -> {h + dev_h:.1f} h")


if __name__ == "__main__":
    if sys.argv[1] in ("steps", "memory", "served"):
        {"steps": steps, "memory": memory, "served": served}[sys.argv[1]](Path(sys.argv[2]))
    elif sys.argv[1] == "speed":
        speed([Path(x) for x in sys.argv[2:]])
    elif sys.argv[1] == "load":
        load_of_gpu(Path(sys.argv[2]))
    elif sys.argv[1] == "compare":
        compare(*map(Path, sys.argv[2:5]))
    elif sys.argv[1] == "rl_only":
        sys.exit(rl_only(Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])))
    elif sys.argv[1] == "versus":
        ap = argparse.ArgumentParser()
        for n in ("pool", "a", "b"):
            ap.add_argument(n, type=Path)
        ap.add_argument("--within-a", type=float, default=0.01)
        ap.add_argument("--within-b", type=float, default=0.01)
        versus(ap.parse_args(sys.argv[2:]))
    else:
        ap = argparse.ArgumentParser()
        ap.add_argument("runs", type=Path, nargs="+")
        ap.add_argument("--dev-seconds", type=float, required=True)
        ap.add_argument("--dev-runs", type=int, required=True)
        ap.add_argument("--pool", type=Path, required=True)
        estimate(ap.parse_args(sys.argv[2:]))

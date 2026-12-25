"""
ops/lib/sft_stats.py
====================
Short tables for ops/sft_run.sh (SFT environment):
    sft_stats.py step RUN                 loss, speed and peak memory of a training (stats.json)
    sft_stats.py dev POOL FILE [FILE...]  solved, format-valid and mean reward per run on dev
    sft_stats.py estimate ...             hours of the real training, from the speed of the short one
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def rows(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def step(run: Path) -> None:
    s = json.loads((run / "stats.json").read_text(encoding="utf-8"))
    loss = [(x["step"], x["loss"]) for x in s["log"] if "loss" in x]
    val = [(x["step"], x["eval_loss"]) for x in s["log"] if "eval_loss" in x]
    t = s["seconds_per_step"]
    if not loss or any(not 0 < x < 100 for _, x in loss + val):
        sys.exit(f"the loss is missing or not plausible: {loss + val}")
    print(f"  steps {s['global_step']} of {s['max_steps']}, {sum(t) / len(t):.1f} s per step, peak memory {s['peak_gib']} GiB")
    print("  loss " + ", ".join(f"{n}: {x:.3f}" for n, x in loss[:: max(1, len(loss) // 8)]))
    if val:
        print("  validation loss " + ", ".join(f"{n}: {x:.3f}" for n, x in val))


def dev(pool: Path, files: list[str]) -> None:
    n_dev = len(json.loads((pool / "split_tasks.json").read_text(encoding="utf-8"))["dev"])
    for f in files:
        rs = rows(f)
        if any(r["split"] != "dev" for r in rs):
            sys.exit(f"{f} holds tasks that are not from dev")
        mean = lambda k: sum((r.get("score") or {}).get(k) or 0 for r in rs) / len(rs)                      # noqa: E731
        print(f"  {Path(f).stem}: {len(rs)} of {n_dev} dev tasks, solved {sum((r.get('score') or {}).get('score') == 1.0 for r in rs) / len(rs):.1%}, "
              f"format-valid {mean('format_valid'):.1%}, mean check score {mean('check_score'):.3f}, mean reward {mean('combined_reward'):.3f}")


def estimate(a: argparse.Namespace) -> None:
    from transformers import AutoTokenizer
    from training_pipeline.check_sft_data import check
    s = json.loads((a.short / "stats.json").read_text(encoding="utf-8"))
    speed = s["tokens_per_epoch"] / s["max_steps"] / (sum(s["seconds_per_step"]) / len(s["seconds_per_step"]))
    data = rows(a.data / f"{a.variant}_train.jsonl")
    c = check(AutoTokenizer.from_pretrained(a.model), data)
    train = c["tokens"] * a.epochs / speed / 3600
    n_dev = len(json.loads((a.pool / "split_tasks.json").read_text(encoding="utf-8"))["dev"])
    evals = a.epochs * (a.dev_seconds / a.dev_runs * n_dev / 3600 + 0.1)          # 0.1 h: merging and starting the server
    print(f"  this data: {c['traces']} examples, {c['tokens'] / 1e6:.1f} million tokens, median {c['length_median']}, longest {c['length_max']}")
    print(f"  speed {speed:.0f} tokens/s -> {train / a.epochs:.1f} h per epoch, {train:.1f} h for {a.epochs} epochs")
    print(f"  dev runs of all epochs about {evals:.1f} h (upper estimate, a short run fills the server less) -> about {train + evals:.1f} h per seed")


if __name__ == "__main__":
    if sys.argv[1] == "step":
        step(Path(sys.argv[2]))
    elif sys.argv[1] == "dev":
        dev(Path(sys.argv[2]), sys.argv[3:])
    else:
        ap = argparse.ArgumentParser()
        for f, t in (("--short", Path), ("--data", Path), ("--pool", Path), ("--variant", str), ("--model", str), ("--epochs", int),
                     ("--dev-seconds", float), ("--dev-runs", int)):
            ap.add_argument(f, type=t, required=True)
        estimate(ap.parse_args(sys.argv[2:]))

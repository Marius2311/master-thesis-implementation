"""
ops/lib/sft_stats.py
====================
Short tables for ops/sft_run.sh (SFT environment):
    sft_stats.py step RUN                 loss, speed and peak memory of a training (stats.json)
    sft_stats.py layers RUN0 RUN4         --keep-layers that fills the card, from the peak memory with 0 and with 4 kept layers
    sft_stats.py faster RUN0 RUN          the same examples without and with kept layers: speed, load, loss. Fails if the loss differs
                                          or nothing is gained
    sft_stats.py batch RUN1 RUN2          one and two examples of the same length at a time
    sft_stats.py dev POOL FILE [FILE...]  solved, format-valid and mean reward per run on dev
    sft_stats.py best FILE [FILE...]      the run with the highest task success; if equal, the earlier epoch
    sft_stats.py data FOLDER VARIANT      reasons not to train on this data without a look, one per line; nothing = fine
    sft_stats.py alarms RUN DEV_FILE HOURS_FILE   the same for the result of the GPU test
    sft_stats.py estimate ...             hours of the real training, from the speed of the short one
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path


def rows(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load(run: Path) -> dict:
    return json.loads((run / "stats.json").read_text(encoding="utf-8"))


def speed(s: dict) -> float:
    """Tokens per second, waiting for data included."""
    return s["tokens_per_epoch"] / s["max_steps"] * len(s["seconds_per_step"]) / s["seconds_total"]


def layers(a: Path, b: Path, n_layers: int = 36, fill: float = 0.88) -> None:
    """The rest of the card is a reserve for fragmentation: the lengths vary over the hours of the real training."""
    zero, four = load(a), load(b)
    per_layer = (four["peak_gib"] - zero["peak_gib"]) / 4
    if per_layer <= 0:
        sys.exit("four kept layers need no more memory than none: the measurement is not usable")
    print(max(0, min(n_layers, int((fill * zero["card_gib"] - zero["peak_gib"]) / per_layer))))


def faster(a: Path, b: Path) -> None:
    old, new = load(a), load(b)
    for name, s in (("every layer recomputed", old), ("layers kept", new)):
        print(f"  {name}: {speed(s):.0f} tokens/s, GPU load {s['gpu_percent']}%, {s['gpu_watt']} W, peak memory {s['peak_gib']} GiB, "
              f"waiting for data {1 - sum(s['seconds_per_step']) / s['seconds_total']:.0%}")
    pairs = [(x["loss"], y["loss"]) for x, y in zip(old["log"], new["log"]) if "loss" in x]
    print("  loss " + ", ".join(f"{x:.4f} / {y:.4f}" for x, y in pairs) + f"; speed x {speed(new) / speed(old):.2f}")
    if not pairs or any(not abs(x - y) <= 0.01 * abs(x) for x, y in pairs):
        sys.exit("the loss is not the same")
    if speed(new) <= speed(old):
        sys.exit("keeping layers is not faster")


def batch(a: Path, b: Path) -> None:
    one, two = load(a), load(b)
    print(f"  examples of the same length: one example at a time {speed(one):.0f} tokens/s (GPU load {one['gpu_percent']}%), two at a time {speed(two):.0f}: "
          f"x {speed(two) / speed(one):.2f} at best, because real examples differ in length and need padding")


def step(run: Path) -> None:
    s = load(run)
    loss = [(x["step"], x["loss"]) for x in s["log"] if "loss" in x]
    val = [(x["step"], x["eval_loss"]) for x in s["log"] if "eval_loss" in x]
    t = s["seconds_per_step"]
    if not loss or any(not 0 < x < 100 for _, x in loss + val):
        sys.exit(f"the loss is missing or not plausible: {loss + val}")
    print(f"  steps {s['global_step']} of {s['max_steps']}, {sum(t) / len(t):.1f} s per step, peak memory {s['peak_gib']} of {s['card_gib']} GiB, "
          f"GPU load {s['gpu_percent']}%")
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


def best(files: list[str]) -> None:
    """The rule for the checkpoint, the same for every condition, fixed before the first run on dev (Methodology, model selection)."""
    solved = {Path(f).stem: sum((r.get("score") or {}).get("score") == 1.0 for r in rows(f)) / len(rows(f)) for f in files}
    print(max(sorted(solved, key=lambda n: int(n.rsplit("ep", 1)[1])), key=solved.get))


def data(folder: Path, variant: str) -> None:
    """ops/fill_gaps.sh has run its own checks before; these compare the size and the balance with the plan."""
    least = int(os.environ.get("MIN_EXAMPLES", 5000))        # expected: about 6,400 to 7,000 of at most 7,960
    parts = {k: rows(folder / f"{variant}_{k}.jsonl") for k in ("train", "val")}
    n = sum(map(len, parts.values()))
    if n < least:
        print(f"only {n} examples, at least {least} expected")
    for k, rs in parts.items():
        bad = [p for p, c in Counter(r["_meta"]["pair_id"] or r["_meta"]["task_id"] for r in rs).items() if c != 2]
        if bad:
            print(f"{k}: {len(bad)} pairs are not complete, e.g. {bad[:3]}")
    found = {r["_meta"]["template"] for rs in parts.values() for r in rs}
    if len(found) < 57:
        print(f"only {len(found)} of the 57 kinds of tickets occur")


def alarms(run: Path, dev_file: str, hours_file: Path) -> None:
    state = json.loads(max((run / "trainer").glob("checkpoint-*/trainer_state.json"), key=lambda p: p.stat().st_mtime).read_text(encoding="utf-8"))
    val = [x["eval_loss"] for x in state["log_history"] if "eval_loss" in x]
    if len(val) < 2 or not val[-1] < val[0]:
        print(f"the short training did not lower the validation loss: {val}")
    if val and val[0] > float(os.environ.get("MAX_LOSS", 4)):       # a language model that fits its tokenizer is far below
        print(f"the loss of the untrained model is {val[0]:.2f}, so model and data do not fit together")
    rs = rows(dev_file)
    if not any((r.get("score") or {}).get("score") == 1.0 for r in rs):      # untrained: 22% solved, so 0 of 48 is no chance
        print(f"the briefly trained model solved none of {len(rs)} dev tasks")
    hours = float(hours_file.read_text())
    if hours > float(os.environ.get("MAX_HOURS", 24)):
        print(f"the real training would take {hours:.0f} hours")


def estimate(a: argparse.Namespace) -> None:
    from transformers import AutoTokenizer
    from training_pipeline.check_sft_data import check
    per_s = speed(load(a.run))
    data = rows(a.data / f"{a.variant}_train.jsonl")
    c = check(AutoTokenizer.from_pretrained(a.model), data)
    val = check(AutoTokenizer.from_pretrained(a.model), rows(a.data / f"{a.variant}_val.jsonl"))["tokens"]
    evals = 1 + a.epochs * -(-c["traces"] // 16) // 100            # one before the training, one every 100 steps, no backward pass
    train = (c["tokens"] * a.epochs + val * evals / 3) / per_s / 3600
    n_dev = len(json.loads((a.pool / "split_tasks.json").read_text(encoding="utf-8"))["dev"])
    dev_h = a.epochs * (a.dev_seconds / a.dev_runs * n_dev / 3600 + 0.1)          # 0.1 h: merging and starting the server
    print(f"  this data: {c['traces']} examples, {c['tokens'] / 1e6:.1f} million tokens, median {c['length_median']}, longest {c['length_max']}")
    print(f"  speed {per_s:.0f} tokens/s -> {train / a.epochs:.1f} h per epoch, {train:.1f} h for {a.epochs} epochs")
    print(f"  dev runs of all epochs about {dev_h:.1f} h (upper estimate, a short run fills the server less) -> about {train + dev_h:.1f} h per seed")
    a.hours.write_text(str(train + dev_h))


if __name__ == "__main__":
    if sys.argv[1] == "step":
        step(Path(sys.argv[2]))
    elif sys.argv[1] in ("layers", "faster", "batch"):
        {"layers": layers, "faster": faster, "batch": batch}[sys.argv[1]](Path(sys.argv[2]), Path(sys.argv[3]))
    elif sys.argv[1] == "data":
        data(Path(sys.argv[2]), sys.argv[3])
    elif sys.argv[1] == "alarms":
        alarms(Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]))
    elif sys.argv[1] == "best":
        best(sys.argv[2:])
    elif sys.argv[1] == "dev":
        dev(Path(sys.argv[2]), sys.argv[3:])
    else:
        ap = argparse.ArgumentParser()
        for f, t in (("--run", Path), ("--data", Path), ("--pool", Path), ("--hours", Path), ("--variant", str), ("--model", str), ("--epochs", int),
                     ("--dev-seconds", float), ("--dev-runs", int)):
            ap.add_argument(f, type=t, required=True)
        estimate(ap.parse_args(sys.argv[2:]))

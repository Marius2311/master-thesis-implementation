"""
ops/lib/lost_attempts.py
========================
Attempts of a dev run that ended because a request to the model server failed (docs/rl-training.md, section 9). They say nothing about the model, but
the numbers would count them as unsolved. A refused request (HTTP 400) after the first turn is NOT one of them: the context is full, which is the
fault of the attempt; the same rule as server_failed() in training_pipeline/rl_loop.py.
    lost_attempts.py ids FILE OUT       writes the tickets of the lost attempts to OUT, prints their number
    lost_attempts.py merge FILE AGAIN   puts the repeated attempts from AGAIN into the places of the lost ones; everything else stays as it is.
                                        The file as it was is kept in the folder before_repair next to it, which no table reads
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path


def rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def lost(r: dict) -> bool:
    end = str(r["finish_reason"])
    return end.startswith("teacher_error") and not ("HTTP 400" in end and any(m["role"] == "assistant" for m in r["messages"]))


def solved(rs: list[dict]) -> float:
    return sum((r.get("score") or {}).get("score") == 1.0 for r in rs) / len(rs)


def ids(file: Path, out: Path) -> int:
    rs = rows(file)
    if len({r["task_id"] for r in rs}) != len(rs):
        sys.exit(f"{file} holds a ticket more than once")
    names = [r["task_id"] for r in rs if lost(r)]
    out.write_text("".join(n + "\n" for n in names), encoding="utf-8")
    return len(names)


def merge(file: Path, again: Path) -> str:
    old, new = rows(file), rows(again)
    places = {r["task_id"]: i for i, r in enumerate(old) if lost(r)}
    if extra := {r["task_id"] for r in new} - set(places):
        sys.exit(f"{again} repeats tickets that were not lost: {sorted(extra)[:3]}")
    result, n = list(old), 0
    for r in new:
        i = places[r["task_id"]]
        for k in ("split", "teacher", "gen_params", "harness", "template"):
            if r.get(k) != old[i].get(k):
                sys.exit(f"{again}: {r['task_id']} ran with another {k}: {r.get(k)} instead of {old[i].get(k)}")
        if not lost(r):
            result[i], n = r, n + 1
    if not n:
        return f"  {file.parent.name}/{file.stem}: none of the {len(places)} lost attempts could be repeated"
    keep = file.parent / "before_repair"
    keep.mkdir(exist_ok=True)
    name = next(p for i in range(1, 1000) if not (p := keep / (file.name if i == 1 else f"{file.stem}.{i}.jsonl")).exists())
    part = name.with_suffix(".part")
    shutil.copyfile(file, part)
    os.replace(part, name)
    part = file.with_suffix(".part")
    part.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in result), encoding="utf-8")
    os.replace(part, file)
    good = sum((r.get("score") or {}).get("score") == 1.0 for r in new if not lost(r))
    return f"  {file.parent.name}/{file.stem}: {n} of {len(places)} lost attempts repeated, {good} of them solved; solved on dev {solved(old):.1%} -> {solved(result):.1%}"


if __name__ == "__main__":
    print({"ids": ids, "merge": merge}[sys.argv[1]](Path(sys.argv[2]), Path(sys.argv[3])))

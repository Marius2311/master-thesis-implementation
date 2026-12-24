"""
ops/lib/chosen_setup.py
=======================
Which setup follows from the check of the 27B with prompt_C (ops/large_check.py on the branch claude/project-thread-mbwje2-check-c)?
PASSED: prompt_C with the plan rule, FAILED: prompt_B with the plan rule. Prints the path of the setup file.

    PYTHONPATH=. python ops/lib/chosen_setup.py [--out verdict.json] [FOLDER ...]     default: the two possible folders on the H100

Exit code 0: decided. 75: the check is still running, ask again later. 1: no check, or it stopped without a verdict, or two checks disagree.
A verdict counts only when the check has released its lock: its server has then left the GPU. After round 1 the report may say UNCLEAR; that
is never a verdict, round 2 follows by itself and writes the report again.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import re
import sys
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[2] / "config"
SETUPS = {"PASSED": CONFIG / "agent_setup_c.json", "FAILED": CONFIG / "agent_setup.json"}
# one run per ticket first (21c5784), or both at once (52570bf)
FOLDERS = ("/data/msc/large_check_half", "/data/msc/large_check")
RUNNING = 75
_LINE = re.compile(r"^\*\*(PASSED|FAILED): (.*)\*\* \(same limits", re.M)


def locked(folder: Path) -> bool:
    lock = folder / ".lock"
    if not lock.exists():
        return False
    with open(lock) as f:
        try:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except OSError:
            return True
    return False


def decide(folders: list[Path]) -> tuple[int, dict]:
    """(exit code, {"verdict", "why", "report", "setup"} or {"why"})"""
    there = [f for f in folders if f.is_dir()]
    if busy := [f for f in there if locked(f)]:
        return RUNNING, {"why": f"the check in {busy[0]} is still running"}
    found = []
    for f in there:
        report = f / "report.md"
        if report.exists() and (m := _LINE.search(report.read_text(encoding="utf-8"))):
            found.append({"verdict": m[1], "why": m[2], "report": str(report), "setup": str(SETUPS[m[1]])})
    if len({x["verdict"] for x in found}) == 1:
        return 0, found[0]
    return 1, {"why": "two checks disagree" if found else f"no final verdict in {', '.join(map(str, folders))}"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="*", type=Path, default=[Path(f) for f in FOLDERS])
    ap.add_argument("--out", type=Path, help="write verdict, reason, report and setup as JSON")
    a = ap.parse_args()
    code, found = decide(a.folders)
    if code:
        print(found["why"], file=sys.stderr)
        return code
    if a.out:
        a.out.write_text(json.dumps(found, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(found["setup"])
    return 0


if __name__ == "__main__":
    sys.exit(main())

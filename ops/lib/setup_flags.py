"""
ops/lib/setup_flags.py
======================
Reads the frozen setup (chosen.json of ops/prompt_round.py) and prints its flags for sdg_pipeline/db_bahn/rollout.py on
one line. Used by ops/generate_sft.sh. Stops if the flags do not follow from the sampling and the changes named in the
file with THIS version of the code, or if training data cannot be generated with one of the changes. It also stops if the prompt round left the large model "to decide by hand" (result.json next to
the file): the teacher is that model. After Marius has decided, SETUP_DECIDED=1 lets the setup through.

    PYTHONPATH=. python ops/lib/setup_flags.py chosen.json
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from agent_format.harness import RESUMABLE, parse_aids
from evaluation.harness_selection import SAMPLINGS, rollout_flags


def setup_flags(setup: dict) -> list[str]:
    if setup["sampling"] not in SAMPLINGS:
        raise ValueError(f"unknown sampling {setup['sampling']}")
    if other := set(setup["changes"]) - set(RESUMABLE):
        raise ValueError(f"training data cannot be generated with {', '.join(sorted(other))}")
    flags = rollout_flags(setup["sampling"], parse_aids(",".join(setup["changes"])))
    if flags != setup["rollout_flags"]:
        raise ValueError(f"the file says {setup['rollout_flags']}, this version of the code says {flags}")
    return flags


def check_large_model(setup_file: Path) -> None:
    result = setup_file.with_name("result.json")
    large = json.loads(result.read_text(encoding="utf-8")).get("large_model") if result.exists() else None
    if large and not large["passed"] and os.environ.get("SETUP_DECIDED") != "1":
        raise ValueError(f"the prompt round found that this setup may harm the large model ({large['why']}); Marius decides")


if __name__ == "__main__":
    try:
        check_large_model(Path(sys.argv[1]))
        print(" ".join(setup_flags(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))))
    except (OSError, ValueError, KeyError) as e:
        sys.exit(f"{type(e).__name__}: {e}")

"""
ops/lib/setup_flags.py
======================
Reads the frozen setup (config/agent_setup.json; docs/harness-selection.md) and prints its flags for
sdg_pipeline/db_bahn/rollout.py on one line. Used by ops/generate_sft.sh. Stops if
  - the flags do not follow from the sampling and the changes named in the file with THIS version of the code;
  - the system prompt is not the one that was chosen (its fingerprint is in the file);
  - training data cannot be generated with one of the changes.

    PYTHONPATH=. python ops/lib/setup_flags.py config/agent_setup.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from agent_format.harness import RESUMABLE, parse_aids
from agent_format.prompt import build_system_prompt, prompt_sha
from evaluation.harness_selection import SAMPLINGS, rollout_flags

FROZEN = Path(__file__).resolve().parents[2] / "config/agent_setup.json"


def setup_flags(setup: dict) -> list[str]:
    if setup["sampling"] not in SAMPLINGS:
        raise ValueError(f"unknown sampling {setup['sampling']}")
    if other := set(setup["changes"]) - set(RESUMABLE):
        raise ValueError(f"training data cannot be generated with {', '.join(sorted(other))}")
    flags = rollout_flags(setup["sampling"], parse_aids(",".join(setup["changes"])))
    if flags != setup["rollout_flags"]:
        raise ValueError(f"the file says {setup['rollout_flags']}, this version of the code says {flags}")
    from sdg_pipeline.db_bahn.tau2_domain.environment import POLICY_PATH
    now = prompt_sha(build_system_prompt(POLICY_PATH.read_text(encoding="utf-8"), None, "native"))
    if now != setup["prompt_sha"]:
        raise ValueError(f"the system prompt {now} is not the chosen one, {setup['prompt_sha']}")
    return flags


if __name__ == "__main__":
    try:
        print(" ".join(setup_flags(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))))
    except (OSError, ValueError, KeyError) as e:
        sys.exit(f"{type(e).__name__}: {e}")

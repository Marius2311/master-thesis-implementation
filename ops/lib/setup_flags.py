"""
ops/lib/setup_flags.py
======================
Reads the frozen setup (config/agent_setup.json; docs/harness-selection.md) and prints its flags for
sdg_pipeline/db_bahn/rollout.py on one line. Used by ops/generate_sft.sh. Stops if
  - the flags do not follow from the sampling and the changes named in the file with THIS version of the code;
  - the system prompt or the note behind the ticket is not the one that was chosen (their fingerprints are in the file);
  - training data cannot be generated with one of the changes.

    PYTHONPATH=. python ops/lib/setup_flags.py config/agent_setup.json [--react]

--react: the flags of the comparison models without plans and checks (docs/training-data.md, §6): the same sampling and the same
description of the domain, but the plain loop. The aids of the setup go, because they ask for a plan.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from agent_format.harness import RESUMABLE, opening_note, parse_aids, with_prompt_aids
from agent_format.prompt import build_system_prompt, prompt_sha
from evaluation.harness_selection import SAMPLINGS, rollout_flags

# Code that builds a prompt without flags (planning test, RL pool, preflight) follows the setup through frozen_aids(); AGENT_SETUP names
# another file, so that it cannot differ from the SETUP a script was started with
FROZEN = Path(os.environ.get("AGENT_SETUP") or Path(__file__).resolve().parents[2] / "config/agent_setup.json")


def frozen_aids() -> tuple[str, ...]:
    return parse_aids(",".join(json.loads(FROZEN.read_text(encoding="utf-8"))["changes"]))


def setup_flags(setup: dict, react: bool = False) -> list[str]:
    if setup["sampling"] not in SAMPLINGS:
        raise ValueError(f"unknown sampling {setup['sampling']}")
    if other := set(setup["changes"]) - set(RESUMABLE):
        raise ValueError(f"training data cannot be generated with {', '.join(sorted(other))}")
    aids = parse_aids(",".join(setup["changes"]))
    flags = rollout_flags(setup["sampling"], aids)
    if flags != setup["rollout_flags"]:
        raise ValueError(f"the file says {setup['rollout_flags']}, this version of the code says {flags}")
    from sdg_pipeline.db_bahn.tau2_domain.environment import POLICY_PATH
    now = prompt_sha(with_prompt_aids(build_system_prompt(POLICY_PATH.read_text(encoding="utf-8"), None, "native"), aids))
    if now != setup["prompt_sha"]:
        raise ValueError(f"the system prompt {now} is not the chosen one, {setup['prompt_sha']}")
    if (now := prompt_sha(opening_note(aids))) != setup["ticket_note_sha"]:
        raise ValueError(f"the note behind the ticket {now} is not the chosen one, {setup['ticket_note_sha']}")
    return rollout_flags(setup["sampling"], ("react",)) if react else flags


if __name__ == "__main__":
    try:
        print(" ".join(setup_flags(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")), "--react" in sys.argv[2:])))
    except (OSError, ValueError, KeyError) as e:
        sys.exit(f"{type(e).__name__}: {e}")

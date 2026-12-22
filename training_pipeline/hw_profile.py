#!/usr/bin/env python3
"""
training_pipeline/hw_profile.py
===============================
Hardware profiles (config/hardware/<name>.yaml): the ONE place for GPU-specific serving and training
flags (implementation brief §2, WP0). Profiles: `generic` (default), `gb10`, `h100`.

Selection: an explicit name, else the HW_PROFILE environment variable, else `generic`.

    from training_pipeline.hw_profile import load
    hw = load()                      # or load("h100")
    hw["grpo"]["micro_bs"]

Shell (ops scripts source ops/lib/hw_profile.sh, which runs this):
    python3 training_pipeline/hw_profile.py --shell [name]   # prints `export HW_...=...` lines
    python3 training_pipeline/hw_profile.py --show  [name]   # prints the resolved profile as JSON

Plain python3 + PyYAML (no torch, no tau2).
"""

from __future__ import annotations

import json
import os
import shlex
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
PROFILE_DIR = REPO / "config" / "hardware"
DEFAULT_PROFILE = "generic"
# Profile that reproduces the pre-WP0 hard-coded flags: used to re-render runs whose resolved
# configuration predates hardware profiles (they all ran on the GB10).
LEGACY_PROFILE = "gb10"


def names() -> list[str]:
    return sorted(p.stem for p in PROFILE_DIR.glob("*.yaml"))


def load(name: str | None = None) -> dict:
    """The resolved profile `name` (else $HW_PROFILE, else 'generic'). Unknown names fail loudly."""
    name = name or os.environ.get("HW_PROFILE") or DEFAULT_PROFILE
    path = PROFILE_DIR / f"{name}.yaml"
    if not path.exists():
        raise SystemExit(f"unknown hardware profile {name!r}; have {names()}")
    prof = yaml.safe_load(path.read_text())
    if prof.get("name") != name:
        raise SystemExit(f"{path}: 'name' must be {name!r}, found {prof.get('name')!r}")
    return prof


def shell_exports(prof: dict) -> list[str]:
    """`export HW_...` lines for bash. Values are ready to splice into command lines."""
    v, s, g = prof["vllm"], prof["sft"], prof["grpo"]
    gdn = f"--gdn-prefill-backend {v['gdn_prefill_backend']}" if v.get("gdn_prefill_backend") else ""
    env = {
        "HW_PROFILE": prof["name"],
        "HW_GPU": prof["gpu"],
        "HW_VERIFIED": "1" if prof.get("verified") else "0",
        "HW_VLLM_USE_FLASHINFER_SAMPLER": "1" if v["flashinfer_sampler"] else "0",
        "HW_GDN_ARGS": gdn,                       # add to vLLM args of hybrid-GDN models only
        "HW_SFT_ATTN": s["attn_implementation"],
        "HW_GRPO_ATTN": g["attn_implementation"],
        "HW_MERGE_MAX_SHARD_SIZE": prof["merge"]["max_shard_size"],
        "HW_MAX_MODELS_AT_ONCE": str(prof["serving"]["max_models_at_once"]),
    }
    return [f"export {k}={shlex.quote(val)}" for k, val in env.items()]


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in ("--shell", "--show"):
        print(__doc__)
        return 2
    prof = load(argv[1] if len(argv) > 1 else None)
    if argv[0] == "--shell":
        print("\n".join(shell_exports(prof)))
    else:
        print(json.dumps(prof, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

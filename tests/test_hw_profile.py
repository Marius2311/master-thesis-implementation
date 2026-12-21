"""
tests/test_hw_profile.py
========================
Hardware profiles (config/hardware/*.yaml, training_pipeline/hw_profile.py; implementation brief §2,
WP0): every profile loads with the same structure, the shell exports are complete, the GRPO flags
follow the profile, runs from before the profiles re-render with the GB10 flags they ran on, and no
GPU-specific flag is hard-coded outside the profiles any more. CPU only, plain python3 + PyYAML.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from training_pipeline import hw_profile
from training_pipeline.grpo_config import flag_map, load_profile, memory_budget, render_flags

REPO = Path(__file__).resolve().parents[1]


def _keys(d, prefix=""):
    out = set()
    for k, v in d.items():
        out.add(prefix + k)
        if isinstance(v, dict):
            out |= _keys(v, prefix + k + ".")
    return out


def test_profiles_exist_and_share_one_structure():
    names = hw_profile.names()
    assert {"generic", "gb10", "h100"} <= set(names)
    structures = {n: _keys(hw_profile.load(n)) for n in names}
    ref = structures["generic"]
    for n, s in structures.items():
        assert s == ref, f"profile {n} differs in keys: {sorted(s ^ ref)}"


def test_default_is_generic(monkeypatch):
    monkeypatch.delenv("HW_PROFILE", raising=False)
    assert hw_profile.load()["name"] == "generic"
    monkeypatch.setenv("HW_PROFILE", "h100")
    assert hw_profile.load()["name"] == "h100"


def test_unknown_profile_fails_loudly():
    with pytest.raises(SystemExit):
        hw_profile.load("a100-imaginary")


def test_shell_exports_are_complete_and_quoted():
    out = subprocess.run([sys.executable, str(REPO / "training_pipeline/hw_profile.py"), "--shell", "gb10"],
                         capture_output=True, text=True, check=True).stdout
    env = dict(line[len("export "):].split("=", 1) for line in out.splitlines())
    assert env["HW_PROFILE"] == "gb10"
    assert env["HW_VLLM_USE_FLASHINFER_SAMPLER"] == "0"
    assert env["HW_GDN_ARGS"] == "'--gdn-prefill-backend triton'"
    assert env["HW_SFT_ATTN"] == "sdpa"
    h100 = subprocess.run([sys.executable, str(REPO / "training_pipeline/hw_profile.py"), "--shell", "h100"],
                          capture_output=True, text=True, check=True).stdout
    assert "export HW_GDN_ARGS=''" in h100 and "export HW_VLLM_USE_FLASHINFER_SAMPLER=1" in h100


def test_gb10_profile_reproduces_the_pre_wp0_grpo_flags():
    fl = flag_map(render_flags(load_profile("default", run="grpo_test_hw", hw="gb10")))
    assert fl["actor_rollout_ref.model.use_remove_padding"] == "False"
    assert fl["actor_rollout_ref.model.override_config.attn_implementation"] == "sdpa"
    assert fl["actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu"] == "1"
    assert fl["actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu"] == "1"
    assert fl["actor_rollout_ref.rollout.gpu_memory_utilization"] == "0.3"


def test_h100_profile_switches_the_grpo_flags():
    r = load_profile("default", run="grpo_test_hw", hw="h100")
    fl = flag_map(render_flags(r))
    assert fl["actor_rollout_ref.model.use_remove_padding"] == "True"
    assert fl["actor_rollout_ref.model.override_config.attn_implementation"] == "flash_attention_2"
    assert fl["actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu"] == "4"
    assert memory_budget(r)["limit_gb"] == 76


def test_resolved_config_records_the_profile():
    r = load_profile("default", run="grpo_test_hw", hw="h100")
    assert r["hardware"]["name"] == "h100"
    json.dumps(r)  # the resolved configuration stays JSON-serializable


def test_run_without_hardware_key_rerenders_as_gb10():
    # a resolved_config.json written before WP0 has no "hardware" key and explicit train.micro_bs etc.
    r = load_profile("default", run="grpo_test_hw", hw="h100")
    old = json.loads(json.dumps(r))
    del old["hardware"]
    fl = flag_map(render_flags(old))
    assert fl["actor_rollout_ref.model.override_config.attn_implementation"] == "sdpa"
    assert fl["actor_rollout_ref.model.use_remove_padding"] == "False"
    old["train"]["micro_bs"] = 2   # an explicit value stored in an old run wins over the profile
    assert flag_map(render_flags(old))["actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu"] == "2"


# GPU-specific literals that must now come from a profile. Comments and the profiles themselves are
# exempt; anything else is a hard-coded hardware flag (CLAUDE.md hard rule 6).
_FORBIDDEN = ["--gdn-prefill-backend triton", "VLLM_USE_FLASHINFER_SAMPLER=0",
              "attn_implementation=sdpa", "use_remove_padding=False", "--attn flash_attention_2"]
_SCANNED = ["ops", "config", "training_pipeline", "serving", "docker", "evaluation", "sdg_pipeline"]


def test_no_hard_coded_hardware_flags_outside_profiles():
    hits = []
    for top in _SCANNED:
        for f in (REPO / top).rglob("*"):
            if not f.is_file() or f.suffix not in {".sh", ".py", ".yaml", ".yml", ""} \
                    or "config/hardware" in str(f) or f.name.startswith("Dockerfile"):
                continue
            for n, line in enumerate(f.read_text(errors="ignore").splitlines(), 1):
                code = line.split("#", 1)[0] if f.suffix in {".sh", ".yaml", ".yml", ""} else line
                if f.suffix == ".py" and line.lstrip().startswith("#"):
                    continue
                for pat in _FORBIDDEN:
                    if pat in code:
                        hits.append(f"{f.relative_to(REPO)}:{n}: {pat}")
    assert not hits, "hard-coded hardware flags (move them into config/hardware/*.yaml):\n" + "\n".join(hits)

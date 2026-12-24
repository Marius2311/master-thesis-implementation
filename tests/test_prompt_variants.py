"""The variants of the prompt round: same format as the prompt in use, domain-neutral work block, no hint at manipulated results."""

import re

import pytest

from agent_format.harness import REACT_BLOCK, parse_aids, with_prompt_aids
from agent_format.prompt import FORMAT_BLOCK, build_system_prompt
from agent_format.prompt_variants import ENVIRONMENT_BLOCK, WORK_BLOCK
from agent_format.spec import DEVIATION_KINDS


def test_work_block_keeps_the_format_and_the_example():
    example = "Example with placeholder tools"
    assert WORK_BLOCK.split(example)[1] == FORMAT_BLOCK.split(example)[1].split("\n\nThink before each step")[0]
    for kind in DEVIATION_KINDS:      # the meaning of every kind word for word
        line = next(x.strip() for x in FORMAT_BLOCK.splitlines() if x.strip().startswith(f"- {kind}:"))
        assert line in WORK_BLOCK
    for part in ("<plan>", "</plan>", '<check step="k">', '<check step="2.1">', '<revise from="k">', "k. nothing", "think:",
                 "outside all tags", "| expect:"):
        assert part in WORK_BLOCK, part
    assert len(WORK_BLOCK) < len(FORMAT_BLOCK)


def test_work_block_is_domain_neutral_and_the_environment_block_gives_no_hint():
    from sdg_pipeline.db_bahn.translation_map import TOOLS
    assert not [t for t in TOOLS.values() if t in WORK_BLOCK] and not re.search(r"[äöüß]", WORK_BLOCK + ENVIRONMENT_BLOCK)
    assert not re.search(r"deviat|not saved|wrong (train|result)|manipulat|mismatch|<(plan|check|revise)", ENVIRONMENT_BLOCK, re.I)


def test_environment_block_names_only_real_tools_and_the_real_limit():
    from sdg_pipeline.db_bahn.tau2_domain.tools import MAX_HITS, BahnTools
    named = {n for n in re.findall(r"`([a-z_]+)`", ENVIRONMENT_BLOCK) if n not in ("total_hits", "available_at")}
    assert named and all(hasattr(BahnTools, n) for n in named)
    assert f"at most {MAX_HITS} hits" in ENVIRONMENT_BLOCK


@pytest.mark.parametrize("mode", ["native", "text"])
def test_variants_change_only_their_part(mode):
    base = build_system_prompt("POLICY", [{"name": "t"}], mode)
    a, b, c = (with_prompt_aids(base, (v,)) for v in ("prompt_A", "prompt_B", "prompt_C"))
    assert a == base.replace(FORMAT_BLOCK, WORK_BLOCK) != base
    assert b.startswith(f"POLICY\n\n{ENVIRONMENT_BLOCK}\n\n") and b.replace(ENVIRONMENT_BLOCK + "\n\n", "") == base
    assert c == b.replace(FORMAT_BLOCK, WORK_BLOCK)
    react = with_prompt_aids(base, ("prompt_B", "react"))
    assert ENVIRONMENT_BLOCK in react and REACT_BLOCK in react and "<plan>" not in react


def test_only_one_system_prompt_at_a_time():
    assert parse_aids("final_check,prompt_C,plan_status") == ("prompt_C", "plan_status", "final_check")
    assert parse_aids("react,prompt_B") == ("prompt_B", "react")
    for wrong in ("prompt_A,prompt_B", "prompt_A,react", "prompt_C,react"):
        with pytest.raises(ValueError, match="one system prompt"):
            parse_aids(wrong)

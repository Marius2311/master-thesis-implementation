"""ops/lib/chosen_setup.py: only a finished check decides; and both setups that are in question can be used."""

import fcntl
import json

import pytest

from ops.lib.chosen_setup import RUNNING, SETUPS, decide


def folder(tmp_path, name, line):
    d = tmp_path / name
    d.mkdir()
    (d / ".lock").touch()
    if line:
        (d / "report.md").write_text(f"# The 27B\n\nVersion: x\n\n**{line}: why** (same limits as for prompt_B+plan_first)\n")
    return d


def test_only_a_final_verdict_of_a_finished_check_decides(tmp_path):
    passed, failed, unclear, empty = (folder(tmp_path, n, x) for n, x in
                                      (("p", "PASSED"), ("f", "FAILED"), ("u", "UNCLEAR"), ("e", None)))
    code, found = decide([passed, tmp_path / "missing"])
    assert code == 0 and found["verdict"] == "PASSED" and found["setup"].endswith("agent_setup_c.json")
    assert decide([failed, empty])[1]["setup"].endswith("agent_setup.json")
    assert decide([unclear])[0] == decide([empty])[0] == decide([passed, failed])[0] == decide([tmp_path / "missing"])[0] == 1
    with open(passed / ".lock", "w") as lock:       # its server may still be on the GPU
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert decide([passed, failed])[0] == RUNNING


@pytest.mark.parametrize("path", SETUPS.values(), ids=lambda p: p.stem)
def test_both_setups_pass_their_fingerprints_and_differ_only_in_the_working_instructions(path):
    from agent_format.harness import opening_note, parse_aids
    from agent_format.prompt import FORMAT_BLOCK
    from agent_format.work_block_c import WORK_BLOCK_C
    from ops.lib.setup_flags import setup_flags
    from sdg_pipeline.db_bahn.rollout import system_prompt
    from sdg_pipeline.db_bahn.tau2_domain import get_environment
    setup = json.loads(path.read_text(encoding="utf-8"))
    flags, react = setup_flags(setup), setup_flags(setup, react=True)
    assert flags[:-1] == react[:-1] and react[-1] == "react"
    env, aids, block = get_environment(solo_mode=True), parse_aids(flags[-1]), WORK_BLOCK_C if "_c" in path.stem else FORMAT_BLOCK
    assert system_prompt(env, True, aids) == system_prompt(env, True).replace(FORMAT_BLOCK, block)
    assert opening_note(aids) == opening_note(("plan_first",)) and block in system_prompt(env, True, aids)

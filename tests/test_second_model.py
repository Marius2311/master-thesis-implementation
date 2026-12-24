"""ops/second_model.py: what it waits for, which prompt it takes, and what it says about the comparison."""

import fcntl
import json
from types import SimpleNamespace

import pytest

from ops.harness_selection import Stop
from ops.second_model import REPO_ID, chosen_changes, comparison, model_state, plan_first_state, wait
from tests.test_plan_first import rows


def test_it_waits_until_the_prompt_round_has_a_result(tmp_path):
    assert plan_first_state(tmp_path)[0] == "missing"
    with open(tmp_path / ".lock", "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        (tmp_path / "progress.txt").write_text("step 2\nrunning: 4B\n")
        state, line = plan_first_state(tmp_path)
        assert state == "running" and "step 2 | running: 4B" in line
        (tmp_path / "report.md").write_text("x")       # an earlier report counts only when nothing runs
        assert plan_first_state(tmp_path)[0] == "running"
    assert plan_first_state(tmp_path)[0] == "finished"
    (tmp_path / "report.md").unlink()
    state, line = plan_first_state(tmp_path)
    assert state == "stopped" and "ATTENTION" in line


def test_prompt_is_the_chosen_one_or_the_old_one(tmp_path):
    assert chosen_changes(tmp_path) == ()
    (tmp_path / "chosen.json").write_text(json.dumps({"sampling": "t0.6", "changes": ["prompt_F", "plan_first"]}))
    assert chosen_changes(tmp_path) == ("prompt_F", "plan_first")
    (tmp_path / "chosen.json").write_text(json.dumps({"sampling": "t1.0", "changes": []}))
    with pytest.raises(Stop):
        chosen_changes(tmp_path)


def test_a_model_without_its_template_is_not_complete(tmp_path):
    d = tmp_path / f"hub/models--{REPO_ID.replace('/', '--')}/snapshots/1"
    d.mkdir(parents=True)
    for n in ("config.json", "model.safetensors", "tokenizer.json"):
        (d / n).write_text("{}")
    assert model_state([tmp_path])[0] is None
    (d / "chat_template.jinja").write_text("x")
    assert model_state([tmp_path])[0] == d


def test_wait_logs_a_change_once_and_ends_at_the_limit():
    said, answers = [], iter([(None, "a", "A"), (None, "a", "A"), (None, "b", "B"), (7, "c", "C")])
    lab = SimpleNamespace(progress=lambda x: None, say=said.append)
    assert wait(lab, lambda: next(answers), 1, 0) == 7 and said == ["WAITING: A", "WAITING: B"]
    with pytest.raises(Stop, match="waited 0 hours. A"):
        wait(lab, lambda: (None, "a", "A"), 0, 0)


def test_comparison_never_changes_the_prompt_by_itself():
    old = rows()
    assert comparison(old, rows(solved=0.7), 300)[0].startswith("The gain carries over")
    assert comparison(old, rows(solved=0.3), 300)[0].startswith("TO DECIDE BY MARIUS")
    assert comparison(old, rows(), 300)[0].startswith("No reliable difference")

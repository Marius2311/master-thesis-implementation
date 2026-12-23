"""ops/regrade_runs.py: a run that failed only for the wording of a right answer is graded as solved, nothing else moves, the
work folder stays untouched, and a missing run of a later stage does not stop the report."""

import json
import re
import sys
from pathlib import Path

import pytest

from evaluation.harness_selection import load_run
from evaluation.trajectory_reward import score_trajectory
from ops import regrade_runs as regrade
from sdg_pipeline.db_bahn.tau2_domain.environment import DATA_DIR
from tests.db_bahn_helpers import oracle_trace


@pytest.fixture
def work(dom, tasks, keys, tmp_path):
    """Two settings on the same tickets; the reworded one was graded by the literal check."""
    ids = [i for i in json.loads((DATA_DIR / "split_tasks.json").read_text())["dev"]
           if keys[i]["template"] == "t_info_arrival" and any(c.endswith(" min") for c in tasks[i]["evaluation_criteria"]["communicate_info"] or [])][:4]
    assert ids
    for d in ("rows", "runs"):
        (tmp_path / d).mkdir()
    for name, reworded in (("4B_t0.6_plain", True), ("4B_t0.6_no_thinking", False)):
        with open(tmp_path / f"runs/{name}.jsonl", "w") as f:
            for i in ids:
                answer = "; ".join(tasks[i]["evaluation_criteria"]["communicate_info"])
                msgs = oracle_trace(dom, tasks[i], keys[i]) + [
                    {"role": "assistant", "content": re.sub(r"(\d+) min", r"\1-minute delay", answer) if reworded else answer}]
                score = score_trajectory(tasks[i], msgs, keys[i])
                assert score["score"] == 1.0, score
                if reworded:
                    score.update(score=0.0, task_solved=0.0, outcome_score=0.0)
                    score["components"]["communicate"] = False
                f.write(json.dumps({"task_id": i, "sample_idx": 0, "split": "dev", "template": keys[i]["template"], "truncated": False,
                                    "finish_reason": "stop", "score": score, "messages": msgs}) + "\n")
        (tmp_path / f"rows/{name}.json").write_text(json.dumps(load_run(tmp_path / f"runs/{name}.jsonl", keys)))
    (tmp_path / "settings.json").write_text(json.dumps({"data": str(DATA_DIR), "student": "small", "teacher": "large", "n_boot": 200}))
    return tmp_path


def files(folder: Path) -> dict:
    return {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def test_wording_is_corrected_and_nothing_is_written(work, monkeypatch, capsys, tmp_path_factory):
    before, out = files(work), tmp_path_factory.mktemp("new")
    monkeypatch.setattr(sys, "argv", ["x", "--work", str(work), "--out", str(out), "--workers", "1"])
    assert regrade.main() == 0
    assert files(work) == before
    text = capsys.readouterr().out
    assert re.search(r"4B_t0.6_plain +\d+ +0\.0 +100\.0", text) and "answers rejected now: 0" in text
    assert "open: the next step needs the run 4B_t1.0_plain" in text
    new = {n: json.loads((out / f"rows/4B_t0.6_{n}.json").read_text()) for n in ("plain", "no_thinking")}
    assert all(r["solved"] for r in new["plain"])
    assert new["no_thinking"] == json.loads((work / "rows/4B_t0.6_no_thinking.json").read_text())


def test_another_difference_stops_the_script(work, monkeypatch):
    p = work / "runs/4B_t0.6_plain.jsonl"
    r = json.loads(p.read_text().splitlines()[0])
    r["score"]["components"]["grounding"] = False
    regrade._load(str(DATA_DIR))
    with pytest.raises(ValueError, match="grounding"):
        regrade.regrade(json.dumps(r))

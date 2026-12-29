"""evaluation/new_template_check.py: right runs are counted, failed ones shown, and nothing but the pilot tickets is read."""
import json

import pytest

pytest.importorskip("tau2")

from evaluation import new_template_check as nc  # noqa: E402
from evaluation.trajectory_reward import score_trajectory  # noqa: E402
from tests.test_new_templates import pilot  # noqa: E402,F401
from sdg_pipeline.db_bahn.rollout import make_oracle, run_rollout  # noqa: E402


def test_report(pilot, tmp_path):  # noqa: F811
    some = {i: x for i, x in sorted(pilot.items()) if x[1]["template"] == "t_new_free_on_day"}
    (tmp_path / "tasks.json").write_text(json.dumps([t for t, _ in some.values()]))
    (tmp_path / "answer_keys.json").write_text(json.dumps({i: k for i, (_, k) in some.items()}))
    recs = [{**run_rollout(t, k, make_oracle(t, k), max_turns=20, rollout_timeout_s=120), "task_id": i, "split": nc.SPLIT, "sample_idx": 0}
            for i, (t, k) in some.items()]
    clean = next(r for r in recs if some[r["task_id"]][1]["twin_role"] == "twin")
    last = clean["messages"][-1]
    last["content"] = last["content"].replace(some[clean["task_id"]][0]["evaluation_criteria"]["communicate_info"][0], "somebody")
    clean["score"] = score_trajectory(*(some[clean["task_id"]][0], clean["messages"], some[clean["task_id"]][1]))
    recs[-1]["finish_reason"] = "error: ConnectError"
    (tmp_path / "runs.jsonl").write_text("\n".join(map(json.dumps, recs)))
    runs, lost = nc.load(tmp_path, tmp_path / "runs.jsonl")
    text = "\n".join(nc.report(runs, lost, len(some)))
    assert lost == 1 and len(runs) == len(some) - 1 and text.count("\n## ") == 1 and f"## {clean['task_id']}\n" in text
    (tmp_path / "runs.jsonl").write_text(json.dumps({**recs[0], "split": "test_new"}))
    with pytest.raises(SystemExit):
        nc.load(tmp_path, tmp_path / "runs.jsonl")

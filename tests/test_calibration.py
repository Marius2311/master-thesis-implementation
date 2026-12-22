"""WP2: the calibration report (evaluation/calibration.py) uses dev only and counts what it says."""

import json

import pytest

from evaluation import calibration as cal


def _key(template, level, role="none", pair=None, kinds=()):
    return {"template": template, "level": level, "twin_role": role, "pair_id": pair,
            "deviations": [{"kind": k, "recipe": r} for k, r in kinds]}


KEYS = {
    "a": _key("t1", "easy", "twin", "a"),
    "a__dev": _key("t1", "easy", "manipulated", "a", [("failure", "transient")]),
    "b": _key("t1", "hard"),
    "c": _key("t2", "hard", "twin", "c"),
    "c__dev": _key("t2", "hard", "manipulated", "c", [("departure", "skipped_step"), ("wrong_state", "value_corrupt")]),
    "x": _key("t2", "hard"),        # a test task
}
DEV = {"a", "a__dev", "b", "c", "c__dev"}


def _rec(tid, solved):
    return {"task_id": tid, "messages": [{"role": "user", "content": "?"}, {"role": "assistant", "content": "done"}],
            "score": {"score": float(solved), "components": {"db": bool(solved)}}, "finish_reason": "stop"}


def test_selection_keeps_pairs_complete():
    assert cal.select(KEYS, DEV) == ["a", "a__dev", "b", "c", "c__dev"]
    assert cal.select(KEYS, DEV, per_template=1) == ["a", "a__dev", "c", "c__dev"]


def test_every_breakdown_counts_the_right_tasks():
    s = cal.summarise([_rec("a", 1), _rec("a__dev", 0), _rec("b", 0), _rec("c", 1), _rec("c__dev", 1)], KEYS, DEV)
    assert (s["overall"]["n"], s["overall"]["success"]) == (5, 0.6)
    assert s["per_level"]["hard"] == {**s["per_level"]["hard"], "n": 3, "success": 0.667}
    assert {k: v["success"] for k, v in s["per_kind"].items()} == {"failure": 0.0, "departure": 1.0, "wrong_state": 1.0}
    assert s["clean_vs_manipulated"]["manipulated"]["n"] == 2 and s["clean_vs_manipulated"]["clean"]["n"] == 3
    assert s["pairs_solved"] == {"only_clean": 1, "both": 1}
    assert s["failed_components"] == {"db": 2}


def test_a_task_outside_dev_is_refused():
    with pytest.raises(ValueError, match="not a dev task"):
        cal.summarise([_rec("x", 1)], KEYS, DEV)


def test_targets():
    def model(easy, hard):
        return {"overall": {"n": 10, "success": (easy + hard) / 2}, "per_template": {"t1": {"success": easy}, "t2": {"success": hard}},
                "per_level": {"easy": {"success": easy}, "hard": {"success": hard}}}
    ok = cal.verdict(model(0.6, 0.1), model(1.0, 0.8))
    assert ok == {"base_in_range": True, "base_solves_some_hard": True, "base_harder_levels_lower": True,
                  "large_solves_most_hard": True, "templates_large_never_solves": []}
    bad = cal.verdict(model(0.1, 0.0), model(1.0, 0.0))
    assert not (bad["base_in_range"] or bad["base_solves_some_hard"] or bad["large_solves_most_hard"])
    assert bad["templates_large_never_solves"] == ["t2"]
    assert cal.verdict(None, None)["base_in_range"] is None


def test_command_line(tmp_path):
    (tmp_path / "answer_keys.json").write_text(json.dumps(KEYS))
    (tmp_path / "split_tasks.json").write_text(json.dumps({"dev": sorted(DEV), "test": ["x"]}))
    (tmp_path / "t.jsonl").write_text(json.dumps(_rec("b", 1)) + "\n")
    import subprocess
    import sys
    from pathlib import Path
    subprocess.run([sys.executable, "evaluation/calibration.py", "report", "--data", str(tmp_path), "--base", "m",
                    "--large", "n", "--traces", f"m={tmp_path / 't.jsonl'}", "--out", str(tmp_path / "r.json")],
                   check=True, cwd=Path(__file__).resolve().parents[1], env={"PYTHONPATH": ".", "PATH": "/usr/bin:/bin"},
                   capture_output=True)
    res = json.loads((tmp_path / "r.json").read_text())
    assert res["split"] == "dev" and res["models"]["m"]["overall"]["n"] == 1

"""tests/test_rl_stats.py: the rule for the checkpoint, the choice of the number of attempts at a time and the GPU load (ops/lib)."""
import json
from types import SimpleNamespace

import pytest

from ops.lib import rl_stats, sft_stats


def dev(folder, name, solved, reward, n=1000):
    f = folder / f"dev_ep{name}.jsonl"
    f.write_text("".join(json.dumps({"score": {"score": float(i < solved), "combined_reward": reward}}) + "\n" for i in range(n)))
    return str(f)


def test_reward_decides_only_within_one_point(tmp_path):
    files = [dev(tmp_path, 8, 861, 0.9), dev(tmp_path, 16, 862, 0.70), dev(tmp_path, 24, 872, 0.70), dev(tmp_path, 40, 870, 0.75), dev(tmp_path, 32, 862, 0.74)]
    # equal reward: the earlier one
    assert [sft_stats.pick(files), sft_stats.pick(files, 0.01), sft_stats.pick(files[1:3], 0.01)] == ["dev_ep24", "dev_ep40", "dev_ep16"]


def runs(folder, **seconds):
    out = []
    for n, s in seconds.items():
        (folder / f"at{n}").mkdir()
        (folder / f"at{n}/stats.jsonl").write_text(json.dumps({"attempt_seconds": s, "update_seconds": 1, "solved": 1}))
        out.append(folder / f"at{n}")
    return out


def test_another_number_of_attempts_must_be_clearly_faster(tmp_path, capsys):
    a, b, c = runs(tmp_path, _48=100, _96=80, _128=95)
    rl_stats.speed([a, b, c])
    assert capsys.readouterr().out.split()[-1] == "96"
    rl_stats.speed([a, c])
    assert capsys.readouterr().out.split()[-1] == "48"


def test_load(tmp_path, capsys):
    f = tmp_path / "gpu.csv"
    f.write_text("2026/12/30 14:00:00.000, 90, 300.5, 80000\n2026/12/30 14:00:10.000, 100, 390.0, 20000\n2026/12/30, [N/A], 1, 2\nhalf")
    rl_stats.load_of_gpu(f)
    assert "50% of the time, load 90%, 300 W" in (out := capsys.readouterr().out) and "load 100%, 390 W" in out


def pool_and_runs(tmp_path, base, **solved):
    """200 pairs; every run solves its first tasks. The folders look like those of ops/rl_run.sh."""
    keys = {f"{i}{r}": {"pair_id": str(i), "twin_role": w, "deviations": d} for i in range(200)
            for r, w, d in (("a", "manipulated", [{"kind": "failure"}]), ("b", "twin", []))}
    (tmp_path / "answer_keys.json").write_text(json.dumps(keys))

    def write(name, ep, n):
        (tmp_path / name).mkdir()
        f = tmp_path / name / f"dev_ep{ep}.jsonl"
        f.write_text("".join(json.dumps({"task_id": t, "score": {"score": float(i < n), "combined_reward": 0.0}}) + "\n" for i, t in enumerate(keys)))
        (tmp_path / name / f"dev_ep{ep}.jsonl.done").touch()
        (tmp_path / f"summary_{name}.txt").write_text("RL\nfinished 30 Dec 12:00\n")
    write("base", 0, base)
    for name, n in solved.items():
        write(name, 8, n)
    return tmp_path


def test_a_weak_first_seed_of_rl_only_is_the_last(tmp_path, capsys):
    p = pool_and_runs(tmp_path, 80, rl_only_s42=82)
    assert [rl_stats.rl_only(p, p, s) for s in (42, 43, 44)] == [0, 10, 10]
    assert "+0.5 points" in capsys.readouterr().out


def test_two_seeds_far_behind_save_the_third(tmp_path, capsys):
    p = pool_and_runs(tmp_path, 80, rl_only_s42=200, rl_only_s43=259, sft_rl_s42=340, sft_rl_s43=340)
    assert [rl_stats.rl_only(p, p, s) for s in (43, 44)] == [0, 10]
    assert "35.0 and 20.2 points below" in capsys.readouterr().out
    (p / "summary_sft_rl_s43.txt").write_text("RL\nSTOPPED: x\n")
    assert rl_stats.rl_only(p, p, 44) == 0          # a missing number never saves a run


def test_one_close_seed_keeps_the_third(tmp_path):
    p = pool_and_runs(tmp_path, 80, rl_only_s42=200, rl_only_s43=260, sft_rl_s42=340, sft_rl_s43=340)
    assert rl_stats.rl_only(p, p, 44) == 0


def test_two_models_on_the_tickets_with_a_deviation_and_their_twins(tmp_path, capsys):
    p = pool_and_runs(tmp_path, 80, full=200, react=100)
    rl_stats.versus(SimpleNamespace(pool=p, a=p / "full", b=p / "react", within_a=0.01, within_b=0.0))
    out = capsys.readouterr().out
    assert out.count("25.0% against 50.0%, -25.0 points") == 3 and "with a deviation (200)" in out and "all tasks (400)" in out
    (p / "react/dev_ep8.jsonl.done").unlink()
    with pytest.raises(SystemExit, match="not complete"):
        rl_stats.chosen(p / "react", 0.0)

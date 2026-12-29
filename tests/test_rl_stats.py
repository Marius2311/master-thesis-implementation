"""tests/test_rl_stats.py: the rule for the checkpoint, the choice of the number of attempts at a time and the GPU load (ops/lib)."""
import json

from ops.lib import rl_stats, sft_stats


def dev(folder, name, solved, reward, n=1000):
    f = folder / f"dev_ep{name}.jsonl"
    f.write_text("".join(json.dumps({"score": {"score": float(i < solved), "combined_reward": reward}}) + "\n" for i in range(n)))
    return str(f)


def test_reward_decides_only_within_one_point(tmp_path, capsys):
    files = [dev(tmp_path, 8, 861, 0.9), dev(tmp_path, 16, 862, 0.70), dev(tmp_path, 24, 872, 0.70), dev(tmp_path, 40, 870, 0.75), dev(tmp_path, 32, 862, 0.74)]
    sft_stats.best(files)
    sft_stats.best(files, 0.01)
    sft_stats.best(files[1:3], 0.01)      # equal reward: the earlier one
    assert capsys.readouterr().out.split() == ["dev_ep24", "dev_ep40", "dev_ep16"]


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

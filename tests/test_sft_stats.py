"""
tests/test_sft_stats.py
=======================
The limits at which ops/sft_run.sh all stops before the expensive training (ops/lib/sft_stats.py). CPU, no torch.
"""
import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "ops/lib/sft_stats.py"


def stats(*args, **env) -> str:
    r = subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    return r.stdout


def write(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    return path


def example(pair: int) -> dict:
    return {"_meta": {"pair_id": f"p{pair}", "task_id": f"p{pair}", "template": f"t{pair % 57}"}}


def test_data(tmp_path):
    train = [example(i) for i in range(57) for _ in range(2)]
    write(tmp_path / "full_val.jsonl", [example(99), example(99)])
    write(tmp_path / "full_train.jsonl", train)
    assert stats("data", tmp_path, "full", MIN_EXAMPLES="116") == ""
    assert "only 116 examples" in stats("data", tmp_path, "full")
    write(tmp_path / "full_train.jsonl", train[1:])
    assert "1 pairs are not complete" in stats("data", tmp_path, "full", MIN_EXAMPLES="1")
    write(tmp_path / "full_train.jsonl", train[2:])
    assert "only 56 of the 57" in stats("data", tmp_path, "full", MIN_EXAMPLES="1")


def test_alarms(tmp_path):
    def run(val, solved, hours):
        d = tmp_path / "run/trainer/checkpoint-12"
        d.mkdir(parents=True, exist_ok=True)
        (d / "trainer_state.json").write_text(json.dumps({"log_history": [{"eval_loss": v} for v in val]}))
        (tmp_path / "hours").write_text(str(hours))
        dev = write(tmp_path / "dev.jsonl", [{"score": {"score": float(i < solved)}} for i in range(48)])
        return stats("alarms", tmp_path / "run", dev, tmp_path / "hours")
    assert run([1.0, 0.8], 5, 9) == ""
    assert "did not lower" in run([1.0, 1.0], 5, 9)
    assert "do not fit together" in run([11.0, 10.0], 5, 9)
    assert "solved none of 48" in run([1.0, 0.8], 0, 9)
    assert "30 hours" in run([1.0, 0.8], 5, 30)


def test_best_is_the_earlier_epoch_if_equal(tmp_path):
    files = [write(tmp_path / f"dev_ep{n}.jsonl", [{"score": {"score": float(i < k)}} for i in range(10)]) for n, k in ((1, 3), (2, 5), (3, 5))]
    assert stats("best", *files).strip() == "dev_ep2"

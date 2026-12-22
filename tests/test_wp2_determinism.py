"""WP2: the generator regenerates byte-identically (CLAUDE.md hard rule 3).

Two runs in separate processes, with different hash seeds, on a few templates that cover every way a pair is
made (rejected proposal with a template twin, injected deviations, plan mismatches) must write identical files.
CI and the acceptance of WP2 compare two complete small builds the same way."""

import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TEMPLATES = ["t_action_batch_conflict", "t_action_reinforcement", "t_info_connection", "t_action_maintenance",
             "t_info_employee_refine", "t_action_cascade"]


def _start(data_dir: Path, out: Path, hash_seed: str) -> subprocess.Popen:
    out.mkdir()
    shutil.copy(data_dir / "db.json", out / "db.json")
    code = ("import sys; import sdg_pipeline.db_bahn.gen_tasks as gt; "
            f"gt.TEMPLATES[:] = [s for s in gt.TEMPLATES if s.fn.__name__ in {TEMPLATES!r}]; "
            f"sys.argv = ['gen_tasks.py', '--seed', '42', '--profile', 'small', '--out-dir', {str(out)!r}]; gt.main()")
    env = {"PYTHONPATH": str(REPO), "DB_BAHN_DATA": str(out), "LOGURU_LEVEL": "ERROR", "PATH": "/usr/bin:/bin",
           "PYTHONHASHSEED": hash_seed}
    return subprocess.Popen([sys.executable, "-c", code], cwd=REPO, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)


def test_regeneration_is_byte_identical(data_dir, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for p in [_start(data_dir, a, "1"), _start(data_dir, b, "2")]:
        text, _ = p.communicate(timeout=900)
        assert p.returncode == 0, text[-3000:]
    for name in ("tasks.json", "answer_keys.json", "split_tasks.json", "pool_report.md"):
        assert (a / name).read_bytes() == (b / name).read_bytes(), name
    assert b"__dev" in (a / "tasks.json").read_bytes() and b"__twin" in (a / "tasks.json").read_bytes()

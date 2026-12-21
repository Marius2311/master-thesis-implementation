"""WP2: the generator (task draws, deviation picks, twins, splits) regenerates byte-identically.

Replaces the WP0 legacy-equivalence test, which WP2 retired on purpose: the pool now contains twin pairs,
deviation labels and a dev split, so it can no longer equal the legacy pool. Two runs of the generator on
two small templates (one injected-pair template, one ticket-steered twin template) must write identical
files (CLAUDE.md hard rule 3)."""

import shutil
import subprocess
import sys
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
TEMPLATES = ["t_action_status_conflict", "t_action_batch_conflict"]
def _generate(data_dir: Path, out: Path):
    out.mkdir()
    shutil.copy(data_dir / "db.json", out / "db.json")
    code = ("import sys; import sdg_pipeline.db_bahn.gen_tasks as gt; "
            f"gt.TEMPLATES[:] = [s for s in gt.TEMPLATES if s.fn.__name__ in {TEMPLATES!r}]; "
            f"sys.argv = ['gen_tasks.py', '--seed', '42', '--out-dir', {str(out)!r}]; gt.main()")
    env = {"PYTHONPATH": str(REPO), "DB_BAHN_DATA": str(out), "LOGURU_LEVEL": "ERROR", "PATH": "/usr/bin:/bin"}
    p = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True, text=True, timeout=1800)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]


def test_regeneration_is_byte_identical(data_dir, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    _generate(data_dir, a)
    _generate(data_dir, b)
    for name in ("tasks.json", "answer_keys.json", "split_tasks.json"):
        assert (a / name).read_bytes() == (b / name).read_bytes(), name
    assert b"__dev" in (a / "tasks.json").read_bytes() and b"__twin" in (a / "tasks.json").read_bytes()

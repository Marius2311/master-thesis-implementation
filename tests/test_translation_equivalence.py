"""
tests/test_translation_equivalence.py
=====================================
WP0 acceptance (implementation brief §6): the English task pool is the German pool of commit ce44439,
translated. Every task keeps its split, template, fault, answer key (oracle calls, injections,
reference actions, assertions, communicate items, facts) and ticket anchors; only the language changed.

The legacy side is the committed fixture tests/fixtures/wp0_legacy_pool.json.gz (built from a
generation at ce44439 with `translation_check.py --dump-legacy`); it is mapped through
sdg_pipeline/db_bahn/translation_map.py and compared task by task with the generated pool (see
conftest). Plain python3 for the comparison; the pool itself is generated in the tau2 venv.

The fixture may cover a SUBSET of the templates (it does at the moment: the templates where the
translation could change orderings or ids — filter combos, station groups — plus connections, name
search, refusal, transient faults, a cascade and a ticket-variant template). Each template draws from
its own rng streams, so a subset compares exactly; any English pool (CI, the smoke script, a full
generation) is checked on those templates.

The comparison is pinned to seed 42 and the default generator arguments — the only pool the fixture
describes. A later work package that changes the generator ON PURPOSE (WP2: twins, dev split) retires
this test together with the fixture; until then any difference is a translation bug.
"""
import gzip
import json
from pathlib import Path

import pytest

from sdg_pipeline.db_bahn.translation_check import compare, legacy_to_english, raw_signatures

FIXTURE = Path(__file__).parent / "fixtures" / "wp0_legacy_pool.json.gz"


@pytest.fixture(scope="module")
def result(data_dir):
    if not FIXTURE.exists():
        pytest.skip(f"legacy fixture missing: {FIXTURE}")
    with gzip.open(FIXTURE, "rt", encoding="utf-8") as f:
        legacy = legacy_to_english(json.load(f))
    res = compare(raw_signatures(Path(data_dir)), legacy)
    if len(res["templates_missing_in_english"]) == len(res["templates_compared"]):
        # a partial scratch pool without any covered template (gen_tasks.py itself hard-fails when a
        # template of its registry produces no task, so a full pool never lands here)
        pytest.skip("the pool contains none of the templates the fixture covers")
    return res


def test_every_covered_template_is_present(result):
    assert not result["templates_missing_in_english"], result["templates_missing_in_english"]


def test_same_tasks(result):
    assert result["n_english"] == result["n_legacy"], result
    assert not result["n_only_in_english"] and not result["n_only_in_legacy"], \
        {k: result[k] for k in ("only_in_english", "only_in_legacy")}


def test_same_counts_per_template_and_split(result):
    assert result["counts_per_template_and_split_equal"]


def test_identical_structure_task_by_task(result):
    assert result["identical"], json.dumps({"field_diffs": result["field_diffs"],
                                            "examples": result["examples"][:5]}, ensure_ascii=False,
                                           indent=1, default=str)

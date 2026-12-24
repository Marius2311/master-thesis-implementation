"""ops/large_check.py: the measure "solved and format-valid" and the comparison (invented rows)."""

from ops.large_check import differences, with_usable
from tests.test_plan_first import rows


def test_usable_needs_both_in_the_same_run():
    found = with_usable(rows())
    assert all(r["m"]["usable"][0] == (r["solved"] and r["m"]["format_valid"][0]) for r in found)
    assert 0 < sum(r["m"]["usable"][0] for r in found) < min(sum(r["solved"] for r in found), sum(r["m"]["format_valid"][0] for r in found))


def test_differences_point_from_the_first_to_the_second():
    c = differences(with_usable(rows(solved=0.4, valid=0.3)), with_usable(rows(solved=0.7, valid=0.6, no_plan=0.2)), 300)
    assert c["usable"]["diff"] > 0 and c["usable"]["reliable"] and c["missing_plan"]["diff"] < 0 < c["task_success"]["diff"]

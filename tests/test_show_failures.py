"""The text view of a selection (ops/show_failures.py): ASCII, bounded, the same choice every time, dev only."""

import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("show_failures", Path(__file__).resolve().parents[1] / "ops/show_failures.py")
show = importlib.util.module_from_spec(spec)
spec.loader.exec_module(show)


def run(task: str, template: str, cause: str | None, sample: int = 0):
    return ({}, {"task_id": task, "sample": sample, "template": template, "causes": [(0, cause)] if cause else []}, {})


def test_lines_are_ascii_and_cut():
    assert show.plain("Köln – ok\n→ “x”") == 'Koeln - ok -> "x"'
    assert len(show.plain("a" * 999)) == show.WIDTH and show.plain("a" * 999).endswith("[..]")
    assert show.middle_out("a" * 50 + "b" * 50, 10, 5) == "a" * 10 + " [..] " + "b" * 5


def test_pick_takes_turns_between_causes_and_templates_and_shows_a_ticket_once():
    runs = [run(f"a{i}", "t_a", "wrong_plan") for i in range(5)] + [run("b", "t_b", "wrong_plan"), run("b", "t_b", "wrong_plan", 1),
            run("c", "t_c", "wrong_answer"), run("ok", "t_a", None)]
    got = show.pick(runs)
    assert got == show.pick(runs[::-1])
    ids = [x[1]["task_id"] for x in got]
    assert sorted(ids) == ["a0", "a1", "a2", "a3", "a4", "b", "c"]
    assert ids[1] == "c" and "b" in ids[:3]          # every cause first, then a new template before a second t_a


def test_portions_are_bounded_and_complete(monkeypatch):
    monkeypatch.setattr(show, "show", lambda x: [x[1]["task_id"]] * 70)
    runs = [run(f"a{i}", "t_a", "wrong_plan") for i in range(9)]
    parts = [show.portion(runs, n) for n in (1, 2, 3)]
    assert [len(p) for p in parts] == [280, 280, 70] and len({x for p in parts for x in p}) == 9
    assert show.portion(runs, 4) == ["no more failed runs"]


def test_other_splits_are_refused(tmp_path):
    (tmp_path / "data").mkdir(), (tmp_path / "runs").mkdir()
    (tmp_path / "data/answer_keys.json").write_text("{}")
    (tmp_path / "data/tasks.json").write_text("[]")
    (tmp_path / "runs/x.jsonl").write_text('{"split": "test", "task_id": "a"}\n')
    with pytest.raises(SystemExit, match="dev"):
        show.load(tmp_path, "x")


def ended(last: str, components: dict, need=("MA-1", "already")):
    msgs = [{"role": "user", "content": "x"}, {"role": "assistant", "content": f"<think>MA-1 already</think>{last}"}]
    key = {"task": {"evaluation_criteria": {"communicate_info": list(need)}}, "say": list(need)}
    return show.ending(({"messages": msgs}, {"components": components}, key))


def test_ending_tells_missing_work_from_an_answer_in_the_wrong_place():
    only = {"communicate": False, "completed": True, "db_match": True}
    assert ended('<check step="1">ok – MA-1 already there</check>', only) == ("facts only inside tags", ["MA-1", "already"], True)
    assert ended('<check step="1">ok – MA-1 already there</check>', {**only, "db_match": False})[2] is False
    assert ended('<check step="1">ok</check>\nMA-1 is there.', only) == ("answer", ["already"], False)
    assert ended('<revise from="2">\n2. a(b="c") | expect: d\n</revise>', only)[0] == "revision, next call not made"
    assert ended('<check step="1">ok</check>', only)[0] == "checks only"
    assert ended("MA-1", {**only, "completed": False})[0] == "cut off"


def test_checks_without_a_result_count_as_invented():
    check = {"role": "assistant", "content": '<check step="1">ok</check>'}
    assert show.invented([{"role": "user", "content": "Please continue."}, check])
    assert not show.invented([{"role": "tool", "content": "{}"}, check])

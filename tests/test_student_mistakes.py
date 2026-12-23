"""Mistakes of the student that the teacher repairs (sdg_pipeline/db_bahn/student_mistakes.py), with scripted models."""
import json

import pytest

pytest.importorskip("tau2")

from evaluation.label_check import shows_repaired_mistake  # noqa: E402
from sdg_pipeline.db_bahn import rollout as ro  # noqa: E402
from sdg_pipeline.db_bahn.rollout import make_oracle, run_rollout  # noqa: E402
from sdg_pipeline.db_bahn.student_mistakes import propose, repair, run_all, steps_to_ask  # noqa: E402


@pytest.fixture(scope="module")
def single(tasks, keys):
    """A clean task without a twin whose reference solution has one call in each of at least three turns."""
    for tid, k in sorted(keys.items()):
        if not k.get("pair_id") and not k.get("deviations") and not k.get("choices") and len(k["oracle_calls"]) >= 3:
            run = run_rollout(tasks[tid], k, make_oracle(tasks[tid], k), 20, 60, native=True)["messages"]
            if len(steps_to_ask(run)) >= 2 and not any("<revise" in m["content"] for m in run[2:]):
                return tid, run
    pytest.skip("no such task in this pool")


def _student(garble):
    """Repeats the call of `run` at this turn, with nonsense arguments if garble(turn)."""
    def make(run):
        turns = [m for m in run if m["role"] == "assistant"]

        def call(messages, tools):
            t = sum(m["role"] == "assistant" for m in messages)
            fn = turns[t]["tool_calls"][0]["function"]
            args = json.loads(fn["arguments"])
            if garble(t):
                args = {k: "bogus" for k in args} or {"bogus": 1}
            return f"<think>\nI am the student.\n</think>\n\nno tags at all\n<tool_call>\n" \
                   f"{json.dumps({'name': fn['name'], 'arguments': args})}\n</tool_call>", [], "stop"
        return call
    return make


def test_the_first_rejected_call_is_kept_with_the_teachers_check(tasks, keys, single):
    tid, run = single
    res = propose(tasks[tid], keys[tid], run, _student(lambda t: True)(run), 1, 60)
    assert res["messages"] and res["turn"] in steps_to_ask(run) and res["samples"] == 1
    *before, wrong, answer = res["messages"]
    assert before == run[1:len(before) + 1]                         # everything before is the teacher's run
    assert "I am the student." in wrong["content"] and "<check" in wrong["content"] and "no tags" not in wrong["content"]
    assert "bogus" in wrong["tool_calls"][0]["function"]["arguments"] and answer["content"].startswith('{"error"')


def test_right_calls_and_unreadable_turns_are_no_mistakes(tasks, keys, single):
    tid, run = single
    res = propose(tasks[tid], keys[tid], run, _student(lambda t: False)(run), 2, 60)
    assert res["messages"] is None and res["samples"] == 2 * len(steps_to_ask(run))
    assert propose(tasks[tid], keys[tid], run, lambda m, t: ("just text", [], "stop"), 1, 60)["messages"] is None


def test_a_turn_with_the_plan_is_never_asked(single):
    assert 0 not in steps_to_ask(single[1])


def _repairing(tasks, keys, tid, run, turn, revise=True):
    """A teacher that reports the rejected call, revises the plan and then follows the reference solution."""
    texts = [m["content"] for m in run if m["role"] == "assistant"]
    calls = [m.get("tool_calls") for m in run if m["role"] == "assistant"]
    first = texts[0][texts[0].index("<plan>"):texts[0].index("</plan>")].splitlines()

    def call(messages, tools):
        t = sum(m["role"] == "assistant" for m in messages)
        old = t - 1                                                  # one turn behind the reference solution
        if t == turn + 1:
            moved = [f"{int(x.split('.')[0]) + 1}.{x.split('.', 1)[1]}" for x in first
                     if x.split(".")[0].isdigit() and int(x.split(".")[0]) > turn]
            text = f'<check step="{turn + 1}">deviation: failure - the call was refused</check>\n'
            if revise:
                text += f'<revise from="{turn + 2}">\n' + "\n".join(moved) + "\n</revise>\n"
        else:
            text = texts[old].replace(f'step="{old}"', f'step="{t}"')
        for c in calls[old] or []:
            f = c["function"]
            text += f"\n<tool_call>\n{json.dumps({'name': f['name'], 'arguments': json.loads(f['arguments'])})}\n</tool_call>"
        return text, [], "stop"
    return call


def test_the_teacher_repairs_the_mistake_and_every_try_is_stored(tasks, keys, single):
    tid, run = single
    got = propose(tasks[tid], keys[tid], run, _student(lambda t: True)(run), 1, 60)
    prefix = [run[0], *got["messages"]]
    att = repair(tasks[tid], keys[tid], prefix, _repairing(tasks, keys, tid, run, got["turn"]), 3, 1, 20, 60)
    assert [a["kind"] for a in att] == ["student_mistake"] and att[0]["why_not"] == []
    assert shows_repaired_mistake(att[0]) and att[0]["self_caused"][0]["turn"] == got["turn"]
    # reported but without a new plan: stored, tried again, never an example
    bad = repair(tasks[tid], keys[tid], prefix, _repairing(tasks, keys, tid, run, got["turn"], revise=False), 2, 1, 20, 60)
    assert len(bad) == 2 and not any(map(shows_repaired_mistake, bad))


def test_a_run_stops_at_its_target_continues_and_reports_a_lost_server(tmp_path):
    out, jobs = tmp_path / "x.jsonl", [(f"t{i}", None) for i in range(10)]
    done = []

    def work(job):
        done.append(job[0])
        return {"task_id": job[0], "ok": True}
    assert run_all(jobs, work, lambda r: r["ok"], 3, out, 1) == 0 and done == ["t0", "t1", "t2"]
    with open(out, "a") as f:
        f.write('{"task_id": "t3", "o')                             # a killed run left half a line
    assert run_all(jobs, work, lambda r: r["ok"], 5, out, 1) == 0 and done[3:] == ["t3", "t4"]
    assert [json.loads(line)["task_id"] for line in out.read_text().splitlines()] == ["t0", "t1", "t2", "t3", "t4"]

    def lost(job):
        raise ro.ServerUnavailable("gone")
    assert run_all(jobs, lost, lambda r: r["ok"], 9, out, 1) == 3
    assert len(out.read_text().splitlines()) == 5

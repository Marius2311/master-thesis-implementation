"""Training-data mode of the rollouts (sdg_pipeline/db_bahn/generation.py) with scripted teachers."""
import json
import os
import re
import subprocess
import sys
from argparse import Namespace

import pytest

pytest.importorskip("tau2")

from agent_format.harness import FINAL_CHECK, NOTE  # noqa: E402
from agent_format.parser import parse_trace  # noqa: E402
from evaluation.label_check import usable  # noqa: E402
from agent_format.parser import _parse_steps  # noqa: E402
from sdg_pipeline.db_bahn.generation import FORMAT_HELP, solve_generation, wrong_arguments  # noqa: E402
from sdg_pipeline.db_bahn.rollout import make_oracle, run_rollout  # noqa: E402

ARGS = Namespace(free_runs=0, clean_tries=0, turn_resamples=2, gen_segments=6, max_turns=20, rollout_timeout_s=120,
                 native_tools=False)


@pytest.fixture(scope="module")
def pair(tasks, keys):
    """Both twins of a labelled wrong_state with a write after it."""
    for tid, k in sorted(keys.items()):
        labs = k.get("deviations") or []
        if k.get("twin_role") == "manipulated" and len(labs) == 1 and labs[0]["kind"] == "wrong_state" \
                and not labs[0].get("delay") and not k["plan_forks"] and len(k["oracle_calls"]) >= 3 \
                and labs[0]["detect_oracle_step"] < len(k["oracle_calls"]):
            twin = next(i for i, x in keys.items() if x.get("pair_id") == k["pair_id"] and i != tid)
            return tid, twin
    pytest.skip("no labelled pair in this pool")


class Teacher:
    """The scripted oracle, spoiled by `spoil(turn, n_th_sample_of_that_turn, text)`. It reads its position from the
    history, so it can be sampled again and continued from any prefix."""

    def __init__(self, task, key, spoil):
        self.task, self.key, self.spoil = task, key, spoil
        self.seen, self.prompts, self.segments = {}, [], 0

    def make_call(self, temp_bump=0.0):
        self.segments += 1

        def call(messages, tools):
            turn = sum(m["role"] == "assistant" for m in messages)
            self.prompts.append(json.dumps(messages))
            oracle = make_oracle(self.task, self.key)
            for _ in range(turn):
                oracle(messages, tools)
            text, calls, fr = oracle(messages, tools)
            self.seen[turn] = self.seen.get(turn, 0) + 1
            return self.spoil(turn, self.seen[turn], text), calls, fr
        return call


def _solve(tasks, keys, tid, spoil, **over):
    t = Teacher(tasks[tid], keys[tid], spoil)
    return t, solve_generation(tasks[tid], keys[tid], t.make_call, Namespace(**{**vars(ARGS), **over}), {})


def _last(keys, tid):
    return len(keys[tid]["oracle_calls"])


def test_a_good_run_is_kept_as_it_is(tasks, keys, pair):
    for tid in pair:
        t, res = _solve(tasks, keys, tid, lambda turn, n, text: text)
        assert res["generation"] == {"free": 0, "segments": 1, "continued": 0, "restarts": 0, "clean": 0,
                                     "best": 0, "turns_rejected": {}, "usable": True, "why_not": []}
        assert res["recovery_mode"] == "direct"


def test_a_broken_turn_is_sampled_again_without_a_hint(tasks, keys, pair):
    def spoil(turn, n, text):
        if turn == 0 and n == 1:
            return text.replace("| expect:", "|")         # plan without expectations
        if turn == 1 and n == 1:
            return text.replace("<check", "<chk")          # no readable check
        return text
    t, res = _solve(tasks, keys, pair[1], spoil)
    assert res["generation"]["usable"] and res["generation"]["segments"] == 1
    assert sum(res["generation"]["turns_rejected"].values()) >= 2
    assert t.prompts[0] == t.prompts[1] and t.prompts[2] == t.prompts[3]     # same history, nothing about the error
    assert "<chk" not in json.dumps(res["messages"])


def test_a_hidden_deviation_is_sampled_again(tasks, keys, pair):
    tid = pair[0]
    at = keys[tid]["deviations"][0]["detect_oracle_step"]

    def spoil(turn, n, text):
        if turn == at and n == 1:
            return f'<check step="{at}">ok</check>\n' + text[text.index("<tool_call>"):]
        return text
    t, res = _solve(tasks, keys, tid, spoil)
    assert res["generation"]["usable"] and res["generation"]["turns_rejected"].get("deviation_not_reported") == 1


def test_a_wrong_answer_continues_from_the_last_good_step(tasks, keys, pair):
    tid = pair[1]
    end = _last(keys, tid)
    t, res = _solve(tasks, keys, tid, lambda turn, n, text:
                    text.split("Result:")[0] + "Max Muster (MA-99999) did it." if turn == end and n == 1 else text)
    assert res["generation"]["usable"] and res["recovery_mode"] == "generation"
    assert (res["generation"]["segments"], res["generation"]["continued"], res["generation"]["restarts"]) == (2, 1, 0)
    assert t.seen[0] == 1 and t.seen[end] == 2             # only the answer was written again
    assert "MA-99999" not in json.dumps(res["messages"])


def test_a_stuck_turn_goes_back_step_by_step_and_then_starts_anew(tasks, keys, pair):
    tid = pair[1]
    # turn 2 stays broken until the search has written turn 1 anew
    t = Teacher(tasks[tid], keys[tid], None)
    t.spoil = lambda turn, n, text: text.replace("<check", "<chk") if turn == 2 and t.seen.get(1, 0) < 3 else text
    res = solve_generation(tasks[tid], keys[tid], t.make_call, ARGS, {})
    assert res["generation"]["usable"]
    assert res["generation"]["continued"] >= 1 and res["generation"]["segments"] == t.segments


def test_the_limit_holds_and_the_failure_is_named(tasks, keys, pair):
    t, res = _solve(tasks, keys, pair[1], lambda turn, n, text: text.replace("| expect:", "|"), gen_segments=3)
    g = res["generation"]
    assert not g["usable"] and g["segments"] == t.segments == 3 and g["restarts"] == 2
    assert res["recovery_mode"] == "failed" and res["finish_reason"] == "turn_rejected"
    assert len(t.prompts) == 3 * (1 + ARGS.turn_resamples)
    assert "not_solved" in g["why_not"]


@pytest.mark.parametrize("aids", [(), ("plan_first",), ("plan_status", "final_check")])
def test_every_oracle_trace_passes_the_gate(tasks, keys, aids):
    """The gate must never reject what the reference agent does: one task per template and one per recipe."""
    seen = set()
    for tid, k in sorted(keys.items()):
        kinds = {x["recipe"] for x in k.get("deviations") or []} or {k["template"]}
        if kinds <= seen:
            continue
        seen |= kinds
        t, res = _solve(tasks, keys, tid, lambda turn, n, text: text, harness_aids=aids)
        assert res["generation"]["usable"] and not res["generation"]["turns_rejected"], (tid, res["generation"])
        assert parse_trace(res["messages"]).format_valid and not usable(res, k)


# --- every rollout is kept, and a mistake of the teacher is replaced --------------------------------------
class Clumsy(Teacher):
    """Garbles its call at turn 1 the first time, which the domain answers with an error; afterwards it reports the
    error, revises the plan and goes on. `broken`: that many samples of the turn after the mistake have no readable check."""

    def __init__(self, task, key, broken=0, react=True):
        super().__init__(task, key, None)
        self.broken, self.react = broken, react

    def make_call(self, temp_bump=0.0):
        self.segments += 1

        def call(messages, tools):
            done = [m for m in messages if m["role"] == "assistant"]
            turn = len(done)
            slipped = turn > 1 and "bogus" in json.dumps(done[1])
            oracle, texts = make_oracle(self.task, self.key), []
            for _ in range(turn + 1):
                texts.append(oracle(messages, tools)[0])
            at = ("slipped" if slipped else "", turn)
            self.seen[at] = n = self.seen.get(at, 0) + 1
            if turn == 1 and n == 1:
                head, body = texts[1].split("<tool_call>")
                c = json.loads(body.split("</tool_call>")[0])
                c["arguments"] = {k: "bogus" for k in c["arguments"]}
                return f"{head}<tool_call>\n{json.dumps(c)}\n</tool_call>", [], "stop"
            if slipped and turn == 2:
                steps = texts[0].split("</plan>")[0].splitlines()[2:]
                moved = "\n".join(f"{int(x.split('.')[0]) + 1}.{x.split('.', 1)[1]}" for x in steps)
                verdict = "deviation: failure - the call was refused" if self.react else "ok"
                text = f'<check step="2">{verdict}</check>\n<revise from="3">\n{moved}\n</revise>\n' \
                       + texts[1][texts[1].index("<tool_call>"):]
                return text.replace("<check", "<chk") if n <= self.broken else text, [], "stop"
            if slipped:
                return texts[turn - 1].replace(f'step="{turn - 1}"', f'step="{turn}"'), [], "stop"
            return texts[turn], [], "stop"
        return call


def _clumsy(tasks, keys, tid, **kw):
    over = {k: kw.pop(k) for k in list(kw) if k in vars(ARGS)}
    t = Clumsy(tasks[tid], keys[tid], **kw)
    return t, solve_generation(tasks[tid], keys[tid], t.make_call,
                               Namespace(**{**vars(ARGS), "free_runs": 2, "clean_tries": 2, **over}), {})


def _types(a):
    return [s["type"] for s in a["self_caused"]]


def test_a_repaired_mistake_is_replaced(tasks, keys, pair):
    t, res = _clumsy(tasks, keys, pair[1])
    kinds = [(a["kind"], _types(a), a["why_not"]) for a in res["attempts"]]
    assert kinds == [("free", ["own_error"], []), ("clean", [], [])]
    assert res["attempts"][0]["self_caused"] == [{"turn": 1, "type": "own_error", "reported": True, "revised": True}]
    assert res["attempts"][1]["parent"] == 0 and res["generation"]["best"] == 1 and res["generation"]["usable"]
    # the branch shares everything before the mistake, and no system prompt is stored twice
    cut = res["attempts"][1]["resumed_at"]
    assert res["attempts"][1]["messages"][:cut - 1] == res["attempts"][0]["messages"][:cut - 1]
    assert res["messages"][1:] == res["attempts"][1]["messages"] and "bogus" not in json.dumps(res["messages"])


def test_a_mistake_that_is_never_replaced_gives_no_demonstration(tasks, keys, pair):
    t, res = _clumsy(tasks, keys, pair[1], clean_tries=0)
    assert not res["attempts"][0]["why_not"]
    assert not res["generation"]["usable"] and res["generation"]["why_not"] == ["mistake_not_replaced"]


def test_a_mistake_the_search_went_around_never_comes_back(tasks, keys, pair):
    # no sample after the mistake is readable, so the search goes back before it and never sees it again
    t, res = _clumsy(tasks, keys, pair[1], free_runs=0, broken=1 + ARGS.turn_resamples)
    assert [a["kind"] for a in res["attempts"]] == ["gated", "gated"]
    failed, main = res["attempts"]
    assert failed["why_not"] and len(failed["rejected"]) == 1 + ARGS.turn_resamples
    assert "<chk" in failed["rejected"][0]["content"] and failed["rejected"][0]["turn"] == 2
    assert not main["why_not"] and not main["self_caused"] and res["generation"]["best"] == 1
    assert "bogus" in json.dumps(failed["messages"]) and "bogus" not in json.dumps(res["messages"])


def test_a_mistake_nobody_reports_is_kept_but_not_usable(tasks, keys, pair):
    t, res = _clumsy(tasks, keys, pair[1], react=False, gen_segments=1, clean_tries=0, free_runs=1)
    free = res["attempts"][0]
    assert free["solved"] and "error_marked_ok" in free["why_not"]       # what a filter by outcome alone would take
    assert free["self_caused"][0]["reported"] is False


def test_free_runs_stop_at_the_first_solved_one(tasks, keys, pair):
    end = _last(keys, pair[1])
    t, res = _solve(tasks, keys, pair[1], lambda turn, n, text:
                    "MA-99999 did it." if turn == end and n == 1 else text, free_runs=3)
    assert [(a["kind"], a["solved"]) for a in res["attempts"]] == [("free", False), ("free", True)]
    assert res["generation"]["segments"] == 0 and res["generation"]["usable"]


def test_the_training_data_mode_samples_a_bare_revision_again(tasks, keys, pair):
    tid = pair[0]
    at = keys[tid]["deviations"][0]["detect_oracle_step"]
    t, res = _solve(tasks, keys, tid, lambda turn, n, text:
                    text.split("<tool_call>")[0] if turn == at and n == 1 else text)
    assert res["generation"]["usable"] and res["generation"]["turns_rejected"] == {"revision_without_call": 1}
    assert "continued_after_revision" not in res


def test_a_run_goes_on_once_after_a_message_with_only_a_revision(tasks, keys, pair):
    from agent_format.spec import CONTINUE_MESSAGE
    from sdg_pipeline.db_bahn.rollout import run_rollout
    tid = pair[0]
    at = keys[tid]["deviations"][0]["detect_oracle_step"]

    def teacher(times):
        def call(messages, tools):
            bare = sum(m["role"] == "user" for m in messages) - 1
            n = sum(m["role"] == "assistant" for m in messages) - bare
            oracle = make_oracle(tasks[tid], keys[tid])
            for _ in range(n):
                oracle(messages, tools)
            text, calls, fr = oracle(messages, tools)
            if n == at and bare < times:
                return text.split("<tool_call>")[0], calls, fr
            return text[text.index("<tool_call>"):] if n == at else text, calls, fr
        return call
    res = run_rollout(tasks[tid], keys[tid], teacher(1), 20, 120)
    assert res["continued_after_revision"] and "continued_after_plan" not in res
    assert [m["content"] for m in res["messages"] if m["role"] == "user"][1:] == [CONTINUE_MESSAGE]
    assert res["score"]["score"] == 1.0
    assert "revision_without_call" in {e.code for e in parse_trace(res["messages"]).format_errors}
    assert "format_invalid" in usable(res, keys[tid])
    res = run_rollout(tasks[tid], keys[tid], teacher(9), 20, 120)      # a second time it ends
    assert sum(m["role"] == "user" for m in res["messages"]) == 2 and res["score"]["score"] == 0.0


def test_a_failing_server_leaves_the_task_open(tasks, keys, pair):
    from sdg_pipeline.db_bahn.rollout import ServerUnavailable

    def solve(error):
        def call(messages, tools):
            raise error
        return solve_generation(tasks[pair[1]], keys[pair[1]], lambda temp_bump=0.0: call, ARGS, {})
    with pytest.raises(ServerUnavailable):
        solve(ConnectionError("refused"))
    res = solve(RuntimeError("HTTP 400: maximum context length"))      # the run is to blame, not the server
    assert res["recovery_mode"] == "failed" and res["generation"]["segments"] == ARGS.gen_segments


def test_mixed_order_gives_whole_pairs_of_every_template(keys):
    from collections import Counter

    from sdg_pipeline.db_bahn.rollout import mixed_order
    order = mixed_order(list(keys), keys)
    assert sorted(order) == sorted(keys) and order == mixed_order(list(keys)[::-1], keys)
    first = mixed_order(list(keys), keys, 60)
    assert 60 <= len(first) <= 61 and first == order[:len(first)]
    pairs = Counter(keys[t]["pair_id"] for t in first if keys[t].get("pair_id"))
    assert set(pairs.values()) == {2}
    assert len({keys[t]["template"] for t in first}) >= 30


def test_generation_refuses_the_test_split_and_evaluations(tmp_path):
    r = subprocess.run([sys.executable, "sdg_pipeline/db_bahn/rollout.py", "--generation", "--split", "test",
                        "--output", str(tmp_path / "x.jsonl")], capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": "."})
    assert r.returncode != 0 and "never touch the test split" in r.stderr
    from evaluation import eval_report
    f = tmp_path / "gen.jsonl"
    f.write_text(json.dumps({"task_id": "t", "sample_idx": 0, "generation": {}}) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="not an evaluation"):
        eval_report.load(str(f))


# --- the aids of the harness -----------------------------------------------------------------------
AIDS = {"harness_aids": ("plan_status", "final_check")}


def _without_notes(messages):
    return [{k: v for k, v in m.items() if k != NOTE} for m in messages]


def test_a_continued_run_sees_the_same_aids_as_an_uninterrupted_one(tasks, keys, pair):
    # the wrong answer (twice: the first one and the one after the final check) is sampled again from the prefix
    end = _last(keys, pair[0])
    t, res = _solve(tasks, keys, pair[0], lambda turn, n, text:
                    "MA-99999 did it." if turn >= end and n == 1 else text, **AIDS)
    _, whole = _solve(tasks, keys, pair[0], lambda turn, n, text: text, **AIDS)
    assert res["generation"]["usable"] and res["generation"]["continued"] >= 1 and not res["attempts"][-1]["self_caused"]
    assert whole["generation"]["segments"] == 1
    assert res["messages"] == whole["messages"]
    assert all(NOTE in m for m in res["messages"] if m["role"] == "tool")
    assert sum(m["content"] == FINAL_CHECK for m in res["messages"]) == 1
    _, plain = _solve(tasks, keys, pair[0], lambda turn, n, text: text)
    assert _without_notes(whole["messages"])[1:len(plain["messages"])] == plain["messages"][1:]


def test_a_prefix_with_the_final_check_is_not_asked_again(tasks, keys, pair):
    # only the answer after the check is unreadable, so the search samples the first answer again
    end = _last(keys, pair[1])
    t, res = _solve(tasks, keys, pair[1], lambda turn, n, text:
                    "<tool_call>broken" if turn == end + 1 and n <= 3 else text, native_tools=False, **AIDS)
    assert res["generation"]["usable"] and res["attempts"][0]["finish_reason"] == "turn_rejected"
    assert sum(m["content"] == FINAL_CHECK for m in res["messages"]) == 1
    prefix = res["messages"][:-1]
    again = run_rollout(tasks[pair[1]], keys[pair[1]], Teacher(tasks[pair[1]], keys[pair[1]], lambda a, b, x: x).make_call(),
                        5, 120, resume_messages=prefix, harness=AIDS["harness_aids"])
    assert again["messages"] == res["messages"] and again["harness_log"]["final_check"]


def test_an_answer_that_needed_the_final_check_is_a_mistake(tasks, keys, pair):
    """The first answer leaves something out, the answer after the check is complete: solved, but no demonstration."""
    end = _last(keys, pair[1])
    t, res = _solve(tasks, keys, pair[1], lambda turn, n, text:
                    text.split("Result:")[0] + "All done." if turn == end and n == 1 else text, free_runs=1, clean_tries=2, **AIDS)
    free, clean = res["attempts"]
    assert free["solved"] and [s["type"] for s in free["self_caused"]] == ["early_answer"]
    assert free["self_caused"][0]["turn"] == end
    assert clean["kind"] == "clean" and not clean["self_caused"] and res["generation"]["best"] == 1


def test_aids_with_a_state_of_their_own_are_refused(tmp_path, tasks, keys, pair):
    with pytest.raises(ValueError, match="format_fix"):
        run_rollout(tasks[pair[0]], keys[pair[0]], None, 5, 120, resume_messages=[], harness=("format_fix",))
    for extra, message in ((["--harness", "format_fix"], "does not support format_fix"), (["--seed", "1"], "the same one")):
        r = subprocess.run([sys.executable, "sdg_pipeline/db_bahn/rollout.py", "--generation", "--split", "sft_train", "--max-regen",
                            "0", "--output", str(tmp_path / "x.jsonl"), *extra], capture_output=True, text=True,
                           env={**os.environ, "PYTHONPATH": "."})
        assert r.returncode != 0 and message in r.stderr


def test_solve_only_stops_at_the_first_solved_run_and_ignores_the_format(tasks, keys, pair):
    """Demonstrations without plans and checks: a wrong answer is run again, nothing but the outcome selects."""
    def bare(turn, n, text):
        text = re.sub(r"<(plan|check|revise)\b.*?</\1>", "", text, flags=re.S).strip()
        return "MA-99999 did it." if n == 1 and "<tool_call>" not in text else text
    for tid in pair:
        _, res = _solve(tasks, keys, tid, bare, free_runs=4, solve_only=True, harness_aids=("react",))
        assert [(a["kind"], a["accepted"]) for a in res["attempts"]] == [("free", False), ("free", True)]
        assert res["generation"]["usable"] and res["recovery_mode"] == "generation" and res["score"]["score"] == 1.0
        assert "<plan>" not in json.dumps(res["messages"])
    _, res = _solve(tasks, keys, pair[0], lambda *a: "No.", free_runs=2, solve_only=True, harness_aids=("react",))
    assert len(res["attempts"]) == 2 and res["generation"]["why_not"] == ["not_solved"]


# --- a message with only the plan (every rollout, not only the training-data mode) ------------------
def _plan_first(t, times=1):
    """The oracle, but its first `times` messages hold only the plan."""
    def call(messages, tools):
        n = sum(m["role"] == "assistant" for m in messages)
        oracle = make_oracle(t.task, t.key)
        for _ in range(max(0, n - times)):
            oracle(messages, tools)
        text, calls, fr = oracle(messages, tools)
        if n < times:
            return text.split("<tool_call>")[0], calls, fr
        return text[text.index("</plan>") + 7:] if n == times else text, calls, fr
    return call


def test_a_run_goes_on_once_after_a_message_with_only_the_plan(tasks, keys, pair):
    from agent_format.spec import CONTINUE_MESSAGE
    from evaluation.trajectory_reward import score_trajectory
    from sdg_pipeline.db_bahn.rollout import run_rollout
    for tid in pair:
        t = Teacher(tasks[tid], keys[tid], None)
        res = run_rollout(tasks[tid], keys[tid], _plan_first(t), 20, 120)
        assert res["continued_after_plan"] and res["finish_reason"] == "final_answer"
        assert [m["content"] for m in res["messages"] if m["role"] == "user"][1:] == [CONTINUE_MESSAGE]
        assert res["score"]["score"] == 1.0 == score_trajectory(tasks[tid], res["messages"], keys[tid])["score"]
        tr = parse_trace(res["messages"])      # solved, but never training data
        assert [e.code for e in tr.format_errors] == ["plan_without_call"] and not tr.behavior_flags
        assert usable(res, keys[tid]) == ["format_invalid"]
    # a second time it ends
    res = run_rollout(tasks[tid], keys[tid], _plan_first(t, times=9), 20, 120)
    assert sum(m["role"] == "assistant" for m in res["messages"]) == 2 and res["score"]["score"] == 0.0
    assert {"plan_without_call", "plan_without_action"} <= {e.code for e in parse_trace(res["messages"]).format_errors}


def test_only_a_bare_plan_continues(tasks, keys, pair):
    from sdg_pipeline.db_bahn.rollout import run_rollout
    plan = "<plan>\n1. get_delay(train_number=\"ICE 1\") | expect: the delay\n</plan>"
    for text in (plan + "\nThe train is on time.", "The train is on time.", plan.replace("</plan>", "")):
        res = run_rollout(tasks[pair[1]], keys[pair[1]], lambda m, t: (text, [], "stop"), 20, 120)
        assert "continued_after_plan" not in res and sum(m["role"] == "user" for m in res["messages"]) == 1


def test_the_training_data_mode_samples_a_bare_plan_again(tasks, keys, pair):
    t, res = _solve(tasks, keys, pair[1], lambda turn, n, text:
                    text.split("<tool_call>")[0] if turn == 0 and n == 1 else text)
    assert res["generation"]["usable"] and res["generation"]["turns_rejected"] == {"plan_without_action": 1}
    assert "continued_after_plan" not in res


def test_the_examples_of_the_format_help_are_right():
    steps = [ln.strip() for ln in FORMAT_HELP.splitlines() if re.match(r"\s+\d+\. ", ln)]
    assert len(steps) == 8
    for line in steps:
        errors = []
        _parse_steps(line, int(line.split(".")[0]), 0, "help", errors)
        assert not errors, (line, errors)


def test_the_format_help_comes_late_and_leaves_no_trace(tasks, keys, pair):
    broken = lambda turn, n, text: text.replace("| expect:", "|") if turn == 0 and n <= 2 else text    # noqa: E731
    t, res = _solve(tasks, keys, pair[1], broken, format_help_from=2)
    shown = [json.dumps(FORMAT_HELP)[1:-1] in p for p in t.prompts]
    assert res["generation"]["usable"] and shown[:3] == [False, False, True] and not any(shown[3:])
    assert "More examples" not in json.dumps(res["messages"]) + json.dumps(res["attempts"])
    assert res["attempts"][0]["helped"] == [0]
    t, res = _solve(tasks, keys, pair[1], broken)
    assert not any("More examples" in p for p in t.prompts) and "helped" not in res["attempts"][0]


def test_the_format_help_is_no_answer_to_a_wrong_check(tasks, keys, pair):
    tid = pair[0]
    at = keys[tid]["deviations"][0]["detect_oracle_step"]
    t, res = _solve(tasks, keys, tid, lambda turn, n, text: f'<check step="{at}">ok</check>\n' + text[text.index("<tool_call>"):]
                    if turn == at and n <= 2 else text, format_help_from=1)
    assert res["generation"]["usable"] and res["generation"]["turns_rejected"].get("deviation_not_reported") == 2
    assert not any("More examples" in p for p in t.prompts)


def test_every_plan_sees_the_format_help_and_later_turns_get_fewer_samples(tasks, keys, pair):
    broken = lambda turn, n, text: text.replace("| expect:", "|") if turn == 0 and n <= 4 else text    # noqa: E731
    t, res = _solve(tasks, keys, pair[1], broken, plan_help=True, plan_resamples=5)
    shown = [json.dumps(FORMAT_HELP)[1:-1] in p for p in t.prompts]
    assert res["generation"]["usable"] and shown[:5] == [True] * 5 and not any(shown[5:])
    assert "More examples" not in json.dumps(res["messages"]) + json.dumps(res["attempts"])
    assert res["attempts"][0]["helped"] == [0] and len(res["attempts"]) == 1
    t, res = _solve(tasks, keys, pair[1], lambda turn, n, text: "" if turn == 1 else text, plan_resamples=5, gen_segments=1)
    assert t.seen[1] == 1 + ARGS.turn_resamples and t.seen[0] == 1


def test_a_call_with_a_wrong_argument_name_never_runs(tasks, keys, pair):
    good = {"id": "c", "type": "function", "function": {"name": "get_maintenance_status", "arguments": '{"identifier": "ICE 1"}'}}
    call = lambda name, args: [{"function": {"name": name, "arguments": args}}]      # noqa: E731
    assert not wrong_arguments([good]) and not wrong_arguments([]) and not wrong_arguments(call("get_maintenance_status", {"identifier": "ICE 1"}))
    for name, args in (("get_maintenance_status", '{"train_number": "ICE 1"}'), ("get_maintenance_status", "{}"), ("get_maintenance", '{"identifier": "ICE 1"}'),
                       ("get_maintenance_status", '{"identifier": "ICE 1", "x": 1}'), ("get_maintenance_status", "[]")):
        assert wrong_arguments([good, *call(name, args)])
    t = Teacher(tasks[pair[1]], keys[pair[1]], lambda turn, n, text: text)
    make = t.make_call
    def spoiled(temp_bump=0.0):
        inner = make()
        def f(messages, tools):
            text, calls, fr = inner(messages, tools)
            if sum(m["role"] == "assistant" for m in messages) == 0 and t.seen[0] <= 2:       # the plan names one argument wrongly, twice
                k = text.index('"arguments": {"') + len('"arguments": {"')
                text = text[:k] + "wrong_" + text[k:]
            return text, calls, fr
        return f
    res = solve_generation(tasks[pair[1]], keys[pair[1]], spoiled, ARGS, {})
    assert res["generation"]["usable"] and res["generation"]["turns_rejected"] == {"wrong_arguments": 2} and len(res["attempts"]) == 1
    assert "wrong_" not in json.dumps([m.get("tool_calls") for m in res["messages"]])

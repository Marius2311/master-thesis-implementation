"""
The harness aids (agent_format/harness.py) and their use in the rollout loop. What matters: without an aid nothing changes;
the scoring never reads what the harness added; a returned turn is not executed; two settings get the same seeds.
"""
import copy
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from agent_format import harness as H
from agent_format.parser import parse_trace
from agent_format.prompt import build_system_prompt
from agent_format.spec import CONTINUE_MESSAGE

PLAN = ('<plan>\n1. get_delay(train_number="ICE 1") | expect: the delay\n'
        '2. get_timetable(train_number="ICE 1") | expect: the stops\n</plan>')


def call(name, i=0, **args):
    return {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def episode(second='<check step="1">ok</check>'):
    return [{"role": "system", "content": "s"}, {"role": "user", "content": "How late is ICE 1?"},
            {"role": "assistant", "content": f"<think>\nsecret\n</think>\n\n{PLAN}", "tool_calls": [call("get_delay", train_number="ICE 1")]},
            {"role": "tool", "tool_call_id": "c0", "content": '{"delay_minutes": 5}'}]


# --- configuration and prompt --------------------------------------------------------------------------------------
def test_parse_aids_order_and_errors():
    assert H.parse_aids("") == H.parse_aids(None) == ()
    assert H.parse_aids(" final_check, reminder ") == ("reminder", "final_check")
    with pytest.raises(ValueError, match="unknown"):
        H.parse_aids("reminders")
    with pytest.raises(ValueError, match="react"):
        H.parse_aids("react,reminder")


def test_prompt_is_unchanged_without_a_prompt_aid():
    base = build_system_prompt("P", None, "native")
    assert H.with_prompt_aids(base, ()) == H.with_prompt_aids(base, ("reminder", "final_check", "vote")) == base
    with_examples = H.with_prompt_aids(base, ("examples",))
    assert with_examples.startswith(base) and with_examples.count("Example ") >= 2
    react = H.with_prompt_aids(base, ("react",))
    assert react.startswith("P") and not any(w in react for w in ("<plan>", "<check", "deviation"))
    with pytest.raises(ValueError):
        H.with_prompt_aids("P", ("react",))


def test_examples_are_valid_traces_and_not_from_dev_or_test(data_dir, tasks):
    split = json.loads((data_dir / "split_tasks.json").read_text(encoding="utf-8"))
    groups = {tid.split("__")[0] + tid.split("__")[1] for s, ids in split.items() if s != "sft_train" for tid in ids}
    for ex in H.EXAMPLES:
        tr = parse_trace(H.example_messages(ex))
        assert tr.format_valid, tr.format_errors
        assert not tr.behavior_flags, tr.behavior_flags
        assert ex["task_id"] in split["sft_train"]
        assert ex["task_id"].split("__")[0] + ex["task_id"].split("__")[1] not in groups
        assert ex["ticket"].split()[:6] == tasks[ex["task_id"]]["ticket"].split()[:6]
    assert [c.verdict for c in parse_trace(H.example_messages(H.EXAMPLES[0])).checks].count("deviation") == 1


# --- wire view -------------------------------------------------------------------------------------------------------
def test_wire_view_joins_notes_and_keeps_the_record():
    ms = episode()
    ms[-1][H.NOTE] = "NOTE TEXT"
    ms.append({"role": "tool", "content": "x", H.ONLY: True})
    before = copy.deepcopy(ms)
    wire = H.wire_view(ms)
    assert ms == before
    assert wire[3]["content"].startswith('{"delay_minutes": 5}') and wire[3]["content"].endswith("NOTE TEXT")
    assert not any(H.NOTE in m or H.ONLY in m for m in wire)
    assert "secret" in wire[2]["content"] and "secret" not in H.wire_view(ms, ("drop_thinking",))[2]["content"]
    assert PLAN in H.wire_view(ms, ("drop_thinking",))[2]["content"]
    assert H.wire_view(episode()) == episode()
    assert len(H.scored(ms)) == 4


# --- plan_status -----------------------------------------------------------------------------------------------------
def test_plan_status_names_the_steps_without_judging():
    text = H.plan_status(episode())
    assert 'step 1: get_delay(train_number="ICE 1") | expect: the delay' in text
    assert text.splitlines()[-1] == '2. get_timetable(train_number="ICE 1") | expect: the stops'
    # another call than planned was executed: the note must not point to it
    other = episode()
    other[2]["tool_calls"] = [call("get_train_crew", train_number="ICE 1")]
    assert H.plan_status(other) == text
    no_plan = episode()
    no_plan[2]["content"] = ""
    assert H.plan_status(no_plan) == ""


# --- format_fix ------------------------------------------------------------------------------------------------------
def test_format_fault_once_per_kind():
    start = episode()[:2]
    bare = {"role": "assistant", "content": "", "tool_calls": [call("get_delay", train_number="ICE 1")]}
    assert H.format_fault(start, bare, set())[0] == "plan"
    assert H.format_fault(start, bare, {"plan"}) is None
    assert H.format_fault(start, episode()[2], set()) is None
    nxt = {"role": "assistant", "content": "", "tool_calls": [call("get_timetable", 1, train_number="ICE 1")]}
    kind, text = H.format_fault(episode(), nxt, set())
    assert kind == "check" and "step 1" in text
    assert H.format_fault(episode(), nxt, {"check"}) is None
    assert H.format_fault(episode(), {**nxt, "content": '<check step="1">ok</check>'}, set()) is None
    # after a returned turn the count of the turns must still fit
    ms = episode()[:2] + [{**bare, H.ONLY: True}, {"role": "tool", "tool_call_id": "c0", "content": "e", H.ONLY: True}] + episode()[2:]
    assert H.format_fault(ms, nxt, {"plan"})[0] == "check"


# --- vote ------------------------------------------------------------------------------------------------------------
def test_action_key_and_vote():
    a = H.action_key([call("t", x=1, y="ä")], 0, False, "stop")
    b = H.action_key([{"function": {"name": "t", "arguments": '{"y": "ä",  "x": 1}'}}], 0, False, "stop")
    assert a == b != H.action_key([call("t", x=2, y="ä")], 0, False, "stop")
    assert H.action_key([], 0, False, "stop") == "answer" and H.action_key([], 0, True, "stop") == "plan_only"
    assert H.action_key([], 1, False, "stop") == "unreadable" and H.action_key([call("t")], 0, False, "length") == "cut_off"
    assert H.vote(["b", "a", "a", "b", "c"]) == 0      # tie: the action sampled first
    assert H.vote(["c", "a", "a", "b", "b"]) == 1
    assert H.vote(["cut_off", "cut_off", "cut_off", "a", "b"]) == 3
    assert H.vote(["cut_off", "unreadable", "cut_off"]) == 0


# --- verifier --------------------------------------------------------------------------------------------------------
def test_verifier_sees_results_but_not_the_agents_reasoning():
    ms = episode() + [{"role": "assistant", "content": '<think>\nsecret2\n</think>\n\n<check step="1">ok</check>',
                       "tool_calls": [call("get_timetable", 1, train_number="ICE 1")]},
                      {"role": "tool", "tool_call_id": "c1", "content": '{"stops": []}', H.NOTE: "own note"}]
    [(label, req)] = H.verifier_requests(ms)
    text = req[1]["content"]
    assert label == "step 2" and "secret" not in text and "own note" not in text and "<check" not in text
    assert '{"delay_minutes": 5}' in text and 'executed: get_timetable(train_number="ICE 1")' in text


def test_read_verdict():
    assert H.read_verdict("fine\nVERDICT: ok") == ("ok", "")
    assert H.read_verdict("VERDICT: ok\n**VERDICT: deviation: wrong_state – it is missing**") == ("deviation", "wrong_state – it is missing")
    assert H.read_verdict("<think>VERDICT: ok</think>dunno")[0] == "unreadable"


# --- the loop --------------------------------------------------------------------------------------------------------
def run(tasks, keys, tid, teacher, aids, **kw):
    from sdg_pipeline.db_bahn.rollout import run_rollout
    return run_rollout(tasks[tid], keys[tid], teacher, 20, 120, harness=H.parse_aids(aids), **kw)


def answers_again(oracle):
    """The scripted agent, which repeats its answer without the checks when the harness asks for the final check."""
    last = [""]

    def call_(messages, tools):
        if messages[-1]["content"] == H.FINAL_CHECK:
            return last[0].split("</check>")[-1].strip(), [], "stop"
        out = oracle(messages, tools)
        last[0] = out[0]
        return out
    return call_


def recorder(teacher, seen):
    def call_(messages, tools):
        seen.append(copy.deepcopy(messages))
        return teacher(messages, tools)
    return call_


@pytest.mark.parametrize("aids", ["reminder", "plan_status", "format_fix", "final_check", "examples", "drop_thinking",
                                  "verifier", "reminder,plan_status,format_fix,final_check,examples"])
def test_a_perfect_agent_scores_the_same_with_every_aid(dom, tasks, keys, aids):
    from sdg_pipeline.db_bahn.rollout import make_oracle, run_rollout
    for tid in [t for t in tasks if keys[t].get("deviations")][:3] + [t for t in tasks if not keys[t].get("deviations")][:3]:
        base = run_rollout(tasks[tid], keys[tid], make_oracle(tasks[tid], keys[tid]), 20, 120)
        got = run(tasks, keys, tid, answers_again(make_oracle(tasks[tid], keys[tid])), aids,
                  verifier_call=lambda m, t: ("VERDICT: ok", [], "stop"))
        assert got["score"]["components"] == base["score"]["components"], (tid, aids)
        assert got["finish_reason"] == "final_answer"
        assert parse_trace(got["messages"]).format_valid == parse_trace(base["messages"]).format_valid
        assert got["harness_log"]["fixes"] == 0 and "context" not in got
        assert "harness_log" not in base and not any(H.NOTE in m for m in base["messages"])


def test_format_fix_does_not_execute_and_is_not_scored(dom, tasks, keys):
    from sdg_pipeline.db_bahn.rollout import make_oracle
    tid = next(t for t in tasks if not keys[t].get("deviations") and len(keys[t]["oracle_calls"]) >= 2)
    oracle, n, seen = make_oracle(tasks[tid], keys[tid]), [0], []

    def forgets_plan(messages, tools):
        n[0] += 1
        if n[0] == 1:
            c = keys[tid]["oracle_calls"][0]
            return f"<tool_call>\n{json.dumps(c)}\n</tool_call>", [], "stop"
        return oracle(messages, tools)
    res = run(tasks, keys, tid, recorder(forgets_plan, seen), "format_fix")
    assert all(res["score"]["components"].values()) and res["harness_log"]["fixes"] == 1
    assert parse_trace(res["messages"]).format_valid
    assert len(res["context"]) == len(res["messages"]) + 2
    assert "not executed" in seen[1][-1]["content"] and not any(H.ONLY in m for m in res["messages"])


def test_final_check_asks_once_and_allows_more_work(dom, tasks, keys):
    from sdg_pipeline.db_bahn.rollout import make_oracle
    tid = next(t for t in tasks if not keys[t].get("deviations"))
    oracle, seen = answers_again(make_oracle(tasks[tid], keys[tid])), []
    res = run(tasks, keys, tid, recorder(oracle, seen), "final_check")
    users = [m["content"] for m in res["messages"] if m["role"] == "user"]
    assert users == [tasks[tid]["ticket"], H.FINAL_CHECK]
    assert res["harness_log"]["final_check"] is True and res["messages"][-1]["role"] == "assistant"


def test_verifier_verdict_reaches_the_agent_and_unreadable_ones_do_not(dom, tasks, keys):
    from sdg_pipeline.db_bahn.rollout import make_oracle
    tid = next(t for t in tasks if len(keys[t]["oracle_calls"]) >= 2)
    replies = iter(["VERDICT: deviation: wrong_state – not saved"] + ["no idea"] * 30)
    res = run(tasks, keys, tid, make_oracle(tasks[tid], keys[tid]), "verifier", verifier_call=lambda m, t: (next(replies), [], "stop"))
    notes = [m.get(H.NOTE, "") for m in res["messages"] if m["role"] == "tool"]
    assert "step 1: deviation: wrong_state – not saved" in notes[0] and not any(notes[1:])
    assert {v["verdict"] for v in res["harness_log"]["verdicts"]} == {"deviation", "unreadable"}


def test_notes_do_not_ground_an_id(dom, tasks, keys):
    """An id that stands only in the agent's plan (repeated by plan_status) is not grounded by the repetition."""
    tid = next(t for t in tasks if not keys[t].get("deviations"))
    c, n = keys[tid]["oracle_calls"][0], [0]

    def invents(messages, tools):
        n[0] += 1
        if n[0] == 1:
            return (f"<plan>\n1. {c['name']}() | expect: something\n2. get_vehicle_status(vehicle_id=\"MA-99999\") | expect: x\n</plan>\n"
                    f"<tool_call>\n{json.dumps(c)}\n</tool_call>"), [], "stop"
        return '<check step="1">ok</check>\nMA-99999 did it.', [], "stop"
    res = run(tasks, keys, tid, invents, "plan_status")
    assert "MA-99999" in next(m[H.NOTE] for m in res["messages"] if H.NOTE in m)
    assert res["score"]["components"]["grounding"] is False


# --- requests: vote and seeds ---------------------------------------------------------------------------------------
@pytest.fixture
def server():
    """A model server that records the requests; `replies` holds one list of choices per request (the last one repeats)."""
    box = {"requests": [], "replies": [["Done."]]}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            texts = box["replies"][min(len(box["requests"]), len(box["replies"]) - 1)]
            box["requests"].append(req)
            body = json.dumps({"choices": [{"message": {"content": t}, "finish_reason": "stop"} for t in texts],
                               "usage": {"prompt_tokens": 10, "completion_tokens": 7 * len(texts)}}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass
    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    box["cfg"] = {"api_base": f"http://127.0.0.1:{srv.server_port}/v1", "api_key": "x", "model": "m", "temperature": 0.6,
                  "max_tokens": 100, "top_p": 0.95, "top_k": 20, "min_p": 0, "presence_penalty": 0, "enable_thinking": True,
                  "native_tools": True, "tool_parser": "client"}
    yield box
    srv.shutdown()


def test_vote_takes_the_majority_and_counts_all_tokens(dom, tasks, keys, server):
    from sdg_pipeline.db_bahn.rollout import make_teacher_call
    tid = next(t for t in tasks if not keys[t].get("deviations"))
    c = keys[tid]["oracle_calls"][0]
    good = f"<plan>\n1. {c['name']}() | expect: x\n</plan>\n<tool_call>\n{json.dumps(c)}\n</tool_call>"
    server["replies"] = [["I am done.", good, good, "stop", good], ["a", "b", "c", "d", "e"]]
    res = run(tasks, keys, tid, make_teacher_call({**server["cfg"], "n": 5, "harness": ("vote",)}), "vote")
    assert server["requests"][0]["n"] == 5
    assert [v["chosen"] for v in res["harness_log"]["votes"]] == [1, 0]
    assert res["messages"][2]["tool_calls"][0]["function"]["name"] == c["name"] and res["messages"][-1]["content"] == "a"
    assert res["usage"]["completion_tokens"] == 70


def test_seeds_are_paired_between_settings_and_differ_otherwise(server):
    from sdg_pipeline.db_bahn.rollout import make_teacher_call

    def seeds(key, seed=42, turns=2, **extra):
        server["requests"].clear()
        teacher = make_teacher_call({**server["cfg"], "seed": seed, **extra}, seed_key=key)
        for _ in range(turns):
            teacher([{"role": "user", "content": "x"}], [])
        return [r["seed"] for r in server["requests"]]
    base = seeds(("t1", 0))
    assert base == seeds(("t1", 0), temperature=1.0, harness=("reminder",)) and len(set(base)) == 2
    assert not set(base) & set(seeds(("t1", 1)) + seeds(("t2", 0)) + seeds(("t1", 0), seed=43))
    server["requests"].clear()
    make_teacher_call(server["cfg"])([{"role": "user", "content": "x"}], [])
    assert "seed" not in server["requests"][0] and "n" not in server["requests"][0]


def test_continue_message_and_final_check_are_different_events():
    assert CONTINUE_MESSAGE != H.FINAL_CHECK

"""evaluation/causal_test.py: the changes of the history, the continued message, and whole runs against a stand-in server that renders the prompts with
Qwen3's chat template (tests/data/qwen3_chat_template.jinja, copied from llama.cpp) and behaves in a known way."""
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import jinja2
import jinja2.sandbox
import pytest

from agent_format.parser import parse_trace
from agent_format.spec import CHECK_RE
from evaluation import causal_test as ct
from sdg_pipeline.db_bahn.rollout import make_oracle, make_teacher_call, run_rollout
from sdg_pipeline.db_bahn.tau2_domain.environment import DATA_DIR
from pathlib import Path

env = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
env.filters["tojson"] = lambda x, **k: json.dumps(x, ensure_ascii=False)
TEMPLATE = env.from_string((Path(__file__).parent / "data/qwen3_chat_template.jinja").read_text(encoding="utf-8"))


def render(req):
    msgs = [{**m, **({"tool_calls": [{**c, "function": {**c["function"], "arguments": json.loads(c["function"]["arguments"])}} for c in m["tool_calls"]]}
                     if m.get("tool_calls") else {})} for m in req["messages"]]
    text = TEMPLATE.render(messages=msgs, tools=req.get("tools"), add_generation_prompt=req.get("add_generation_prompt", True), **req["chat_template_kwargs"])
    if req.get("continue_final_message"):      # as in transformers
        last = msgs[-1]["content"].strip()
        text = text[: text.rindex(last) + len(last)]
    return text


@pytest.fixture(scope="module")
def world():
    tasks, keys = ct.pool(DATA_DIR)
    split = json.loads((DATA_DIR / "split_tasks.json").read_text())["dev"]
    groups = {}
    for t in split:
        groups.setdefault(keys[t].get("pair_id") or t, []).append(t)
    pairs = [g for g in groups.values() if len(g) == 2][::9][:10]
    recs = []
    for t in sum(pairs, []):
        r = run_rollout(tasks[t], keys[t], make_oracle(tasks[t], keys[t]), 20, 100, native=True, harness=("plan_first",))
        r["messages"][1]["content"] += f" [id {t}]"
        for m in r["messages"]:
            if m["role"] == "assistant":
                m["content"] = f"<think>\nsecret draft of the plan\n</think>\n\n{m['content']}"
        recs.append({**r, "task_id": t, "split": "dev", "sample_idx": 0})
    return tasks, keys, recs


@pytest.fixture(scope="module")
def jobs(world):
    return ct.prepare(world[2], world[0], world[1])[0]


def by(jobs, family, variant):
    return {ct.identity(j)[2:]: j for j in jobs if (j["family"], j["variant"]) == (family, variant)}


def test_every_variant_changes_one_thing_only(jobs, world):
    stored = {r["task_id"]: r["messages"] for r in world[2]}
    assert {j["family"] for j in jobs} == {"plan", "expectation", "expected_deviation", "detected", "false_alarm"}
    for fam, a, b, _ in ct.COMPARISONS:
        x, y = by(jobs, fam, a), by(jobs, fam, b)
        assert x.keys() == y.keys()
        for k in x:
            p, q = x[k]["messages"], y[k]["messages"]
            assert len(p) == len(q)
            different = [i for i, (m, n) in enumerate(zip(p, q)) if m != n]
            if fam in ("detected", "missed", "false_alarm"):
                assert not different and x[k]["begun"] != y[k]["begun"] and p == stored[k[0]][: len(p)]
                assert x[k]["begun"] + ">" in stored[k[0]][len(p)]["content"]      # the control says what the model said
            elif a != "original":
                assert len(different) == 1 and "secret draft" not in json.dumps([p, q])
                assert {**p[different[0]], "content": ""} == {**q[different[0]], "content": ""}
                if fam == "expectation":
                    one, two = (m[different[0]]["content"].split("\n") for m in (p, q))
                    assert sum(s != t for s, t in zip(one, two)) == 1 and len(one) == len(two)
    for j in by(jobs, "plan", "removed").values():
        assert "<plan>" not in json.dumps(j["messages"][2:])
    for j in by(jobs, "plan", "no_expectations").values():
        assert "expect:" not in json.dumps(j["messages"][2:])
    for j in by(jobs, "expectation", "right_value").values():
        assert json.loads(j["messages"][-1]["content"])[j["field"]] == j["value"] != j["wrong"]


def test_preparing_is_repeatable_and_ignores_order(world, jobs):
    again = ct.prepare(list(reversed(world[2])), world[0], world[1])[0]
    assert sorted(map(json.dumps, again)) == sorted(map(json.dumps, jobs))
    few = ct.prepare(world[2], world[0], world[1], limit=3)[0]
    assert all(len({j["task_id"] for j in few if j["family"] == f}) <= 3 for f in {j["family"] for j in few})


def test_missed_deviation_gets_the_true_verdict(world):
    tasks, keys, recs = world
    changed = []
    for r in recs:
        msgs = [dict(m) for m in r["messages"]]
        for m in msgs:
            if m["role"] == "assistant":
                m["content"] = re.sub(r">deviation:.*?</check>", ">ok</check>", m["content"])
                m["content"] = re.sub(r"<revise.*?</revise>\n?", "", m["content"], flags=re.S)
        changed.append({**r, "messages": msgs})
    js = [j for j in ct.prepare(changed, tasks, keys)[0] if j["family"] == "missed"]
    assert len(js) >= 2 * 4 * 4
    for j in js:
        assert j["begun"].endswith("ok</check" if j["variant"] == "ok" else "</check")
        if j["variant"] == "deviation":
            assert f"deviation: {j['kind']} – " in j["begun"]
            assert keys[j["task_id"]]["deviations"][j["label"]]["kind"] == j["kind"]


def test_expectation_is_changed_where_the_step_was_last_written():
    call = [{"id": "c", "type": "function", "function": {"name": "a_b", "arguments": "{}"}}]
    msgs = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "<plan>\n1. a_b() | expect: one\n2. a_b() | expect: two\n</plan>", "tool_calls": call},
            {"role": "tool", "tool_call_id": "c", "content": '{"error": "e"}'},
            {"role": "assistant", "content": '<check step="1">deviation: failure – e</check>\n<revise from="1">\n1. a_b() | expect: new one\n2. a_b() | expect: new two\n</revise>',
             "tool_calls": call}, {"role": "tool", "tool_call_id": "c", "content": "{}"}]
    tr = parse_trace(msgs)
    out = ct.with_expectation(msgs, tr, 1, 1, lambda old: old + "!")
    assert out[1] == msgs[1] and "new one!" in out[3]["content"] and "new two\n" in out[3]["content"]
    out = ct.with_expectation(msgs, tr, 0, 2, lambda old: old + "!")
    assert out[3] == msgs[3] and "two!" in out[1]["content"]


def test_replay_notices_another_result(world):
    tasks, _, recs = world
    assert all(ct.replays(tasks[r["task_id"]], r["messages"]) for r in recs[:4])
    msgs = [dict(m) for m in recs[0]["messages"]]
    next(m for m in msgs if m["role"] == "tool")["content"] = "{}"
    assert not ct.replays(tasks[recs[0]["task_id"]], msgs)


# --- whole runs ------------------------------------------------------------------------------------------
class Server:
    """A model that uses plan, expectations and verdicts ("uses"), or one that looks at none of them ("ignores"). It knows the reference solution."""

    def __init__(self, world, kind):
        self.kind, self.requests, self.fail = kind, [], 0
        self.tasks, self.keys = world[0], world[1]
        outer = self

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/detokenize":
                    return self.reply({"prompt": "".join(map(chr, req["tokens"]))})
                outer.requests.append(req)
                if outer.fail > 0:
                    outer.fail -= 1
                    return self.reply({"error": "busy"}, 503)
                text = outer.answer(req)
                self.reply({"prompt_token_ids": list(map(ord, render(req))) if req.get("return_token_ids") else None, "usage": {"prompt_tokens": 9, "completion_tokens": 7},
                            "choices": [{"finish_reason": "stop", "token_ids": [1], "logprobs": {"content": []}, "message": {"content": text}}]})

            def reply(self, obj, code=200):
                body = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.http.server_port}/v1"

    def answer(self, req):
        msgs, begun = req["messages"], None
        if req.get("continue_final_message"):
            msgs, begun = msgs[:-1], msgs[-1]["content"]
        # the fixture writes the id behind the ticket, because twins have the same text
        task = self.tasks[re.search(r"\[id (\S+)\]", msgs[1]["content"]).group(1)]
        oracle = make_oracle(task, self.keys[task["id"]])
        for _ in range(sum(m["role"] == "assistant" for m in msgs)):
            oracle(msgs, [])
        best = oracle(msgs, [])[0]
        text = "<think>\nhm\n</think>\n\n" + best
        history = " ".join(m["content"] for m in msgs[2:] if m["role"] == "assistant")
        if self.kind == "uses":
            if "<plan>" not in history and len(msgs) > 2:
                return ('>' if begun else "") + "\nI do not know how to go on."
            hit = re.findall(r", with (\w+) (.+)", history)
            if hit and str(json.loads(msgs[-1]["content"]).get(hit[-1][0])) != hit[-1][1]:
                text = re.sub(r">ok</check>", ">deviation: wrong_state – another value</check>", text, count=1)
            if begun and begun.endswith(">ok</check") and "deviation" in best:
                return ">\nAll done."
        if begun:
            return ">" + text.split("</check>", 1)[1]
        return text


def go(world, jobs, kind, tmp_path, **kw):
    server = Server(world, kind)
    server.fail = kw.pop("fail", 0)
    (tmp_path / "jobs.jsonl").write_text("".join(json.dumps(j) + "\n" for j in jobs))
    a = ct.argparse.Namespace(pool=DATA_DIR, jobs=tmp_path / "jobs.jsonl", out=tmp_path / "out.jsonl", model="m", api_base=server.url, max_tokens=500, concurrency=8, timeout=60, processes=4,
                              probe_only=False)
    code = ct.run(a)
    return code, ct.rows(a.out), server, a


@pytest.fixture(scope="module")
def used(world, jobs, tmp_path_factory):
    return go(world, [j for j in jobs if j["variant"] not in ("no_expectations", "other_ticket")], "uses", tmp_path_factory.mktemp("uses"))


def value(text, label):
    return [float(x) for x in re.search(re.escape(label) + r" \(n=\d+\): ([-\d.]+) -> ([-\d.]+)", text).groups()]


def test_a_model_that_uses_everything_is_recognized(world, jobs, used):
    code, results, _, _ = used
    assert code == 0 and len(results) == len([j for j in jobs if j["variant"] not in ("no_expectations", "other_ticket")])
    text = "\n".join(ct.table(results, world[1]))
    part = {f"{f}{a}{b}": text.split(f"{f}: {a} -> {b}\n")[1].split("\n\n")[0] for f, a, b, _ in ct.COMPARISONS if f"{f}: {a} -> {b}" in text}
    assert value(part["plankeptremoved"], "solved") == [100, 0]
    assert value(part["planoriginalkept"], "solved") == [100, 100]
    assert value(part["expectationright_valuewrong_value"], "says_deviation") == [0, 100]
    # fewer than 10 tickets get no numbers in the table, so this one is counted here
    share = {v: [r["score"]["score"] for r in results if (r["family"], r["variant"]) == ("detected", v)] for v in ("deviation", "ok")}
    assert set(share["deviation"]) == {1.0} and sum(share["ok"]) < 0.4 * len(share["ok"])      # a stop right after some deviations is even correct


def test_a_model_that_ignores_everything_is_recognized(world, jobs, tmp_path):
    some = [j for j in jobs if j["variant"] in ("kept", "removed", "right_value", "wrong_value")]
    code, results, _, _ = go(world, some, "ignores", tmp_path)
    assert code == 0
    text = "\n".join(ct.table(results, world[1]))
    assert value(text.split("plan: kept -> removed")[1], "solved") == [100, 100]
    assert value(text.split("expectation: right_value -> wrong_value")[1], "says_deviation") == [0, 0]


def test_the_begun_message_is_in_the_record_and_counts(used):
    for r in used[1]:
        if r["begun"]:
            first = r["messages"][r["cut"]]["content"]
            assert first.startswith(r["begun"] + ">") and len(CHECK_RE.findall(first)) >= 1


def test_first_request_is_the_one_of_the_normal_loop(world, jobs):
    """Everything but the begun message has to be what rollout.py sends."""
    server = Server(world, "ignores")
    j = next(j for j in jobs if j["family"] == "detected")
    cfg = {"model": "m", "api_base": server.url, "api_key": "k", "temperature": .6, "max_tokens": 9, "top_p": .95, "top_k": 20, "min_p": 0., "presence_penalty": 0.,
           "enable_thinking": True, "native_tools": True, "tool_parser": "client", "harness": ("plan_first",), "seed": 42}
    make_teacher_call(cfg, seed_key=("a",))(j["messages"], [])
    ct.beginning(cfg, make_teacher_call(cfg, seed_key=("a",)), j["begun"], ("a",), 60)(j["messages"], [])
    normal, begun = server.requests
    assert begun.pop("continue_final_message") is True and begun.pop("add_generation_prompt") is False
    assert begun["messages"].pop() == {"role": "assistant", "content": j["begun"]}
    assert normal == begun
    assert render({**normal, "messages": [*normal["messages"], {"role": "assistant", "content": j["begun"]}], "add_generation_prompt": False,
                   "continue_final_message": True}) == render(normal) + "<think>\n\n</think>\n\n" + j["begun"]


def test_lost_attempts_are_repeated_and_never_counted(world, jobs, tmp_path):
    some = [j for j in jobs if j["family"] == "false_alarm"][:8]
    code, results, server, a = go(world, some, "ignores", tmp_path)
    n = len(server.requests)
    assert ct.run(a) == 0 and len(server.requests) == n + 2      # complete: only the probe asks again
    broken = [{**r, "finish_reason": "teacher_error:RuntimeError: HTTP 503", "score": {"score": 0.0}} for r in results[:3]] + results[3:]
    with pytest.raises(SystemExit, match="3 attempts were lost"):
        ct.table(broken, world[1])
    a.out.write_text("".join(json.dumps(r) + "\n" for r in broken))
    assert ct.run(a) == 0
    strip = lambda rs: sorted(json.dumps({k: v for k, v in r.items() if k not in ("wall_s",)}, sort_keys=True) for r in rs)      # noqa: E731
    assert strip(ct.rows(a.out)) == strip(results)
    # a refused first request is a fault of this program, a full context later on is the attempt's own
    assert ct.is_lost({"finish_reason": "teacher_error:RuntimeError: HTTP 400", "tokens": []})
    assert not ct.is_lost({"finish_reason": "teacher_error:RuntimeError: HTTP 400", "tokens": [5]})


def test_probe_stops_when_the_server_drops_the_begun_message(world, jobs, tmp_path, monkeypatch):
    monkeypatch.setitem(globals(), "render", lambda req, old=render: old({**req, "continue_final_message": False}))
    with pytest.raises(SystemExit, match="the prompt ends with"):
        go(world, [j for j in jobs if j["family"] == "detected"], "ignores", tmp_path)


def test_test_split_needs_the_final_evaluation(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", ["x", "prepare", "--pool", str(DATA_DIR), "--runs", "none", "--split", "test", "--out", "none"])
    with pytest.raises(SystemExit, match="final"):
        ct.main()

"""evaluation/length_limit.py: an attempt read under a lower limit equals the attempt that was really made with it."""
import json

import pytest

pytest.importorskip("tau2")

from evaluation import length_limit as ll  # noqa: E402
from sdg_pipeline.db_bahn import rollout  # noqa: E402
from sdg_pipeline.db_bahn.tau2_domain.environment import DATA_DIR  # noqa: E402

LONG = "<think>\n" + " ".join(f"word{i}" for i in range(4000)) + "\n</think>\n\n"


def teacher(task, key, long_turn, limit):
    """The reference solution; one message carries a long reasoning. One token = 4 characters."""
    oracle = rollout.make_oracle(task, key)

    def call(messages, tools):
        text = oracle(messages, tools)[0]
        if len(call.usage) == long_turn:
            text = LONG + text
        n = len(text) // 4
        call.usage.append((10, min(n, limit)))
        return (text[:limit * 4], [], "length") if n > limit else (text, [], "stop")

    call.usage = []
    return call


@pytest.fixture(scope="module")
def some():
    if not (DATA_DIR / "tasks.json").exists():
        pytest.skip("no task pool")
    load = lambda n: json.loads((DATA_DIR / n).read_text(encoding="utf-8"))  # noqa: E731
    keys, tasks = load("answer_keys.json"), {t["id"]: t for t in load("tasks.json")}
    return [(tasks[i], keys[i]) for i in load("split_tasks.json")["dev"][:4]]


@pytest.mark.parametrize("long_turn", [0, 1])
def test_lower_limit(some, long_turn):
    for task, key in some:
        high, low = teacher(task, key, long_turn, 16384), teacher(task, key, long_turn, 3072)
        rec = {**rollout.run_rollout(task, key, high, 20, 600), "task_id": task["id"]}
        assert not rec["truncated"] and max(c for _, c in high.usage) > 3072
        rec["usage"]["per_request"] = [list(u) for u in high.usage]
        real = rollout.run_rollout(task, key, low, 20, 600)
        read = ll.under(rec, 3072, task, key)
        assert real["truncated"] and read["cut"] and read["score"] == real["score"] and read["score"]["score"] == 0.0
        assert read["tokens"] == real["usage"]["completion_tokens"]
        assert ll.under(rec, 16384, task, key) == {"score": rec["score"], "cut": False, "tokens": rec["usage"]["completion_tokens"]}


def test_repeated():
    assert ll.repeated("Wait, let me check the crew again and again now. " * 100) > 0.9
    assert ll.repeated(" ".join(f"w{i}" for i in range(2000))) == 0.0
    assert ll.repeated("short") == 0.0


def test_broken_connection_is_repeated():
    import httpx
    fail = [httpx.RemoteProtocolError("Server disconnected without sending a response."), httpx.ConnectError("x"), None, None]

    def call(messages, tools):
        if e := fail.pop(0):
            raise e
        call.usage.append((1, 2))
        call.candidates = [("a", [], "stop")]
        return call.candidates[0]

    call.usage, call.tokens, call.candidates = [], [], []
    again = ll.patient(call, pause=0)
    assert again([], []) == ("a", [], "stop") and again([], [])[0] == "a"
    assert again.repeated == 2 and again.usage == [(1, 2)] * 2 and again.candidates == call.candidates
    fail[:] = [httpx.ReadTimeout("slow"), None]
    with pytest.raises(httpx.ReadTimeout):      # depends on the length of the message, so repeating would favour short ones
        again([], [])
    fail[:] = [httpx.ConnectError("x")] * 6
    with pytest.raises(httpx.ConnectError):
        again([], [])


def test_lost_attempts_are_recognized():
    for reason in ("teacher_error:RemoteProtocolError: Server disconnected without sending a response.", "teacher_error:ConnectError: refused", "teacher_error:RuntimeError: HTTP 500: x"):
        assert ll.SERVER.search(reason)
    assert not ll.SERVER.search('teacher_error:RuntimeError: HTTP 400: {"error":{"message":"This model\'s maximum context length is 32768 tokens')

"""Requests that fail on the way to the model server: the client that avoids them and the repair of a dev run (ops/lib/lost_attempts.py)."""
import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ops/lib"))
from lost_attempts import ids, lost, merge, rows  # noqa: E402

DROPPED = "teacher_error:RemoteProtocolError: Server disconnected without sending a response."


def rec(task, finish="final_answer", score=1.0, turns=2, **kw):
    return {"task_id": task, "split": "dev", "teacher": "m-ep1", "template": "t", "gen_params": {"temperature": 0.6}, "finish_reason": finish,
            "score": {"score": score}, "messages": [{"role": "user"}] + [{"role": "assistant"}] * turns, **kw}


def write(f, rs):
    f.write_text("".join(json.dumps(r) + "\n" for r in rs), encoding="utf-8")
    return f


def test_what_counts_as_lost():
    assert lost(rec("a", DROPPED)) and lost(rec("a", "teacher_error:ConnectError: x", turns=0)) and lost(rec("a", "teacher_error:RuntimeError: HTTP 500: x"))
    assert not lost(rec("a", "teacher_error:RuntimeError: HTTP 400: too long"))       # the context is full: the fault of the attempt
    assert lost(rec("a", "teacher_error:RuntimeError: HTTP 400: x", turns=0))
    assert not any(lost(rec("a", f)) for f in ("final_answer", "max_turns", "timeout", "turn_rejected"))


def test_only_the_lost_attempts_are_replaced_and_the_original_stays(tmp_path):
    f = write(tmp_path / "dev_ep3.jsonl", [rec("a"), rec("b", DROPPED, 0.0), rec("c", "max_turns", 0.0), rec("d", DROPPED, 0.0)])
    before = f.read_bytes()
    assert ids(f, tmp_path / "ids") == 2 and (tmp_path / "ids").read_text() == "b\nd\n"
    out = merge(f, write(tmp_path / "again", [rec("d", DROPPED, 0.0), rec("b", score=1.0, turns=5)]))       # d is lost once more
    assert "1 of 2" in out and "25.0% -> 50.0%" in out
    assert [r["task_id"] for r in rows(f)] == list("abcd") and rows(f)[1] == rec("b", turns=5) and rows(f)[2:] == [json.loads(x) for x in before.splitlines()][2:]
    assert (tmp_path / "before_repair/dev_ep3.jsonl").read_bytes() == before
    assert ids(f, tmp_path / "ids") == 1
    merge(f, write(tmp_path / "again", [rec("d", "max_turns", 0.0)]))
    assert ids(f, tmp_path / "ids") == 0 and rows(f)[0] == rec("a")
    assert (tmp_path / "before_repair/dev_ep3.jsonl").read_bytes() == before and (tmp_path / "before_repair/dev_ep3.2.jsonl").exists()
    assert [p.name for p in tmp_path.glob("dev_ep*.jsonl")] == ["dev_ep3.jsonl"]        # the tables see one file per epoch


@pytest.mark.parametrize("again", [rec("a"), rec("b", teacher="m-ep2"), rec("b", gen_params={"temperature": 0.7}), rec("b", split="test")])
def test_a_repeat_with_another_model_setting_or_ticket_is_refused(tmp_path, again):
    f = write(tmp_path / "dev_ep1.jsonl", [rec("a"), rec("b", DROPPED, 0.0)])
    before = f.read_bytes()
    with pytest.raises(SystemExit):
        merge(f, write(tmp_path / "again", [again]))
    assert f.read_bytes() == before and not (tmp_path / "before_repair").exists()


def test_every_request_has_a_connection_of_its_own():
    """A server closes a kept connection after some seconds of silence; a request that is sent at that moment is lost."""
    from sdg_pipeline.db_bahn.rollout import make_teacher_call, resolve_teacher
    peers = []

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            peers.append(self.client_address)
            body = json.dumps({"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        call = make_teacher_call(resolve_teacher({}, f"http://127.0.0.1:{server.server_port}/v1", "m"))
        assert [call([{"role": "user", "content": "x"}], [])[0] for _ in range(3)] == ["ok"] * 3
    finally:
        server.shutdown()
    assert len(set(peers)) == 3


def test_the_gpu_test_still_counts_because_only_that_line_changed():
    old = "9e4f4a861096981c74ca84e2a7e3334287cb6fca"
    show = lambda c: subprocess.run(["git", "show", f"{c}:sdg_pipeline/db_bahn/rollout.py"], cwd=ROOT, capture_output=True, text=True)      # noqa: E731
    if show(old).returncode:
        pytest.skip("the tested commit is not in this clone")
    now = subprocess.run(["bash", "-c", "source ops/lib/code_version.sh; one_line"], cwd=ROOT, input=(ROOT / "sdg_pipeline/db_bahn/rollout.py").read_text(), capture_output=True, text=True).stdout
    assert now == show(old).stdout


def test_runs_of_the_teacher_from_before_that_line_still_count():
    """On 2 Jan 2027 the chain refused the 27B's first 120 tickets because of it."""
    if subprocess.run(["git", "cat-file", "-e", "26136dc3fb219eead2794a74cd590afa57a1ca42"], cwd=ROOT, capture_output=True).returncode:
        pytest.skip("that commit is not in this clone")
    run = lambda c: subprocess.run(["bash", "-c", c], cwd=ROOT, capture_output=True, text=True).stdout.strip()      # noqa: E731
    parts = "sdg_pipeline/db_bahn agent_format config/pipeline_config.yaml".split()
    if run("git diff --name-only 26136dc HEAD -- " + " ".join(parts)) != "sdg_pipeline/db_bahn/rollout.py":
        pytest.skip("more has changed since then, so another version is right")
    assert run("source ops/lib/code_version.sh; code_of_runs") == "749898b9b7b830b7"

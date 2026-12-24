#!/usr/bin/env python3
"""
A stand-in for `vllm serve` in the CPU tests of ops/harness_selection.py: same command line, /health, /tokenize and
/v1/chat/completions. The "model" follows the reference solution of the ticket with a probability that depends on the
setting, so the tests know which changes really help (FAKE_GAINS). FAKE_CRASH_AFTER=n kills the server once after n
requests (the file FAKE_CRASH_FLAG remembers it).
"""
import json
import os
import random
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

args = sys.argv[1:]
assert args[0] == "serve"
MODEL, PORT = args[1], int(args[args.index("--port") + 1])
DATA = Path(os.environ["DB_BAHN_DATA"])
KEYS = json.loads((DATA / "answer_keys.json").read_text(encoding="utf-8"))
# both twins of a pair have the same ticket; the model follows the solution without the deviation, so it raises no false
# alarm and fails where something was manipulated
TASKS = {t["ticket"]: t for t in sorted(json.loads((DATA / "tasks.json").read_text(encoding="utf-8")),
                                        key=lambda t: not KEYS[t["id"]].get("deviations"))}
GAINS = json.loads(os.environ.get("FAKE_GAINS", "{}"))
NO_PLAN = json.loads(os.environ.get("FAKE_NO_PLAN", "{}"))      # share of runs of the small model that skip the plan, per setting
BASE = 0.95 if "27B" in MODEL else 0.3
CRASH, FLAG = int(os.environ.get("FAKE_CRASH_AFTER", 0)), os.environ.get("FAKE_CRASH_FLAG", "")
count, lock = [0], threading.Lock()


def setting(req):
    text = json.dumps(req["messages"], ensure_ascii=False)
    found = {"reminder": "Reminder of the format", "plan_status": "Your plan. Steps to check now", "examples": "Two worked examples",
             "prompt_A": "**First message: the plan and the first call.**", "prompt_B": "## How things belong together", "start": "## Your first message", "plan_first": "[Note of the system, not part of the text above]\\nYour first message"}
    on = [n for n, sign in found.items() if sign in text]
    if not req["chat_template_kwargs"]["enable_thinking"]:
        on.append("no_thinking")
    return on + [f"t{req['temperature']}"]


def answer(req, seed):
    from agent_format.harness import FINAL_CHECK
    from sdg_pipeline.db_bahn.rollout import make_oracle
    msgs = req["messages"]
    if msgs[0]["content"].startswith("You verify"):
        return "VERDICT: ok"
    think = "<think>\nLet me see.\n</think>\n\n" if req["chat_template_kwargs"]["enable_thinking"] else ""
    if msgs[-1]["content"] == FINAL_CHECK:
        return think + next(m["content"] for m in reversed(msgs) if m["role"] == "assistant").split("</check>")[-1].strip()
    msgs = [{**m, "content": (m.get("content") or "").split("\n\n[Note of the system")[0]} for m in msgs]
    ticket = msgs[1]["content"]
    task = TASKS[ticket]
    key = KEYS[task["id"]]
    turns = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
    # good or bad is decided by the ticket and the seed of the first turn, which the model "remembers" in its plan
    p = BASE + sum(GAINS.get(n, 0) for n in setting(req))
    bad = "(unsure)" in json.dumps(msgs[2:]) if turns else random.Random(f"{ticket}{seed}").random() > p
    if turns and "plan_status" in setting(req):      # seen from the second turn on: it can turn a bad run into a good one
        bad = bad and random.Random(f"{ticket}later").random() > GAINS.get("plan_status", 0)
    oracle = make_oracle(task, key)
    for i in turns:
        oracle(msgs[:i], [])
    text = oracle(msgs, [])[0]
    if bad:
        text = text.replace("| expect: ", "| expect: (unsure) ") if "<tool_call>" in text else "I could not do this."
    skip = max([NO_PLAN.get(n, 0) for n in setting(req)], default=0) if "27B" not in MODEL else 0
    if not turns and random.Random(f"{ticket}{seed}plan").random() < skip:
        text = re.sub(r"<plan>.*?</plan>", "", text, flags=re.S)
    return think + text


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def send(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.send({})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize":
            msgs = req["messages"]
            if "SmolLM3" in MODEL and "--chat-template" not in args:      # its template renders nothing but the text
                msgs = [{"role": m["role"], "content": m["content"]} for m in msgs]
            return self.send({"count": len(json.dumps([msgs, req.get("tools")]).split())})
        with lock:
            count[0] += 1
            if CRASH and count[0] > CRASH and not os.path.exists(FLAG):
                Path(FLAG).touch()
                os._exit(1)
        assert req["model"] == MODEL and "seed" in req
        texts = [answer(req, req["seed"] + i) for i in range(req.get("n", 1))]
        self.send({"choices": [{"message": {"content": t}, "finish_reason": "stop"} for t in texts],
                   "usage": {"prompt_tokens": 100, "completion_tokens": sum(len(t) for t in texts) // 4}})

    def log_message(self, *a):
        pass


class Server(ThreadingHTTPServer):
    request_queue_size = 128


print("fake vllm:", " ".join(args), flush=True)
Server(("127.0.0.1", PORT), Handler).serve_forever()

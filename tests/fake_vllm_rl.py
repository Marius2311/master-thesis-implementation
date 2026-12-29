#!/usr/bin/env python3
"""
A stand-in for `vllm serve` in the CPU tests of training_pipeline/rl_loop.py: chat requests with token ids, sleeping, adapters. A token
is a byte. The prompt is written like Qwen3's template: the reasoning before the last user message is dropped. Every second attempt, by its seed,
gives up, so the rewards of a group differ (twins share their ticket, so one of the two is solved with the wrong key, which also lowers rewards). FAKE_EVENTS: file with everything but the chat requests. FAKE_CRASH_AFTER=n with FAKE_CRASH_FLAG: the
server dies once after n requests. FAKE_NO_SLEEP=1: sleeping fails.
"""
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from sdg_pipeline.db_bahn.rollout import make_oracle

args = sys.argv[1:]
PORT = int(args[args.index("--port") + 1])
DATA = Path(os.environ["DB_BAHN_DATA"])
KEYS = json.loads((DATA / "answer_keys.json").read_text(encoding="utf-8"))
TASKS = {t["ticket"]: t for t in json.loads((DATA / "tasks.json").read_text(encoding="utf-8"))}
CRASH, FLAG = int(os.environ.get("FAKE_CRASH_AFTER", 0)), os.environ.get("FAKE_CRASH_FLAG", "")
state = {"n": 0, "models": {args[args.index("--served-model-name") + 1]}, "asleep": False}
lock = threading.Lock()


def event(text):
    with lock, open(os.environ["FAKE_EVENTS"], "a") as f:
        f.write(text + "\n")


def prompt(msgs):
    last = max(i for i, m in enumerate(msgs) if m["role"] == "user")
    out = ""
    for i, m in enumerate(msgs):
        text = m.get("content") or ""
        if m["role"] == "assistant":
            think = f"<think>\n{m['reasoning']}\n</think>\n\n" if m.get("reasoning") and i > last else ""
            calls = "".join("\n<tool_call>\n" + json.dumps({"name": c["function"]["name"], "arguments": json.loads(c["function"]["arguments"])},
                                                          ensure_ascii=False) + "\n</tool_call>" for c in m.get("tool_calls") or [])
            text = think + text + calls
        out += f"<|{m['role']}|>{text}<|end|>"
    return out + "<|assistant|>"


def answer(req):
    msgs = [{**m, "content": (m.get("content") or "").split("\n\n[Note of the system")[0]} for m in req["messages"]]
    task = TASKS[msgs[1]["content"]]
    oracle = make_oracle(task, KEYS[task["id"]])
    turns = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
    if not turns and (req.get("seed") or 0) % 2:
        return "<think>\nToo hard.\n</think>\n\nI could not do this."
    for i in turns:
        oracle(msgs[:i], [])
    return "<think>\nLet me see.\n</think>\n\n" + oracle(msgs, [])[0]


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def send(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.send({})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        req = json.loads(self.rfile.read(n)) if n else {}
        if self.path != "/v1/chat/completions":
            event(self.path + (" " + req["lora_name"] if req.get("lora_name") else ""))
            if self.path.startswith("/sleep"):
                if os.environ.get("FAKE_NO_SLEEP"):
                    return self.send({"error": "no"}, 500)
                state["asleep"] = True
            elif self.path == "/wake_up":
                state["asleep"] = False
            elif self.path == "/v1/load_lora_adapter":
                assert (Path(req["lora_path"]) / "adapter_config.json").exists()
                state["models"].add(req["lora_name"])
            elif self.path == "/v1/unload_lora_adapter":
                state["models"].remove(req["lora_name"])
            return self.send({})
        with lock:
            state["n"] += 1
            if CRASH and state["n"] > CRASH and not os.path.exists(FLAG):
                Path(FLAG).touch()
                os._exit(1)
        if state["asleep"] or req["model"] not in state["models"]:
            return self.send({"error": f"asleep or no model {req['model']}"}, 404)
        rl = req.get("return_token_ids")      # else a run on dev
        assert not rl or req["logprobs"] and req["temperature"] == 1.0
        text = answer(req)
        out = list((text + "<|end|>").encode())
        self.send({"prompt_token_ids": list(prompt(req["messages"]).encode()), "usage": {"prompt_tokens": 1, "completion_tokens": len(out)},
                   "choices": [{"message": {"content": text}, "finish_reason": "stop", "token_ids": out,
                                "logprobs": {"content": [{"logprob": -5.0} for _ in out]}}]})

    def log_message(self, *a):
        pass


class Server(ThreadingHTTPServer):
    request_queue_size = 128


event("start")
Server(("127.0.0.1", PORT), Handler).serve_forever()

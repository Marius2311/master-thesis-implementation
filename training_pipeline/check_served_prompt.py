"""
training_pipeline/check_served_prompt.py
========================================
Is the prompt a served model gets token by token the one it was trained on? For every assistant turn of some training examples,
the server (vLLM, /tokenize) renders the conversation so far as the rollout harness sends it, and the ids must be the ones the
training used up to this turn. A different chat template, tool schema or tokenizer file would otherwise lower the results without
any error. SFT environment, needs the running server.

    PYTHONPATH=. python training_pipeline/check_served_prompt.py --data full_train.jsonl --model MODEL --api http://localhost:8000
"""

import argparse
import json
import random
import urllib.request

from training_pipeline.collator_multiturn import build_masked_labels


def to_server(messages: list[dict]) -> list[dict]:
    """As sdg_pipeline/db_bahn/rollout.py (to_wire) sends them: reasoning in its own field, arguments as text."""
    out = []
    for m in messages:
        m = {k: v for k, v in m.items() if k != "mask"}
        if m["role"] == "assistant":
            if "</think>" in m["content"]:
                think, rest = m["content"].split("</think>", 1)
                think = think.replace("<think>", "", 1).strip()
                m = {**m, "content": rest.strip(), **({"reasoning": think, "reasoning_content": think} if think else {})}
            if m.get("tool_calls"):
                m["tool_calls"] = [{**c, "function": {**c["function"], "arguments": json.dumps(c["function"]["arguments"], ensure_ascii=False)}}
                                   for c in m["tool_calls"]]
        out.append(m)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True, help="the served folder; its tokenizer is used for the training side")
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--n", type=int, default=20)
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    with open(args.data, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    turns = 0
    for r in random.Random(0).sample(rows, min(args.n, len(rows))):
        ids, labels = build_masked_labels(tok, r["messages"], tools=r["tools"])
        last_user = max(i for i, m in enumerate(r["messages"]) if m["role"] == "user")
        for i, m in enumerate(r["messages"]):
            if m["role"] != "assistant" or i < last_user:
                continue
            body = {"model": args.model, "messages": to_server(r["messages"][:i]), "tools": r["tools"], "add_generation_prompt": True,
                    "chat_template_kwargs": {"enable_thinking": True}}
            req = urllib.request.Request(args.api + "/tokenize", json.dumps(body).encode(), {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                served = json.load(resp)["tokens"]
            if ids[:len(served)] != served or labels[len(served) - 1] != -100 or labels[len(served)] == -100:
                k = next((k for k, (a, b) in enumerate(zip(ids, served)) if a != b), min(len(ids), len(served)))
                raise SystemExit(f"{r['_meta']['task_id']}, message {i}: the prompts differ at token {k}\n"
                                 f"training: {tok.decode(ids[max(0, k - 20):k + 20])!r}\nserver:   {tok.decode(served[max(0, k - 20):k + 20])!r}")
            turns += 1
    print(f"prompt of the server = prompt of the training, token by token, in {turns} turns")


if __name__ == "__main__":
    main()

"""
evaluation/metrics/plan_test.py
===============================
The isolated planning test (WP4; Methodology §3.6 "Plan quality"): a model only writes a plan, nothing is executed.

System prompt, tools and decoding are those of a normal run (D3). One neutral line after the request asks for the plan
alone (items.PLAN_ONLY). One answer per ticket: both twins of a pair share their ticket, so only the unmanipulated one
is asked; a pair with two different tickets counts twice.

    python evaluation/metrics/plan_test.py --data POOL --split dev --model NAME --api-base http://localhost:8000/v1 \\
        --out plans.jsonl [--k 1] [--n-tasks 50]

The rule behind the ticket (aid plan_first) is not sent here: it asks for a tool call in the same message, PLAN_ONLY for none.

Resumes a file that exists. Assess it with evaluation/metrics/report.py --plan-test NAME=plans.jsonl. Runs in the tau2
venv, because prompt and tools come from the domain.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.metrics.items import PLAN_ONLY  # noqa: E402


def select(ids: list[str], keys: dict, tickets: dict[str, str], n: int | None = None) -> list[str]:
    """One task per ticket, the unmanipulated twin first; n: at most this many, spread evenly over the templates."""
    seen, chosen = set(), []
    for tid in sorted(ids, key=lambda t: (keys[t].get("twin_role") == "manipulated", t)):
        if tickets[tid] not in seen:
            seen.add(tickets[tid])
            chosen.append(tid)
    if n is None:
        return sorted(chosen)
    by_template = defaultdict(list)
    for tid in sorted(chosen):
        by_template[keys[tid]["template"]].append(tid)
    order = [tids[i] for i in range(max(map(len, by_template.values()))) for _, tids in sorted(by_template.items()) if i < len(tids)]
    return order[:n]


def main() -> None:
    ap = argparse.ArgumentParser(description="Isolated planning test: one plan per ticket")
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--final-eval", action="store_true", help="allow the test split (only the final evaluation)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-base", default="http://localhost:8000/v1")
    ap.add_argument("--config", default="config/pipeline_config.yaml")
    ap.add_argument("--n-tasks", type=int, default=None)
    ap.add_argument("--k", type=int, default=1, help="plans per ticket")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=3072, help="as per turn in a normal run")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    if args.split.startswith("test") and not args.final_eval:
        ap.error("the test split is used once, in the final evaluation (--final-eval)")
    os.environ["DB_BAHN_DATA"] = str(args.data.resolve())       # before the domain is imported
    from data_pipeline.common import load_config
    from ops.lib.setup_flags import frozen_aids
    from sdg_pipeline.db_bahn.rollout import (extract_think, make_teacher_call, openai_tools, parse_tool_calls,
                                              resolve_teacher, system_prompt, unparsed_calls)
    from sdg_pipeline.db_bahn.tau2_domain import get_environment

    keys = json.loads((args.data / "answer_keys.json").read_text(encoding="utf-8"))
    splits = json.loads((args.data / "split_tasks.json").read_text(encoding="utf-8"))
    tickets = {t["id"]: t["ticket"] for t in json.loads((args.data / "tasks.json").read_text(encoding="utf-8"))}
    ids = select(splits[args.split], keys, tickets, args.n_tasks)
    cfg = {**resolve_teacher(load_config(args.config), args.api_base, args.model), "max_tokens": args.max_tokens,
           "native_tools": True, "tool_parser": "client"}
    env = get_environment(solo_mode=True)
    prompt, tools = system_prompt(env, native=True, harness=frozen_aids()), openai_tools(env)

    done = set()
    if args.out.exists():
        done = {(r["task_id"], r["sample_idx"]) for r in map(json.loads, args.out.open(encoding="utf-8"))}
    todo = [(t, s) for t in ids for s in range(args.k) if (t, s) not in done]
    print(f"{len(ids)} tickets x {args.k}, {len(todo)} to do")
    lock, failed = threading.Lock(), []

    def work(item: tuple[str, int]) -> None:
        tid, sample = item
        messages = [{"role": "system", "content": prompt}, {"role": "user", "content": tickets[tid] + PLAN_ONLY}]
        call = make_teacher_call(cfg)
        try:
            content, native_calls, finish = call(messages, tools)
        except Exception as e:  # noqa: BLE001 — a lost request is asked again on resume, never counted as a bad plan
            with lock:
                failed.append(f"{tid}: {type(e).__name__}: {str(e)[:120]}")
            return
        think, visible = extract_think(content)
        clean, calls, _ = parse_tool_calls(visible, native_calls)
        lost, rest = unparsed_calls(visible, calls)
        answer = {"role": "assistant", "content": (f"<think>\n{think}\n</think>\n\n" if think else "") + (rest if lost else clean)}
        usage = getattr(call, "usage", None) or []
        rec = {"plan_test": True, "task_id": tid, "sample_idx": sample, "split": args.split, "teacher": args.model,
               "template": keys[tid]["template"], "finish_reason": finish, "called_a_tool": bool(calls or lost),
               "usage": {"completion_tokens": sum(c for _, c in usage)} if usage else {}, "messages": [*messages, answer]}
        with lock, args.out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(args.concurrency) as pool:
        list(pool.map(work, todo))
    print(f"-> {args.out}" + (f"; {len(failed)} requests failed, run again to repeat them: {failed[:3]}" if failed else ""))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

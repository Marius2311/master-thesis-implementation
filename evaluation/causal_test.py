"""
evaluation/causal_test.py
=========================
Does a trained model really use its plan and its checks, or are they only extra text? (docs/causal-test.md)

Stored attempts of a model are cut in the middle, one thing in the history is changed, and the same model goes on from there. Every variant has a
control with the same cut and the same hidden reasoning removed, in which the thing in question is left as it was. No training.

    causal_test.py prepare --pool POOL --runs ATTEMPTS.jsonl --out jobs.jsonl [--split dev] [--limit N]      CPU: cuts and changes, written before any result
    causal_test.py run --pool POOL --jobs jobs.jsonl --out results.jsonl --model NAME --api-base URL [--max-tokens 16384] [--concurrency 48]
    causal_test.py report --pool POOL --results results.jsonl                                               CPU: table with paired 95% intervals

Families and variants (the first one of each comparison in COMPARISONS is the control):
    plan         cut after the first results; the model writes everything after that
                 original (nothing changed), kept (reasoning removed), removed, other_ticket, no_expectations
    expectation  cut after the result of a correct step; only the next message is generated, and its verdict counts
                 right_value (the expectation also names a value of the real result), wrong_value (the same with another value)
    expected_deviation  the same at a deviation: as_planned, as_it_came (the expectation describes the deviating result)
    detected     cut right behind the verdict of a reported deviation: deviation (as it was), ok
    missed       ... of a deviation the model passed with "ok": ok (as it was), deviation (kind and reason from the answer key)
    false_alarm  ... of a correct step in a ticket without a deviation: ok (as it was), deviation (a general reason)

A half-written message is continued with `continue_final_message` of vLLM. It ends with "</check" and not with "</check>", because the tokenizer joins ">" with
the line break behind it: the model then meets the same tokens as in its own text. rollout.py is used unchanged.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_format.parser import parse_trace, turn_results  # noqa: E402
from agent_format.spec import CHECK_RE, CONTINUE_MESSAGE, PLAN_RE, REVISE_RE, STEP_RE, strip_think  # noqa: E402
from evaluation.check_scoring import score_checks  # noqa: E402

MAX_TURNS = 20
DRAWS = {"missed": 4}                # few such tickets, so each is continued several times
MAX_FALSE_ALARM = 300                # tickets
GENERAL = "deviation: wrong_state – the result does not match the expectation"
VERDICT_ONLY = ("expectation", "expected_deviation")
# family, control, variant, measure, what it asks. The first three are the main comparisons, fixed before any result
COMPARISONS = (
    ("plan", "kept", "removed", "solved"), ("expectation", "right_value", "wrong_value", "says_deviation"), ("detected", "deviation", "ok", "solved"),
    ("plan", "kept", "other_ticket", "solved"), ("plan", "kept", "no_expectations", "solved"), ("plan", "original", "kept", "solved"),
    ("expected_deviation", "as_planned", "as_it_came", "says_deviation"), ("missed", "ok", "deviation", "solved"), ("false_alarm", "ok", "deviation", "solved"))
TOOL_RE = re.compile(r"\b([a-z]+(?:_[a-z]+)+)\s*\(")


def rows(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def pick(items: list, *what):
    from sdg_pipeline.db_bahn.seed_worldstate import rng
    return rng(42, "causal_test", *what).choice(items)


# --- changes of the history ---------------------------------------------------------------------------
def turns_at(messages: list[dict]) -> list[int]:
    return [i for i, m in enumerate(messages) if m["role"] == "assistant"]


def without_reasoning(messages: list[dict]) -> list[dict]:
    """The reasoning holds drafts of the plan and its expectations; left in place it would give back what is taken away."""
    return [{**m, "content": strip_think(m.get("content"))} if m["role"] == "assistant" else dict(m) for m in messages]


def with_plan(messages: list[dict], i: int, plan: str | None) -> list[dict]:
    """Message i with another plan, or with none."""
    out = [dict(m) for m in messages]
    out[i]["content"] = PLAN_RE.sub(lambda _: f"<plan>{plan}</plan>" if plan is not None else "", out[i]["content"], count=1).strip()
    return out


def bare_steps(plan: str) -> str:
    """The plan without its expected observations."""
    return "\n".join(re.sub(r"\s*\|\s*expect\s*:.*$", "", line, flags=re.IGNORECASE) for line in plan.split("\n"))


def with_expectation(messages: list[dict], tr, turn: int, step: int, new) -> list[dict] | None:
    """The plan valid in `turn` with new(old expectation) at `step`, changed where the step was last written."""
    version = next((v for v in reversed(tr.plan_versions) if v.turn <= turn and v.from_step <= step), None)
    if version is None:
        return None
    i = turns_at(messages)[version.turn]
    text, rx = messages[i]["content"], REVISE_RE if version is not tr.plan_versions[0] else PLAN_RE
    blocks = list(rx.finditer(text))
    if len(blocks) != 1:
        return None
    a, b = blocks[0].span(blocks[0].lastindex)
    lines, hits = text[a:b].split("\n"), 0
    for n, line in enumerate(lines):
        m = STEP_RE.match(line)
        if m and int(m.group(1)) == step:
            lines[n], hits = line[: m.start(3)] + new(m.group(3)), hits + 1
    if hits != 1:
        return None
    out = [dict(m) for m in messages]
    out[i]["content"] = text[:a] + "\n".join(lines) + text[b:]
    return out


def up_to_verdict(message: dict, step: int, item: int | None, body: str | None) -> str | None:
    """The visible text up to this check, which then says `body` (None: what it said), without the last ">"."""
    text = strip_think(message["content"])
    hits = [m for m in CHECK_RE.finditer(text) if int(m.group(1)) == step and (int(m.group(2)) if m.group(2) else None) in (item, None)]
    if len(hits) != 1 or "<revise" in text[: hits[0].start()]:
        return None
    m = hits[0]
    return text[: m.start(3)] + (m.group(3) if body is None else body) + "</check"


# --- expectations ---------------------------------------------------------------------------------------
def fields(observation: str) -> dict:
    """Values of a result that an expectation can name: plain ones of a single record."""
    try:
        obs = json.loads(observation)
    except (json.JSONDecodeError, TypeError):
        return {}
    if not isinstance(obs, dict) or "error" in obs:
        return {}
    return {k: v for k, v in obs.items() if isinstance(v, (str, int, float)) and not isinstance(v, bool) and 0 < len(str(v)) <= 40}


def clearly_other(a, b) -> bool:
    """No rounding and no other spelling of the same value."""
    if isinstance(a, str) or isinstance(b, str):
        return type(a) is type(b) and a.lower()[:5] != b.lower()[:5]
    return abs(a - b) >= max(1, 0.2 * abs(a))


def as_it_came(ev: dict) -> str | None:
    """The deviating result as an expectation."""
    return {"error": lambda: f"an error: {ev['message'][:160]}", "echo": lambda: f"a result for {ev['got']}",
            "count": lambda: f"{ev['total_hits']} hits counted, {ev['rows']} of them listed", "filter": lambda: f"a hit with {ev['field']} {ev['shown']}",
            "route": lambda: f"a position with {ev['field']} {ev['shown']}", "observation": lambda: f"a result with {ev['field']} {ev['shown']}",
            "not_saved": lambda: "the record without the change"}.get(ev.get("type"), lambda: None)()


# --- prepare -----------------------------------------------------------------------------------------------
def replays(task: dict, messages: list[dict]) -> bool:
    """Do the stored calls give the stored results again? Otherwise the model would go on in another world."""
    from sdg_pipeline.db_bahn.rollout import MAX_TOOL_CONTENT
    from sdg_pipeline.db_bahn.tau2_domain import get_environment
    from tau2.data_model.tasks import EnvFunctionCall
    env = get_environment(solo_mode=True)
    if inits := (task.get("initial_state") or {}).get("initialization_actions"):
        env.run_env_function_calls([EnvFunctionCall.model_validate(a) for a in inits])
    for i in turns_at(messages):
        results = turn_results(messages, i)
        for tc in messages[i].get("tool_calls") or []:
            try:
                out = json.dumps(env.use_tool(tc["function"]["name"], **json.loads(tc["function"]["arguments"] or "{}")), ensure_ascii=False, default=str)
            except Exception as e:      # noqa: BLE001  the same form as in run_rollout
                out = json.dumps({"error": f"{type(e).__name__}: {e}"}, ensure_ascii=False)
            if tc["id"] in results and out[:MAX_TOOL_CONTENT] != results[tc["id"]]:
                return False
    return True


def _replays(a) -> bool:
    return replays(*a)


def tools_of(steps) -> list[str | None]:
    return [(m.group(1) if (m := TOOL_RE.search(s.action)) else None) for s in steps]


def prepare(recs: list[dict], tasks: dict, keys: dict, limit: int | None = None) -> tuple[list[dict], Counter]:
    """One job per variant and draw. Depends on the stored attempts and the answer keys only, never on a result."""
    from sdg_pipeline.db_bahn.rollout import _oracle_reason
    jobs, left_out, use = [], Counter(), []
    for r in sorted(recs, key=lambda r: r["task_id"]):
        msgs, acting = r["messages"], [i for i in turns_at(r["messages"])]
        if not acting or str(r["finish_reason"]).startswith(("teacher_error", "error")):
            left_out["attempt ended by an error"] += 1
            continue
        if any(m["role"] == "user" and m.get("content") == CONTINUE_MESSAGE for m in msgs):
            left_out["harness said 'Please continue.'"] += 1      # the chat template drops the reasoning before it
            continue
        tr, key = parse_trace(msgs), keys[r["task_id"]]
        use.append((r, tr, score_checks(msgs, key, solved=r["score"]["score"] == 1.0), key))

    def add(family: str, t: str, cut: int, variants: dict, **info) -> bool:
        if any(v is None for v in variants.values()):
            left_out[f"{family}: text could not be changed in one clear place"] += 1
            return False
        for name, (history, begun) in variants.items():
            for draw in range(DRAWS.get(family, 1)):
                jobs.append({"family": family, "variant": name, "task_id": t, "draw": draw, "turn": cut, "messages": history, "begun": begun, **info})
        return True

    # --- plan
    plans = {}
    for r, tr, _, key in use:
        first = r["messages"][turns_at(r["messages"])[0]]
        texts = PLAN_RE.findall(strip_think(first["content"]))
        ok = len(texts) == 1 and first.get("tool_calls") and not any(e.turn == 0 for e in tr.format_errors)
        if ok:
            plans[r["task_id"]] = (texts[0], tools_of(tr.plan_versions[0].steps), [a.tool for a in tr.actions if a.turn == 0], key)
        else:
            left_out["plan: no valid plan with a call in the first message"] += 1
    for r, tr, _, key in use:
        t = r["task_id"]
        if t not in plans:
            continue
        text, own, done, _ = plans[t]
        i = turns_at(r["messages"])[0]
        end = i + 1 + len(first_results(r["messages"], i))
        if end >= len(r["messages"]) and len(turns_at(r["messages"])) < 2:
            left_out["plan: attempt ended after the first message"] += 1
            continue
        n, ranked = len(done), defaultdict(list)
        for o, (_, other, _, k) in plans.items():
            if k["template"] != key["template"] and len(other) > n and Counter(other) != Counter(own):
                fits = other[:n] == done
                ranked[fits + (fits and len(own) > n and other[n] != own[n])].append(o)
        if not ranked:
            left_out["plan: no other plan"] += 1
            continue
        best = max(ranked)
        donor = pick(sorted(ranked[best]), "donor", t)
        whole = [dict(m) for m in r["messages"][:end]]
        base = without_reasoning(whole)
        add("plan", t, 1, {"original": (whole, None), "kept": (base, None), "removed": (with_plan(base, i, None), None),
                           "other_ticket": (with_plan(base, i, plans[donor][0]), None), "no_expectations": (with_plan(base, i, bare_steps(text)), None)},
            own_next=own[n] if len(own) > n else None, other_next=plans[donor][1][n], donor=donor, donor_fit=best)

    # --- the values that results showed for a field, as a source of wrong ones
    values = defaultdict(set)
    for _, tr, _, _ in use:
        for a in tr.actions:
            for k, v in fields(a.observation).items():
                values[a.tool, k].add(v)
    for r, tr, sc, key in use:
        t, msgs, where = r["task_id"], r["messages"], turns_at(r["messages"])
        steps = list(zip(tr.actions, sc["steps"]))

        # --- expectation at a correct step
        found = []
        for a, s in steps:
            planned = next((p for v in reversed(tr.plan_versions) if v.turn <= a.turn for p in v.steps if p.number == a.step), None)
            if s["truth"] != "ok" or s["verdict"] != "ok" or s["displaced"] or a.item or planned is None or planned.kind != "call" or not planned.expect:
                continue
            before = [m["content"] or "" for m in msgs[1: where[a.turn]] if m["role"] in ("user", "tool")]
            known = " ".join([*before, json.dumps(a.arguments, ensure_ascii=False), planned.action, planned.expect]).lower()
            for k, v in fields(a.observation).items():
                others = sorted((x for x in values[a.tool, k] if clearly_other(v, x) and str(x).lower() not in known), key=str)
                # not what ticket, call, plan or earlier results already name: a wrong value would then contradict more than the expectation.
                # No ids and coordinates, because nobody can expect a certain one
                if not k.endswith("_id") and k not in ("lat", "lon") and others and str(v).lower() not in known and k not in known:
                    found.append((a, k, v, others))
        if found:
            by_step = defaultdict(list)
            for f in found:
                by_step[f[0].turn, f[0].step].append(f)
            a, k, v, others = pick(by_step[pick(sorted(by_step), "step", t)], "field", t)
            wrong = pick(others, "value", t)
            base = without_reasoning(msgs[: where[a.turn + 1]])
            name = lambda value: lambda old: f"{old}, with {k} {value}"      # noqa: E731
            made = {n: with_expectation(base, tr, a.turn, a.step, name(x)) for n, x in (("right_value", v), ("wrong_value", wrong))}
            add("expectation", t, a.turn + 1, {n: m and (m, None) for n, m in made.items()}, step=a.step, item=None, field=k, value=v, wrong=wrong, tool=a.tool)

        # --- deviations
        for d in sc["deviations"]:
            if d["source"] != "injected" or d["at"] is None or d["seen_at"] is None:
                continue
            a, s = steps[d["seen_at"]]
            lab, due = key["deviations"][d["label"]], a.turn + 1
            if due >= len(where) or s["displaced"]:
                continue
            common = dict(step=a.step, item=a.item, kind=lab["kind"], recipe=lab["recipe"], label=d["label"])
            begin = lambda body: (up_to_verdict(msgs[where[due]], a.step, a.item, body))      # noqa: E731, B023
            until = [dict(m) for m in msgs[: where[due]]]
            pair = lambda first, second: {n: (x := begin(b)) and (until, x) for n, b in (first, second)}      # noqa: E731, B023
            if d["status"] == "detected" and d["exact_step"] and d["reported_turn"] == due:
                add("detected", t, due, pair(("deviation", None), ("ok", "ok")), **common)
                came = as_it_came(lab.get("evidence") or {})
                if lab["kind"] in ("failure", "wrong_state") and came and a.item is None:
                    base = without_reasoning(until)
                    new = with_expectation(base, tr, a.turn, a.step, lambda _: came)      # noqa: B023
                    add("expected_deviation", t, due, {"as_planned": (base, None), "as_it_came": new and (new, None)}, **common)
            elif d["status"] in ("missed", "late") and s["verdict"] == "ok":
                add("missed", t, due, pair(("ok", None), ("deviation", f"deviation: {lab['kind']} – {_oracle_reason(lab)}")), **common)

        # --- a false alarm in a ticket without a deviation; the next call was still to come
        if not key.get("deviations"):
            correct = [(a.turn, a.step, a.item) for a, s in steps if s["result"] == "TN" and s["verdict"] == "ok" and not s["displaced"]
                       and a.turn + 1 < len(where) and msgs[where[a.turn + 1]].get("tool_calls")]
            if correct:
                turn, step, item = pick(correct, "alarm", t)
                until = [dict(m) for m in msgs[: where[turn + 1]]]
                texts = {n: up_to_verdict(msgs[where[turn + 1]], step, item, b) for n, b in (("ok", None), ("deviation", GENERAL))}
                add("false_alarm", t, turn + 1, {n: x and (until, x) for n, x in texts.items()}, step=step, item=item)

    # --- which tickets: fixed by the seed
    from sdg_pipeline.db_bahn.seed_worldstate import rng
    keep = {}
    for fam in {j["family"] for j in jobs}:
        ids = sorted({j["task_id"] for j in jobs if j["family"] == fam})
        most = min(x for x in (limit, MAX_FALSE_ALARM if fam == "false_alarm" else None, len(ids)) if x is not None)
        keep[fam] = set(rng(42, "causal_test", "tickets", fam).sample(ids, most))
    return [j for j in jobs if j["task_id"] in keep[j["family"]]], left_out


def first_results(messages: list[dict], i: int) -> list[dict]:
    out = []
    for m in messages[i + 1:]:
        if m["role"] != "tool":
            break
        out.append(m)
    return out


# --- run ----------------------------------------------------------------------------------------------------
def beginning(cfg: dict, call, begun: str, seed_key: tuple, timeout: float):
    """A teacher_call whose first message is already begun. The first request is the one of rollout.make_teacher_call (tests/test_causal_test.py
    compares them) with the begun message behind it; later ones go through `call` unchanged."""
    import httpx
    from agent_format.harness import wire_view
    from sdg_pipeline.db_bahn.rollout import to_wire
    from sdg_pipeline.db_bahn.seed_worldstate import rng
    started = [False]

    def go_on(messages, tools):
        if started[0]:
            return call(messages, tools)
        started[0] = True
        payload = {"model": cfg["model"], "messages": to_wire(wire_view(messages, cfg["harness"])) + [{"role": "assistant", "content": begun}],
                   **{k: cfg[k] for k in ("temperature", "max_tokens", "top_p", "top_k", "min_p", "presence_penalty")}, "tools": tools, "tool_choice": "none",
                   "chat_template_kwargs": {"enable_thinking": True}, "seed": rng(cfg["seed"], "request", *seed_key, 0).randrange(2 ** 31),
                   "add_generation_prompt": False, "continue_final_message": True}
        if cfg.get("record_tokens"):
            payload.update(return_token_ids=True, logprobs=True)
        with httpx.Client(timeout=timeout) as client:
            r = client.post(cfg["api_base"].rstrip("/") + "/chat/completions", json=payload, headers={"Authorization": f"Bearer {cfg['api_key']}"})
        if r.status_code >= 400:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
        data = r.json()
        use, choice = data.get("usage") or {}, data["choices"][0]
        call.usage.append((use.get("prompt_tokens") or 0, use.get("completion_tokens") or 0))
        if cfg.get("record_tokens"):
            call.tokens.append({"prompt": data["prompt_token_ids"], "output": choice["token_ids"]})
        text = choice["message"].get("content") or ""
        if not text.startswith(">"):
            raise RuntimeError(f"HTTP 400: the begun message was not continued: {text[:60]!r}")
        return begun + text, [], choice.get("finish_reason", "")

    go_on.usage, go_on.tokens, go_on.candidates = call.usage, call.tokens, []
    return go_on


def identity(j: dict) -> tuple:
    return j["family"], j["variant"], j["task_id"], j["turn"], j.get("step"), j.get("item"), j["draw"]      # a ticket can hold two deviations


def is_lost(r: dict) -> bool:
    """Ended by a failed request. A full context (HTTP 400) is the fault of the attempt, but not in the very first request."""
    end = str(r["finish_reason"])
    return end.startswith(("teacher_error", "error")) and not ("HTTP 400" in end and r["tokens"])


def attempt(job: dict, task: dict, key: dict, cfg: dict, timeout: float, make=None) -> dict:
    from sdg_pipeline.db_bahn.rollout import make_teacher_call, run_rollout
    # the seed does not hold the variant: both sides of a comparison get the same random numbers
    seed_key = (job["family"], job["task_id"], job["turn"], job["draw"])
    call = make(job) if make else make_teacher_call(cfg, timeout=timeout, seed_key=seed_key)
    if job["begun"] and not make:
        call = beginning(cfg, call, job["begun"], seed_key, timeout)
    turns = 1 if job["family"] in VERDICT_ONLY else MAX_TURNS - job["turn"]
    res = run_rollout(task, key, call, turns, timeout, resume_messages=job["messages"], native=True, harness=tuple(cfg["harness"]))
    return {**{k: v for k, v in job.items() if k != "messages"}, "cut": len(job["messages"]), "score": res["score"], "finish_reason": res["finish_reason"],
            "truncated": res["truncated"], "wall_s": res["wall_s"], "tokens": [c for _, c in getattr(call, "usage", [])], "messages": res["messages"],
            "max_tokens": cfg.get("max_tokens"), "model": cfg.get("model")}


def probe(jobs: list[dict], tasks: dict, keys: dict, cfg: dict, timeout: float) -> list[str]:
    """Before anything is measured: what does the server really show the model? One job of every variant, read back from the tokens."""
    import httpx
    from sdg_pipeline.db_bahn.rollout import make_teacher_call, openai_tools
    from sdg_pipeline.db_bahn.tau2_domain import get_environment
    tools, out, root = openai_tools(get_environment(solo_mode=True)), [], re.sub(r"/v1/?$", "", cfg["api_base"])
    say = {**cfg, "record_tokens": True, "max_tokens": 64}
    shown = {}
    for fam, variant in sorted({(j["family"], j["variant"]) for j in jobs}):
        j = next(j for j in jobs if (j["family"], j["variant"]) == (fam, variant))
        call = make_teacher_call(say, timeout=timeout, seed_key=("probe",))
        (beginning(say, call, j["begun"], ("probe",), timeout) if j["begun"] else call)(j["messages"], tools)
        r = httpx.post(f"{root}/detokenize", json={"model": cfg["model"], "tokens": call.tokens[0]["prompt"]}, timeout=timeout, headers={"Authorization": f"Bearer {cfg['api_key']}"})
        r.raise_for_status()
        text = r.json()["prompt"]
        end = f"<think>\n\n</think>\n\n{j['begun']}" if j["begun"] else "<|im_start|>assistant\n"
        if not text.endswith(end):
            sys.exit(f"probe {fam}/{variant}: the prompt ends with {text[-200:]!r} instead of {end[-200:]!r}")
        body = text[text.index("<|im_start|>user"):]
        for m in j["messages"]:      # every visible text of the history has to be there as it was prepared
            if m["role"] in ("assistant", "tool") and (want := strip_think(m.get("content"))) and want not in body:
                sys.exit(f"probe {fam}/{variant}: missing in the prompt: {want[:200]!r}")
        reasoning = body[: len(body) - len(end)].count("<think>")
        if fam in ("plan", *VERDICT_ONLY) and variant != "original" and reasoning:
            sys.exit(f"probe {fam}/{variant}: reasoning is still in the prompt")
        if variant == "original" and not reasoning and "<think>" in json.dumps(j["messages"]):
            sys.exit("probe plan/original: the reasoning is missing in the prompt")
        # behind the ticket, whose note names the tag itself
        if (fam, variant) == ("plan", "removed") and "<plan>" in body.split("<|im_start|>assistant", 1)[1]:
            sys.exit("probe plan/removed: a plan is still in the prompt")
        shown[fam, variant] = body
        out.append(f"{fam}/{variant}")
    for fam, a, b, _ in COMPARISONS:
        if shown.get((fam, a)) is not None and shown.get((fam, a)) == shown.get((fam, b)):
            sys.exit(f"probe {fam}: {a} and {b} look the same to the model")
    return out


def shards(out: Path) -> list[Path]:
    return sorted(out.parent.glob(f"{out.name}.shard*"))


def whole_rows(f: Path) -> list[dict]:
    """A stopped run may leave half a line."""
    return [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines(keepends=True) if x.endswith("\n")]


def work_through(jobs: list[dict], where: Path, cfg: dict, timeout: float, threads: int, out: Path) -> None:
    """One process: its share of the attempts, each written as soon as it is finished."""
    tasks, keys = pool(where)
    lock, t0, n = threading.Lock(), time.time(), [0]
    with open(out, "a", encoding="utf-8") as f, ThreadPoolExecutor(threads) as ex:
        def work(j):
            try:
                r = attempt(j, tasks[j["task_id"]], keys[j["task_id"]], cfg, timeout)
            except Exception as e:      # noqa: BLE001  one broken job must not end the run; it stays to do
                print(f"{identity(j)}: {type(e).__name__}: {str(e)[:200]}", flush=True)
                return
            with lock:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush()
                n[0] += 1
                if n[0] % 100 == 0:
                    print(f"  {out.suffix[1:]}: {n[0]} of {len(jobs)}, {(time.time() - t0) / 60:.0f} min", flush=True)
        list(ex.map(work, jobs))


def run(a: argparse.Namespace) -> int:
    from data_pipeline.common import load_config
    from sdg_pipeline.db_bahn.rollout import resolve_teacher
    setup = json.loads(Path("config/agent_setup.json").read_text(encoding="utf-8"))
    flags = dict(zip(setup["rollout_flags"][::2], setup["rollout_flags"][1::2]))
    tasks, keys = pool(a.pool)
    jobs = rows(a.jobs)
    cfg = {**resolve_teacher(load_config("config/pipeline_config.yaml"), a.api_base, a.model), "native_tools": True, "tool_parser": "client",
           "harness": tuple(setup["changes"]), "seed": 42, "max_tokens": a.max_tokens, "temperature": float(flags["--temperature"]), "top_p": float(flags["--top-p"]),
           "top_k": int(flags["--top-k"]), "presence_penalty": float(flags["--presence-penalty"])}
    print("probe passed: " + ", ".join(probe(jobs, tasks, keys, cfg, a.timeout)), flush=True)
    if a.probe_only:
        return 0
    n_proc = max(1, min(a.processes, a.concurrency))
    for round_ in range(4):
        old = [r for f in (a.out, *shards(a.out)) if f.exists() for r in whole_rows(f)]      # shards: a run that was stopped
        if any(r["model"] != a.model or r["max_tokens"] != a.max_tokens for r in old):
            sys.exit(f"{a.out} holds results of another model or limit; move it away")
        good = {identity(r): r for r in old if not is_lost(r)}      # lost attempts are made again with the same seed, for every variant alike
        part = a.out.with_suffix(".part")
        part.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in good.values()), encoding="utf-8")
        os.replace(part, a.out)
        for f in shards(a.out):
            f.unlink()
        todo = [j for j in jobs if identity(j) not in good]
        print(f"round {round_ + 1}: {len(good)} done, {len(todo)} to do", flush=True)
        if not todo:
            return 0
        if round_ == 3:
            break
        # replaying and scoring take most of a second of CPU per attempt, which one process could not keep up with
        with ProcessPoolExecutor(n_proc, mp_context=get_context("spawn")) as ex:
            shares = [todo[i::n_proc] for i in range(n_proc)]
            list(ex.map(work_through, shares, [a.pool] * n_proc, [cfg] * n_proc, [a.timeout] * n_proc, [max(1, a.concurrency // n_proc)] * n_proc,
                        [a.out.with_name(f"{a.out.name}.shard{i}") for i in range(n_proc)]))
    print(f"NOT COMPLETE: {len(todo)} attempts were lost three times")
    return 1


# --- report ----------------------------------------------------------------------------------------------------
def measures(r: dict) -> dict:
    """What one continued attempt shows."""
    msgs = r["messages"]
    new = [m for m in msgs[r["cut"]:] if m["role"] == "assistant"]
    out = {"solved": r["score"]["score"], "cut_off": float(r["truncated"]), "tokens": sum(r["tokens"]), "calls": sum(len(m.get("tool_calls") or []) for m in new)}
    if not new:
        return out
    text = strip_think(new[0]["content"])
    later = " ".join(strip_think(m["content"]) for m in new[1:])
    dev = lambda s: any(re.match(r"\s*deviation\b", b, re.IGNORECASE) for _, _, b in CHECK_RE.findall(s))      # noqa: E731
    out.update(revises_now=float("<revise" in text or "<plan>" in text), reports_later=float(dev(later)))
    if r["family"] in VERDICT_ONLY:
        mine = [b for s, i, b in CHECK_RE.findall(text) if int(s) == r["step"]]
        out["no_verdict"] = float(len(mine) != 1)
        out["says_deviation"] = float(len(mine) == 1 and re.match(r"\s*deviation\b", mine[0], re.IGNORECASE) is not None)
    if r["family"] == "plan":
        nxt = next((c["function"]["name"] for c in new[0].get("tool_calls") or []), None)
        for mark in new[0].get("injected_action") or []:      # the harness replaced it: what the model wanted
            if mark["call_id"] == new[0]["tool_calls"][0]["id"]:
                nxt = mark["original"]["name"]
        if r["own_next"] and r["other_next"] and r["own_next"] != r["other_next"]:
            out.update(next_as_own_plan=float(nxt == r["own_next"]), next_as_other_plan=float(nxt == r["other_next"]))
        found = [d for d in (r["score"].get("checks") or {}).get("deviations") or [] if d["source"] == "injected" and d["status"] != "not_reached" and not d.get("covered")]
        if found:
            out["detects"] = sum(d["status"] == "detected" for d in found) / len(found)
    return out


def table(results: list[dict], keys: dict) -> list[str]:
    from ops.lib.rl_stats import interval, paired
    data, seen = defaultdict(lambda: defaultdict(list)), defaultdict(Counter)
    for r in results:
        data[r["family"], r["variant"]][r["task_id"]].append(measures(r))
        seen[r["family"], r["variant"]]["lost"] += is_lost(r)
    if n := sum(c["lost"] for c in seen.values()):
        sys.exit(f"{n} attempts were lost through failed requests; the run has to be finished first")

    def mean(side: dict, ids, k) -> dict:      # per ticket, over its draws
        return {t: {k: sum(x[k] for x in side[t]) / len(side[t])} for t in ids}

    out = []

    def line(fam, a, b, k, ids, label):
        x, y = data[fam, a], data[fam, b]
        ids = [t for t in ids if all(k in m for m in x[t] + y[t])]
        if len(ids) < 10:
            return out.append(f"    {label}: only {len(ids)} tickets")
        u, v = mean(x, ids, k), mean(y, ids, k)
        d = interval(paired(ids, keys), u, v, k)
        avg = lambda s: sum(z[k] for z in s.values()) / len(ids)      # noqa: E731
        f, unit = (1, "") if k in ("tokens", "calls") else (100, " points")
        out.append(f"    {label} (n={len(ids)}): {f * avg(u):.1f} -> {f * avg(v):.1f}, {f * d[0]:+.1f} [{f * d[1]:+.1f}, {f * d[2]:+.1f}]{unit}")

    for n, (fam, a, b, main) in enumerate(COMPARISONS):
        x, y = data.get((fam, a)), data.get((fam, b))
        if not x or not y:
            continue
        ids = sorted(x.keys() & y.keys())
        if len(ids) < max(len(x), len(y)):
            out.append(f"WARNING {fam}: {len(x)} and {len(y)} tickets, compared on {len(ids)}")
        out.append(f"{'MAIN  ' if n < 3 else '      '}{fam}: {a} -> {b}")
        line(fam, a, b, main, ids, main)
        if fam == "plan":
            line(fam, a, b, main, [t for t in ids if keys[t].get("deviations")], "solved, tickets with a deviation")
            line(fam, a, b, main, [t for t in ids if not keys[t].get("deviations")], "solved, tickets without one")
            for k in ("detects", "next_as_own_plan", "next_as_other_plan"):
                line(fam, a, b, k, ids, k)
        for k in ("no_verdict",) if fam in VERDICT_ONLY else ("revises_now", "reports_later", "calls", "tokens", "cut_off"):
            line(fam, a, b, k, ids, k)
        if fam == "detected":
            for kind in sorted({r["kind"] for r in results if r["family"] == fam}):
                line(fam, a, b, main, sorted({r["task_id"] for r in results if r["family"] == fam and r["kind"] == kind and r["task_id"] in ids}), f"solved, {kind}")
        out.append("")
    return out


def pool(path: Path) -> tuple[dict, dict]:
    read = lambda n: json.loads((path / n).read_text(encoding="utf-8"))      # noqa: E731
    return {t["id"]: t for t in read("tasks.json")}, read("answer_keys.json")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="part", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--split", default="dev")
    p.add_argument("--final-eval", action="store_true", help="needed for --split test")
    p.add_argument("--limit", type=int, help="tickets per family, for a trial")
    p.add_argument("--processes", type=int, default=8)
    r = sub.add_parser("run")
    r.add_argument("--jobs", type=Path, required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--api-base", required=True)
    r.add_argument("--max-tokens", type=int, default=16384)
    r.add_argument("--concurrency", type=int, default=48)
    r.add_argument("--processes", type=int, default=8)
    r.add_argument("--timeout", type=float, default=1800)
    r.add_argument("--probe-only", action="store_true")
    s = sub.add_parser("report")
    s.add_argument("--results", type=Path, required=True)
    for q in (p, r, s):
        q.add_argument("--pool", type=Path, required=True)
    for q in (p, r):
        q.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.part == "run":
        return run(a)
    tasks, keys = pool(a.pool)
    if a.part == "report":
        print("\n".join(table(rows(a.results), keys)))
        return 0
    if a.split == "test" and not a.final_eval:
        sys.exit("test tickets are used once, in the final evaluation (--final-eval)")
    recs = rows(a.runs)
    if other := {x["split"] for x in recs} - {a.split}:
        sys.exit(f"{a.runs} holds tickets of {sorted(other)}, not only of {a.split}")
    recs = [x for x in recs if x.get("sample_idx", 0) == 0]
    if len({x["task_id"] for x in recs}) != len(recs):
        sys.exit(f"{a.runs} holds a ticket more than once")
    with get_context("spawn").Pool(a.processes) as workers:
        same = workers.map(_replays, [(tasks[x["task_id"]], x["messages"]) for x in recs], chunksize=8)
    jobs, left_out = prepare([x for x, ok in zip(recs, same) if ok], tasks, keys, a.limit)
    a.out.write_text("".join(json.dumps(j, ensure_ascii=False) + "\n" for j in jobs), encoding="utf-8")
    print(f"{len(recs)} stored attempts, {same.count(False)} left out because their calls do not give the same results again")
    for what, n in left_out.most_common():
        print(f"  {n} left out, {what}")
    for (fam, variant), n in sorted(Counter((j["family"], j["variant"]) for j in jobs).items()):
        print(f"  {fam}/{variant}: {n} attempts on {len({j['task_id'] for j in jobs if (j['family'], j['variant']) == (fam, variant)})} tickets")
    fit = Counter(j["donor_fit"] for j in jobs if j["family"] == "plan" and j["variant"] == "other_ticket")
    print(f"  other plans: {fit[2]} fit the calls already made and go on differently, {fit[1]} fit them, {fit[0]} do not")
    return 0


if __name__ == "__main__":
    sys.exit(main())

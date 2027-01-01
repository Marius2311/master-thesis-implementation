"""
evaluation/length_limit.py
==========================
What the limit of tokens per message costs a model on dev (docs/length-limit.md). Three parts:

    length_limit.py look --pool POOL [--pool POOL2] RUNS.jsonl [...]
                                          the attempts that were cut off in stored runs: where, how, and whether the text repeats itself.
                                          Standard library only, reads and prints
    length_limit.py run -- FLAGS          sdg_pipeline/db_bahn/rollout.py with the same FLAGS; each record also gets the tokens of every single
                                          request (usage.per_request), which rollout.py itself only stores as a sum
    length_limit.py report --pool POOL --runs RUNS.jsonl [--stored RUNS.jsonl] [--rl RUNS.jsonl --rl-stored RUNS.jsonl]
                                          the same attempts under every limit up to the one they were made with

Why one run is enough for all limits: the limit does not change how a message is sampled, it only ends it. An attempt made with a high limit
therefore shows what would have happened with a lower one: it is the same up to the first message that is longer, and it ends there, unsolved.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import Counter
from functools import cache
from pathlib import Path

LIMITS = (3072, 4096, 6144, 8192, 12288, 16384)
# an attempt that the connection or the server ended. "RemoteProtocolError: Server disconnected" ended 4 to 18 of the 935 attempts of the stored dev
# runs, whose own check looks for "Disconnected" and missed it
SERVER = re.compile(r"error:.*(Connect|Timeout|HTTP 5|[Dd]isconnected|ProtocolError|ReadError|WriteError)")


@cache      # the comparison of both models uses the same records, with what `under` stored in them
def rows(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def repeated(text: str, tail: int = 300, n: int = 8) -> float:
    """Share of the last `tail` words that repeat eight words in a row from earlier in the text, word for word. Near 1 = a loop."""
    words = text.split()
    seen: set[tuple] = set()
    again = total = 0
    for i in range(len(words) - n + 1):
        gram = tuple(words[i:i + n])
        if i >= len(words) - n + 1 - tail:
            total += 1
            again += gram in seen
        seen.add(gram)
    return again / total if total else 0.0


def text_of(m: dict) -> str:
    return (m.get("content") or "") + "".join(json.dumps(c.get("function") or c, ensure_ascii=False) for c in m.get("tool_calls") or [])


def solved(r: dict) -> bool:
    return (r.get("score") or {}).get("score") == 1.0


def percent(a: int, b: int) -> str:
    return f"{a}/{b} ({100 * a / b:.0f}%)" if b else "0/0"


# --- look --------------------------------------------------------------------------------------------
def look(pools: list[Path], files: list[Path], examples: int) -> None:
    keys: dict[str, dict] = {}
    for p in pools:
        keys.update(json.loads((p / "answer_keys.json").read_text(encoding="utf-8")))
    runs = {}
    for f in files:
        try:
            lines = f.read_text(encoding="utf-8").splitlines(keepends=True)
            runs[f] = {r["task_id"]: r for r in map(json.loads, (x for x in lines if x.endswith("\n")))}      # the last line of a running run may be half written
        except (OSError, ValueError) as e:
            print(f"{f}: not readable, {e}")
    for f, by_id in runs.items():
        rs = list(by_id.values())
        if any(r["split"] not in ("dev", "new_pilot") for r in rs):
            sys.exit(f"{f} holds tasks that are not from dev")
        cut = [r for r in rs if r.get("truncated")]
        name = "/".join(f.parts[-2:])
        print(f"\n=== {name}: {len(rs)} attempts, {len(cut)} cut off, {sum('error' in str(r['finish_reason']) for r in rs)} ended by an error")
        if not cut:
            continue
        last = {r["task_id"]: [m for m in r["messages"] if m["role"] == "assistant"][-1] for r in cut}
        rep = {t: repeated(text_of(m)) for t, m in last.items()}
        print(f"repeats itself at the end: clearly (over half) {percent(sum(v > .5 for v in rep.values()), len(cut))}, partly (20-50%) "
              f"{percent(sum(.2 < v <= .5 for v in rep.values()), len(cut))}, hardly {percent(sum(v <= .2 for v in rep.values()), len(cut))}")
        print(f"still thinking when cut off: {percent(sum('</think>' not in (m.get('content') or '') for m in last.values()), len(cut))}")
        turn = Counter(min(sum(m["role"] == "assistant" for m in r["messages"]), 8) for r in cut)
        print("cut off in message: " + ", ".join(f"{n}{'+' if n == 8 else ''}: {c}" for n, c in sorted(turn.items())))
        role = lambda r: {"manipulated": "with deviation", "twin": "its twin without"}.get(keys.get(r["task_id"], {}).get("twin_role"), "single ticket")  # noqa: E731
        both, some = Counter(map(role, rs)), Counter(map(role, cut))
        print("by kind: " + ", ".join(f"{k} {percent(some[k], both[k])}" for k in sorted(both)))
        total, most = Counter(r["template"] for r in rs), Counter(r["template"] for r in cut)
        print("templates: " + ", ".join(f"{t} {c}/{total[t]}" for t, c in most.most_common(8)) + (f", {len(most) - 8} more" if len(most) > 8 else ""))
        full = statistics.median(len(text_of(m)) for m in last.values())      # characters of a message that has the full 3,072 tokens
        long = [max((len(text_of(m)) for m in r["messages"] if m["role"] == "assistant"), default=0) / full for r in rs if not r.get("truncated")]
        print("longest message of the attempts NOT cut off, as a share of the limit (estimated from characters): "
              + ", ".join(f"{a:.0%}-{b:.0%}: {sum(a <= x < b for x in long)}" for a, b in ((.4, .6), (.6, .8), (.8, 1.0))) + f", above: {sum(x >= 1 for x in long)}")
        others = [o for g, o in runs.items() if g != f and "full_s" in str(g) and "full_s" in str(f)]
        if others:
            n = [(solved(o[t]), bool(o[t].get("truncated"))) for t in last for o in others if t in o]
            print(f"the same tickets with the other SFT seeds: solved {percent(sum(a for a, _ in n), len(n))}, cut off again {percent(sum(b for _, b in n), len(n))}")
        order = sorted(last, key=lambda t: rep[t])
        for t in [order[i * (len(order) - 1) // max(1, examples - 1)] for i in range(min(examples, len(order)))]:
            print(f"  {t}, repeats {rep[t]:.0%}, ends: ..." + " ".join(text_of(last[t]).split())[-330:])


# --- run ---------------------------------------------------------------------------------------------
def patient(call, tries: int = 6, pause: float = 1.0):
    """The same request again, on a new connection, when the connection broke before there was an answer. vLLM closes a connection after 5 s without a
    request, and httpx still uses one of that age, so a request can meet a closed connection. The model has not answered then, so nothing is chosen
    by repeating. Not repeated: an answer with an error code, and a time-out, which depends on the length of the message."""
    import time

    import httpx

    def again(messages, tools):
        for n in range(tries):
            try:
                out = call(messages, tools)
                again.candidates = call.candidates
                return out
            except (httpx.RemoteProtocolError, httpx.ConnectError, httpx.ReadError, httpx.WriteError):
                if n == tries - 1:
                    raise
                again.repeated += 1
                time.sleep(pause * n)

    again.candidates, again.usage, again.tokens, again.repeated = call.candidates, call.usage, call.tokens, 0
    return again


def run(flags: list[str]) -> None:
    from sdg_pipeline.db_bahn import rollout
    original, make = rollout.run_rollout, rollout.make_teacher_call

    def with_requests(task, key, teacher_call, *a, **kw):
        res = original(task, key, teacher_call, *a, **kw)
        if "usage" in res:
            res["usage"].update(per_request=[list(u) for u in teacher_call.usage], repeated=teacher_call.repeated)
        return res

    rollout.run_rollout = with_requests
    rollout.make_teacher_call = lambda *a, **kw: patient(make(*a, **kw))
    sys.argv = ["rollout.py", *flags]
    rollout.main()


# --- report ------------------------------------------------------------------------------------------
def under(rec: dict, limit: int, task: dict, key: dict) -> dict:
    """The attempt as it would have ended with this limit. Scoring takes about a second, so every result is kept."""
    known = rec.setdefault("_under", {})
    if limit not in known:
        known[limit] = _under(rec, limit, task, key)
    return known[limit]


def _under(rec: dict, limit: int, task: dict, key: dict) -> dict:
    from evaluation.trajectory_reward import score_trajectory
    from sdg_pipeline.db_bahn.rollout import read_turn
    used = [c for _, c in (rec.get("usage") or {}).get("per_request") or []]
    first = next((i for i, c in enumerate(used) if c > limit), None)
    if first is None:
        return {"score": rec["score"], "cut": bool(rec["truncated"]), "tokens": sum(used)}
    where = [i for i, m in enumerate(rec["messages"]) if m["role"] == "assistant"]
    if len(where) != len(used):
        sys.exit(f"{rec['task_id']}: {len(used)} requests but {len(where)} messages")
    # only format and checks depend on where exactly the text ends; the cut is placed by the share of characters
    text = text_of(rec["messages"][where[first]])
    turn = read_turn(text[: int(len(text) * limit / used[first])], [], [])[0]
    score = score_trajectory(task, [*rec["messages"][: where[first]], turn], key, cut_off=True)
    return {"score": score, "cut": True, "tokens": sum(used[:first]) + limit}


def report(pool: Path, runs: Path, stored: Path | None) -> list[str]:
    from ops.lib.rl_stats import interval, paired
    load = lambda name: json.loads((pool / name).read_text(encoding="utf-8"))      # noqa: E731
    keys, tasks, wanted = load("answer_keys.json"), {t["id"]: t for t in load("tasks.json")}, len(load("split_tasks.json")["dev"])
    recs = rows(runs)
    if any(r["split"] != "dev" for r in recs):
        sys.exit(f"{runs} holds tasks that are not from dev")
    lost = [r for r in recs if SERVER.search(str(r["finish_reason"]))]
    recs = [r for r in recs if not SERVER.search(str(r["finish_reason"]))]
    top = recs[0]["gen_params"]["max_tokens"]
    ids, units = [r["task_id"] for r in recs], paired([r["task_id"] for r in recs], keys)
    mean = lambda xs: sum(xs) / max(1, len(xs))      # noqa: E731
    out = [f"{len(recs)} of {wanted} dev tickets, one attempt each, made with {top:,} tokens per message; {len(lost)} lost through the server"]
    broken = [(r.get("usage") or {}).get("repeated", 0) for r in recs]
    out.append(f"requests repeated on a new connection: {sum(broken)} of {sum(len(r['usage']['per_request']) for r in recs if r.get('usage'))}, in {sum(b > 0 for b in broken)} attempts")
    if len(recs) < wanted:
        out.append("WARNING: not complete. The attempts that are missing are the slow and long ones, so the table is too favourable")
    out += ["", "the same attempts under each limit:", "   limit  solved  format  checks  reward  cut off  tokens/ticket  (median, solved only)   solved against 3,072"]
    limits = [x for x in LIMITS if x < top] + [top]
    at = {x: {r["task_id"]: under(r, x, tasks[r["task_id"]], keys[r["task_id"]]) for r in recs} for x in limits}
    sc = {x: {t: v["score"] for t, v in at[x].items()} for x in limits}
    for x in limits:
        v, s = at[x].values(), sc[x].values()
        gain = interval(units, sc[limits[0]], sc[x], "score") if x != limits[0] else None
        out.append(f"  {x:6,}  {mean([z['score'] for z in s]):6.1%}  {mean([z['format_valid'] for z in s]):6.1%}  {mean([z['check_score'] for z in s]):6.3f}  "
                   f"{mean([z['combined_reward'] for z in s]):6.3f}  {sum(z['cut'] for z in v):3d} {mean([z['cut'] for z in v]):5.1%}  {mean([z['tokens'] for z in v]):8.0f}  "
                   f"({statistics.median(z['tokens'] for z in v):.0f}, {mean([z['tokens'] for z in v if z['score']['score'] == 1.0]):.0f})"
                   + (f"   {100 * gain[0]:+.1f} [{100 * gain[1]:+.1f}, {100 * gain[2]:+.1f}] points" if gain else ""))
    longest = {r["task_id"]: max((c for _, c in (r.get("usage") or {}).get("per_request") or [(0, 0)])) for r in recs}
    over = [r for r in recs if longest[r["task_id"]] > limits[0]]
    end = Counter("solved" if solved(r) else "still cut off" if r["truncated"] else "finished, but wrong" for r in over)
    out += ["", f"attempts with a message over {limits[0]:,} tokens: {len(over)}; " + ", ".join(f"{k} {n}" for k, n in end.most_common())]
    won = sorted(longest[r["task_id"]] for r in over if solved(r))
    if won:
        out.append(f"longest message of the {len(won)} solved ones: median {statistics.median(won):,.0f}, 90% below {won[int(0.9 * (len(won) - 1))]:,}, largest {won[-1]:,}")
    cut = [r for r in recs if r["truncated"]]
    loops = sum(repeated(text_of([m for m in r["messages"] if m["role"] == "assistant"][-1])) > .5 for r in cut)
    out.append(f"cut off even at {top:,}: {len(cut)}; {loops} of them repeat themselves word for word, {sum(r['usage']['per_request'][-1][1] < top for r in cut)} had filled the context of 32,768")
    for name, some in (("with a deviation", [t for t in ids if keys[t].get("deviations")]), ("their twins without it", [t for t in ids if keys[t].get("twin_role") == "twin"])):
        if some:
            a, b = (mean([sc[x][t]["score"] for t in some]) for x in (limits[0], top))
            out.append(f"{name} ({len(some)}): solved {a:.1%} at {limits[0]:,}, {b:.1%} at {top:,}")
    if stored:
        kept = [r for r in rows(stored) if r["task_id"] in sc[top] and not SERVER.search(str(r["finish_reason"]))]
        old = {r["task_id"]: r["score"] for r in kept}
        cuts, gone = mean([bool(r.get("truncated")) for r in kept]), sum(bool(SERVER.search(str(r["finish_reason"]))) for r in rows(stored))
        d = interval(paired(list(old), keys), old, {t: sc[limits[0]][t] for t in old}, "score")
        out += ["", f"control, this run at {limits[0]:,} against the stored run made with {limits[0]:,} (only chance should differ):",
                f"  without the {gone} attempts that the stored run lost through the connection and counted as unsolved, so on {len(old)} tickets",
                f"  solved {mean([sc[limits[0]][t]['score'] for t in old]):.1%} against {mean([z['score'] for z in old.values()]):.1%}, {100 * d[0]:+.1f} [{100 * d[1]:+.1f}, {100 * d[2]:+.1f}] points; "
                f"cut off {mean([at[limits[0]][t]['cut'] for t in old]):.1%} against {cuts:.1%}; "
                f"format-valid {mean([sc[limits[0]][t]['format_valid'] for t in old]):.1%} against {mean([z['format_valid'] for z in old.values()]):.1%}"]
    return out


def both(pool: Path, sft: Path, rl: Path, names: tuple[str, str] = ("SFT", "SFT + RL")) -> list[str]:
    """The model after RL against the one before under every limit. Two separate runs, so each difference holds chance; how much it CHANGES with the limit does not
    depend on a second run, because every limit is read off the same attempts."""
    from ops.lib.rl_stats import interval, paired
    load = lambda name: json.loads((pool / name).read_text(encoding="utf-8"))      # noqa: E731
    keys, tasks = load("answer_keys.json"), {t["id"]: t for t in load("tasks.json")}
    a, b = ({r["task_id"]: r for r in rows(f) if not SERVER.search(str(r["finish_reason"]))} for f in (sft, rl))
    ids = sorted(a.keys() & b.keys())
    units, top = paired(ids, keys), a[ids[0]]["gen_params"]["max_tokens"]
    mean = lambda xs: sum(xs) / len(xs)      # noqa: E731
    show = lambda g: f"{100 * g[0]:+.1f} [{100 * g[1]:+.1f}, {100 * g[2]:+.1f}]"      # noqa: E731
    out = [f"{names[1]} against {names[0]} on the same {len(ids)} dev tickets:", f"   limit  solved {names[0]} -> {names[1]}       difference in points   cut off          tokens/ticket    change of the difference against 3,072"]
    first, more = None, []
    for x in [x for x in LIMITS if x < top] + [top]:
        u, v = ({t: under(d[t], x, tasks[t], keys[t]) for t in ids} for d in (a, b))
        gap = {t: {"g": v[t]["score"]["score"] - u[t]["score"]["score"]} for t in ids}
        first = first or gap
        s, r = (mean([w[t]["score"]["score"] for t in ids]) for w in (u, v))
        out.append(f"  {x:6,}  {s:6.1%} -> {r:6.1%}  {show(interval(units, {t: {} for t in ids}, gap, 'g')):>32}   {mean([u[t]['cut'] for t in ids]):5.1%} -> {mean([v[t]['cut'] for t in ids]):5.1%}"
                   f"  {mean([u[t]['tokens'] for t in ids]):6.0f} -> {mean([v[t]['tokens'] for t in ids]):6.0f}" + ("" if gap is first else f"   {show(interval(units, first, gap, 'g'))}"))
        row = lambda w: {t: {**w[t]["score"], "tokens": w[t]["tokens"]} for t in ids}      # noqa: E731
        d = {k: interval(units, row(u), row(v), k) for k in ("format_valid", "check_score", "tokens")}
        more.append(f"  {x:6,}  {show(d['format_valid']):>22}   " + "   ".join("{:+.{p}f} [{:+.{p}f}, {:+.{p}f}]".format(*d[k], p=p) for k, p in (("check_score", 3), ("tokens", 0))))
    return [*out, "   limit  format-valid, points      check score               tokens/ticket", *more]


def main() -> None:
    if sys.argv[1:2] == ["run"]:
        return run([x for x in sys.argv[2:] if x != "--"])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="part", required=True)
    p = sub.add_parser("look")
    p.add_argument("--pool", type=Path, action="append", required=True)
    p.add_argument("--examples", type=int, default=3)
    p.add_argument("files", type=Path, nargs="+")
    p = sub.add_parser("report")
    p.add_argument("--pool", type=Path, required=True)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--stored", type=Path)
    p.add_argument("--rl", type=Path, help="the same for the model after RL; adds the comparison of both")
    p.add_argument("--rl-stored", type=Path)
    p.add_argument("--names", nargs=2, default=["SFT", "SFT + RL"], help="what the two models are called in the report")
    a = ap.parse_args()
    if a.part == "look":
        look(a.pool, a.files, a.examples)
    else:
        out = report(a.pool, a.runs, a.stored)
        if a.rl:
            out = ["", f"######## {a.names[0]}", *out, "", f"######## {a.names[1]}", *report(a.pool, a.rl, a.rl_stored), "", "######## BOTH", *both(a.pool, a.runs, a.rl, tuple(a.names))]
        print("\n".join(out))


if __name__ == "__main__":
    main()

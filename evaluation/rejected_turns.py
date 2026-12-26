"""
evaluation/rejected_turns.py
============================
Why turns of the teacher were thrown away in the data generation, and whether more tries per turn would help (CPU, reads the
stored attempts only; also during a running generation). Written for the templates whose pairs get lost to the format.

    python evaluation/rejected_turns.py --traces traces_sft.jsonl [--templates a,b] [--examples 6]

Per template, for the checked runs ("gated" and "clean"):
  - passed at try 1, 2, 3, 4: the share of turns accepted at this try, among those that needed it. If it stays level, further
    tries of the same turn help; if it falls towards zero, the remaining turns are ones the teacher cannot write
  - the reasons, separately for the turn with the plan and for later turns
With --templates also the rejected lines themselves: the plan step, or the check with the step it should have named.
Needs no answer key: checks that are only wrong in content appear under their reason, without a line.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agent_format.parser import parse_trace  # noqa: E402
from agent_format.spec import CHECK_RE, strip_think  # noqa: E402


def tries_per_turn(attempt: dict) -> list[tuple[int, int, bool]]:
    """(turn, samples thrown away, was one accepted?) for every turn this attempt sampled under the gate."""
    if attempt["kind"] == "free":
        return []
    starts = [i for i, m in enumerate(attempt["messages"], 1) if m.get("role") == "assistant"]     # 0 = the system prompt
    thrown = Counter(x["turn"] for x in attempt["rejected"])
    new = [t for t, i in enumerate(starts) if i >= attempt["resumed_at"]]
    out = [(t, thrown[t], True) for t in new]
    if thrown[len(starts)]:
        out.append((len(starts), thrown[len(starts)], False))
    return out


def lines(attempt: dict, rejected: dict) -> list[tuple[str, str]]:
    """(reason, the text at fault) of one rejected turn, as the parser saw it."""
    history, turn = [], 0
    for m in attempt["messages"]:
        if m.get("role") == "assistant":
            if turn == rejected["turn"]:
                break
            turn += 1
        history.append(m)
    trace = parse_trace([*history, {"role": "assistant", "content": rejected["content"], "tool_calls": rejected["tool_calls"]}])
    plan = {s.number: s.action for s in (parse_trace(history).plan if turn else [])}
    before = [f"{a.step}{f'.{a.item}' if a.item else ''}: {a.tool}" for a in trace.actions if a.turn == turn - 1]
    wrote = [f"{s}{f'.{i}' if i else ''}" for s, i, _ in CHECK_RE.findall(strip_think(rejected["content"]))]
    out = []
    for e in trace.format_errors:
        if e.turn != turn:
            continue
        text = e.detail
        if e.code in ("missing_check", "check_wrong_step", "revise_out_of_range"):
            asked = sorted({a.step for a in trace.actions if a.turn == turn - 1 and a.step})
            text += f" | calls before [{', '.join(before)}] | checks written [{', '.join(wrote)}] | " \
                    f"plan of {len(plan)} steps: " + " / ".join(f"{k}. {plan[k]}" for k in asked if k in plan)
        out.append((e.code, " ".join(text.split())))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True)
    ap.add_argument("--templates", default="", help="only these templates, separated by commas, with the rejected lines")
    ap.add_argument("--examples", type=int, default=6, help="lines per reason and template")
    ap.add_argument("--short", action="store_true", help="only the tries, no reasons")
    ap.add_argument("--width", type=int, default=330)
    args = ap.parse_args()
    only = set(filter(None, args.templates.split(",")))
    needed: dict[str, Counter] = defaultdict(Counter)       # template -> {(plan turn?, try): turns that got this far}
    passed: dict[str, Counter] = defaultdict(Counter)
    why: dict[str, dict[bool, Counter]] = defaultdict(lambda: {True: Counter(), False: Counter()})
    shown: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)       # one line per ticket, so that no ticket fills the list
    with open(args.traces, encoding="utf-8") as f:
        for line in f:
            if not line.endswith("\n"):        # a running generation may be in the middle of a line
                continue
            r = json.loads(line)
            t = r["template"]
            if only and t not in only:
                continue
            for a in r.get("attempts") or []:
                for turn, thrown, ok in tries_per_turn(a):
                    for name in (t, "ALL"):
                        for n in range(1, thrown + ok + 1):
                            needed[name][turn == 0, min(n, 5)] += n <= 5      # 5 stands for the fifth and all later tries
                        if ok:
                            passed[name][turn == 0, min(thrown + 1, 5)] += 1
                for x in a["rejected"]:
                    why[t][x["turn"] == 0].update(x["reasons"])
                    if only:
                        for code, text in lines(a, x):
                            shown[t, code].setdefault(r["task_id"], text)

    def rates(name: str, plan: bool) -> str:
        return " ".join(f"{passed[name][plan, n] / needed[name][plan, n]:4.0%} of {needed[name][plan, n]:<6}" for n in range(1, 6)
                        if needed[name][plan, n])
    print("accepted at try 1, 2, 3, 4, and at any later try if there were more, among the turns that needed this try")
    # the hardest first: turns that no try could save
    lost = {t: sum(needed[t][p, 4] - passed[t][p, 4] for p in (True, False)) for t in needed}
    for t in sorted(needed, key=lambda t: (t != "ALL", -lost[t], t)):
        for plan, label in ((True, "plan "), (False, "later")):
            print(f"  {t if plan else '':38} {label} {rates(t, plan)}")
    if args.short:
        return
    print("\nreasons per thrown away turn, the most frequent first")
    for t in sorted(why, key=lambda t: (-lost.get(t, 0), t)):
        for plan, label in ((True, "plan "), (False, "later")):
            if why[t][plan]:
                print(f"  {t if plan else '':38} {label} " + ", ".join(f"{k} {n}" for k, n in why[t][plan].most_common(6)))
    for (t, code), found in sorted(shown.items(), key=lambda kv: (kv[0][0], -len(kv[1]))):
        print(f"\n{t}, {code}: {len(found)} tickets")
        for text in list(found.values())[:args.examples]:
            print(f"    {text[:args.width]}")


if __name__ == "__main__":
    main()

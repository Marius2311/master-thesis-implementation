"""
ops/show_failures.py
====================
Prints the results of a harness selection as plain text, for copying out of a terminal when no file can be sent.
Only reads WORK, so it can run next to a selection that is still going. CPU only.

    python ops/show_failures.py --work /data/msc/harness_selection overview    # all settings, failures of one setting
    python ops/show_failures.py --work /data/msc/harness_selection part 1      # failed runs, first portion
    python ops/show_failures.py --work /data/msc/harness_selection endings     # how runs end, what answers lack (needs numpy)

The failed runs shown are picked by a fixed rule, not by hand: in turn from every first cause of failure (docs/metrics.md),
within a cause one per template before a template repeats, the rest in the order of a hash. A ticket appears once.
Lines are plain ASCII and cut, and marked with [..] where something is missing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from agent_format.parser import parse_trace  # noqa: E402
from agent_format.spec import CONTINUE_MESSAGE, answer_text  # noqa: E402
from evaluation.metrics.episode import CAUSES, analyse  # noqa: E402
from evaluation.trajectory_reward import _flat, _visible  # noqa: E402
from sdg_pipeline.db_bahn.choices import resolve  # noqa: E402

WIDTH, PART_LINES, RUN_LINES = 230, 300, 75
MEASURES = (("task_success", "solved"), ("format_valid", "format"), ("plan_quality", "plan ok"), ("adherence", "adhere"),
            ("detection_injected", "detect"), ("runs_with_false_alarm", "alarms"), ("revision_success", "rev.succ"))
LETTERS = str.maketrans({"–": "-", "—": "-", "→": "->", "…": "...", "ß": "ss", "ä": "ae", "ö": "oe", "ü": "ue", "Ä": "Ae", "Ö": "Oe",
                         "Ü": "Ue", "’": "'", "‘": "'", "“": '"', "”": '"', "≥": ">=", "≤": "<=", "×": "x", "✓": "ok"})


def plain(text: object, width: int = WIDTH) -> str:
    """One line of ASCII, cut to `width`."""
    s = unicodedata.normalize("NFKD", " ".join(str(text).split()).translate(LETTERS)).encode("ascii", "ignore").decode()
    return s if len(s) <= width else s[:width - 5] + " [..]"


def middle_out(text: str, head: int, tail: int) -> str:
    s = plain(text, 10 ** 9)
    return s if len(s) <= head + tail + 6 else f"{s[:head]} [..] {s[-tail:]}"


def load(work: Path, name: str) -> list[tuple[dict, dict, dict]]:
    """(record, analysed row, answer key) of every run of a setting."""
    keys = json.loads((work / "data" / "answer_keys.json").read_text(encoding="utf-8"))
    tasks = json.loads((work / "data" / "tasks.json").read_text(encoding="utf-8"))
    say = {t["id"]: (t.get("evaluation_criteria") or {}).get("communicate_info") or [] for t in tasks}
    twins = {k["pair_id"]: k for k in keys.values() if k.get("twin_role") == "twin"}
    full = {t["id"]: t for t in tasks}
    out = []
    with open(work / "runs" / f"{name}.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("split") != "dev":
                raise SystemExit("only dev runs may be looked at")
            key = keys[r["task_id"]]
            twin = twins.get(key.get("pair_id")) if key.get("twin_role") == "manipulated" else None
            out.append((r, analyse(r, key, twin), {**key, "say": say[r["task_id"]], "task": full[r["task_id"]]}))
    return out


def settings(work: Path) -> list[str]:
    lines = [f"{'setting':<28}{'runs':>6}" + "".join(f"{short:>9}" for _, short in MEASURES)]
    for p in sorted((work / "rows").glob("*.json")):
        rows = json.loads(p.read_text(encoding="utf-8"))
        cells = []
        for m, _ in MEASURES:
            n = sum(r["m"][m][1] for r in rows)
            cells.append(f"{100 * sum(r['m'][m][0] for r in rows) / n:9.1f}" if n else f"{'-':>9}")
        lines.append(f"{p.stem:<28}{len(rows):>6}" + "".join(cells))
    return lines


def solved_by(title: str, runs: list, group) -> list[str]:
    cells: dict[str, list[bool]] = defaultdict(list)
    for x in runs:
        for g in group(x):
            cells[g].append(x[1]["solved"])
    return [f"-- {title}: solved / runs"] + [f"   {plain(g, 60):<62}{sum(v):>4} /{len(v):>4} {100 * sum(v) / len(v):6.1f}%"
                                              for g, v in sorted(cells.items())]


def counts(title: str, c: Counter) -> list[str]:
    return [f"-- {title}"] + [f"   {plain(k, 60):<62}{n:>5}" for k, n in c.most_common()]


def overview(work: Path, name: str) -> list[str]:
    runs = load(work, name)
    failed = [x for x in runs if not x[1]["solved"]]
    first, every = Counter(x[1]["causes"][0][1] for x in failed), Counter(c for x in failed for c in {c for _, c in x[1]["causes"]})
    per_task = Counter(sum(x[1]["solved"] for x in runs if x[1]["task_id"] == t) for t in {x[1]["task_id"] for x in runs})
    errors = [{e.code for e in parse_trace(x[0]["messages"]).format_errors} for x in runs]
    out = settings(work) + ["", f"== {name}: {len(failed)} of {len(runs)} runs failed",
                            "   tickets by number of solved runs: " + ", ".join(f"{k}: {n}" for k, n in sorted(per_task.items()))]
    out += ["-- cause of failure: first one / occurs at all"]
    out += [f"   {c:<62}{first[c]:>5}{every[c]:>6}" for c in CAUSES if every[c]]
    out += counts("failed parts of the verifier (failed runs)",
                  Counter(k for x in failed for k, v in x[1]["components"].items() if v is False))
    out += counts("how failed runs ended", Counter(str(x[0]["finish_reason"])[:50] for x in failed))
    out += solved_by("goal only or detailed", runs, lambda x: ["goal only" if x[2]["goal_only"] else "detailed"])
    out += solved_by("deviation kind", runs, lambda x: x[1]["kinds"] or ["none"])
    out += counts("injected deviations", Counter(f"{d['kind']}: {d['status']}" for x in runs for d in x[1]["deviations"]
                                                 if d["source"] == "injected"))
    out += solved_by("ticket type", runs, lambda x: [x[1]["family"]])
    out += solved_by("template", runs, lambda x: [x[1]["template"]])
    out += counts("format errors (runs that contain them)", Counter(c for e in errors for c in e))
    return out


ENDINGS = ("answer", "facts only inside tags", "revision, next call not made", "plan only", "checks only", "cut off", "nothing")


def ending(x: tuple[dict, dict, dict]) -> tuple[str, list[str], bool]:
    """(how the run ended, required facts its answer lacks, solved if text inside the tags counted as well). The last one
    only separates "did not do the work" from "did it and wrote the answer in the wrong place"; it changes no score."""
    record, row, key = x
    msgs = record["messages"]
    task = resolve(msgs, {k: v for k, v in key.items() if k not in ("say", "task")}, key["task"])[1]
    need = (task.get("evaluation_criteria") or {}).get("communicate_info") or []
    turns = [_visible(m.get("content")) for m in msgs if m.get("role") == "assistant"]
    outside, everything = _flat("\n".join(map(answer_text, turns))), _flat("\n".join(turns))
    lacks = [c for c in need if _flat(c) not in outside]
    others = all(v is not False for k, v in row["components"].items() if k != "communicate")
    inside = bool(lacks) and others and all(_flat(c) in everything for c in need)
    last = turns[-1] if turns else ""
    if row["components"].get("completed") is False:
        how = "cut off"
    elif answer_text(last).strip():
        how = "answer"
    elif need and all(_flat(c) in _flat(last) for c in need):
        how = "facts only inside tags"
    elif "<revise" in last:
        how = "revision, next call not made"
    elif "<plan" in last:
        how = "plan only"
    else:
        how = "checks only" if "<check" in last else "nothing"
    return how, lacks, inside


def invented(messages: list[dict]) -> bool:
    """A message checks results although no tool answered since the last message: the results are made up."""
    return any(m["role"] == "assistant" and "<check" in _visible(m.get("content")) and messages[i - 1]["role"] != "tool"
               for i, m in enumerate(messages))


def looping(messages: list[dict]) -> bool:
    return any(m["role"] == "assistant" and _visible(m.get("content")).count("<check") > 30 for m in messages)


def endings(work: Path, base: str) -> list[str]:
    """Settings side by side: planning and solving, how failed runs end, which facts answers lack; then answers to read."""
    from evaluation.harness_selection import first_samples
    from evaluation.metrics.stats import difference
    prefix = base.rsplit("_", 1)[0]
    names = [n for n in (base, *(f"{prefix}_{c}" for c in ("react", "examples", "final_check", "plan_status", "format_fix", "reminder")))
             if (work / "rows" / f"{n}.json").exists()]
    out = [f"-- solved minus {base}, same tickets and same number of runs: points, 95% interval"]
    rows = {n: json.loads((work / "rows" / f"{n}.json").read_text(encoding="utf-8")) for n in names}
    goal = {k: v["goal_only"] for k, v in json.loads((work / "data" / "answer_keys.json").read_text(encoding="utf-8")).items()}
    for n in names[1:]:
        k = 1 + min(max(r["sample"] for r in rows[x]) for x in (base, n))
        for label, keep in (("all", None), ("detailed", False), ("goal only", True)):
            a, b = ([(r["cluster"], {"s": tuple(r["m"]["task_success"])}) for r in first_samples(rows[x], k)
                     if keep is None or goal[r["task_id"]] == keep] for x in (base, n))
            if a and b:
                d = difference(a, b)["s"]
                ci = f"[{100 * d['ci95'][0]:+.1f}, {100 * d['ci95'][1]:+.1f}]" if d["ci95"] else "[no interval]"
                out.append(f"   {n:<24}{label:<11}{100 * d['diff']:+6.1f}  {ci}  {k} runs per ticket")
    show_runs = []
    for n in names:
        runs = load(work, n)
        ends = [ending(x) for x in runs]
        failed = [(x, e) for x, e in zip(runs, ends) if not x[1]["solved"]]
        out += ["", f"== {n}: {len(runs)} runs, {len(failed)} failed"]
        when = {"no_plan": "never a plan", "plan_after_action": "plan only after the first call"}
        for label in ("plan in the first message", *when.values()):
            some = [x for x in runs if when.get(x[1]["plan"][1], "plan in the first message") == label]
            if some:
                out.append(f"   {label:<34}{len(some):>5} runs, solved {100 * sum(x[1]['solved'] for x in some) / len(some):5.1f}%")
        asked = [x for x in runs if any(m["role"] == "user" and m.get("content") == CONTINUE_MESSAGE for m in x[0]["messages"])]
        out.append(f"   {'asked to continue':<34}{len(asked):>5} runs, solved {sum(x[1]['solved'] for x in asked)}")
        for label, test in (("checks although no result came", invented), ("one message repeats checks (over 30)", looping)):
            some = [x for x in runs if test(x[0]["messages"])]
            out.append(f"   {label:<38}{len(some):>5} runs, solved {sum(x[1]['solved'] for x in some)}")
        count = Counter(e[0] for _, e in failed)
        out += [f"   failed, ended with: {how:<30}{count[how]:>5}" for how in ENDINGS if count[how]]
        out.append(f"   {'failed, solved if tags counted':<50}{sum(e[2] for _, e in failed):>5}")
        only = [(x, e) for x, e in failed if [k for k, v in x[1]["components"].items() if v is False] == ["communicate"]]
        real = [(x, e) for x, e in only if e[0] == "answer"]
        out.append(f"   {'failed only by missing facts':<50}{len(only):>5}")
        out.append(f"   {'  of these with a real answer':<50}{len(real):>5}")
        words = Counter(c if not any(ch.isdigit() for ch in c) and c[:1].islower() else "(an id, name, time or number)"
                        for _, e in real for c in set(e[1]))
        out.append("   facts these answers lack: " + "; ".join(f"{plain(w, 40)} {c}" for w, c in words.most_common(14)))
        if n == base:
            show_runs = real
    out += ["", f"-- answers of {base} that fail only by missing facts, picked by hash"]
    for x, e in sorted(show_runs, key=lambda y: hashlib.sha256(f"end|{y[0][1]['task_id']}|{y[0][1]['sample']}".encode()).hexdigest())[:16]:
        answer = answer_text(_visible(x[0]["messages"][-1].get("content")))
        ticket = next(m["content"] for m in x[0]["messages"] if m["role"] == "user")
        out += [f"## {x[1]['task_id']} run {x[1]['sample']}", "TICKET " + plain(ticket, 420), "LACKS " + plain("; ".join(e[1])),
                "ANSWER " + middle_out(answer, 500, 150)]
    return out


def pick(runs: list) -> list:
    """Failed runs in the fixed order described above."""
    def order(x):
        return hashlib.sha256(f"show|{x[1]['task_id']}|{x[1]['sample']}".encode()).hexdigest()
    queues, used = {}, set()
    for cause in CAUSES:
        seen: Counter = Counter()
        ranked = []
        for x in sorted((x for x in runs if x[1]["causes"] and x[1]["causes"][0][1] == cause), key=order):
            ranked.append((seen[x[1]["template"]], len(ranked), x))
            seen[x[1]["template"]] += 1
        queues[cause] = [x for _, _, x in sorted(ranked, key=lambda y: y[:2])]
    out = []
    while any(queues.values()):
        for q in queues.values():
            while q:
                x = q.pop(0)
                if x[1]["task_id"] not in used:
                    used.add(x[1]["task_id"])
                    out.append(x)
                    break
    return out


def call(name: str, args: object) -> str:
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return f"{name}({args})"
    return f"{name}({', '.join(f'{k}={v}' for k, v in args.items())})" if isinstance(args, dict) else f"{name}({args})"


def show(x: tuple[dict, dict, dict]) -> list[str]:
    record, row, key = x
    wrong = [k for k, v in row["components"].items() if v is False]
    head = [f"##### {row['task_id']} run {row['sample']}",
            f"CAUSES {', '.join(f'{c}@{t if t < 10 ** 6 else chr(45)}' for t, c in row['causes'])} | VERIFIER {', '.join(wrong) or '-'} | "
            f"ENDED {record['finish_reason']} | GOAL ONLY {key['goal_only']}"]
    for d in key.get("deviations") or []:
        head.append(f"DEVIATION {d['kind']} at {call(d['trigger']['tool'], d['trigger'].get('match') or {})}: {json.dumps(d.get('evidence'), ensure_ascii=False)}")
    head += [f"FOUND {d['source']} {d['kind']}: {d['status']}, answer {d['answer']}, quality {d['quality']}" for d in row["deviations"]]
    if row["plan"][0] != "yes":
        head.append(f"PLAN VERDICT {row['plan']}")
    if errors := parse_trace(record["messages"]).format_errors:
        head.append("FORMAT " + "; ".join(f"{e.code}@{e.turn} {e.detail}" for e in errors[:4]))
    head.append("EXPECTED " + "; ".join(call(c["name"], c["arguments"]) for c in key["oracle_calls"]))
    if key["say"]:
        head.append("ANSWER MUST CONTAIN " + "; ".join(map(str, key["say"])))
    if key.get("status"):
        head.append(f"EXPECTED STATUS {key['status']}")
    body, last = [], next((i for i in range(len(record["messages"]) - 1, -1, -1) if record["messages"][i]["role"] == "assistant"), 0)
    for i, m in enumerate(record["messages"]):
        text = m.get("content") or ""
        if m["role"] == "user":
            body.append("TICKET " + middle_out(text, 700, 200) if not body else "USER " + plain(text))
        elif m["role"] == "tool":
            body.append("  RESULT " + plain(text, WIDTH - 9))
        elif m["role"] == "assistant":
            think, sep, visible = text.rpartition("</think>")
            if sep:
                body.append("  THINK " + middle_out(think.replace("<think>", ""), 250, 250))
            lines = [line for line in visible.splitlines() if line.strip()]
            if len(lines) > 40:
                lines = [*lines[:25], f"[.. {len(lines) - 30} lines ..]", *lines[-5:]]
            body += ["  | " + (middle_out(line, 500, 200) if i == last else plain(line, WIDTH - 4)) for line in lines]
            for c in m.get("tool_calls") or []:
                f = c.get("function", c)
                body.append("  CALL " + plain(call(f["name"], f["arguments"]), WIDTH - 7))
    head = [plain(line, 2 * WIDTH) for line in head]
    room = RUN_LINES - len(head)
    if len(body) > room:                       # the start and the end say most about a failure
        body = body[:room * 2 // 3] + [f"  [.. {len(body) - room + 1} lines ..]"] + body[-(room - room * 2 // 3 - 1):]
    return head + body


def portion(runs: list, n: int) -> list[str]:
    """Portion n (from 1) of the failed runs; a run is never split."""
    at, lines = 1, []
    for x in pick(runs):
        block = show(x)
        if lines and len(lines) + len(block) > PART_LINES:
            if at == n:
                return lines
            at, lines = at + 1, []
        lines += block
    return lines if at == n else ["no more failed runs"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--run", default="4B_t0.6_plain", help="name of the setting, as in WORK/rows")
    ap.add_argument("what", choices=("overview", "part", "endings"))
    ap.add_argument("n", type=int, nargs="?", default=1)
    a = ap.parse_args()
    lines = (overview(a.work, a.run) if a.what == "overview" else endings(a.work, a.run) if a.what == "endings" else
             portion(load(a.work, a.run), a.n))
    print("\n".join([f"===== START {a.what} {a.n}", *lines, f"===== END {a.what} {a.n}, {len(lines)} lines"]))


if __name__ == "__main__":
    main()

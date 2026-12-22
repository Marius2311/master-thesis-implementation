"""
evaluation/metrics/labels.py
============================
Validation of the rules and of the LM judge against 100 manual labels (WP4; Methodology §3.6; docs/metrics.md §5).

  Set A   50 cases the rules decided   manual label against rules and judge   are the rules right?
  Set B   50 undecided cases           manual label against the judge         is the judge right where it is needed?

    P=evaluation/metrics
    python $P/report.py ... --items-out items.jsonl --decided-out decided.jsonl
    python $P/labels.py decided   --items decided.jsonl --out set_a.jsonl
    python $P/judge.py  --items items.jsonl set_a.jsonl ... --out decisions.jsonl
    python $P/labels.py page      --decided set_a.jsonl --open items.jsonl --judge decisions.jsonl --out label_page.html --key label_key.jsonl
    python $P/labels.py agreement --labels labels.jsonl --key label_key.jsonl --judge decisions.jsonl --out agreement.json

The page works offline in any browser, keeps the answers in it and exports them as labels.jsonl. It shows exactly what
the judge sees. Both sets are mixed, and nothing on the page tells the set, the model, the rule or the judge.

Both samples are balanced: the same number for every measure, model and verdict (set A: rule, set B: judge), as far as
there are enough cases, and different tasks before a second case of one task. A random sample would hold almost only
confirmed calls, and an error in the rare verdicts would stay unseen. The price: an agreement describes this balanced
sample and is no estimate for all cases. "Not sure" answers are counted but do not enter the agreement.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402

from evaluation.metrics.items import QUESTIONS  # noqa: E402

TYPES = ("plan", "revision", "step", "self_caused")
# Decided by Marius on 2026-12-22, before the labelling. Not options, so that they cannot follow the result.
TARGETS = {("A", "rules"): 0.9, ("B", "judge"): 0.8}


def _order(seed: int, item_id: str) -> str:
    return hashlib.sha256(f"{seed}:{item_id}".encode()).hexdigest()


def balanced(items: list[dict], n: int, cell: Callable[[dict], tuple], seed: int = 42) -> list[dict]:
    """n different cases. First the measures take turns, then the cells (model, verdict) within a measure."""
    pools: dict = defaultdict(lambda: defaultdict(list))
    for i in sorted({i["id"]: i for i in items}.values(), key=lambda i: _order(seed, i["id"])):
        pools[i["type"]][cell(i)].append(i)
    chosen, used = [], Counter()
    while len(chosen) < n and any(pools.values()):
        for t in TYPES:
            if not pools[t] or len(chosen) == n:
                continue
            c = min(pools[t], key=lambda c: (used[t, c], c))
            pick = min(pools[t][c], key=lambda i: used[t, "task", i["cluster"]])
            pools[t][c].remove(pick)
            used[t, c] += 1
            used[t, "task", pick["cluster"]] += 1
            chosen.append(pick)
            if not pools[t][c]:
                del pools[t][c]
    return chosen


def sample_decided(items: list[dict], n: int = 50, seed: int = 42) -> list[dict]:
    """Set A. The judge's verdict plays no role, because it does not exist yet."""
    return balanced([i for i in items if i["rule"]], n, lambda i: (i["run"], i["rule"]), seed)


def sample_open(items: list[dict], judge: dict[str, str], n: int = 50, seed: int = 42) -> list[dict]:
    """Set B, only questions the judge has answered."""
    return balanced([i for i in items if i["id"] in judge], n, lambda i: (i["run"], judge[i["id"]]), seed)


def in_page_order(items: list[dict], seed: int = 42) -> list[dict]:
    # one question after the other, so that the person keeps one in mind; the sets are mixed within it
    return sorted(items, key=lambda i: (TYPES.index(i["type"]), _order(seed + 1, i["id"])))


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Judge validation</title>
<style>
:root{color-scheme:light dark}
body{font:16px/1.5 system-ui,sans-serif;max-width:60rem;margin:0 auto;padding:1rem 1rem 9rem}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font:14px/1.5 ui-monospace,monospace;background:#8881;padding:.8rem;border-radius:6px;margin:.3rem 0 1rem}
h2{font-size:1rem;margin:0}
#q{white-space:pre-line;border-left:4px solid #37c;padding-left:.8rem}
footer{position:fixed;bottom:0;left:0;right:0;background:Canvas;border-top:1px solid #8886;padding:.7rem 1rem;display:flex;gap:.5rem;flex-wrap:wrap;align-items:center;justify-content:center}
button{font:inherit;padding:.5rem 1rem;border-radius:6px;border:1px solid #8888;cursor:pointer}
button[aria-pressed=true]{background:#37c;color:#fff}
</style></head><body>
<p id="pos" role="status"></p><p id="q"></p><div id="text"></div>
<footer><button id="prev">Back</button><button data-v="yes">Yes (y)</button><button data-v="no">No (n)</button>
<button data-v="unsure">Not sure (u)</button><button id="next">Next</button><button id="save">Export labels</button></footer>
<script id="data" type="application/json">__DATA__</script>
<script>
const {items, questions, key} = JSON.parse(document.getElementById("data").textContent);
const $ = id => document.getElementById(id);
let labels = {}; try { labels = JSON.parse(localStorage.getItem(key)) || {}; } catch (e) {}
let at = Math.max(0, items.findIndex(i => !labels[i.id]));
function show() {
  const it = items[at];
  $("pos").textContent = `Item ${at + 1} of ${items.length}, ${Object.keys(labels).length} answered`;
  $("q").textContent = questions[it.type];
  $("text").replaceChildren(...it.text.split(/^## /m).filter(Boolean).flatMap(part => {
    const cut = part.indexOf("\\n"), h = document.createElement("h2"), p = document.createElement("pre");
    h.textContent = part.slice(0, cut); p.textContent = part.slice(cut + 1).trim(); return [h, p]; }));
  document.querySelectorAll("[data-v]").forEach(b => b.setAttribute("aria-pressed", labels[it.id] === b.dataset.v));
  scrollTo(0, 0);
}
function go(d) { at = Math.min(items.length - 1, Math.max(0, at + d)); show(); }
function answer(v) { labels[items[at].id] = v; try { localStorage.setItem(key, JSON.stringify(labels)); } catch (e) {} at < items.length - 1 ? go(1) : show(); }
document.querySelectorAll("[data-v]").forEach(b => b.addEventListener("click", () => answer(b.dataset.v)));
$("prev").addEventListener("click", () => go(-1)); $("next").addEventListener("click", () => go(1));
$("save").addEventListener("click", () => {
  const lines = items.filter(i => labels[i.id]).map(i => JSON.stringify({id: i.id, type: i.type, label: labels[i.id]}));
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([lines.join("\\n") + "\\n"])); a.download = "labels.jsonl"; a.click(); });
addEventListener("keydown", e => {
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  const v = {y: "yes", n: "no", u: "unsure"}[e.key];
  if (v) answer(v); else if (e.key === "ArrowLeft") go(-1); else if (e.key === "ArrowRight") go(1); });
show();
</script></body></html>
"""


def page(items: list[dict]) -> str:
    key = "judge-labels-" + hashlib.sha256("".join(i["id"] for i in items).encode()).hexdigest()[:12]
    data = {"key": key, "questions": QUESTIONS, "items": [{k: i[k] for k in ("id", "type", "text")} for i in items]}
    # "<" escaped: text written by a model must not be able to end the script element
    return PAGE.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("<", "\\u003c"))


def kappa(pairs: list[tuple[str, str]]) -> float | None:
    """Cohen's kappa; None if both always give the same single answer (agreement by chance is then 1)."""
    if not pairs:
        return None
    n = len(pairs)
    observed = sum(a == b for a, b in pairs) / n
    first, second = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    chance = sum(first[v] * second[v] for v in ("yes", "no")) / n ** 2
    return None if chance == 1 else (observed - chance) / (1 - chance)


def _wilson(hits: int, n: int, z: float = 1.96) -> list[float]:
    """95% interval of a share; stays meaningful at 100% agreement, where resampling would give no width."""
    p, d = hits / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(max(0, mid - half)), float(min(1, mid + half))]


def compare(pairs: list[tuple[str, str, str]]) -> dict:
    """(measure, manual label, other verdict) -> agreement and direction of the errors, in total and per measure."""
    out = {}
    for t in ("all", *TYPES):
        some = [(a, b) for m, a, b in pairs if t in ("all", m)]
        if some:
            hits = sum(a == b for a, b in some)
            out[t] = {"n": len(some), "agree": hits, "agreement": hits / len(some), "ci95": _wilson(hits, len(some)),
                      "kappa": kappa(some), "too_lenient": some.count(("no", "yes")), "too_strict": some.count(("yes", "no"))}
    return out


def agreement(labels: list[dict], key: list[dict], judge: dict[str, str]) -> dict:
    """Set A: manual against rules, manual against judge, judge against rules. Set B: manual against judge."""
    manual = {x["id"]: x["label"] for x in labels}             # a repeated label replaces the earlier one
    if unknown := set(manual) - {k["id"] for k in key}:
        raise SystemExit(f"{len(unknown)} labels do not belong to this key file")
    out = {}
    for name in ("A", "B"):
        cases = [k for k in key if k["set"] == name]
        done = [(k, manual[k["id"]]) for k in cases if manual.get(k["id"]) in ("yes", "no")]
        out[name] = {"cases": len(cases), "labelled": sum(k["id"] in manual for k in cases),
                     "not_sure": sum(manual.get(k["id"]) == "unsure" for k in cases),
                     "without_judge_answer": sum(k["id"] not in judge for k in cases),
                     "judge": compare([(k["type"], m, judge[k["id"]]) for k, m in done if k["id"] in judge])}
        if name == "A":
            out[name]["rules"] = compare([(k["type"], m, k["rule"]) for k, m in done])
            # "manual" is the rule here: too_lenient = the judge says yes where the rules say no
            out[name]["judge_against_rules"] = compare([(k["type"], k["rule"], judge[k["id"]]) for k in cases if k["id"] in judge])
    return out


def to_markdown(res: dict) -> str:
    head = ["Compared", "Measure", "Cases", "Agreement", "95% interval", "Kappa", "Yes instead of no", "No instead of yes"]
    lines = ["# Validation of the rules and the judge", "",
             *(f"- Target for the {what} on set {name}: at least {t:.0%} agreement with the manual labels. "
               + ("No labels yet." if not (c := res[name][what].get("all")) else
                  f"{'Reached' if c['agreement'] >= t else 'Missed'} ({c['agreement']:.0%} of {c['n']} cases).")
               for (name, what), t in TARGETS.items()), "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, what, label in (("A", "rules", "Set A: rules against manual labels"), ("A", "judge", "Set A: judge against manual labels"),
                              ("A", "judge_against_rules", "Set A: judge against rules"), ("B", "judge", "Set B: judge against manual labels")):
        for m, c in res[name][what].items():
            lines.append(f"| {label} | {m.replace('_', '-')} | {c['n']} | {c['agreement']:.0%} | {c['ci95'][0]:.0%} to {c['ci95'][1]:.0%} | "
                         f"{'–' if c['kappa'] is None else format(c['kappa'], '.2f')} | {c['too_lenient']} | {c['too_strict']} |")
    lines += ["", *(f"Set {n}: {r['labelled']} of {r['cases']} labelled, {r['not_sure']} not sure, {r['without_judge_answer']} "
                    "without an answer of the judge." for n, r in res.items())]
    return "\n".join(lines) + "\n"


def _load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def _write(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate the rules and the LM judge against manual labels")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("decided", help="draw set A")
    d.add_argument("--items", required=True, type=Path)
    d.add_argument("--n", type=int, default=50)
    d.add_argument("--out", required=True, type=Path)
    p = sub.add_parser("page", help="draw set B and write the page")
    p.add_argument("--decided", required=True, type=Path, help="set A")
    p.add_argument("--open", required=True, type=Path)
    p.add_argument("--judge", required=True, type=Path)
    p.add_argument("--n", type=int, default=50, help="size of set B")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--key", required=True, type=Path, help="sets and rule verdicts; not for the person who labels")
    a = sub.add_parser("agreement")
    a.add_argument("--labels", required=True, type=Path)
    a.add_argument("--key", required=True, type=Path)
    a.add_argument("--judge", required=True, type=Path)
    a.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    if args.cmd == "decided":
        chosen = sample_decided(_load(args.items), args.n)
        _write(args.out, chosen)
        print(f"set A: {len(chosen)} {dict(Counter((i['type'], i['run'], i['rule']) for i in chosen))} -> {args.out}")
        return
    judge = {x["id"]: x["verdict"] for x in _load(args.judge) if x["verdict"] in ("yes", "no")}
    if args.cmd == "page":
        sets = {"A": _load(args.decided), "B": sample_open(_load(args.open), judge, args.n)}
        args.out.write_text(page(in_page_order([i for s in sets.values() for i in s])), encoding="utf-8")
        _write(args.key, [{"set": n, **{k: i[k] for k in ("id", "type", "run", "task_id", "rule")}} for n, s in sets.items() for i in s])
        print(f"set A: {len(sets['A'])}, set B: {len(sets['B'])} {dict(Counter((i['type'], i['run'], judge[i['id']]) for i in sets['B']))} -> {args.out}")
        return
    res = agreement(_load(args.labels), _load(args.key), judge)
    text = to_markdown(res)
    print(text)
    if args.out:
        args.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
        args.out.with_suffix(".md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()

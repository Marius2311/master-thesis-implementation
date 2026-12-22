"""
evaluation/metrics/labels.py
============================
Validation of the LM judge against manual labels (WP4; Methodology §3.6: at least 100 items, agreement reported;
specification: docs/metrics.md §4).

1. Draw a sample of the open questions and write a page for labelling. The page works offline in any browser, keeps the
   answers in it and exports them as labels.jsonl. It shows exactly what the judge sees, and never the judge's answer:

       python evaluation/metrics/labels.py sample --items items.jsonl --n 120 --out label_page.html

2. Compare the exported labels with the judge:

       python evaluation/metrics/labels.py agreement --labels labels.jsonl --judge decisions.jsonl --out agreement.json

The sample takes the same number of every question type, as far as there are enough, because the judge can be good at
one type and bad at another. "Not sure" answers are counted but do not enter the agreement.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402

from evaluation.metrics.items import QUESTIONS  # noqa: E402

TYPES = ("plan", "revision", "step", "self_caused")


def _order(seed: int, item_id: str) -> str:
    return hashlib.sha256(f"{seed}:{item_id}".encode()).hexdigest()


def sample(items: list[dict], n: int, seed: int = 42) -> list[dict]:
    """n different questions, spread evenly over the types; small types give their share to the others."""
    pools = defaultdict(list)
    for i in sorted({i["id"]: i for i in items}.values(), key=lambda i: _order(seed, i["id"])):
        pools[i["type"]].append(i)
    chosen = []
    while len(chosen) < n and any(pools.values()):
        for t in TYPES:
            if pools[t] and len(chosen) < n:
                chosen.append(pools[t].pop(0))
    # one type after the other: the person keeps one question in mind
    return sorted(chosen, key=lambda i: (TYPES.index(i["type"]), _order(seed, i["id"])))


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


def agreement(labels: list[dict], decisions: list[dict]) -> dict:
    """Agreement, kappa and the direction of the errors: overall and per question type."""
    judge = {d["id"]: d["verdict"] for d in decisions if d.get("verdict") in ("yes", "no")}
    manual = {x["id"]: x for x in labels}                      # a repeated label replaces the earlier one
    out = {"labelled": len(manual), "not_sure": sum(x["label"] == "unsure" for x in manual.values()),
           "without_judge_answer": sum(x["label"] != "unsure" and x["id"] not in judge for x in manual.values())}
    for t in ("all", *TYPES):
        pairs = [(x["label"], judge[x["id"]]) for x in manual.values()
                 if t in ("all", x["type"]) and x["label"] in ("yes", "no") and x["id"] in judge]
        if not pairs:
            continue
        hits, k = sum(a == b for a, b in pairs), kappa(pairs)
        out[t] = {"n": len(pairs), "agreement": hits / len(pairs), "ci95": _wilson(hits, len(pairs)), "kappa": k,
                  "judge_too_lenient": sum(p == ("no", "yes") for p in pairs),
                  "judge_too_strict": sum(p == ("yes", "no") for p in pairs)}
    return out


def _load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate the LM judge against manual labels")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--items", required=True, type=Path)
    s.add_argument("--n", type=int, default=120)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--out", required=True, type=Path)
    a = sub.add_parser("agreement")
    a.add_argument("--labels", required=True, type=Path)
    a.add_argument("--judge", required=True, type=Path)
    a.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    if args.cmd == "sample":
        chosen = sample(_load(args.items), args.n, args.seed)
        args.out.write_text(page(chosen), encoding="utf-8")
        print(f"{len(chosen)} items {dict(Counter(i['type'] for i in chosen))} -> {args.out}")
        return
    res = agreement(_load(args.labels), _load(args.judge))
    text = json.dumps(res, indent=1)
    print(text)
    if args.out:
        args.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()

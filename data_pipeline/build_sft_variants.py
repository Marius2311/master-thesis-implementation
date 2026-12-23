"""
data_pipeline/build_sft_variants.py
===================================
Turns ONE run of the training-data mode (rollout.py --generation) into the SFT data of every trained variant
(Methodology §3.4 and §3.6; spec: docs/training-data.md).

  full           as injected_only, but a fixed share of the examples shows a mistake and its repair  (SFT, SFT→RL)
  injected_only  plan, check, revise; no trace holds a deviation the agent caused itself             (ablation A2)
  outcome_only   the first free run that solved the task, whatever its checks and its format look like (ablation A1)

Every variant gets exactly one trace of exactly the same tasks, so the variants differ in the traces and not in the
tasks or the amount of data. A task is dropped from all of them if one has no trace for it; a twin whose partner is
dropped goes too, because the pairs only teach the difference between a deviation and none when both sides are there.
For the same reason a mistake is only ever shown on a task WITHOUT a twin: a mistake in a clean twin would put a
deviation on both sides of the pair. `full` and `injected_only` therefore differ in the examples with a mistake and in
nothing else. Their share (--mistake-share, 20%) is set before any training; docs/training-data.md §2 gives the reasons.

What gives no loss (message key "mask", training_pipeline/collator_multiturn.py), while the model still sees it:
  - a call the harness altered (unplanned action): the agent did not choose it; masked in every variant
  - a turn with a mistake (full only): everything but its checks. The next turn, which reports the
    mistake and revises the plan, is trained. This is the only role of mistakes: they are no negative examples.
  - outcome_only masks no mistakes: knowing which step was wrong is the step-level signal this ablation leaves out.

Deterministic: same input, same bytes. The validation share is drawn per pair and is the same in every variant.

Usage (tau2 venv, for the tool schemas):
    PYTHONPATH=. python data_pipeline/build_sft_variants.py --input traces_sft.jsonl --data POOL_DIR --out OUT_DIR \
        [--mistakes mistakes_repaired.jsonl]      # sdg_pipeline/db_bahn/student_mistakes.py
Output: OUT_DIR/<variant>_{train,val}.jsonl ({"messages", "tools", "_meta"}) and OUT_DIR/manifest.json.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from data_pipeline.common import args_dict, write_jsonl
from evaluation.label_check import shows_repaired_mistake

VARIANTS = ("full", "injected_only", "outcome_only")
MISTAKES = {"own_error", "wrong_write", "unknown_tool"}     # self-caused deviations that lie in the action itself


def select(attempts: list[dict], variant: str) -> int | None:
    """Index of the attempt a variant trains on, None if it has none. "mistake" = the example with a repaired mistake,
    which `full` takes for the share of tasks that build() draws."""
    if variant == "outcome_only":
        return next((i for i, a in enumerate(attempts)
                     if a["kind"] == "free" and a["accepted"] and not a["n_unparsed_calls"]), None)
    if variant == "mistake":
        return next((i for i, a in enumerate(attempts) if shows_repaired_mistake(a)), None)
    return next((i for i, a in enumerate(attempts) if not a["why_not"] and not a["self_caused"]), None)


def to_messages(system: dict, attempt: dict, variant: str) -> list[dict]:
    """The chat messages of an attempt, with arguments as dicts (as the chat template needs them) and masks."""
    bad = {s["turn"] for s in attempt["self_caused"] if s["type"] in MISTAKES} if variant != "outcome_only" else set()
    out, turn = [], -1
    for m in [system, *attempt["messages"]]:
        e = {"role": m["role"], "content": m.get("content") or ""}
        if m.get("tool_call_id"):
            e["tool_call_id"] = m["tool_call_id"]
        if m["role"] == "assistant":
            turn += 1
            calls = m.get("tool_calls") or []
            if calls:
                e["tool_calls"] = [{"id": c.get("id", ""), "type": "function", "function": {
                    "name": c["function"]["name"], "arguments": args_dict(c["function"].get("arguments"))}} for c in calls]
            altered = {x["call_id"] for x in m.get("injected_action") or []}
            if turn in bad:
                e["mask"] = {"all_but_checks": True}
            elif altered:
                e["mask"] = {"calls": [i for i, c in enumerate(calls) if c.get("id") in altered]}
        out.append(e)
    return out


def _in_val(group: str, share: float) -> bool:
    from sdg_pipeline.db_bahn.seed_worldstate import rng
    return rng(0, "sft_val", group).random() < share


def _draw(tasks: list[str], n: int) -> set[str]:
    from sdg_pipeline.db_bahn.seed_worldstate import rng
    return set(sorted(tasks, key=lambda t: (rng(0, "sft_mistake", t).random(), t))[:n])


def build(records: list[dict], keys: dict, tools: list[dict], val_share: float, mistake_share: float = 0.0,
          mistakes: list[dict] = ()) -> tuple[dict, dict]:
    """({variant: {"train": rows, "val": rows}}, manifest). `mistakes`: records {"task_id", "attempts"} whose attempts
    are added to those of the task."""
    by_task: dict[str, dict] = {}
    for r in records:
        if "attempts" not in r and str(r.get("finish_reason")).startswith("error:"):
            r = {**r, "attempts": []}           # the harness failed on this task: counted as a task without a trace
        if "attempts" not in r:
            raise SystemExit("the input has no 'attempts': it does not come from rollout.py --generation")
        if r["task_id"] in by_task:
            raise SystemExit(f"task {r['task_id']} appears twice in the input")
        by_task[r["task_id"]] = r
    for m in mistakes:
        if r := by_task.get(m["task_id"]):
            by_task[m["task_id"]] = {**r, "attempts": r["attempts"] + m["attempts"]}

    group = {t: keys[t].get("pair_id") or t for t in by_task}
    size = Counter(k.get("pair_id") for k in keys.values() if k.get("pair_id"))
    chosen = {t: {v: select(r["attempts"], v) for v in VARIANTS} for t, r in by_task.items()}
    missing = {t: [v for v in VARIANTS if c[v] is None] for t, c in chosen.items()}
    have = Counter(group[t] for t in by_task if not missing[t])
    kept = sorted(t for t in by_task if not missing[t] and have[group[t]] == size.get(keys[t].get("pair_id"), 1))

    # the share counts all kept tasks, the examples come only from tasks without a twin
    able = [t for t in kept if not keys[t].get("pair_id") and not keys[t].get("deviations")
            and select(by_task[t]["attempts"], "mistake") is not None]
    drawn = _draw(able, round(mistake_share * len(kept)))
    for t in drawn:
        chosen[t]["full"] = select(by_task[t]["attempts"], "mistake")

    out = {v: {"train": [], "val": []} for v in VARIANTS}
    stats = {v: Counter() for v in VARIANTS}
    for t in kept:
        r, part = by_task[t], "val" if _in_val(group[t], val_share) else "train"
        for v in VARIANTS:
            i = chosen[t][v]
            a = r["attempts"][i]
            msgs = to_messages(r["messages"][0], a, v)
            out[v][part].append({"messages": msgs, "tools": tools, "_meta": {
                "task_id": t, "template": r["template"], "pair_id": keys[t].get("pair_id"),
                "twin_role": keys[t].get("twin_role"), "teacher": r["teacher"], "variant": v, "attempt": i,
                "attempt_kind": a["kind"], "self_caused": a["self_caused"], "mix_source": v}})
            st = stats[v]
            st["traces"] += 1
            st["usable"] += not a["why_not"]
            st["from_" + a["kind"]] += 1
            st["masked_turns"] += sum("mask" in m for m in msgs)
            for ty in {s["type"] for s in a["self_caused"]}:
                st["with_" + ty] += 1
    pairs = Counter(group[t] for t in kept if keys[t].get("pair_id"))
    manifest = {
        "tasks_in": len(by_task), "tasks_kept": len(kept),
        "dropped_no_trace": dict(Counter(v for m in missing.values() for v in m)),
        "dropped_partner_missing": sum(not m for m in missing.values()) - len(kept),
        "pairs_in": len({group[t] for t in by_task if keys[t].get("pair_id")}), "pairs_kept": len(pairs),
        "not_in_a_pair": sum(not keys[t].get("pair_id") for t in kept),
        "mistakes": {"target_share": mistake_share, "share": round(len(drawn) / len(kept), 4) if kept else None,
                     "examples": len(drawn), "available": len(able),
                     "by_source": dict(Counter(
                         "student" if by_task[t]["attempts"][chosen[t]["full"]]["kind"] == "student_mistake" else "teacher"
                         for t in sorted(drawn)))},
        "val_tasks": len(out["full"]["val"]),
        "templates": dict(sorted(Counter(by_task[t]["template"] for t in kept).items())),
        "deviation_kinds": dict(sorted(Counter(d["kind"] for t in kept for d in keys[t].get("deviations") or []).items())),
        "variants": {v: dict(sorted(st.items())) for v, st in stats.items()},
    }
    return out, manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="records of rollout.py --generation")
    ap.add_argument("--data", required=True, help="folder of the task pool (answer_keys.json, split_tasks.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-share", type=float, default=0.02, help="share of the pairs held out to watch the loss")
    ap.add_argument("--mistakes", default=None, help="repaired mistakes of the student (student_mistakes.py repair)")
    ap.add_argument("--mistake-share", type=float, default=0.2,
                    help="share of the examples of `full` that show a repaired mistake (docs/training-data.md §2)")
    args = ap.parse_args()

    pool = Path(args.data)
    keys = json.loads((pool / "answer_keys.json").read_text(encoding="utf-8"))
    train_ids = set(json.loads((pool / "split_tasks.json").read_text(encoding="utf-8"))["sft_train"])
    with open(args.input, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    extra = []
    if args.mistakes:
        with open(args.mistakes, encoding="utf-8") as f:
            extra = [json.loads(line) for line in f if line.strip()]
    if off := [r["task_id"] for r in records + extra if r["task_id"] not in train_ids]:
        raise SystemExit(f"{len(off)} records are not from the split sft_train, e.g. {off[0]}")

    from sdg_pipeline.db_bahn.rollout import openai_tools
    from sdg_pipeline.db_bahn.tau2_domain import get_environment
    out, manifest = build(records, keys, openai_tools(get_environment(solo_mode=True)), args.val_share,
                          args.mistake_share, extra)
    for v, parts in out.items():
        for part, rows in parts.items():
            write_jsonl(rows, Path(args.out) / f"{v}_{part}.jsonl")
    (Path(args.out) / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

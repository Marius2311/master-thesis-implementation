"""
data_pipeline/build_sft_variants.py
===================================
Turns ONE run of the training-data mode (rollout.py --generation) into the SFT data of every trained variant
(Methodology §3.4 and §3.6; spec: docs/training-data.md).

  full           plan, check, revise: solved, every check right, no mistake of the teacher in the trace
                 (SFT, SFT→RL, and the ablation without self-caused deviations, which differs only in its RL reward)
  outcome_only   the first free run that solved the task, whatever its checks and its format look like (ablation A1)

`full` is the main training set and does not depend on the ablation: it holds every pair whose two sides have a
demonstration (decided by Marius, 25 Dec 2026). A twin without its partner is dropped, because the pairs only teach the
difference between a deviation and none when both sides are there. `outcome_only` holds one trace for each of the same
tasks; a pair without a solved free run on both sides is missing there ("outcome_only_missing" in the manifest) until
further free runs supply it. A comparison of the two needs the same tasks on both sides.

A call the harness altered (unplanned action) gives no loss, while the model still sees it (message key "mask",
training_pipeline/collator_multiturn.py): the agent did not choose it. The same in both variants.

What the harness added to a tool result (plan_status, reminder) stands in the data as the model saw it. An episode with a
second user message (final_check) becomes one row per stretch, so that every turn is trained with its reasoning and in the
context the model has at inference (agent_format/harness.py, wire_view and training_views).

Deterministic: same input, same bytes. The validation share is drawn per pair and is the same in every variant.

Usage (tau2 venv, for the tool schemas):
    PYTHONPATH=. python data_pipeline/build_sft_variants.py --input traces_sft.jsonl --data POOL_DIR --out OUT_DIR
Output: OUT_DIR/<variant>_{train,val}.jsonl ({"messages", "tools", "_meta"}) and OUT_DIR/manifest.json.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from agent_format.harness import RESUMABLE, training_views, wire_view
from data_pipeline.common import args_dict, write_jsonl
from evaluation.label_check import mistakes

VARIANTS = ("full", "outcome_only")


def select(attempts: list[dict], variant: str) -> int | None:
    """Index of the attempt a variant trains on, None if it has none."""
    if variant == "outcome_only":
        return next((i for i, a in enumerate(attempts)
                     if a["kind"] == "free" and a["accepted"] and not a["n_unparsed_calls"]), None)
    return next((i for i, a in enumerate(attempts) if not a["why_not"] and not mistakes(a)), None)


def to_messages(system: dict, attempt: dict) -> list[dict]:
    """The chat messages of an attempt, with arguments as dicts (as the chat template needs them) and masks."""
    out = []
    for m in wire_view([system, *attempt["messages"]]):
        e = {"role": m["role"], "content": m.get("content") or ""}
        if m.get("tool_call_id"):
            e["tool_call_id"] = m["tool_call_id"]
        if m["role"] == "assistant":
            calls = m.get("tool_calls") or []
            if calls:
                e["tool_calls"] = [{"id": c.get("id", ""), "type": "function", "function": {
                    "name": c["function"]["name"], "arguments": args_dict(c["function"].get("arguments"))}} for c in calls]
            altered = {x["call_id"] for x in m.get("injected_action") or []}
            if altered:
                e["mask"] = {"calls": [i for i, c in enumerate(calls) if c.get("id") in altered]}
        out.append(e)
    return out


def _in_val(group: str, share: float) -> bool:
    from sdg_pipeline.db_bahn.seed_worldstate import rng
    return rng(0, "sft_val", group).random() < share


def build(records: list[dict], keys: dict, tools: list[dict], val_share: float) -> tuple[dict, dict]:
    """({variant: {"train": rows, "val": rows}}, manifest)"""
    by_task: dict[str, dict] = {}
    for r in records:
        if "attempts" not in r and str(r.get("finish_reason")).startswith("error:"):
            r = {**r, "attempts": []}           # the harness failed on this task: counted as a task without a trace
        if "attempts" not in r:
            raise SystemExit("the input has no 'attempts': it does not come from rollout.py --generation")
        if r["task_id"] in by_task:
            raise SystemExit(f"task {r['task_id']} appears twice in the input")
        if other := set(r.get("harness") or []) - set(RESUMABLE):
            raise SystemExit(f"no conversion for the harness aid {', '.join(sorted(other))}")
        by_task[r["task_id"]] = r
    if len(aids := {tuple(r.get("harness") or ()) for r in records}) > 1:
        raise SystemExit(f"the records come from different harness setups: {sorted(aids)}")

    group = {t: keys[t].get("pair_id") or t for t in by_task}
    size = Counter(k.get("pair_id") for k in keys.values() if k.get("pair_id"))
    chosen = {t: {v: select(r["attempts"], v) for v in VARIANTS} for t, r in by_task.items()}

    def whole_pairs(tasks: list[str]) -> list[str]:
        have = Counter(group[t] for t in tasks)
        return sorted(t for t in tasks if have[group[t]] == size.get(keys[t].get("pair_id"), 1))

    with_trace = [t for t in by_task if chosen[t]["full"] is not None]
    kept = whole_pairs(with_trace)
    tasks = {"full": kept, "outcome_only": whole_pairs([t for t in kept if chosen[t]["outcome_only"] is not None])}

    out = {v: {"train": [], "val": []} for v in VARIANTS}
    stats = {v: Counter() for v in VARIANTS}
    for v in VARIANTS:
        for t in tasks[v]:
            r, part = by_task[t], "val" if _in_val(group[t], val_share) else "train"
            i = chosen[t][v]
            a = r["attempts"][i]
            msgs = to_messages(r["messages"][0], a)
            views = training_views(msgs)
            out[v][part] += [{"messages": view, "tools": tools, "_meta": {
                "task_id": t, "part": n + 1, "parts": len(views), "template": r["template"], "pair_id": keys[t].get("pair_id"),
                "twin_role": keys[t].get("twin_role"), "teacher": r["teacher"], "variant": v, "attempt": i,
                "attempt_kind": a["kind"], "self_caused": a["self_caused"], "mix_source": v}} for n, view in enumerate(views)]
            st = stats[v]
            st["traces"] += 1
            st["rows"] += len(views)
            st["usable"] += not a["why_not"]
            st["from_" + a["kind"]] += 1
            st["turns_with_a_masked_call"] += sum("mask" in m for m in msgs)
            for ty in {s["type"] for s in a["self_caused"]}:
                st["with_" + ty] += 1
    pairs = Counter(group[t] for t in kept if keys[t].get("pair_id"))
    manifest = {
        "tasks_in": len(by_task), "tasks_kept": len(kept),
        "dropped_no_trace": len(by_task) - len(with_trace),
        "dropped_partner_missing": len(with_trace) - len(kept),
        # only these tasks need further free runs before the ablation can be trained on the tasks of the main set
        "outcome_only_missing": [t for t in kept if chosen[t]["outcome_only"] is None],
        "pairs_in": len({group[t] for t in by_task if keys[t].get("pair_id")}), "pairs_kept": len(pairs),
        "not_in_a_pair": sum(not keys[t].get("pair_id") for t in kept),
        "val_tasks": sum(_in_val(group[t], val_share) for t in kept),
        "harness": sorted(set().union(*aids)),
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
    args = ap.parse_args()

    pool = Path(args.data)
    keys = json.loads((pool / "answer_keys.json").read_text(encoding="utf-8"))
    splits = json.loads((pool / "split_tasks.json").read_text(encoding="utf-8"))
    train_ids = set(splits["sft_train"]) | set(splits.get("sft_spare", ()))      # sft_spare: replacements, gen_spare.py
    with open(args.input, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    if off := [r["task_id"] for r in records if r["task_id"] not in train_ids]:
        raise SystemExit(f"{len(off)} records are neither from sft_train nor from sft_spare, e.g. {off[0]}")

    from sdg_pipeline.db_bahn.rollout import openai_tools
    from sdg_pipeline.db_bahn.tau2_domain import get_environment
    out, manifest = build(records, keys, openai_tools(get_environment(solo_mode=True)), args.val_share)
    for v, parts in out.items():
        for part, rows in parts.items():
            write_jsonl(rows, Path(args.out) / f"{v}_{part}.jsonl")
    (Path(args.out) / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

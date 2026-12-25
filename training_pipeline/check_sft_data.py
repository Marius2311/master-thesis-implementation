"""
training_pipeline/check_sft_data.py
===================================
Tokenizes the SFT data exactly as the training does and reports what the training would see: lengths, the share of
tokens with loss, masked steps, and how many traces a length limit would drop. CPU only; needs torch and transformers
(training container or the vLLM venv). Fails if a trace has no trained token or a mask cannot be placed.

    PYTHONPATH=. python training_pipeline/check_sft_data.py --data OUT_DIR --model Qwen/Qwen3-4B --out check.json
"""

import argparse
import json
from pathlib import Path

from data_pipeline.common import STUDENT_MODEL_DEFAULT
from training_pipeline.collator_multiturn import build_masked_labels

LIMITS = (8192, 12288, 16384, 24576)


def check(tok, rows: list[dict]) -> dict:
    lengths, trained, masked, pairs_over = [], 0, 0, {n: set() for n in LIMITS}
    for r in rows:
        ids, labels = build_masked_labels(tok, r["messages"], tools=r["tools"])
        n = sum(x != -100 for x in labels)
        if not n:
            raise SystemExit(f"no trained token in {r['_meta']['task_id']}")
        if any(m.get("mask") for m in r["messages"]):
            bare = [{k: v for k, v in m.items() if k != "mask"} for m in r["messages"]]
            masked += sum(x != -100 for x in build_masked_labels(tok, bare, tools=r["tools"])[1]) - n
        lengths.append(len(ids))
        trained += n
        for lim in LIMITS:
            if len(ids) >= lim:
                pairs_over[lim].add(r["_meta"]["pair_id"] or r["_meta"]["task_id"])
    lengths.sort()
    q = lambda p: lengths[min(len(lengths) - 1, int(p * len(lengths)))] if lengths else 0   # noqa: E731
    return {"traces": len(rows), "tokens": sum(lengths), "trained_tokens": trained, "masked_step_tokens": masked,
            "length_median": q(.5), "length_p95": q(.95), "length_max": lengths[-1] if lengths else 0,
            "over_limit": {str(n): sum(x >= n for x in lengths) for n in LIMITS},
            "groups_hit_by_limit": {str(n): len(s) for n, s in pairs_over.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="output folder of build_sft_variants.py")
    ap.add_argument("--model", default=STUDENT_MODEL_DEFAULT)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    res = {}
    for f in sorted(Path(args.data).glob("*_train.jsonl")) + sorted(Path(args.data).glob("*_val.jsonl")):
        with open(f, encoding="utf-8") as fh:
            res[f.stem] = check(tok, [json.loads(line) for line in fh if line.strip()])
    text = json.dumps(res, indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

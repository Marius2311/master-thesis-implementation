"""
sdg_pipeline/db_bahn/translation_check.py
=========================================
WP0 acceptance instrument: proves that the English task pool is the German pool of commit ce44439,
translated — same tasks, same splits, same answer keys — and nothing else changed.

For every task it builds a STRUCTURAL SIGNATURE: id, split, template, kind, fault, injected,
expected_calls, expected/forbidden tools, oracle_calls, initialization actions, reference actions,
env assertions, communicate_info (as a sorted multiset), reward basis, answer-key facts, and the
entity tokens of the ticket (ids, times, dates, train and vehicle numbers — the anchors a ticket must
keep). Ticket wording and the `purpose` line are free text and are not compared.

WP2 retired the test and its fixture on purpose (twins, labels and the dev split change the pool); the
fixture is in git history (commit d7d5d40). The legacy side was stored once as a compact gzip fixture (tests/fixtures/wp0_legacy_pool.json.gz,
built with --dump-legacy from a generation at ce44439) and mapped through translation_map at compare
time, so a correction of the mapping never needs a new fixture.

Usage:
    # once, on a generation of the legacy code (git worktree at ce44439):
    python sdg_pipeline/db_bahn/translation_check.py --dump-legacy <legacy data dir> tests/fixtures/wp0_legacy_pool.json.gz
    # compare a fresh English generation against it:
    python sdg_pipeline/db_bahn/translation_check.py --compare <english data dir> tests/fixtures/wp0_legacy_pool.json.gz
Plain python3 (no tau2 needed).
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from collections import Counter
from pathlib import Path

from sdg_pipeline.db_bahn.translation_map import (
    TEMPLATES, TOOLS, english_task_id, translate_deep, translate_value)

# entity anchors of a ticket: the verifier's grounding patterns (evaluation/trajectory_reward.py),
# duplicated so this module stays import-light
_ENTITY_PATTERNS = [
    re.compile(r"\bMA-\d+\b"), re.compile(r"\bWO-\d{4}-\d+\b"), re.compile(r"\bAS-\d+\b"),
    re.compile(r"\b\d{1,2}:\d{2}\b"), re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),
    re.compile(r"\b(?:ICE|IC|EC|ECE|RJ|EN)\s?\d+\b"), re.compile(r"\b[A-Za-z0-9]+-9\d{3}\b"),
]
# templates whose task ids carry legacy vocabulary tokens (filter combos, station groups)
_TOKEN_TEMPLATES = {"t_info_mitarbeiter_suche", "t_info_wartung_depot", "t_action_batch_liste",
                    "t_info_ma_verfeinern", "t_info_wo_verfeinern", "t_action_batch_konflikt",
                    "t_info_iteration_bedingt", "t_action_iteration_ersatz"}


def _entities(text: str) -> list[str]:
    return sorted(tok for pat in _ENTITY_PATTERNS for tok in pat.findall(text or ""))


def _split_of(splits: dict) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for name, ids in splits.items():
        for i in ids:
            out.setdefault(i, []).append(name)
    return {i: sorted(v) for i, v in out.items()}


def _raw_signature(task: dict, key: dict, split: list[str]) -> dict:
    crit = task.get("evaluation_criteria") or {}
    return {
        "split": split,
        "template": key.get("template"),
        "kind": key.get("kind"),
        "fault": key.get("fault"),
        "injected": key.get("injected"),
        "expected_calls": key.get("expected_calls"),
        "expected_tools": key.get("expected_tools") or [],
        "forbidden_tools": key.get("forbidden_tools") or [],
        "oracle_calls": key.get("oracle_calls") or [],
        "init": ((task.get("initial_state") or {}).get("initialization_actions")) or [],
        "actions": crit.get("actions") or [],
        "env_assertions": crit.get("env_assertions") or [],
        "communicate": sorted(str(c) for c in (crit.get("communicate_info") or [])),
        "reward_basis": crit.get("reward_basis") or [],
        "facts": key.get("facts"),
        "ticket_entities": _entities(task.get("ticket") or ""),
    }


def raw_signatures(data_dir: Path) -> dict[str, dict]:
    tasks = json.loads((data_dir / "tasks.json").read_text(encoding="utf-8"))
    keys = json.loads((data_dir / "answer_keys.json").read_text(encoding="utf-8"))
    split_of = _split_of(json.loads((data_dir / "split_tasks.json").read_text(encoding="utf-8")))
    return {t["id"]: _raw_signature(t, keys[t["id"]], split_of.get(t["id"], [])) for t in tasks}


def _map_tool_list(xs: list) -> list:
    return [TOOLS.get(x, x) for x in xs]


def _map_call_list(calls: list) -> list:
    out = []
    for c in translate_deep(calls):
        args = c.get("arguments") or {}
        if "tool_name" in args:  # inject_transient_fault(tool_name=<tool>)
            args["tool_name"] = TOOLS.get(args["tool_name"], args["tool_name"])
        out.append(c)
    return out


def legacy_to_english(raw: dict[str, dict]) -> dict[str, dict]:
    """Map legacy signatures (German) into the English namespace via translation_map."""
    out = {}
    for old_id, s in raw.items():
        tpl = s["template"]
        new_id = english_task_id(old_id, tpl in _TOKEN_TEMPLATES)
        out[new_id] = {
            **s,
            "template": TEMPLATES[tpl],
            "expected_tools": _map_tool_list(s["expected_tools"]),
            "forbidden_tools": _map_tool_list(s["forbidden_tools"]),
            "oracle_calls": _map_call_list(s["oracle_calls"]),
            "init": _map_call_list(s["init"]),
            "actions": _map_call_list(s["actions"]),
            "env_assertions": _map_call_list(s["env_assertions"]),
            "communicate": sorted(str(translate_value(c)) for c in s["communicate"]),
            "facts": translate_deep(s["facts"]),
        }
    return out


def compare(english: dict[str, dict], legacy_mapped: dict[str, dict], max_report: int = 20) -> dict:
    """Task-by-task comparison. Returns counts and the first mismatches per field.
    Only the templates the legacy fixture covers are compared: every template draws from its own
    rng streams (keyed on its legacy name), so a template subset is exactly comparable."""
    covered = {s["template"] for s in legacy_mapped.values()}
    english = {k: v for k, v in english.items() if v["template"] in covered}
    only_new = sorted(set(english) - set(legacy_mapped))
    only_old = sorted(set(legacy_mapped) - set(english))
    field_diffs: Counter = Counter()
    examples: list[dict] = []
    for tid in sorted(set(english) & set(legacy_mapped)):
        a, b = english[tid], legacy_mapped[tid]
        for f in a:
            if a[f] != b.get(f):
                field_diffs[f] += 1
                if len(examples) < max_report:
                    examples.append({"id": tid, "field": f, "english": a[f], "legacy_mapped": b.get(f)})
    per_tpl_split = Counter((s["template"], tuple(s["split"])) for s in english.values())
    per_tpl_split_old = Counter((s["template"], tuple(s["split"])) for s in legacy_mapped.values())
    return {
        "n_english": len(english), "n_legacy": len(legacy_mapped),
        "only_in_english": only_new[:max_report], "n_only_in_english": len(only_new),
        "only_in_legacy": only_old[:max_report], "n_only_in_legacy": len(only_old),
        "counts_per_template_and_split_equal": per_tpl_split == per_tpl_split_old,
        "field_diffs": dict(field_diffs), "examples": examples,
        "templates_compared": sorted(covered),
        "templates_missing_in_english": sorted(covered - {s["template"] for s in english.values()}),
        "identical": not only_new and not only_old and not field_diffs,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[3])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dump-legacy", nargs=2, metavar=("LEGACY_DATA_DIR", "OUT_GZ"))
    g.add_argument("--compare", nargs=2, metavar=("ENGLISH_DATA_DIR", "LEGACY_GZ"))
    args = ap.parse_args(argv)
    if args.dump_legacy:
        src, out = Path(args.dump_legacy[0]), Path(args.dump_legacy[1])
        raw = raw_signatures(src)
        out.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(out, "wt", encoding="utf-8") as f:
            json.dump(raw, f, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        print(f"wrote {len(raw)} legacy signatures -> {out} ({out.stat().st_size / 1e6:.2f} MB)")
        return 0
    eng = raw_signatures(Path(args.compare[0]))
    with gzip.open(args.compare[1], "rt", encoding="utf-8") as f:
        legacy = legacy_to_english(json.load(f))
    res = compare(eng, legacy)
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str)[:20000])
    return 0 if res["identical"] else 1


if __name__ == "__main__":
    sys.exit(main())

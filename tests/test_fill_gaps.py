"""Coverage of the training set, the second try for lost pairs and the replacement tickets (docs/training-data.md §9)."""
import json
from collections import Counter

import pytest

pytest.importorskip("tau2")

from data_pipeline.build_sft_variants import select  # noqa: E402
from data_pipeline.fill_gaps import joined, merge, rest, retried, retry_ids  # noqa: E402
from evaluation.coverage import cell, count, gaps, report  # noqa: E402
from evaluation.failed_answers import Answers  # noqa: E402
from evaluation.regrade import corrected_worlds, without_attempts  # noqa: E402
from sdg_pipeline.db_bahn.gen_spare import capped, spare_pairs  # noqa: E402


def _key(pair, role, recipes=("transient",), template="t"):
    return {"template": template, "pair_id": pair, "twin_role": role,
            "deviations": [{"recipe": r, "held_out": False} for r in recipes] if role == "manipulated" else []}


KEYS = {f"{p}{s}": _key(p, r) for p in "abc" for s, r in (("d", "manipulated"), ("n", "twin"))} | {"single": _key(None, "none")}
IDS = sorted(KEYS)


def _attempt(good, kind="free", parent=None, note=""):
    return {"kind": kind, "parent": parent, "why_not": [] if good else ["not_solved"], "self_caused": [], "solved": good, "accepted": good,
            "n_unparsed_calls": 0, "note": note}


def _record(task, *attempts):
    best = select(list(attempts), "full")
    return {"task_id": task, "attempts": list(attempts), "wall_s": 60.0, "usage": {"completion_tokens": 5}, "messages": [task],
            "generation": {"usable": best is not None, "best": best or 0, "why_not": [] if best is not None else ["not_solved"]}}


def test_only_the_failed_side_runs_again():
    demo = {"ad": True, "an": True, "bd": False, "bn": True, "cn": True, "single": False}      # cd was never finished
    assert retry_ids(demo, IDS, KEYS, set()) == ["bd", "cd", "single"]
    # a corrected wording: both sides, or the two would show different tickets; a complete pair stays as it is
    assert retry_ids(demo, IDS, KEYS, {"bd", "bn", "ad", "an"}) == ["bd", "bn", "cd", "single"]


def test_the_attempts_of_both_tries_stay():
    first = _record("bd", _attempt(False), _attempt(False, "gated", 0))
    r = joined(first, _record("bd", _attempt(False), _attempt(True, "gated", 0)))
    assert [a.get("round") for a in r["attempts"]] == [None, None, 2, 2]
    assert r["attempts"][3]["parent"] == 2 and r["generation"]["best"] == 3 == select(r["attempts"], "full")
    assert r["generation"]["usable"] and r["wall_s"] == 120 and r["usage"] == {"completion_tokens": 10}
    lost = joined(first, _record("bd", _attempt(False)))
    assert not lost["generation"]["usable"] and lost["generation"]["best"] == 2
    assert joined(first, {"task_id": "bd", "wall_s": 0}) is first      # an error of the harness adds nothing


def test_a_reworded_pair_is_taken_as_a_whole_or_not_at_all():
    old = [_record("bd", _attempt(False, note="old")), _record("bn", _attempt(True, note="old"))]
    both = {t: _record(t, _attempt(True, note="new")) for t in ("bd", "bn")}
    half = {**both, "bn": _record("bn", _attempt(False, note="new"))}
    def notes(retry):
        return {r["task_id"]: [a["note"] for a in r["attempts"]] for r in merge(old, retry, [], KEYS, IDS, {"bd", "bn"})}
    assert notes(both) == {"bd": ["new"], "bn": ["new"]}
    assert notes(half) == {"bd": ["old"], "bn": ["old"]}


def test_tickets_the_main_run_never_finished_and_spares_are_added():
    out = list(merge([_record("ad", _attempt(True))], {"cd": _record("cd", _attempt(True))}, [_record("x", _attempt(True))], KEYS, IDS, set()))
    assert [r["task_id"] for r in out] == ["ad", "cd", "x"]


def test_attempts_in_a_wrong_world_do_not_count(tmp_path):
    """A corrected injection or answer key: the stored demonstration showed the wrong behaviour. A corrected text alone does not."""
    def pool(name, inits, tickets, key):
        d = tmp_path / name
        d.mkdir()
        (d / "tasks.json").write_text(json.dumps([{"id": t, "ticket": x, "initial_state": i, "evaluation_criteria": {}}
                                                  for t, i, x in zip("ab", inits, tickets)]))
        (d / "answer_keys.json").write_text(json.dumps({"a": {"k": key}, "b": {"k": 1}}))
        return str(d)
    old = pool("old", [None, None], ["x", "x"], 1)
    assert corrected_worlds(old, pool("text", [None, None], ["x", "y"], 1)) == set()
    assert corrected_worlds(old, pool("init", [None, {"keep": 1}], ["x", "x"], 1)) == {"b"}
    assert corrected_worlds(old, pool("key", [None, None], ["x", "x"], 2)) == {"a"}
    main = {"ad": without_attempts(_record("ad", _attempt(True, note="old"))), "an": _record("an", _attempt(True, note="old"))}
    demo = {t: select(r["attempts"], "full") is not None for t, r in main.items()}
    assert demo == {"ad": False, "an": True} and "ad" in retry_ids(demo, IDS, KEYS, set())
    for good in (True, False):        # whatever the second try brings, nothing old comes back
        out = {r["task_id"]: r for r in merge(main.values(), {"ad": _record("ad", _attempt(good, note="new"))}, [], KEYS, IDS, set())}
        assert [a["note"] for a in out["ad"]["attempts"]] == ["new"] and out["ad"]["generation"]["usable"] == good


def test_coverage_counts_pairs_and_never_plans_for_the_test():
    keys = {**KEYS, "sd": _key("s", "manipulated"), "sn": _key("s", "twin"), "ed": _key("e", "manipulated", ("wrong_argument",)),
            "en": _key("e", "twin", ())}
    splits = {"sft_train": [*IDS, "ed", "en"], "sft_spare": ["sd", "sn"]}
    demo = {t: t not in ("bd", "cd", "ed") for t in keys}
    planned, kept = count(demo, keys, splits)
    assert planned == {("t", ("transient",)): 3, ("t", ("wrong_argument",)): 1}
    assert kept == {("t", ("transient",)): 2}               # a and the replacement s
    assert gaps(planned, kept) == [{"template": "t", "recipes": ["transient"], "n": 1}, {"template": "t", "recipes": ["wrong_argument"], "n": 1}]
    test = Counter({("t", ("wrong_argument",)): 4, ("t", ("no_candidate",)): 2, ("t", ("stale_data",)): 7})
    text = report(planned, kept, test, {"stale_data"}, planned)
    assert "2 of 4 planned pairs" in text and "MISSING" in text
    assert "never planned for training: 2 tickets in 1 combinations" in text and "stale_data (7 test tickets)" in text


def test_replacements_are_new_and_of_the_wanted_kind(data_dir, tasks, keys):
    import yaml
    from sdg_pipeline.db_bahn import gen_tasks as gt
    splits = json.loads((data_dir / "split_tasks.json").read_text(encoding="utf-8"))
    cfg = yaml.safe_load(gt.CONFIG.read_text(encoding="utf-8"))
    want = [{"template": "t_info_arrival", "recipes": ["transient"], "n": 2}, {"template": "t_info_batch_phantom", "recipes": ["rejected_proposal"], "n": 1},
            {"template": "t_info_arrival", "recipes": ["no_candidate"], "n": 1}]      # the last one cannot exist
    args = (42, data_dir / "db.json", want, keys, {t["ticket"] for t in tasks.values()}, [], cfg)
    made, left = spare_pairs(*args)
    assert len(made) == 6 and left == {("t_info_arrival", ("no_candidate",)): 1}
    assert not set(made) & set(keys) and not {t["ticket"] for t, *_ in made.values()} & {t["ticket"] for t in tasks.values()}
    got = Counter(cell(k) for _, k, role, _ in made.values() if role == "manipulated")
    assert got == {("t_info_arrival", ("transient",)): 2, ("t_info_batch_phantom", ("rejected_proposal",)): 1}
    # with all unused tickets taken the reserve of the ReAct comparison is next
    extra = frozenset(t for t in splits["sft_extra_clean"] if keys[t]["template"] == "t_info_arrival")
    known = {t["ticket"] for t, *_ in made.values()}
    assert spare_pairs(*args)[0].keys() == made.keys()       # reproducible
    everything = [{"template": "t_info_arrival", "recipes": ["transient"], "n": 500}]
    more, _ = spare_pairs(42, args[1], everything, keys, args[4] | known, [], cfg, extra)
    assert extra & set(more) and not (set(more) - extra) & set(keys)


def test_failed_answers_separate_the_phrase_from_the_behaviour():
    def run(text, **components):
        return {"finish_reason": "final_answer", "messages": [{"role": "assistant", "content": text}],
                "score": {"components": {"communicate": True, "db_match": True, **components}, "error": None}}
    task = {"id": "x", "ticket": "t", "evaluation_criteria": {"communicate_info": ["not changed"]}}
    out = Answers(3, set())
    out.add(task, [run("The crew was not changed."), run("The crew could not be updated.", communicate=False),
                   run("Done.", communicate=False, db_match=False)])
    text = out.text()
    assert '"not changed" missing in 2 of 3 answers, in 1 of them nothing else is wrong' in text
    assert "could not / cannot be 1" in text and "none of these 1" in text and "The crew could not" in text


def test_the_third_try_adds_to_the_second(tmp_path):
    files = [tmp_path / "2.jsonl", tmp_path / "3.jsonl"]
    files[0].write_text("".join(json.dumps(r) + "\n" for r in (_record("bd", _attempt(False), _attempt(False, "gated", 0)), _record("cd", _attempt(True)))) + '{"half a li')
    files[1].write_text(json.dumps(_record("bd", _attempt(False), _attempt(True, "gated", 0))) + "\n")
    tries = retried([str(f) for f in files])
    out = {r["task_id"]: r for r in merge([_record("bd", _attempt(False)), _record("cd", _attempt(False))], tries, [], KEYS, IDS, set())}
    bd = out["bd"]["attempts"]
    assert [a.get("round") for a in bd] == [None, 2, 2, 3, 3] and [a["parent"] for a in bd] == [None, None, 1, None, 3]
    assert out["bd"]["generation"]["best"] == 4 == select(bd, "full") and out["cd"]["generation"]["usable"]
    # a reworded pair: one side from each of the two tries, nothing from the main run
    tries = {"bd": tries["bd"], "bn": _record("bn", _attempt(True))}
    both = {r["task_id"]: r for r in merge([_record("bd", _attempt(True)), _record("bn", _attempt(True))], tries, [], KEYS, IDS, {"bd", "bn"})}
    assert len(both["bd"]["attempts"]) == 4 and both["bd"]["generation"]["usable"]


def test_the_third_try_begins_with_the_template_that_lacks_most():
    keys = {f"{t}{n}{s}": _key(f"{t}{n}", r, template=t) for t in "xy" for n in range(4) for s, r in (("d", "manipulated"), ("n", "twin"))}
    keys["lone"] = _key(None, "none", template="x")
    ids = sorted(keys)
    again = ["x0d", "x1d", "x1n", "x2d", "y0d", "y1d", "lone"]
    tried = {"x0d": True, "x2d": False}
    demo = {t: t not in again or tried.get(t, False) for t in ids}       # complete: x 2 of 4 (x0, x3), y 2 of 4
    order = rest(ids, keys, tried, demo, again)
    assert sorted(order) == ["lone", "x1d", "x1n", "x2d", "y0d", "y1d"]           # what has a demonstration does not run again
    assert order[:3] == ["x1d", "x1n", order[2]] and order[2][0] == "y" and order[-2:] == ["x2d", "lone"]
    assert order == rest(ids, keys, tried, demo, again)
    demo["y3d"] = False         # y now lacks more, so it comes first
    assert rest(ids, keys, tried, demo, again)[0][0] == "y"


def test_new_tickets_are_limited_per_template():
    gaps_ = [{"template": "a", "recipes": ["x"], "n": 9}, {"template": "a", "recipes": ["y"], "n": 1}, {"template": "a", "recipes": ["z"], "n": 4},
             {"template": "b", "recipes": ["x"], "n": 2}]
    assert [(x["template"], *x["recipes"], x["n"]) for x in capped(gaps_, 5)] == [("a", "x", 2), ("a", "z", 2), ("a", "y", 1), ("b", "x", 2)]
    assert capped(gaps_, 0) == gaps_ and capped([], 5) == []

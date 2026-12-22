"""LM judge and its validation against manual labels (evaluation/metrics/judge.py, labels.py; docs/metrics.md §4, §5)."""
import json
from collections import Counter

import pytest

from evaluation.metrics.items import QUESTIONS
from evaluation.metrics.judge import messages_for, parse_verdict, run
from evaluation.metrics.labels import agreement, in_page_order, kappa, page, sample_decided, sample_open, to_markdown
from evaluation.metrics.report import load_decisions


def _items(n, kind="plan"):
    return [{"id": f"{kind}{i}", "type": kind, "text": f"## Request\n{i}", "task_id": "t"} for i in range(n)]


@pytest.mark.parametrize("text, verdict", [
    ('Fine.\n{"reason": "ok", "verdict": "yes"}', "yes"), ('```json\n{"verdict": "No", "reason": "x"}\n```', "no"),
    ('{"verdict": "yes"} but then {"verdict": "no"}', "no"), ('<think>{"verdict": "yes"}</think>', None),
    ('{"verdict": "maybe"}', None), ("yes", None), ("", None)])
def test_only_a_clear_last_verdict_counts(text, verdict):
    assert parse_verdict(text)[0] == verdict


def test_the_judge_sees_question_and_rules_but_not_the_task_id():
    msgs = messages_for({**_items(1)[0], "task_id": "t_action_secret"}, "RULES")
    assert "RULES" in msgs[0]["content"] and QUESTIONS["plan"] in msgs[1]["content"]
    assert "t_action_secret" not in json.dumps(msgs)


def test_a_second_start_asks_only_what_is_open(tmp_path):
    out, asked = tmp_path / "d.jsonl", []

    def ask(messages):
        asked.append(messages[1]["content"])
        if "\n1\n" in asked[-1] and len(asked) <= 3:
            raise TimeoutError
        return "?" if "\n2\n" in asked[-1] and len(asked) <= 3 else '{"reason": "r", "verdict": "yes"}'
    assert run(_items(3), ask, "m", out, "P", 1) == {"asked": 3, "answered": 1, "unreadable": 1, "failed": 1}
    assert load_decisions(out) == {"plan0": "yes"}
    assert run(_items(3), ask, "m", out, "P", 1)["asked"] == 2
    assert set(load_decisions(out)) == {"plan0", "plan1", "plan2"}
    for model, policy, settings in (("other", "P", ""), ("m", "changed", ""), ("m", "P", "high")):
        with pytest.raises(SystemExit):
            run(_items(3), ask, model, out, policy, 1, settings)


def _cases(kind, **count):
    """yes_a=5: five cases with the verdict yes from run a"""
    return [{**i, "id": f"{kind}-{name}-{i['id']}", "rule": name[:-2].strip("_"), "run": name[-1], "cluster": f"c{n % 7}"}
            for name, c in count.items() for n, i in enumerate(_items(c, kind))]


def test_set_a_is_balanced_over_measure_model_and_verdict():
    items = _cases("plan", yes_a=200, yes_b=100, no_a=3, no_b=40) + _cases("step", yes_a=900, no_b=30) + _cases("revision", yes_a=4)
    chosen = sample_decided(items + items[:10], 50)
    count = Counter((i["type"], i["rule"], i["run"]) for i in chosen)
    assert len({i["id"] for i in chosen}) == 50 and sum(c for (t, *_), c in count.items() if t == "revision") == 4
    assert count["plan", "no", "a"] == 3 and count["plan", "no", "b"] in (6, 7) and count["step", "no", "b"] in (11, 12)
    assert max(Counter(i["cluster"] for i in chosen if i["type"] == "plan" and i["run"] == "b").values()) <= 3
    assert chosen == sample_decided(items[::-1], 50)


def test_set_b_is_balanced_over_the_answers_of_the_judge():
    items = [{**i, "rule": "", "run": "a", "cluster": i["id"]} for i in _items(60)]
    judge = {i["id"]: "no" if n < 10 else "yes" for n, i in enumerate(items[:50])}      # ten questions without an answer
    chosen = sample_open(items, judge, 16)
    assert Counter(judge[i["id"]] for i in chosen) == {"yes": 8, "no": 8}


def test_the_page_tells_neither_set_nor_model_nor_verdict():
    items = in_page_order(_cases("plan", yes_a=3, no_b=3))
    html = page([{**i, "id": f"x{n}", "run": "secret-model", "rule": "secret-rule"} for n, i in enumerate(items)])
    assert "secret" not in html


def test_the_page_cannot_be_broken_by_model_text():
    html = page([{"id": "a", "type": "plan", "text": "## Plan\n</script><script>alert(1)</script>"}])
    assert "<script>alert(1)" not in html and html.count("</script>") == 2


def test_agreement_per_set_measure_and_direction():
    rules = ["yes"] * 5 + ["no"] * 5
    key = [{"set": "A", "id": f"a{n}", "type": "plan", "rule": r} for n, r in enumerate(rules)] + \
          [{"set": "B", "id": f"b{n}", "type": "step", "rule": ""} for n in range(4)]
    labels = [{"id": f"a{n}", "label": v} for n, v in enumerate(["yes"] * 4 + ["no"] * 6)] + \
             [{"id": "b0", "label": "yes"}, {"id": "b1", "label": "unsure"}, {"id": "b2", "label": "yes"}]
    judge = {**{f"a{n}": r for n, r in enumerate(rules)}, "b0": "no", "b1": "yes"}
    out = agreement(labels, key, judge)
    a, b = out["A"], out["B"]
    assert (a["labelled"], b["labelled"], b["not_sure"], b["without_judge_answer"]) == (10, 3, 1, 2)
    assert a["rules"]["plan"]["agreement"] == 0.9 and a["rules"]["plan"]["kappa"] == pytest.approx(0.8)
    assert (a["rules"]["all"]["too_lenient"], a["rules"]["all"]["too_strict"]) == (1, 0)
    assert a["judge_against_rules"]["all"]["agreement"] == 1 and "rules" not in b
    assert b["judge"]["step"]["n"] == 1 and b["judge"]["step"]["too_strict"] == 1
    assert a["rules"]["all"]["ci95"] == pytest.approx([0.596, 0.982], abs=0.001)
    text = to_markdown(out)
    assert "rules on set A: at least 90% agreement with the manual labels. Reached (90% of 10" in text
    assert "judge on set B: at least 80% agreement with the manual labels. Missed (0% of 1" in text
    assert kappa([("yes", "yes")] * 3) is None
    with pytest.raises(SystemExit, match="key file"):
        agreement([{"id": "zz", "label": "yes"}], key, judge)

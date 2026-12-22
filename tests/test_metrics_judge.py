"""LM judge and its validation against manual labels (evaluation/metrics/judge.py, labels.py; docs/metrics.md §4)."""
import json

import pytest

from evaluation.metrics.items import QUESTIONS
from evaluation.metrics.judge import messages_for, parse_verdict, run
from evaluation.metrics.labels import TYPES, agreement, kappa, page, sample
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


def test_the_sample_is_balanced_and_reproducible():
    items = _items(200) + _items(50, "revision") + _items(5, "step") + _items(40, "self_caused")
    chosen = sample(items + items[:10], 120)
    count = {t: sum(i["type"] == t for i in chosen) for t in TYPES}
    assert count["step"] == 5 and sum(count.values()) == 120 and len({i["id"] for i in chosen}) == 120
    assert max(count["plan"], count["revision"], count["self_caused"]) - 38 <= 1
    assert chosen == sample(items[::-1], 120)


def test_the_page_cannot_be_broken_by_model_text():
    html = page([{"id": "a", "type": "plan", "text": "## Plan\n</script><script>alert(1)</script>"}])
    assert "<script>alert(1)" not in html and html.count("</script>") == 2


def test_agreement_and_kappa():
    labels = [{"id": f"i{n}", "type": "plan", "label": v} for n, v in enumerate(["yes"] * 5 + ["no"] * 5 + ["unsure"])]
    judge = [{"id": f"i{n}", "verdict": v} for n, v in enumerate(["yes"] * 4 + ["no"] * 5 + ["yes"])]
    out = agreement(labels, judge + [{"id": "x", "verdict": None}])
    assert out["not_sure"] == 1 and out["without_judge_answer"] == 0 and "step" not in out
    assert out["all"]["agreement"] == 0.8 and out["all"]["kappa"] == pytest.approx(0.6)
    assert (out["plan"]["judge_too_lenient"], out["plan"]["judge_too_strict"]) == (1, 1)
    assert out["all"]["ci95"] == pytest.approx([0.490, 0.943], abs=0.001)
    assert kappa([("yes", "yes")] * 3) is None

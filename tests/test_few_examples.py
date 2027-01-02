"""The comparison with few demonstrations (docs/few-examples.md): the small sets, the table and the wait for the queue of the main runs."""
import json
import os
import random
import subprocess
from collections import Counter
from pathlib import Path

import pytest

from data_pipeline.build_few_sft import build, draw, quota
from data_pipeline.follow_up_runs import NOTE_HEAD
from ops.lib import few_stats

REPO = Path(__file__).resolve().parents[1]
SIZES, SEEDS = (32, 64), (42, 43, 44)


def row(ticket, variant, template, role, pair, **meta):
    text = f"Ticket {pair}." + (f"{NOTE_HEAD}\nYour first message is the plan." if variant == "full" else "")
    return {"messages": [{"role": "system", "content": variant}, {"role": "user", "content": text}, {"role": "assistant", "content": variant}],
            "tools": [], "_meta": {"task_id": ticket, "part": 1, "parts": 1, "template": template, "pair_id": pair, "twin_role": role, **meta}}


def parts(n_pairs=150, lost=()):
    """Template A has three times as many pairs as B; `lost` tickets are missing in the ReAct set."""
    out = {v: {"train": [], "val": []} for v in ("full", "react_twins")}
    for i in range(n_pairs):
        for side, role in (("__dev", "manipulated"), ("", "twin")):
            for v in out:
                if v == "full" or f"p{i}{side}" not in lost:
                    out[v]["val" if i >= n_pairs - 4 else "train"].append(row(f"p{i}{side}", v, "A" if i % 4 else "B", role, f"p{i}"))
    return out


def keys(ps):
    return {r["_meta"]["task_id"]: {"deviations": [{"kind": "failure"}] if r["_meta"]["twin_role"] == "manipulated" else []} for p in ps["full"].values() for r in p}


def test_both_formats_see_the_same_whole_pairs_in_the_same_order():
    ps = parts(lost={"p3", "p8__dev"})
    sets, manifests = build(ps, keys(ps), SIZES, SEEDS)
    assert set(sets) == {f"n{n}_s{s}" for n in SIZES for s in SEEDS}
    for name, v in sets.items():
        ids = {k: [r["_meta"]["task_id"] for r in v[k]["train"]] for k in v}
        assert ids["full"] == ids["react_twins"] == manifests[name]["ids"] and len(set(ids["full"])) == manifests[name]["tickets"]
        assert {r["messages"][0]["content"] for r in v["react_twins"]["train"]} == {"react_twins"}
        assert set(Counter(r["_meta"]["pair_id"] for r in v["full"]["train"]).values()) == {2}
        assert not {"p3", "p3__dev", "p8", "p8__dev"} & set(ids["full"])
        assert manifests[name]["deviation_kinds"] == {"failure": manifests[name]["tickets"] // 2}
        assert [r["_meta"]["task_id"] for r in v["full"]["val"]] == [r["_meta"]["task_id"] for r in v["react_twins"]["val"]] and len(v["full"]["val"]) == 8


def test_small_sets_are_nested_and_seeds_are_separate():
    pairs = {f"p{i}": "A" if i % 4 else "B" for i in range(150)}
    d = {k: set(v) for k, v in draw(pairs, SIZES, SEEDS).items()}
    assert all(d[32, s] < d[64, s] for s in SEEDS) and len(d[64, 42] | d[64, 43] | d[64, 44]) == 3 * 32
    assert Counter(pairs[p] for p in d[32, 42]) == {"A": 12, "B": 4}
    shuffled = random.Random(1).sample(sorted(pairs), len(pairs))
    assert draw({p: pairs[p] for p in shuffled}, SIZES, SEEDS) == draw(pairs, SIZES, SEEDS)


def test_quota_is_proportional_and_complete():
    q = quota({"a": 119, "b": 39, "c": 60}, 128)
    assert sum(q.values()) == 128 and all(abs(q[t] - 128 * n / 218) < 1 for t, n in (("a", 119), ("b", 39), ("c", 60)))


def test_what_would_make_the_comparison_unfair_is_refused():
    ps = parts()
    twice = {**ps, "full": {**ps["full"], "train": ps["full"]["train"] + [ps["full"]["train"][0]]}}
    with pytest.raises(SystemExit, match="more than one row"):
        build(twice, keys(ps), SIZES, SEEDS)
    other = json.loads(json.dumps(ps))
    other["react_twins"]["train"][0]["messages"][1]["content"] = "Another ticket."
    with pytest.raises(SystemExit, match="show another ticket"):
        build(other, keys(ps), SIZES, SEEDS)
    with pytest.raises(SystemExit, match="too few shared pairs"):
        build(ps, keys(ps), (32, 128), SEEDS)
    with pytest.raises(SystemExit, match="multiples of 16"):
        draw({"p": "A"}, (250,), SEEDS)


def test_verdict():
    v = few_stats.verdict
    assert v(0.08, 0.05, 0.11, [0.1, 0.02, 0.12]) == "PLANS AND CHECKS BETTER"
    assert v(-0.08, -0.11, -0.05, [-0.1, -0.02, -0.12]) == "REACT BETTER"
    assert v(0.08, 0.05, 0.11, [0.2, -0.01, 0.05]) == "OPEN"            # one seed disagrees
    assert v(0.03, 0.01, 0.045, [0.03, 0.03, 0.03]) == "NO RELEVANT DIFFERENCE"      # reliable but too small to matter
    assert v(0.04, 0.01, 0.07, [0.04, 0.04, 0.04]) == "OPEN"


def test_success_at_equal_tokens():
    assert few_stats.at_tokens([(1000, 0.4), (4000, 0.8)], 2000) == pytest.approx(0.6)
    assert few_stats.at_tokens([(1000, 0.4), (4000, 0.8)], 5000) is None


def finished_runs(tmp_path, solved):
    """20 dev pairs; every run solves its first `solved` tickets at the later checkpoint and fewer at the earlier one."""
    ks = {f"{i}{r}": {"pair_id": str(i), "twin_role": w, "deviations": d} for i in range(20) for r, w, d in (("a", "manipulated", [{"kind": "failure"}]), ("b", "twin", []))}
    (tmp_path / "answer_keys.json").write_text(json.dumps(ks))
    (tmp_path / "split_tasks.json").write_text(json.dumps({"dev": list(ks)}))
    for name, n in solved.items():
        (tmp_path / name).mkdir()
        for ep, k in ((2, n - 1), (4, n)):
            f = tmp_path / name / f"dev_ep{ep}.jsonl"
            f.write_text("".join(json.dumps({"task_id": t, "truncated": i == 0, "score": {"score": float(i < k), "combined_reward": float(i < k)}}) + "\n" for i, t in enumerate(ks)))
            Path(f"{f}.done").touch()
        (tmp_path / f"summary_{name}.txt").write_text("SFT\nfinished 10 Jan 12:00\n")
    for n in few_stats.SIZES:
        for s in few_stats.SEEDS:
            (tmp_path / f"n{n}_s{s}").mkdir()
            (tmp_path / f"n{n}_s{s}/tokens.json").write_text(json.dumps({
                "full_train": {"trained_tokens": 2000 * n, "tokens": 10000 * n, "traces": n, "length_median": 1, "length_max": 2},
                "react_twins_train": {"trained_tokens": 1000 * n, "tokens": 8000 * n, "traces": n, "length_median": 1, "length_max": 2}}))


def test_table(tmp_path, capsys):
    full, react = {256: 30, 1024: 36}, {256: 20, 1024: 36}
    finished_runs(tmp_path, {f"{v}_n{n}_s{s}": r[n] for v, r in (("full", full), ("react_twins", react)) for n in (256, 1024) for s in (42, 43, 44)})
    few_stats.result(tmp_path, tmp_path, tmp_path)
    out = capsys.readouterr().out
    first, second = out.split("== 1024")[0], out.split("== 1024")[1]
    assert "plans and checks 75.0%, ReAct 50.0%, lead +25.0 points" in first and "-> PLANS AND CHECKS BETTER" in first
    assert "-> NO RELEVANT DIFFERENCE" in second
    assert "ReAct with as many tokens: 70.0%" in second          # halfway between 50% and 90%
    assert "all tickets for training; seeds with both formats: none yet" in second
    few_stats.show_tokens(tmp_path)
    assert "trained_tokens: plans and checks have 2.00 times as many" in capsys.readouterr().out


def test_no_verdict_before_all_seeds(tmp_path, capsys):
    finished_runs(tmp_path, {f"{v}_n256_s42": n for v, n in (("full", 30), ("react_twins", 20))})
    few_stats.result(tmp_path, tmp_path, tmp_path)
    assert "no verdict before all 3 seeds" in (out := capsys.readouterr().out) and "BETTER" not in out


@pytest.mark.parametrize("last, locked, over", [("10 Jan 12:00 QUEUE DONE", None, True), ("10 Jan 12:00 QUEUE ENDED, not finished: x", None, True),
                                                ("10 Jan 12:00 react_clean_s42: started", None, False),        # the machine was restarted in the middle
                                                ("10 Jan 12:00 QUEUE ENDED", ".lock_queue", False), ("10 Jan 12:00 QUEUE ENDED", ".lock_takeover", False), ("", None, False)])
def test_nothing_starts_before_the_main_queue_is_over(tmp_path, last, locked, over):
    (tmp_path / "queue.txt").write_text(last + "\n")
    script = (REPO / "ops/few_examples.sh").read_text(encoding="utf-8")
    function = script[script.index("queue_over() {"):script.index('if [ -z "${NO_WAIT:-}" ]')]
    hold = f'exec 5>"$RL/{locked}"; flock -n 5; ' if locked else ""
    r = subprocess.run(["bash", "-c", hold + function + "queue_over"], env={**os.environ, "RL": str(tmp_path)})
    assert (r.returncode == 0) == over

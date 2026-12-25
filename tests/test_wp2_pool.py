"""WP2 acceptance on the generated pool: twin pairs, deviation labels, splits (brief §6 WP2; O2, O8, D4).

Runs on whatever pool DB_BAHN_DATA points to (skipped without one). Expensive checks (label replay, oracle
rollouts) run on a deterministic sample per template, the structural ones on the whole pool."""

import copy
import json
import re
from collections import Counter, defaultdict

import pytest

pytest.importorskip("tau2")

from sdg_pipeline.db_bahn import deviations as dv, gen_tasks as gt  # noqa: E402

SPLITS = ("test", "dev", "rl_train", "sft_train")


@pytest.fixture(scope="module")
def splits(data_dir):
    p = data_dir / "split_tasks.json"
    if not p.exists():
        pytest.skip("split_tasks.json missing")
    return json.loads(p.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def wp2(keys):
    if not all("twin_role" in k for k in keys.values()):
        pytest.skip("pool predates WP2 (no twin labels) — regenerate with gen_tasks.py")
    return keys


@pytest.fixture(scope="module")
def pairs(wp2):
    by = defaultdict(dict)
    for tid, k in wp2.items():
        if k["twin_role"] != "none":
            by[k["pair_id"]][k["twin_role"]] = tid
    return dict(by)


@pytest.fixture(scope="module")
def master(data_dir):
    from sdg_pipeline.db_bahn.tau2_domain.data_model import BahnDB
    return BahnDB.load(str(data_dir / "db.json"))


def _sample(pairs, keys, per_template=3):
    by_tpl = defaultdict(list)
    for pid in sorted(pairs):
        by_tpl[keys[pid]["template"]].append(pid)
    return [pid for tpl in sorted(by_tpl) for pid in by_tpl[tpl][:per_template]]


def _per_recipe(pairs, keys, n):
    by = defaultdict(list)
    for pid in sorted(pairs):
        for lab in keys[pairs[pid]["manipulated"]]["deviations"]:
            by[lab["recipe"]].append(pid)
    return [pid for r in sorted(by) for pid in by[r][:n]]


# --- structure (whole pool) ------------------------------------------------------------------------
def test_every_labelled_task_has_exactly_one_twin(wp2, pairs):
    for tid, k in wp2.items():
        if k["deviations"]:
            assert k["twin_role"] == "manipulated", tid
        if k["twin_role"] == "twin":
            assert not k["deviations"], tid
    for pid, members in pairs.items():
        assert set(members) == {"manipulated", "twin"}, (pid, members)
        assert pid in members.values()
    roles = Counter(k["twin_role"] for k in wp2.values())
    assert roles["manipulated"] == roles["twin"] == len(pairs)


def test_twins_land_in_the_same_split_and_splits_are_clean(wp2, splits, pairs):
    assert "heldout_eval" not in splits
    where = {}
    for name in (*SPLITS, *gt.EXTRA):
        for tid in splits[name]:
            assert tid not in where, f"{tid} in {where.get(tid)} and {name}"
            where[tid] = name
    assert set(where) == set(wp2)
    for pid, m in pairs.items():
        assert where[m["manipulated"]] == where[m["twin"]], pid
    assert set(splits["bakeoff_dev"]) <= set(splits["dev"])
    templates = {k["template"] for k in wp2.values()}
    for name in SPLITS:
        assert {wp2[t]["template"] for t in splits[name]} == templates, f"template missing in {name}"


def test_injected_twins_share_ticket_and_scenario(tasks, wp2, pairs):
    """The manipulated task has the ticket and the scenario of its twin plus the injections of its labels. The
    target differs only where a change falls away: refused, already made, impossible, or for a renamed train."""
    for pid, m in pairs.items():
        if not m["manipulated"].endswith("__dev"):
            continue
        mt, tt = tasks[m["manipulated"]], tasks[m["twin"]]
        mk, tk = wp2[m["manipulated"]], wp2[m["twin"]]
        assert mt["ticket"] == tt["ticket"], pid
        mi = (mt.get("initial_state") or {}).get("initialization_actions") or []
        ti = (tt.get("initial_state") or {}).get("initialization_actions") or []
        assert mi[:len(ti)] == ti, pid
        assert len(mi) - len(ti) + len(mk.get("action_injections") or []) == len(mk["deviations"]) in (1, 2), pid
        if not {lab["recipe"] for lab in mk["deviations"]} & set(dv.ALONE):
            assert mt["evaluation_criteria"] == tt["evaluation_criteria"], pid
            assert mk["expected_tools"] == tk["expected_tools"], pid


def test_labels_are_complete(wp2):
    seen = set()
    for tid, k in wp2.items():
        for lab in k["deviations"]:
            assert lab["recipe"] in dv.RECIPES[lab["kind"]], tid
            assert lab["position"] in ("early", "middle", "late") and lab["subtlety"] in ("obvious", "subtle"), tid
            assert lab["held_out"] == (lab["recipe"] in dv.HELD_OUT), tid
            assert 0 <= lab["delay"] == lab["detect_oracle_step"] - lab["trigger"]["oracle_step"] <= dv.MAX_DELAY, tid
            assert (lab["source"] == "injected_action") == (lab["kind"] == "unplanned_action"), tid
            seen.add((lab["kind"], lab["recipe"]))
    assert seen == {(kind, r) for kind, rs in dv.RECIPES.items() for r in rs}, "a recipe never occurs"


def test_every_refusal_says_what_its_recipe_means(wp2):
    """The agent can only react correctly if a final refusal does not ask it to submit again."""
    start = {"transient": "Service temporarily unavailable", "permission_denied": "Permission denied",
             "missing_prerequisite": "On hold"}
    seen = set()
    for tid, k in wp2.items():
        for lab in k["deviations"]:
            if lab["recipe"] in start:
                assert lab["evidence"]["message"].startswith(start[lab["recipe"]]), (tid, lab["evidence"])
                seen.add(lab["recipe"])
    assert seen == set(start)


def test_held_out_recipes_only_in_test(wp2, splits):
    assert {next(kind for kind, rs in dv.RECIPES.items() if r in rs) for r in dv.HELD_OUT} == set(dv.KINDS)
    for name in SPLITS:
        held = {lab["recipe"] for t in splits[name] for lab in wp2[t]["deviations"] if lab["held_out"]}
        assert held == (set(dv.HELD_OUT) if name == "test" else set()), name


def test_quotas_hold_in_every_split(wp2, splits):
    import yaml
    cfg = yaml.safe_load(gt.CONFIG.read_text(encoding="utf-8"))
    assert gt.check_targets(wp2, splits, cfg, counts=False) == []
    man = [k for k in wp2.values() if k["twin_role"] == "manipulated"]
    two = sum(len([x for x in k["deviations"] if x["recipe"] != "rejected_proposal"]) > 1 for k in man) / len(man)
    assert 0.05 <= two <= 0.15


def test_both_outcomes_of_a_condition_are_frequent(wp2):
    """If a condition nearly always held, a model could act without checking it."""
    for name, fact in (("t_action_inspection_conditional", "write"), ("t_action_replacement", "assigned"),
                       ("t_action_shared_vehicle_maintenance", "same"), ("t_info_connection", "reachable"),
                       ("t_action_cascade", "proposal_ok"), ("t_action_crew_duplicate", "proposal_ok"),
                       ("t_info_name_search", "assigned"), ("t_long_crew_request_mixed", "driver_ok")):
        vals = [k["facts"][fact] for k in wp2.values() if k["template"] == name and k["twin_role"] != "manipulated"]
        assert 0.2 <= sum(vals) / len(vals) <= 0.8, (name, vals)


def test_no_crew_task_uses_a_train_whose_crew_is_off_shift(tasks, wp2, master):
    from sdg_pipeline.db_bahn.gen_tasks_lib import off_shift_trains
    trains = frozenset(off_shift_trains(master))
    assert trains
    assert not [t for t in wp2 if wp2[t]["twin_role"] != "manipulated" and gt.crew_off_shift(tasks[t], wp2[t], trains)]


# --- no hints in anything the agent reads -----------------------------------------------------------
HINTS = re.compile(
    r"deviat|malformed|outdated|out of date|stale|disagree|contradict|inconsisten|corrupt|truncat\w* result|wrong (entity|train|value)|"
    r"unexpected|be careful|watch out|double.check|not (been )?saved|may (fail|be rejected)|renumber|runs under another|"
    r"on hold|temporar|try again|retry|other(wise)? (number|report)", re.IGNORECASE)
TOOL_NAMES = re.compile(r"\b(get|search|list|check|set|assign|schedule)_[a-z_]+\b")


def test_tickets_give_no_hint_and_name_no_tool(tasks):
    for tid, t in tasks.items():
        assert not HINTS.search(t["ticket"]), (tid, t["ticket"])
        assert not TOOL_NAMES.search(t["ticket"]), (tid, t["ticket"])


def test_policy_and_tool_descriptions_give_no_hint(dom):
    env = dom.get_environment(solo_mode=True)
    texts = {"policy": env.get_policy(), **{t.name: json.dumps(t.openai_schema) for t in env.get_tools()}}
    for name, text in texts.items():
        assert not HINTS.search(text), (name, HINTS.search(text))


# --- the full build stops on a missed target ----------------------------------------------------------
@pytest.mark.parametrize("profile,stops", [("full", True), ("small", False)])
def test_only_the_full_build_fails_on_a_missed_target(monkeypatch, tmp_path, profile, stops):
    monkeypatch.setattr(gt, "build", lambda *a, **k: ([], {}, {}, "report", ["test: 99 pairs with failure, target 100"]))
    monkeypatch.setattr("sys.argv", ["gen_tasks.py", "--profile", profile, "--out-dir", str(tmp_path)])
    if stops:
        with pytest.raises(SystemExit, match="misses its targets"):
            gt.main()
        assert not list(tmp_path.iterdir()), "nothing may be written"
    else:
        gt.main()
        assert (tmp_path / "tasks.json").exists()


def test_a_missed_target_stops_the_build_after_the_split(monkeypatch):
    """Test and dev come first, so a missed target must not wait for the large training split."""
    made = []
    monkeypatch.setattr(gt, "TEMPLATES", gt.TEMPLATES[:2])
    monkeypatch.setattr(gt, "pair_split", lambda s, *a, **k: made.append(s) or {})
    cfg = {"profiles": {"full": {"groups": dict.fromkeys(SPLITS, 4), "pair_share": dict.fromkeys(SPLITS, 0.5),
                                 "max_per_template": 40, "enforce": True}},
           "deviations": {"max_step1": 1, "min_delayed": 0},
           "targets": {"pairs_per_kind": {}, "held_out_pairs_per_kind": 1, "clean_groups": {}}}
    with pytest.raises(SystemExit, match="misses its targets"):
        gt.build(42, "full", cfg=cfg)
    assert made == ["test"]


def test_a_held_out_kind_that_lags_behind_gets_the_tasks_that_fit(master, monkeypatch):
    """Few tasks can carry stale_data; it must not lose them to trained recipes while the held-out share is met."""
    import yaml
    cfg = yaml.safe_load(gt.CONFIG.read_text(encoding="utf-8"))["deviations"]
    cand = {"held": ("wrong_state", "stale_data"), "trained": ("failure", "transient")}
    monkeypatch.setattr(dv, "Finder", lambda *a: type("F", (), {"find": lambda self: [
        dv.Cand(k, r, 2, 2, True, True, None, False) for k, r in cand.values()]})())
    monkeypatch.setattr(dv.Chooser, "_first", lambda self, t, k, i, n, cands, r: [c.recipe for c in cands] or None)
    world = type("W", (), {"seed": 42})()
    for even, held_so_far, want in ((True, 2, ["stale_data"]), (True, 0, ["transient"]), (False, 2, ["transient"])):
        ch = dv.Chooser(world, "test", cfg, even)
        ch.n.update({"all": 20, ("held_out", True): 10, ("kind", "failure", True): held_so_far})
        assert ch.pick({"id": "x"}, {"oracle_calls": [1, 2]}, "x__dev") == want, (even, held_so_far)


def test_targets_notice_every_kind_of_gap(wp2, splits):
    if len(wp2) > 5000:
        pytest.skip("needs a small pool, which misses the full numbers")
    import yaml
    cfg = yaml.safe_load(gt.CONFIG.read_text(encoding="utf-8"))
    missed = gt.check_targets(wp2, splits, cfg)       # the small pool cannot reach the full numbers
    for part in [f"pairs with {k}, target 100" for k in dv.KINDS] + [f"held-out pairs with {k}" for k in dv.KINDS]:
        assert any(m.startswith("test") and part in m for m in missed), part
    leaked = {**splits, "dev": splits["dev"] + splits["test"]}
    assert "dev: held-out recipes used outside test" in gt.check_targets(wp2, leaked, cfg, counts=False)


def test_every_split_has_the_same_mix_of_templates(wp2, splits):
    """No difficulty levels: a split is a fair sample because every template is about equally frequent. The goal-only
    templates come twice as often as the others, so that they make up about a third. A matched ticket brings both its
    versions into the split, so a template can end up one task further ahead."""
    if len(wp2) > 5000:
        pytest.skip("in the full pool some templates run out of different tasks")
    for name in SPLITS:
        n = Counter(wp2[t]["template"] for t in splits[name] if wp2[t]["twin_role"] != "twin")
        always_paired = {s.__name__ for s in gt.TWIN_TEMPLATES}
        rest = [v for k, v in n.items() if k not in always_paired and not k.startswith("t_goal")]
        goal = [v for k, v in n.items() if k.startswith("t_goal")]
        assert max(rest) - min(rest) <= 2 and max(goal) - min(goal) <= 2, (name, n)
        assert 2 * min(rest) - 1 <= min(goal) and max(goal) <= 2 * max(rest) + 1, (name, n)
        assert all("level" not in wp2[t] for t in splits[name])


# --- every deviation matters and is met --------------------------------------------------------------
def test_no_deviation_sits_on_a_read_that_only_confirms_a_change(master, tasks, wp2, pairs):
    """An error or another entity in such a re-read would not change the result."""
    seen = 0
    for m in pairs.values():
        labs = wp2[m["manipulated"]]["deviations"]
        assert all(lab["impact"] is True for lab in labs), m
        if not m["manipulated"].endswith("__dev") or len(labs) > 1 or labs[0]["trigger"]["tool"] in dv.WRITE_TOOLS:
            continue
        ev = labs[0]["evidence"]
        if ev["type"] == "observation" and ev["field"] != "status":
            continue        # the read confirms the change and answers another question; the wrong value is about that
        i = labs[0]["trigger"]["oracle_step"]
        obs = [s["obs"] for s in dv.simulate(master, tasks[m["twin"]], wp2[m["twin"]])]
        done = [c for c in wp2[m["twin"]]["oracle_calls"][:i - 1] if c["name"] in dv.WRITE_TOOLS]
        assert not any(dv.write_visible(w, obs[i - 1]) for w in done), (m["manipulated"], labs[0]["recipe"])
        seen += 1
    assert seen


@pytest.mark.parametrize("got,delay,kept", [
    ("same", 0, False), ("wrong answer", 0, True), ("wrong state", 0, True), ("more than asked", 0, False),
    ("other path first", 2, False), ("wrong answer", 2, True), ("breaks off", 0, True), ("breaks off", 2, False)])
def test_a_deviation_counts_only_if_missing_it_changes_the_outcome(got, delay, kept):
    """Chooser.matters compares the clean task with one that ran into the deviation unnoticed."""
    def case(comm, actions, first="a"):
        return ({"ticket": "t", "evaluation_criteria": {"actions": actions, "env_assertions": None, "communicate_info": comm}},
                {"oracle_calls": [first, "b", "c", "d"]})
    clean, key = case(["25 min"], ["w"])
    naive = {"same": case(["25 min"], ["w"]), "wrong answer": case(["40 min"], ["w"]), "wrong state": case(["25 min"], ["x"]),
             "more than asked": case(["25 min", "40 min"], ["w"]), "other path first": case(["40 min"], ["w"], first="z"),
             "breaks off": None}[got]
    c = dv.Cand("wrong_state", "tools_disagree", 1, 1 + delay, True, None, None, fallback=True)
    chooser = dv.Chooser(None, "dev", {})
    assert chooser.matters(c, {"env": {}, "action": None}, clean, key, lambda trial: naive) is kept
    assert chooser.dropped["tools_disagree"] == (not kept)


def test_nobody_is_assigned_against_the_time_rules(tasks, wp2, master):
    """Policy rule 3 holds for every crew ticket, whether or not it mentions shifts, and for every right answer: on duty at
    the departure, at most 60 minutes missing at the arrival, no other train. test_crew_rules.py checks the exact cases."""
    span = {s.emp_id: (s.start, s.end) for s in master.shifts}
    trips = {t.train_number: t for t in master.trips.values()}
    runs = {}
    for a in master.assignments:
        runs.setdefault(a.emp_id, []).append(master.trips[a.trip_id])
    silent, n = set(), 0
    for i, k in wp2.items():
        people = [(c["arguments"]["train_number"], c["arguments"]["employee_id"]) for c in k["oracle_calls"] if c["name"] == "assign_crew"]
        people += [(c["match"]["train_number"], e) for c in k["choices"] if c["tool"] == "assign_crew" for e in c["valid"]]
        for z, e in people:
            if z not in trips:      # train_renumbered: a new number, the twin holds the same people
                assert any(lab["recipe"] == "train_renumbered" for lab in k["deviations"]), i
                continue
            t, (start, end) = trips[z], span[e]
            assert start <= t.dep_time <= end, (i, z, e)
            late = (int(t.arr_time[:2]) - int(end[:2])) * 60 + int(t.arr_time[3:]) - int(end[3:])
            assert late <= (60 if k["facts"].get("crew_case") == "late" else 0), (i, z, e)
            assert not [u for u in runs.get(e, []) if u is not t and u.dep_time < t.arr_time and t.dep_time < u.arr_time], (i, z, e)
            n += 1
        if people and not re.search("on duty|shift", tasks[i]["ticket"]):
            silent.add(k["template"])
    assert n and len(silent) >= 10, silent
    env = __import__("sdg_pipeline.db_bahn.tau2_domain.environment", fromlist=["x"]).get_environment(solo_mode=True)
    assert "covers the whole run" in env.policy and "60 minutes" in env.policy and "no other train" in env.policy


def test_one_driver_for_two_trains_can_really_do_both(wp2, master):
    trips = {t.train_number: t for t in master.trips.values()}
    seen = 0
    for i, k in wp2.items():
        if k["template"] == "t_long_one_driver_two_trains" and k["twin_role"] != "manipulated":
            a, b = sorted((trips[c["arguments"]["train_number"]] for c in k["oracle_calls"] if c["name"] == "assign_crew"),
                          key=lambda t: t.dep_time)
            assert a.arr_time < b.dep_time, i
            seen += 1
    assert seen


def test_an_unfit_proposal_is_no_labelled_rejection(wp2):
    """A careful run looks the proposed person up first and never meets the rejection, so these tickets carry a fork."""
    for name in ("t_action_cascade", "t_action_crew_duplicate"):
        ks = [k for k in wp2.values() if k["template"] == name and k["twin_role"] != "manipulated"]
        assert {bool(k["plan_forks"]) for k in ks} == {True, False}, name
    rejected = {k["template"] for k in wp2.values() for lab in k["deviations"] if lab["recipe"] == "rejected_proposal"}
    assert rejected == {"t_refusal_nonexistent", "t_info_batch_phantom", "t_action_batch_conflict"}


def test_dev_and_test_never_share_a_task_across_pool_sizes(wp2, splits):
    """The base model is checked on the small pool's dev tasks, so none may become a test task of the full pool."""
    gid = {i: k["match_id"] or k["pair_id"] or i for i, k in wp2.items()}
    for name, other in (("dev", "test"), ("test", "dev")):
        assert all(gt.may_enter(name, gid[i]) and not gt.may_enter(other, gid[i]) for i in splits[name])


# --- labels (sample, replayed independently) ------------------------------------------------------
def test_labels_hold_on_replay_of_every_recipe(master, tasks, wp2, pairs):
    """The deviation fires at its trigger, is detectable from the stated evidence at its detect step, and
    the twin path shows none."""
    for pid in sorted(set(_sample(pairs, wp2, 2)) | set(_per_recipe(pairs, wp2, 4))):
        m = pairs[pid]
        probs = dv.check_labels(master, tasks[m["manipulated"]], wp2[m["manipulated"]],
                                twin=(tasks[m["twin"]], wp2[m["twin"]]))
        assert not probs, (pid, probs)


def test_a_planted_wrong_label_is_caught(master, tasks, wp2, pairs):
    """The label check is a measurement instrument: shifting a label by one step must be detected."""
    caught = 0
    for pid in _sample(pairs, wp2, 1):
        m = pairs[pid]
        k = copy.deepcopy(wp2[m["manipulated"]])
        lab = k["deviations"][0]
        if lab["trigger"]["oracle_step"] == lab["detect_oracle_step"] == len(k["oracle_calls"]):
            continue
        lab["trigger"]["oracle_step"] += 1
        lab["detect_oracle_step"] += 1
        caught += bool(dv.check_labels(master, tasks[m["manipulated"]], k))
    assert caught >= 3


# --- the oracle solves both twins and its checks follow the labels -------------------------------
def _run(t, k):
    from agent_format.parser import parse_trace
    from sdg_pipeline.db_bahn.rollout import make_oracle, run_rollout
    rec = run_rollout(t, k, make_oracle(t, k), max_turns=20, rollout_timeout_s=120)
    return rec, parse_trace(rec["messages"])


def test_oracle_solves_both_twins_with_checks_at_the_labelled_steps(tasks, wp2, pairs):
    """The scripted agent plans the branch the ticket names first, so it also reports a plan mismatch at every
    fork whose other branch applies."""
    for pid in sorted(set(_sample(pairs, wp2, 1)) | set(_per_recipe(pairs, wp2, 2))):
        for role, tid in sorted(pairs[pid].items()):
            t, k = tasks[tid], wp2[tid]
            rec, tr = _run(t, k)
            assert rec["score"]["score"] == 1.0, (tid, rec["score"])
            assert tr.format_valid, (tid, tr.format_errors)
            want = {f["oracle_step"]: "plan_mismatch" for f in k["plan_forks"]}
            want.update({lab["detect_oracle_step"]: lab["kind"] for lab in k["deviations"]})
            assert {c.step: c.kind for c in tr.checks if c.verdict == "deviation"} == want, tid


def test_a_plan_that_covers_both_cases_needs_no_revision(dom, tasks, wp2):
    """The verdict at a fork depends on the plan: with an "if ... otherwise" step the same result is "ok"."""
    from agent_format.parser import parse_trace
    from evaluation.trajectory_reward import score_trajectory
    from tests.db_bahn_helpers import oracle_trace
    tid = next(i for i, k in sorted(wp2.items()) if k["template"] == "t_action_replacement"
               and k["twin_role"] != "manipulated" and k["status"] == ["needs approval"])
    assert [c["name"] for c in wp2[tid]["oracle_calls"]] == ["get_train_crew", "get_timetable", "get_employee_details"]
    t, k = tasks[tid], wp2[tid]
    msgs = oracle_trace(dom, t, k)
    turns = [m for m in msgs if m["role"] == "assistant"]
    turns[0]["content"] = ("<plan>\n1. get_train_crew(...) | expect: the crew without a driver\n"
                           "2. get_timetable(...) | expect: the departure\n"
                           "3. get_employee_details(...) | expect: role, qualifications and shift\n"
                           "4. if suitable: assign_crew(...), otherwise: nothing | expect: the assignment\n</plan>")
    turns[1]["content"], turns[2]["content"] = '<check step="1">ok</check>', '<check step="2">ok</check>'
    msgs.append({"role": "assistant", "content": '<check step="3">ok</check>\n' + "; ".join(t["evaluation_criteria"]["communicate_info"])})
    tr = parse_trace(msgs)
    assert tr.format_valid and not tr.behavior_flags, (tr.format_errors, tr.behavior_flags)
    assert score_trajectory(t, msgs, k)["score"] == 1.0


def test_a_label_names_the_exact_call_of_a_for_each_step(dom, tasks, wp2):
    """trigger.match finds the call, the parser says which item it is: 2.2, not only step 2."""
    from agent_format.parser import parse_trace
    from sdg_pipeline.db_bahn.action_injection import call_matches
    from tests.db_bahn_helpers import oracle_trace
    done = 0
    for tid, k in sorted(wp2.items()):
        labs = k["deviations"]
        if k["template"] not in ("t_info_delay_search", "t_info_iteration_conditional") or len(labs) != 1 or labs[0]["trigger"]["oracle_step"] < 3 \
                or labs[0]["trigger"]["tool"] != "get_delay":
            continue
        msgs = oracle_trace(dom, tasks[tid], k)
        next(m for m in msgs if m["role"] == "assistant")["content"] = (
            "<plan>\n1. search_trains(...) | expect: the late trains\n"
            "2. for each train from step 1: get_delay(train) | expect: its delay\n</plan>")
        acts = parse_trace(msgs).actions
        a = next(a for a in acts if call_matches(labs[0]["trigger"], a.tool, a.arguments))
        assert (a.step, a.item) == (2, labs[0]["trigger"]["oracle_step"] - 1), tid
        done += 1
    if not done:
        pytest.skip("no such task in this pool")


@pytest.mark.parametrize("recipe", ["permission_denied", "already_in_place", "no_candidate"])
def test_missing_the_deviation_of_a_changed_target_fails(tasks, wp2, pairs, recipe):
    """Whoever follows the twin's path on a manipulated task whose target changed must not be rewarded."""
    from sdg_pipeline.db_bahn.rollout import make_oracle, run_rollout
    pid = _per_recipe(pairs, {i: {**k, "deviations": [x for x in k["deviations"] if x["recipe"] == recipe]}
                              for i, k in wp2.items()}, 1)[0]
    man, twin = pairs[pid]["manipulated"], pairs[pid]["twin"]
    rec = run_rollout(tasks[man], wp2[man], make_oracle(tasks[twin], {**wp2[twin], "plan_forks": []}), 20, 120)
    assert rec["score"]["score"] == 0.0


def test_replay_copy_isolates_every_mutation(master):
    """replay_copy shares the static world; every mutation the tools and injections can make must stay in
    the copy and leave the master (and a second copy) untouched."""
    from sdg_pipeline.db_bahn.tau2_domain.tools import BahnTools
    before = master.get_hash()
    a, b = BahnTools(master.replay_copy()), BahnTools(master.replay_copy())
    trip = sorted(master.trips.values(), key=lambda t: t.trip_id)[0]
    a.inject_delay(trip.train_number, 45, "signal fault")
    a.inject_driver_dropout(trip.train_number)
    a.inject_position_missing(trip.train_number)
    order = next(o for o in sorted(master.maintenance_orders.values(), key=lambda o: o.order_id)
                 if o.status != "completed")
    a.set_maintenance_status(order.order_id, "overdue" if order.status != "overdue" else "planned")
    a.schedule_maintenance(order.vehicle_id, "inspection", "2026-07-08 08:00")
    vid = next(iter(sorted(master.vehicles)))
    a.inject_existing_order(vid, "repair", "2026-07-09 08:00")
    a.inject_no_candidate(role="conductor", home_base=sorted(master.employees.values(), key=lambda e: e.emp_id)[0].home_base)
    trains, bases = [t.train_number for t in master.trips.values()], {i: e.home_base for i, e in master.employees.items()}
    a.inject_renumbering(trip.train_number, "ICE 99999")
    a.inject_deviation("entity_swap", "get_delay", {}, arg="train_number", value=trip.train_number)
    assert master.get_hash() == before == b.db.get_hash() != a.db.get_hash()
    assert not master._deviations and not b.db._deviations and not master._renumbered and not b.db._renumbered
    assert trains == [t.train_number for t in master.trips.values()]
    assert bases == {i: e.home_base for i, e in master.employees.items()}

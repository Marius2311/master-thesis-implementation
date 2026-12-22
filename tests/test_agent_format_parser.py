"""
tests/test_agent_format_parser.py
=================================
The trace parser is a measurement instrument (CLAUDE.md hard rule 4): it decides format validity (O3:
an invalid format scores 0 on the check signal) and feeds every planning and self-reflection metric. These
hand-written traces pin its behavior: well-formed episodes (sequential, parallel, revision, retry), tags
hidden in reasoning, and each malformed variant with the error code it must produce. Plain python3.
"""
import json

from agent_format.parser import format_validity, parse_trace

_ids = iter(range(10_000))


def A(content: str, *calls: tuple[str, dict]) -> dict:
    """An assistant turn; calls = (tool, arguments)."""
    m = {"role": "assistant", "content": content}
    if calls:
        m["tool_calls"] = [{"id": f"c{next(_ids)}", "type": "function",
                            "function": {"name": n, "arguments": json.dumps(a)}} for n, a in calls]
    return m


def episode(*turns) -> list[dict]:
    """Interleave assistant turns with tool results: each turn is (assistant, [observations])."""
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
    for item in turns:
        if isinstance(item, dict):
            msgs.append(item)
            continue
        a, observations = item
        msgs.append(a)
        for tc, obs in zip(a.get("tool_calls") or [], observations):
            msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": obs})
    return msgs


PLAN2 = """<plan>
1. get_delay(train_number="ICE 1") | expect: delay in minutes and a cause
2. get_train_position(train_number="ICE 1") | expect: the next stop
</plan>"""


def codes(findings) -> list[str]:
    return [f.code for f in findings]


# ----------------------------------------------------------------------------- well-formed episodes
def test_sequential_episode_is_valid_and_fully_structured():
    tr = parse_trace(episode(
        (A(PLAN2, ("get_delay", {"train_number": "ICE 1"})), ['{"delay_minutes": 0}']),
        (A('<check step="1">ok</check>', ("get_train_position", {"train_number": "ICE 1"})), ['{"next_stop": "Kassel"}']),
        A('<check step="2">ok</check>\nICE 1 is on time; next stop Kassel.'),
    ))
    assert tr.format_valid, tr.format_errors
    assert [s.expect for s in tr.plan] == ["delay in minutes and a cause", "the next stop"]
    assert [(a.step, a.tool) for a in tr.actions] == [(1, "get_delay"), (2, "get_train_position")]
    assert [(c.step, c.verdict) for c in tr.checks] == [(1, "ok"), (2, "ok")]
    assert tr.final_answer == "ICE 1 is on time; next stop Kassel."
    assert not tr.behavior_flags and not tr.revisions


def test_parallel_steps_get_one_check_each():
    tr = parse_trace(episode(
        (A(PLAN2, ("get_delay", {}), ("get_train_position", {})), ["{}", "{}"]),
        A('<check step="1">ok</check><check step="2">ok</check> Done.'),
    ))
    assert tr.format_valid, tr.format_errors
    assert [a.step for a in tr.actions] == [1, 2]


def test_deviation_with_revision_replaces_the_remaining_plan():
    tr = parse_trace(episode(
        (A(PLAN2, ("get_delay", {})), ['{"error": "ValueError: Train \'ICE 1\' not found."}']),
        (A('<check step="1">deviation: failure – the train was not found</check>\n'
           '<revise from="2">\n2. search_trains(product="ICE") | expect: a list with the train\n'
           '3. get_delay(train_number from step 2) | expect: delay in minutes\n</revise>',
           ("search_trains", {"product": "ICE"})), ['{"hits": []}']),
        (A('<check step="2">ok</check>', ("get_delay", {})), ['{"delay_minutes": 5}']),
        A('<check step="3">ok</check> The train is 5 minutes late.'),
    ))
    assert tr.format_valid, tr.format_errors
    assert tr.actions[0].error is True
    assert tr.checks[0].verdict == "deviation" and tr.checks[0].kind == "failure"
    assert len(tr.revisions) == 1 and tr.revisions[0].from_step == 2
    assert [s.number for s in tr.plan] == [1, 2, 3] and tr.plan[1].action.startswith("search_trains")
    assert [a.step for a in tr.actions] == [1, 2, 3]
    assert not tr.behavior_flags


def test_retry_revises_from_the_failed_step_and_reexecutes_it():
    tr = parse_trace(episode(
        (A(PLAN2, ("get_delay", {})), ['{"error": "ValueError: temporarily unavailable"}']),
        (A('<check step="1">deviation: failure – temporarily unavailable</check>'
           '<revise from="1">\n1. get_delay(train_number="ICE 1") | expect: delay in minutes\n'
           '2. get_train_position(train_number="ICE 1") | expect: the next stop\n</revise>',
           ("get_delay", {})), ['{"delay_minutes": 0}']),
        (A('<check step="1">ok</check>', ("get_train_position", {})), ["{}"]),
        A('<check step="2">ok</check> On time.'),
    ))
    assert tr.format_valid, tr.format_errors
    assert [a.step for a in tr.actions] == [1, 1, 2]


def test_wrong_state_and_departure_kinds_and_dash_variants():
    for sep, kind in (("–", "wrong_state"), ("-", "departure"), ("—", "wrong-state"), (":", "Wrong State")):
        tr = parse_trace(episode(
            (A(PLAN2, ("get_delay", {})), ["{}"]),
            A(f'<check step="1">deviation: {kind} {sep} the value contradicts the ticket</check>'
              '<revise from="2">\n2. get_timetable(train_number="ICE 1") | expect: arrival time\n</revise>'
              ' Stopping here.'),
        ))
        assert not [e for e in tr.format_errors if e.code in ("unknown_kind", "malformed_check")], (kind, sep)
        assert tr.checks[0].kind in ("wrong_state", "departure")


def test_tags_inside_reasoning_do_not_count():
    tr = parse_trace(episode(
        (A("<think>\n<plan>\n1. x | expect: y\n</plan>\n</think>\n\n" + PLAN2, ("get_delay", {})), ["{}"]),
        (A('<think>I will write <check step="9">ok</check> later</think>\n<check step="1">ok</check>',
           ("get_train_position", {})), ["{}"]),
        A('<check step="2">ok</check> Fine.'),
    ))
    assert tr.format_valid, tr.format_errors
    assert len(tr.plan) == 2 and len(tr.checks) == 2


def test_episode_cut_after_a_call_is_a_flag_not_a_format_error():
    tr = parse_trace(episode((A(PLAN2, ("get_delay", {})), ["{}"])))
    assert tr.format_valid
    assert "ended_without_check" in codes(tr.behavior_flags)


def test_answer_without_tools_needs_no_plan():
    tr = parse_trace(episode(A("I cannot do that: no tool can cancel a train.")))
    assert tr.format_valid and tr.final_answer.startswith("I cannot")


# ----------------------------------------------------------------------------- behavior flags (not format)
def test_behavior_flags_are_recorded_but_keep_the_format_valid():
    tr = parse_trace(episode(
        (A(PLAN2, ("get_delay", {})), ["{}"]),
        (A('<check step="1">ok</check>', ("get_timetable", {})), ["{}"]),
        (A('<check step="2">deviation: wrong_state – contradicts the ticket</check>', ("get_delay", {})), ["{}"]),
        A('<check step="3">ok</check> Answer.'),
    ))
    assert tr.format_valid, tr.format_errors
    assert codes(tr.behavior_flags) == ["deviation_without_revise", "unplanned_action"]


def test_answer_with_steps_left_is_flagged():
    tr = parse_trace(episode(
        (A(PLAN2, ("get_delay", {})), ["{}"]),
        A('<check step="1">ok</check> The train is on time.'),
    ))
    assert tr.format_valid and "plan_not_completed" in codes(tr.behavior_flags)


# ----------------------------------------------------------------------------- format errors
def _errors(*turns) -> list[str]:
    return codes(parse_trace(episode(*turns)).format_errors)


def test_missing_plan():
    assert _errors((A("", ("get_delay", {})), ["{}"]), A('<check step="1">ok</check> x')) == ["missing_plan",
                                                                                              "check_wrong_step"]


def test_ok_followed_by_a_revision_is_a_format_error():
    """Marius, 21 Dec 2026: if a plan step has to be adapted, that is a deviation and the model must say so. In the
    WP1 smoke the 27B wrote ok and revised in 5 of 30 episodes, mostly after a lookup ruled out a planned step."""
    rev = '<revise from="2">\n2. get_timetable(x) | expect: y\n</revise>'
    first, last = (A(PLAN2, ("get_delay", {})), ["{}"]), A('<check step="2">ok</check> x')
    assert _errors(first, (A('<check step="1">ok</check>' + rev, ("get_timetable", {})), ["{}"]), last) == [
        "revise_without_deviation"]
    for kind in ("plan_mismatch – ", "wrong_state – ", "failure – ", "departure – ", ""):   # any reported deviation justifies the revision
        dev = f'<check step="1">deviation: {kind}the driver lacks the qualification, so step 2 is impossible</check>'
        assert _errors(first, (A(dev + rev, ("get_timetable", {})), ["{}"]), last) == [], kind
    tr = parse_trace(episode(first, A('<check step="1">deviation: plan mismatch – no case for this</check> x')))
    assert tr.checks[0].kind == "plan_mismatch"


# ----------------------------------------------------------------------------- "if … otherwise …" steps
BRANCH = """<plan>
1. get_employee(Meier) | expect: his qualifications
2. if qualified: assign_crew(Meier), otherwise: search_employees(qualification="ICE") | expect: the assignment or the candidates
3. if step 2 was a search: assign_crew(first hit), otherwise: nothing | expect: the assignment
4. get_train_crew(x) | expect: the new driver
</plan>"""
LOOK = (A(BRANCH, ("get_employee", {})), ["{}"])
ASSIGN, SEARCH, CREW = ("assign_crew", {}), ("search_employees", {}), ("get_train_crew", {})


def _ok(k, *calls):
    return (A(f'<check step="{k}">ok</check>', *calls), ["{}"] * len(calls))


def test_following_either_foreseen_case_is_ok_and_planned():
    """Marius, 21 Dec 2026: a foreseeable fork belongs into the plan; taking a planned case is no deviation."""
    tr = parse_trace(episode(LOOK, _ok(1, SEARCH), _ok(2, ASSIGN), _ok(3, CREW), A('<check step="4">ok</check> x')))
    assert tr.format_valid and not tr.behavior_flags, (tr.format_errors, tr.behavior_flags)
    # the other case: step 3 is "nothing" -> passed over without a check, step numbers stay those of the plan
    tr = parse_trace(episode(LOOK, _ok(1, ASSIGN), _ok(2, CREW), A('<check step="4">ok</check> x')))
    assert tr.format_valid and not tr.behavior_flags, (tr.format_errors, tr.behavior_flags)
    assert [a.step for a in tr.actions] == [1, 2, 4]


def test_a_trailing_if_step_without_a_call_is_a_completed_plan():
    plan = "<plan>\n1. get_delay(x) | expect: minutes\n2. if 30 or more: schedule(x) | expect: the order\n</plan>"
    tr = parse_trace(episode((A(plan, D), ["{}"]), A('<check step="1">ok</check> On time, nothing scheduled.')))
    assert tr.format_valid and not tr.behavior_flags, (tr.format_errors, tr.behavior_flags)


def test_if_step_with_a_call_in_every_case_cannot_be_passed_over():
    plan = "<plan>\n1. if a: f(x), otherwise: g(x) | expect: y\n2. h(x) | expect: y\n</plan>"
    tr = parse_trace(episode((A(plan, ("h", {})), ["{}"]), A('<check step="1">ok</check> x')))
    assert tr.format_valid and codes(tr.behavior_flags) == ["plan_not_completed"]


def test_if_step_needs_one_call_per_case():
    for action, ok in [("if both ids match: schedule(vehicle (step 1), f(x))", True),
                       ("If due before 12:00: f(x); otherwise: g(y)", True),
                       ("if a: f(x), otherwise if b: g(x), otherwise: nothing", True),
                       ("if a: f(x), else no change", True), ("if a (b), then f(x)", True),
                       ('if a: f("or otherwise, g(x)"), otherwise: g(x)', True),
                       ("if a: f(x) and g(x), otherwise: nothing", False), ("if a: f(x), otherwise: g(x), then h(x)", False),
                       ("if a: assign the driver", False), ("if a: f(x), otherwise: find another driver", False)]:
        tr = parse_trace(episode((A(f"<plan>\n1. {action} | expect: x\n</plan>", ("f", {})), ["{}"])))
        assert ("malformed_if" not in codes(tr.format_errors)) is ok, (action, tr.format_errors)


def test_for_each_step_may_carry_a_condition():
    plan = "<plan>\n1. list(x) | expect: orders\n2. for each order from step 1: if not completed: set_status(id) | expect: done\n</plan>"
    tr = parse_trace(episode((A(plan, ("list", {})), ["{}"]), _ok(1, ("set_status", {}), ("set_status", {})), A(OKS + " x")))
    assert tr.format_valid and not tr.behavior_flags, (tr.format_errors, tr.behavior_flags)


# ----------------------------------------------------------------------------- "for each" steps
EACH = """<plan>
1. search_trains(origin="A") | expect: the delayed trains
2. for each train from step 1: get_delay(train_number) | expect: minutes and cause
3. assign_crew(x) | expect: the assignment
</plan>"""
OKS = '<check step="2.1">ok</check><check step="2.2">ok</check>'
FIND = (A(EACH, ("search_trains", {})), ["{}"])
D = ("get_delay", {})


def test_for_each_step_takes_every_call_of_its_tool_with_one_check_each():
    """Marius, 21 Dec 2026: one step may cover calls whose number is unknown when planning; every call is checked."""
    tr = parse_trace(episode(FIND, (A('<check step="1">ok</check>', D, D), ["{}", "{}"]),
                             (A(OKS, ("assign_crew", {})), ["{}"]), A('<check step="3">ok</check> Done.')))
    assert tr.format_valid and not tr.behavior_flags, (tr.format_errors, tr.behavior_flags)
    assert [(a.step, a.item) for a in tr.actions] == [(1, None), (2, 1), (2, 2), (3, None)]
    assert [(c.step, c.item) for c in tr.checks] == [(1, None), (2, 1), (2, 2), (3, None)]
    # the same calls one turn at a time
    tr = parse_trace(episode(FIND, (A('<check step="1">ok</check>', D), ["{}"]), (A('<check step="2.1">ok</check>', D), ["{}"]),
                             (A('<check step="2.2">ok</check>', ("assign_crew", {})), ["{}"]), A('<check step="3">ok</check> x')))
    assert tr.format_valid and not tr.behavior_flags, (tr.format_errors, tr.behavior_flags)


def test_for_each_still_needs_a_check_for_every_call():
    two = (A('<check step="1">ok</check>', D, D), ["{}", "{}"])
    assert _errors(FIND, two, A('<check step="2">ok</check> x')) == ["check_wrong_step", "missing_check", "missing_check"]
    assert _errors(FIND, two, A('<check step="2.1">ok</check> x')) == ["missing_check"]
    assert _errors(FIND, two, A(OKS + '<check step="2.3">ok</check> x')) == ["check_wrong_step"]
    # item numbers belong to "for each" steps only
    assert _errors((A(PLAN2, D), ["{}"]), A('<check step="1.1">ok</check> x')) == ["check_wrong_step", "missing_check"]


def test_retry_of_one_item_is_a_revision_behind_the_for_each_step():
    dev = '<check step="2.1">ok</check><check step="2.2">deviation: failure – temporarily unavailable</check>'
    rev = '<revise from="3">\n3. get_delay(second train) | expect: minutes\n4. assign_crew(x) | expect: y\n</revise>'
    two = (A('<check step="1">ok</check>', D, D), ["{}", '{"error": "x"}'])
    tr = parse_trace(episode(FIND, two, (A(dev + rev, D), ["{}"]), (A('<check step="3">ok</check>', ("assign_crew", {})), ["{}"]),
                             A('<check step="4">ok</check> x')))
    assert tr.format_valid and not tr.behavior_flags, (tr.format_errors, tr.behavior_flags)
    assert "malformed_revise" in _errors(FIND, two, (A(dev + rev.replace('from="3"', 'from="2.2"'), D), ["{}"]))


def test_for_each_with_nothing_to_do_is_skipped_and_flagged():
    tr = parse_trace(episode(FIND, (A('<check step="1">ok</check>', ("assign_crew", {})), ["{}"]), A('<check step="3">ok</check> x')))
    assert tr.format_valid and codes(tr.behavior_flags) == ["for_each_not_executed"]


def test_for_each_names_exactly_one_tool():
    for action, ok in [("for each order due before 12:00: set_status(id (from step 1), f(x))", True),
                       ("For every train in step 1: get_delay (train)", True),
                       ("For each such train: get_train_crew + search_employees(role)", False),   # verbatim pattern, WP1 smoke
                       ("for each train: get_delay(t), then get_position(t)", False), ("for each train: look it up", False)]:
        tr = parse_trace(episode((A(f"<plan>\n1. {action} | expect: x\n</plan>", D), ["{}"])))
        assert ("malformed_for_each" not in codes(tr.format_errors)) is ok, (action, tr.format_errors)


def test_text_after_ok_inside_the_check_is_malformed():
    assert "malformed_check" in _errors((A(PLAN2, D), ["{}"]), A('<check step="1">ok – as planned</check> x'))


def test_plan_after_the_first_action():
    errs = _errors((A("", ("get_delay", {})), ["{}"]), A(PLAN2 + " x"))
    assert "missing_plan" in errs and "plan_after_action" in errs


def test_a_plan_without_any_action_is_not_format_valid():
    """WP1 GPU smoke: the 3 "format-valid" base-model episodes had only written a plan and stopped."""
    assert _errors(A(PLAN2)) == ["plan_without_action"]
    assert _errors(A(PLAN2 + " The train is on time.")) == ["plan_without_action"]
    assert _errors(A("Train ICE 9 does not exist.")) == []                    # a direct answer needs no plan
    assert _errors((A(PLAN2, ("get_delay", {})), ["{}"])) == []              # acted, then cut off


def test_step_without_expectation_and_bad_numbering():
    assert "step_without_expect" in _errors((A("<plan>\n1. get_delay(x)\n</plan>", ("get_delay", {})), ["{}"]),
                                            A('<check step="1">ok</check> x'))
    assert "step_numbering" in _errors((A("<plan>\n1. a | expect: b\n3. c | expect: d\n</plan>",
                                          ("a", {})), ["{}"]), A('<check step="1">ok</check> x'))
    assert "unparsed_step_line" in _errors((A("<plan>\nfirst I look it up\n1. a | expect: b\n</plan>",
                                              ("a", {})), ["{}"]), A('<check step="1">ok</check> x'))


def test_missing_duplicate_and_wrong_checks():
    assert _errors((A(PLAN2, ("get_delay", {})), ["{}"]), A("x")) == ["missing_check"]
    assert _errors((A(PLAN2, ("get_delay", {})), ["{}"]),
                   A('<check step="1">ok</check><check step="1">ok</check> x')) == ["duplicate_check"]
    assert _errors((A(PLAN2, ("get_delay", {})), ["{}"]),
                   A('<check step="2">ok</check> x')) == ["check_wrong_step", "missing_check"]


def test_kind_is_optional_for_format_validity():
    """Marius, 21 Dec 2026: the kind stays in the prompt and in every demonstration, but a check without a
    (known) kind is still a valid check. Kind accuracy is a WP4 diagnostic, never a reward component."""
    call = (A(PLAN2, ("get_delay", {})), ["{}"])
    for body in ("deviation: timeout – the call was slow", "deviation: the call was slow",
                 "deviation – the call was slow"):
        tr = parse_trace(episode(call, A(f'<check step="1">{body}</check> x')))
        assert tr.format_valid, (body, tr.format_errors)
        c = tr.checks[0]
        assert c.verdict == "deviation" and c.kind is None and "slow" in c.reason, (body, c)
        assert "deviation_without_kind" in codes(tr.behavior_flags), body
    tr = parse_trace(episode(call, A('<check step="1">deviation: failure – the call was rejected</check> x')))
    assert tr.checks[0].kind == "failure" and "deviation_without_kind" not in codes(tr.behavior_flags)


def test_malformed_check():
    assert "malformed_check" in _errors((A(PLAN2, ("get_delay", {})), ["{}"]),
                                        A('<check step="1">looks fine to me</check> x'))
    # a deviation still needs a reason, only the kind is optional
    for body in ("deviation", "deviation:", "deviation –"):
        assert "malformed_check" in _errors((A(PLAN2, ("get_delay", {})), ["{}"]),
                                            A(f'<check step="1">{body}</check> x')), body


def test_unclosed_tags_and_bad_revisions():
    assert "unclosed_tag" in _errors((A("<plan>\n1. a | expect: b\n", ("a", {})), ["{}"]),
                                     A('<check step="1">ok</check> x'))
    assert "revise_out_of_range" in _errors(
        (A(PLAN2, ("get_delay", {})), ["{}"]),
        A('<check step="1">deviation: failure – e</check><revise from="7">\n7. a | expect: b\n</revise> x'))
    assert "step_numbering" in _errors(
        (A(PLAN2, ("get_delay", {})), ["{}"]),
        A('<check step="1">deviation: failure – e</check><revise from="2">\n1. a | expect: b\n</revise> x'))


def test_a_second_plan_is_an_error_use_revise():
    errs = _errors((A(PLAN2, ("get_delay", {})), ["{}"]),
                   (A('<check step="1">ok</check>' + PLAN2, ("get_delay", {})), ["{}"]),
                   A('<check step="2">ok</check> x'))
    assert "plan_after_action" in errs


def test_format_validity_aggregate():
    good = parse_trace(episode((A(PLAN2, ("get_delay", {})), ["{}"]), A('<check step="1">ok</check> x')))
    bad = parse_trace(episode((A("", ("get_delay", {})), ["{}"]), A("x")))
    agg = format_validity([good, bad])
    assert agg["episodes"] == 2 and agg["format_valid"] == 1 and agg["format_valid_rate"] == 0.5
    assert agg["episodes_with_error"]["missing_plan"] == 1


def test_to_dict_is_json_serializable():
    tr = parse_trace(episode((A(PLAN2, ("get_delay", {})), ["{}"]), A('<check step="1">ok</check> x')))
    d = json.loads(json.dumps(tr.to_dict()))
    assert d["format_valid"] is True and d["actions"][0]["step"] == 1


def test_deviation_followed_by_the_final_answer_needs_no_revision():
    tr = parse_trace(episode(
        (A(PLAN2, ("get_delay", {})), ['{"error": "ValueError: Train \'ICE 9\' not found."}']),
        A('<check step="1">deviation: failure – the train does not exist</check> ICE 9 not found.'),
    ))
    assert tr.format_valid and "deviation_without_revise" not in codes(tr.behavior_flags)


def test_results_belong_to_the_calls_of_their_own_turn():
    """The harness numbers calls per turn, so the same id returns in every turn of an episode."""
    def turn(text, value):
        return [{"role": "assistant", "content": text, "tool_calls": [
                    {"id": "n00000000", "type": "function", "function": {"name": "get_item", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "n00000000", "content": value}]
    msgs = [*turn("<plan>\n1. get_item() | expect: a\n2. get_item() | expect: b\n</plan>", '{"error": "locked"}'),
            *turn('<check step="1">ok</check>', '{"b": 1}'),
            {"role": "assistant", "content": '<check step="2">ok</check>\ndone'}]
    acts = parse_trace(msgs).actions
    assert [(a.observation, a.error) for a in acts] == [('{"error": "locked"}', True), ('{"b": 1}', False)]

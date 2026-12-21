"""WP2: the generic deviation injection in BahnTools (inject_deviation + the use_tool hook).

The injection is a measurement instrument: it must fire exactly once on the intended call, behave the same
on every call path, and stay invisible to the DB hash that the outcome verifier compares."""

import pytest

pytest.importorskip("tau2")

from tau2.data_model.tasks import EnvFunctionCall  # noqa: E402

from sdg_pipeline.db_bahn.tau2_domain import get_environment  # noqa: E402


def _env(*inits):
    env = get_environment(solo_mode=True)
    env.run_env_function_calls([EnvFunctionCall.model_validate(
        {"env_type": "assistant", "func_name": "inject_deviation", "arguments": a}) for a in inits])
    return env


def _two_trains(env):
    trips = sorted(env.tools.db.trips.values(), key=lambda t: t.trip_id)
    return trips[0].train_number, trips[1].train_number


@pytest.fixture(scope="module")
def trains():
    return _two_trains(get_environment(solo_mode=True))


def test_entity_swap_fires_once_and_the_echo_reveals_it(trains):
    a, b = trains
    env = _env({"recipe": "entity_swap", "tool": "get_timetable", "match": {"train_number": a},
                "arg": "train_number", "value": b})
    first = env.use_tool("get_timetable", train_number=a)
    assert first["train_number"] == b                                   # the departure is visible in the echo
    assert env.use_tool("get_timetable", train_number=a)["train_number"] == a   # a re-read recovers


def test_the_injection_only_fires_on_a_matching_call(trains):
    a, b = trains
    env = _env({"recipe": "entity_swap", "tool": "get_timetable", "match": {"train_number": a},
                "arg": "train_number", "value": b})
    assert env.use_tool("get_timetable", train_number=b)["train_number"] == b   # other entity: untouched
    assert env.use_tool("get_delay", train_number=a)["train_number"] == a       # other tool: untouched
    assert env.use_tool("get_timetable", train_number=a)["train_number"] == b   # still armed for its call


def test_value_corrupt_changes_the_result_not_the_db(trains):
    a, _ = trains
    clean = get_environment(solo_mode=True)
    true = clean.use_tool("get_timetable", train_number=a)
    env = _env({"recipe": "value_corrupt", "tool": "get_timetable", "match": {"train_number": a},
                "id_field": "train_number", "id_value": a, "field": "destination", "value": "Nowhere Hbf"})
    assert env.use_tool("get_timetable", train_number=a)["destination"] == "Nowhere Hbf"
    assert env.use_tool("get_timetable", train_number=a)["destination"] == true["destination"]
    assert env.tools.db.get_hash() == clean.tools.db.get_hash()


def test_db_hash_is_blind_to_armed_and_fired_injections(trains):
    a, b = trains
    clean = get_environment(solo_mode=True)
    env = _env({"recipe": "entity_swap", "tool": "get_delay", "match": {"train_number": a},
                "arg": "train_number", "value": b})
    assert env.tools.db.get_hash() == clean.tools.db.get_hash()
    env.use_tool("get_delay", train_number=a)
    assert env.tools.db.get_hash() == clean.tools.db.get_hash()


def test_a_swapped_write_lands_on_the_other_entity_in_live_and_gold_alike():
    """The gold replay re-runs the reference writes with the same injection, so an agent that redoes
    the write for the right entity reaches the gold DB hash, and one that does not misses it."""
    base = get_environment(solo_mode=True)
    vehicles = sorted(base.tools.db.vehicles)[:2]
    inj = {"recipe": "entity_swap", "tool": "schedule_maintenance", "match": {"vehicle_id": vehicles[0]},
           "arg": "vehicle_id", "value": vehicles[1]}
    call = {"vehicle_id": vehicles[0], "maintenance_type": "inspection", "due_at": "2026-07-08 08:00"}
    gold, recovered, missed = _env(inj), _env(inj), _env(inj)
    for env in (gold, recovered):
        assert env.use_tool("schedule_maintenance", **call)["vehicle_id"] == vehicles[1]
        assert env.use_tool("schedule_maintenance", **call)["vehicle_id"] == vehicles[0]
    missed.use_tool("schedule_maintenance", **call)
    assert recovered.tools.db.get_hash() == gold.tools.db.get_hash() != missed.tools.db.get_hash()


def test_unknown_recipe_or_tool_is_rejected():
    env = get_environment(solo_mode=True)
    with pytest.raises(ValueError):
        env.tools.inject_deviation("teleport", "get_delay", {})
    with pytest.raises(ValueError):
        env.tools.inject_deviation("entity_swap", "rebook_passengers", {})

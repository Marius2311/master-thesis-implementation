"""
tests/test_english_domain.py
============================
WP0 acceptance (implementation brief §6; decision D1): everything the agent can see in the custom
domain is English — tool schemas, policy, system prompts, tickets, task purposes, communicate_info,
tool outputs and error/rejection messages. Proper names (stations, depots, employee names, headsigns,
vehicle types) keep their German spelling by design and are removed before the scan.

German is detected by umlauts/ß and by a list of German words that cannot occur in English text.
Needs the tau2 venv; the task-pool checks also need the generated fixtures (see conftest).
"""
import json
import re

import pytest

GERMAN_WORDS = re.compile(
    r"\b(und|oder|der|das|dem|den|des|ein|eine|einen|nicht|ist|sind|wird|wurde|wurden|mit|für|auf|bitte|"
    r"keine|kein|noch|bereits|zug|züge|zuege|verspätung|verspaetung|wartung|mitarbeiter|lokführer|"
    r"lokfuehrer|zugbegleiter|auftrag|aufträge|fahrzeug|halt|pünktlich|puenktlich|gefunden|abgelehnt|"
    r"geplant|abgeschlossen|überfällig|ueberfaellig|niedrig|mittel|hoch|grund|minuten|schicht|"
    r"heimatbasis|qualifikation|zugnummer|fahrplan|anschluss|umstieg|richtlinie|werkzeug|werkzeuge|"
    r"antwort|aufgabe|prüfe|pruefe|nenne|setze|plane|teile|suche|finde)\b",
    re.IGNORECASE)
UMLAUT = re.compile(r"[äöüÄÖÜß]")


@pytest.fixture(scope="module")
def env(dom, data_dir):
    return dom.get_environment(solo_mode=True)


@pytest.fixture(scope="module")
def proper_names(env):
    """Every proper name of the frozen world, longest first (so 'Berlin Hbf' goes before 'Berlin')."""
    db = env.tools.db
    names = {s.name for s in db.stations.values()}
    names |= {t.headsign for t in db.trips.values()}
    names |= {v.home_depot for v in db.vehicles.values()} | {v.type for v in db.vehicles.values()}
    names |= {e.name for e in db.employees.values()} | {e.home_base for e in db.employees.values()}
    for e in db.employees.values():
        names |= set(e.name.split())
    return sorted((n for n in names if n), key=len, reverse=True)


def _strip(text: str, names: list[str]) -> str:
    for n in names:
        if n in text:
            text = text.replace(n, " ")
    return text


def _german(text: str, names: list[str]) -> list[str]:
    t = _strip(text, names)
    return UMLAUT.findall(t) + [m.group(0) for m in GERMAN_WORDS.finditer(t)]


def _assert_english(items: dict[str, str], names: list[str]):
    bad = {k: (_german(v, names), v[:160]) for k, v in items.items() if _german(v, names)}
    assert not bad, f"{len(bad)} German item(s), first ones:\n" + "\n".join(
        f"  {k}: {hits[:5]} in {txt!r}" for k, (hits, txt) in list(bad.items())[:10])


def test_tool_schemas_are_english(env, proper_names):
    items = {t.name: json.dumps(t.openai_schema, ensure_ascii=False) for t in env.get_tools()}
    assert len(items) == 14
    _assert_english(items, proper_names)


def test_policy_and_system_prompts_are_english(env, proper_names):
    from sdg_pipeline.db_bahn import rollout
    _assert_english({"policy": env.get_policy(),
                     "system_prompt_text": rollout.system_prompt(env, native=False),
                     "system_prompt_native": rollout.system_prompt(env, native=True)}, proper_names)


def test_tool_messages_are_english(dom, env, proper_names):
    """Outputs of every READ tool plus the error and rejection messages of every tool."""
    db = env.tools.db
    trip = sorted(db.trips.values(), key=lambda t: t.trip_id)[0]
    emp = sorted(db.employees.values(), key=lambda e: e.emp_id)[0]
    closed = next(o for o in db.maintenance_orders.values() if o.status == "completed")
    items = {}

    def run(label, name, **kw):
        try:
            items[label] = json.dumps(env.use_tool(name, **kw), ensure_ascii=False, default=str)
        except Exception as e:  # noqa: BLE001 — the message IS what the agent sees
            items[label] = str(e)

    run("timetable", "get_timetable", train_number=trip.train_number)
    run("delay", "get_delay", train_number=trip.train_number)
    run("position", "get_train_position", train_number=trip.train_number)
    run("maintenance", "get_maintenance_status", identifier=trip.train_number)
    run("crew", "get_train_crew", train_number=trip.train_number)
    run("employee", "get_employee_details", employee_id=emp.emp_id)
    run("assignments", "get_employee_assignments", employee_id=emp.emp_id)
    run("search_trains", "search_trains", product="ICE")
    run("search_employees", "search_employees", role="train driver")
    run("list_orders", "list_maintenance_orders", status="overdue")
    run("connection", "check_connection", feeder_train_number=trip.train_number,
        connecting_train_number=trip.train_number)
    # error and rejection paths
    run("err_unknown_train", "get_delay", train_number="XYZ 0")
    run("err_unknown_identifier", "get_maintenance_status", identifier="nope")
    run("err_unknown_employee", "get_employee_details", employee_id="MA-0")
    run("err_no_filter_trains", "search_trains")
    run("err_no_filter_employees", "search_employees")
    run("err_bad_time", "search_employees", available_at="6 Uhr")
    run("err_no_filter_orders", "list_maintenance_orders")
    run("err_bad_status", "list_maintenance_orders", status="x")
    run("err_bad_severity", "list_maintenance_orders", severity="x")
    run("err_unknown_vehicle", "schedule_maintenance", vehicle_id="V-0", maintenance_type="repair",
        due_at="2026-07-05 06:00")
    run("err_bad_due", "schedule_maintenance", vehicle_id=trip.vehicle_id, maintenance_type="repair", due_at="x")
    run("err_unknown_order", "set_maintenance_status", order_id="WO-0", status="planned")
    run("err_terminal", "set_maintenance_status", order_id=closed.order_id, status="planned")
    crew_member = next(a for a in db.assignments if a.trip_id == trip.trip_id)
    run("err_duplicate", "assign_crew", train_number=trip.train_number,
        employee_id=crew_member.emp_id, role="conductor")
    non_driver = next(e for e in db.employees.values() if e.role == "conductor")
    run("err_role", "assign_crew", train_number=trip.train_number, employee_id=non_driver.emp_id,
        role="train driver")
    from sdg_pipeline.db_bahn.tau2_domain.tools import TRANSIENT_MSG
    items["transient"] = TRANSIENT_MSG
    assert "Assignment rejected" in items["err_role"] or "Assignment rejected" in items["err_duplicate"]
    _assert_english(items, proper_names)


def test_world_values_are_english(env, proper_names):
    db = env.tools.db
    items = {
        "roles": " ".join(sorted({e.role for e in db.employees.values()})),
        "qualifications": " ".join(sorted({q for e in db.employees.values() for q in e.qualifications})),
        "statuses": " ".join(sorted({o.status for o in db.maintenance_orders.values()})),
        "types": " ".join(sorted({o.type for o in db.maintenance_orders.values()})),
        "severities": " ".join(sorted({o.severity for o in db.maintenance_orders.values()})),
        "causes": " | ".join(sorted({d.cause for d in db.delays})),
        "remarks": " | ".join(sorted({re.sub(r"\d+", "N", d.remark) for d in db.delays})),
    }
    _assert_english(items, proper_names)


def test_task_pool_is_english(tasks, proper_names):
    items = {}
    for tid, t in tasks.items():
        items[f"{tid}:ticket"] = t["ticket"]
        items[f"{tid}:purpose"] = t["description"]["purpose"]
        items[f"{tid}:communicate"] = " | ".join(t["evaluation_criteria"].get("communicate_info") or [])
        items[f"{tid}:id"] = tid.replace("_", " ").replace("-", " ")
    _assert_english(items, proper_names)


def test_answer_keys_use_english_tools(keys):
    from sdg_pipeline.db_bahn.translation_map import TOOLS
    english = set(TOOLS.values()) | {"get_employee_assignments"}      # added after the translation
    used = {c["name"] for k in keys.values() for c in (k.get("oracle_calls") or [])}
    used |= {x for k in keys.values() for x in (k.get("expected_tools") or [])}
    assert used <= english, f"non-English tool names in answer keys: {sorted(used - english)}"


def test_detector_flags_german_but_not_proper_names():
    names = ["München Hbf", "Anna Müller"]
    assert _german("Der Zug ist pünktlich.", names)
    assert _german("Wartungsauftrag nicht gefunden", names)
    assert not _german("ICE 1562 from München Hbf is on time; Anna Müller is the train driver.", names)

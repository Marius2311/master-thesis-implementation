"""
sdg_pipeline/db_bahn/translation_map.py
=======================================
The German -> English mapping of the db_bahn domain (WP0, implementation brief §6; decision D1).

Why a module and not only a document:
  1. The task generator keeps its RANDOM DRAWS byte-stable across the translation. Every rng(...) key,
     every pool ordering and every split shuffle is derived from the legacy (German) identifiers, so the
     English pool contains exactly the same entities, fault rolls and split assignments as the German
     pool at commit ce44439. `legacy()` maps an English value back to the legacy string for that purpose.
  2. The WP0 equivalence test (retired in WP2, which changes the pool on purpose; see git history) maps the legacy baseline signatures
     through these tables and compares them with a fresh English generation.

Nothing here is shown to the agent. Proper names (stations, depots, employee names, train and vehicle
ids) are not translated. The human-readable version of these tables is docs/glossary-de-en.md.
"""

from __future__ import annotations

import re

# --- tool names ------------------------------------------------------------------------------
TOOLS: dict[str, str] = {
    "fahrplan": "get_timetable",
    "verspaetung": "get_delay",
    "zugstandort": "get_train_position",
    "wartung_status": "get_maintenance_status",
    "mitarbeiter_info": "get_train_crew",
    "mitarbeiter_details": "get_employee_details",
    "zuege_suchen": "search_trains",
    "mitarbeiter_suchen": "search_employees",
    "wartung_liste": "list_maintenance_orders",
    "anschluss_pruefen": "check_connection",
    "wartung_einplanen": "schedule_maintenance",
    "crew_zuweisen": "assign_crew",
    "wartung_status_setzen": "set_maintenance_status",
}

# injections and env assertions (not tools; used in initialization_actions / env_assertions)
FUNCTIONS: dict[str, str] = {
    "inject_verspaetung": "inject_delay",
    "inject_lokfuehrer_ausfall": "inject_driver_dropout",
    "inject_standort_unbekannt": "inject_position_missing",
    "inject_grund_unbekannt": "inject_delay_without_cause",
    "inject_transient_stoerung": "inject_transient_fault",
    "assert_maintenance_exists": "assert_maintenance_exists",
    "assert_crew_assigned": "assert_crew_assigned",
    "assert_maintenance_status": "assert_maintenance_status",
}

# --- argument names and output fields (one table: the same word means the same thing everywhere) --
FIELDS: dict[str, str] = {
    # arguments
    "zugnummer": "train_number",
    "kennung": "identifier",
    "mitarbeiter_id": "employee_id",
    "von": "origin",
    "nach": "destination",
    "produkt": "product",
    "min_verspaetung_minuten": "min_delay_minutes",
    "rolle": "role",
    "heimatbasis": "home_base",
    "qualifikation": "qualification",
    "verfuegbar_um": "available_at",
    "faellig_vor": "due_before",
    "schweregrad": "severity",
    "zubringer_zugnummer": "feeder_train_number",
    "anschluss_zugnummer": "connecting_train_number",
    "umsteigebahnhof": "transfer_station",
    "fahrzeug_id": "vehicle_id",
    "typ": "maintenance_type",
    "faellig_am": "due_at",
    "auftrag_id": "order_id",
    "minuten": "minutes",
    "grund": "cause",
    "anzahl": "count",
    # tool outputs
    "abfahrt": "departure",
    "ankunft": "arrival",
    "halte": "stops",
    "an": "arr",
    "ab": "dep",
    "verspaetung_minuten": "delay_minutes",
    "meldung": "remark",
    "fortschritt_prozent": "progress_percent",
    "naechster_halt": "next_stop",
    "quelle": "source",
    "wartungsauftraege": "maintenance_orders",
    "besatzung": "crew",
    "treffer_gesamt": "total_hits",
    "treffer": "hits",
    "hinweis": "note",
    "qualifikationen": "qualifications",
    "schicht": "shift",
    "zubringer": "feeder",
    "anschluss": "connection",
    "umstiege": "transfers",
    "ankunft_zubringer_plan": "feeder_arrival_planned",
    "ankunft_zubringer_effektiv": "feeder_arrival_effective",
    "abfahrt_anschluss_plan": "connection_departure_planned",
    "abfahrt_anschluss_effektiv": "connection_departure_effective",
    "verspaetung_zubringer_minuten": "feeder_delay_minutes",
    "verspaetung_anschluss_minuten": "connection_delay_minutes",
    "puffer_minuten": "buffer_minutes",
    "anschluss_erreichbar": "connection_reachable",
    # answer-key facts (generator-internal, never shown to the agent)
    "standort": "position",
    "verspaetung": "delay",
    "ankunft_plan": "arrival_planned",
    "ziel": "destination",
    "offene_auftraege": "open_orders",
    "lokfuehrer": "driver",
    "details": "details",
    "ersatz_id": "replacement_id",
    "ausgefallen": "dropped_out",
    "betroffen": "affected",
    "basis": "base",
    "vorschlag_ungueltig": "invalid_proposal",
    "bereits_eingeteilt": "already_assigned",
    "alternative": "alternative",
    "verspaetung_min": "delay_min",
    "schwelle": "threshold",
    "abgeschlossen": "completed",
    "offen": "open",
    "auftraege": "orders",
    "zuege": "trains",
    "gruppe": "group",
    "sieger": "max_train",
    "gesamt": "total",
    "verfuegbar": "available",
    "erreichbar": "reachable",
    "puffer": "buffer",
    "traeger": "carriers",
    "station": "station",
}

# --- enumerated values (world vocabulary, statuses, fixed answer phrases) ----------------------
VALUES: dict[str, str] = {
    # roles
    "Lokführer": "train driver",
    "Zugbegleiter": "conductor",
    "Disponent": "dispatcher",
    "Techniker": "technician",
    # qualifications (ICE/IC/EC are product names and stay)
    "Nacht": "night",
    "Gefahrgut": "dangerous goods",
    # maintenance status and severity
    "geplant": "planned",
    "in_Arbeit": "in_progress",
    "abgeschlossen": "completed",
    "überfällig": "overdue",
    "niedrig": "low",
    "mittel": "medium",
    "hoch": "high",
    # maintenance types
    "Inspektion": "inspection",
    "Reparatur": "repair",
    "Reinigung": "cleaning",
    "Radsatztausch": "wheelset replacement",
    "Softwareupdate": "software update",
    # delay causes and remarks
    "Bauarbeiten": "construction work",
    "Signalstörung": "signal failure",
    "Verspätung eines vorausfahrenden Zuges": "delay of a preceding train",
    "Warten auf Anschlussreisende": "waiting for connecting passengers",
    "technische Störung am Zug": "technical fault on the train",
    "Notarzteinsatz": "medical emergency",
    "pünktlich": "on time",
    # position and connection status
    "unterwegs": "en_route",
    "nicht_unterwegs": "not_en_route",
    "kein_gemeinsamer_bahnhof": "no_common_station",
    # fixed communicate_info phrases (substring checks, lower-cased by the verifier)
    "nicht gefunden": "not found",
    "stornier": "cancel",
    "nicht": "not",
    "bereits": "already",
    "keine aktuelle positionsmeldung": "no current position report",
    "kein grund vermerkt": "no cause recorded",
    # answer-key flavors
    "rolle": "role",
    "qual": "qual",
    "standort": "position",
    "grund": "cause",
}

# communicate_info phrases built as f"{n} minuten" -> f"{n} minutes"
MINUTES_RE = re.compile(r"^(\d+) minuten$")

# --- task-id prefixes (legacy prefix in the generator -> English prefix in the written files) ---
TEMPLATES: dict[str, str] = {
    # legacy generator function name -> English function name
    "t_info_verspaetung": "t_info_delay",
    "t_info_standort": "t_info_position",
    "t_info_ankunft": "t_info_arrival",
    "t_info_wartung": "t_info_maintenance",
    "t_info_crew": "t_info_crew",
    "t_info_mitarbeiter": "t_info_employee",
    "t_action_wartung": "t_action_maintenance",
    "t_action_crew": "t_action_crew",
    "t_action_wartung_status": "t_action_maintenance_status",
    "t_action_ersatz": "t_action_replacement",
    "t_info_zugsuche_status": "t_info_train_search_status",
    "t_info_verspaetung_suche": "t_info_delay_search",
    "t_info_mitarbeiter_suche": "t_info_employee_search",
    "t_info_schichtcheck": "t_info_shift_check",
    "t_info_wartung_depot": "t_info_maintenance_depot",
    "t_info_zug_komplett": "t_info_train_full_status",
    "t_info_ankunft_suche": "t_info_arrival_search",
    "t_action_ersatz_quali": "t_action_replacement_qualification",
    "t_action_crew_doppelt": "t_action_crew_duplicate",
    "t_action_verstaerkung": "t_action_reinforcement",
    "t_action_wartung_suche": "t_action_maintenance_search",
    "t_action_inspektion_bedingt": "t_action_inspection_conditional",
    "t_action_ueberfaellig": "t_action_overdue",
    "t_action_wstatus_konflikt": "t_action_status_conflict",
    "t_action_wartung_batch": "t_action_maintenance_batch",
    "t_action_gefahrgut": "t_action_dangerous_goods",
    "t_info_batch_verspaetung": "t_info_batch_delay",
    "t_action_batch_liste": "t_action_batch_list",
    "t_info_iteration_bedingt": "t_info_iteration_conditional",
    "t_info_aggregation": "t_info_aggregation",
    "t_refusal_nicht_existent": "t_refusal_nonexistent",
    "t_refusal_nicht_machbar": "t_refusal_infeasible",
    "t_refusal_policy": "t_refusal_policy",
    "t_action_kaskade": "t_action_cascade",
    "t_info_umlauf_fahrzeug": "t_info_shared_vehicle",
    "t_info_ma_verfeinern": "t_info_employee_refine",
    "t_info_wo_verfeinern": "t_info_order_refine",
    "t_info_datenluecke": "t_info_data_gap",
    "t_info_anschluss": "t_info_connection",
    "t_info_teilerledigt": "t_info_partially_done",
    "t_info_name_suche": "t_info_name_search",
    "t_info_transient": "t_info_transient",
    "t_action_lagebericht": "t_action_status_report",
    "t_action_batch_konflikt": "t_action_batch_conflict",
    "t_info_batch_phantom": "t_info_batch_phantom",
    "t_action_iteration_ersatz": "t_action_iteration_replacement",
    "t_action_doppelfault": "t_action_double_fault",
    "t_action_umlauf_wartung": "t_action_shared_vehicle_maintenance",
}
TEMPLATES_REV: dict[str, str] = {v: k for k, v in TEMPLATES.items()}


def id_prefix(template_fn_name: str) -> str:
    """Task-id prefix of a template: its function name without the leading 't_'."""
    return template_fn_name[2:] if template_fn_name.startswith("t_") else template_fn_name


# tokens of legacy combo/group keys inside task ids (after sid(): '|' and spaces became '-')
ID_TOKENS: dict[str, str] = {
    "Lokfuehrer": "train-driver", "Zugbegleiter": "conductor", "Disponent": "dispatcher",
    "Techniker": "technician", "Nacht": "night", "Gefahrgut": "dangerous-goods",
    "geplant": "planned", "in_Arbeit": "in_progress", "ueberfaellig": "overdue",
    "niedrig": "low", "mittel": "medium", "hoch": "high", "alle": "all",
    "von": "from", "nach": "to",
}

# legacy() reverses only the WORLD vocabulary (values that exist in db.json or are drawn by the
# generator), never the answer phrases, so a coincidental English word cannot be mapped back.
_WORLD_KEYS = ("Lokführer", "Zugbegleiter", "Disponent", "Techniker", "Nacht", "Gefahrgut",
               "geplant", "in_Arbeit", "abgeschlossen", "überfällig", "niedrig", "mittel", "hoch",
               "Inspektion", "Reparatur", "Reinigung", "Radsatztausch", "Softwareupdate",
               "Bauarbeiten", "Signalstörung", "Verspätung eines vorausfahrenden Zuges",
               "Warten auf Anschlussreisende", "technische Störung am Zug", "Notarzteinsatz")
_REV_VALUES: dict[str, str] = {VALUES[k]: k for k in _WORLD_KEYS}


def legacy(value):
    """English value -> the legacy German string, for RNG keys and orderings only (see module doc).
    Values without a translation (proper names, ids, times) are returned unchanged."""
    if isinstance(value, str):
        return _REV_VALUES.get(value, value)
    return value


def english_task_id(legacy_id: str, entity_tokens: bool) -> str:
    """Rename a legacy task id (prefix__entity__nr) to English. `entity_tokens` is True only for
    templates whose entity key is a filter combo or a station group built from translated values;
    for every other template the entity is a proper name or an id and stays as it is."""
    prefix, entity, nr = legacy_id.split("__")
    eng_prefix = id_prefix(TEMPLATES["t_" + prefix])
    if entity_tokens:
        entity = "-".join(ID_TOKENS.get(tok, tok) for tok in entity.split("-"))
    return f"{eng_prefix}__{entity}__{nr}"


# --- deep translation of legacy structures (used by the equivalence test) -----------------------
def translate_value(v):
    """Map one legacy leaf value: enumerated values, 'N minuten' phrases, '+N Min' remarks."""
    if not isinstance(v, str):
        return v
    if v in VALUES:
        return VALUES[v]
    m = MINUTES_RE.match(v)
    if m:
        return f"{m.group(1)} minutes"
    m = re.match(r"^\+(\d+) Min(?:: (.*))?$", v)
    if m:
        cause = m.group(2)
        return f"+{m.group(1)} min" + (f": {VALUES.get(cause, cause)}" if cause else "")
    return v


def translate_deep(obj):
    """Recursively translate dict keys (FIELDS) and leaf values (translate_value); also function
    names when a dict carries a 'name'/'func_name' entry."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            nk = FIELDS.get(k, k)
            if k in ("name", "func_name") and isinstance(v, str) and (v in TOOLS or v in FUNCTIONS):
                out[nk] = TOOLS.get(v) or FUNCTIONS[v]
            else:
                out[nk] = translate_deep(v)
        return out
    if isinstance(obj, list):
        return [translate_deep(x) for x in obj]
    return translate_value(obj)


# --- human-readable glossary (docs/glossary-de-en.md is generated from the tables above) -------------
def glossary() -> str:
    lines = [
        "# Glossary German → English (db_bahn domain, WP0)\n",
        "The custom domain was translated from German to English in WP0 (decision D1, implementation brief §4)",
        "to avoid a language confound with the English public benchmarks. This page lists every renamed",
        "identifier and value. It is **generated** from `sdg_pipeline/db_bahn/translation_map.py`, which the",
        "code and the WP0 equivalence test (retired in WP2; see git history) use — edit the module, not",
        "this page, and regenerate with `python3 sdg_pipeline/db_bahn/translation_map.py --glossary`.\n",
        "**Not translated (proper names):** station names, depot names, employee names, headsigns, vehicle",
        "types, train numbers (`ICE 1562`), vehicle ids (`ICE4-9001`), employee ids (`MA-4471`), order ids",
        "(`WO-2026-1000`), and the products ICE/IC/EC/ECE/RJ/EN.\n",
        "**Seed material:** the generator keeps the German template names and vocabulary as RNG keys and",
        "orderings (never shown to the agent), so the English pool contains the same tasks, faults and",
        "splits as the German pool at commit `ce44439`.\n",
    ]

    def table(title: str, d: dict) -> None:
        lines.extend([f"## {title}\n", "| German | English |", "|---|---|"])
        lines.extend(f"| `{k}` | `{v}` |" for k, v in d.items())
        lines.append("")

    table("Tools", TOOLS)
    table("Fault injections and env assertions", FUNCTIONS)
    table("Arguments, output fields and answer-key facts", FIELDS)
    table("Values (world vocabulary, statuses, fixed answer phrases)", VALUES)
    lines.append("Communicate phrases of the form `N minuten` become `N minutes`; delay remarks "
                 "`+N Min: <cause>` become `+N min: <cause>`.\n")
    table("Task templates (generator function names; task-id prefix = name without `t_`)", TEMPLATES)
    table("Legacy tokens inside task ids of filter-combo and station-group templates", ID_TOKENS)
    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    from pathlib import Path
    if sys.argv[1:] != ["--glossary"]:
        sys.exit("usage: python3 sdg_pipeline/db_bahn/translation_map.py --glossary")
    out = Path(__file__).resolve().parents[2] / "docs" / "glossary-de-en.md"
    out.write_text(glossary(), encoding="utf-8")
    print(f"wrote {out}")

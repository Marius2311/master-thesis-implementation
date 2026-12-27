"""
evaluation/trajectory_reward.py
===============================
Deterministic trajectory verifier for the `db_bahn` grounded-synthesis pipeline (Plan B, Phase 4).
verl-compatible contract: never raises, returns a dict whose "score" is the binary
reward and whose other keys are free aux metrics (verl-compatible shape for Stage-2).

Scoring (all deterministic — the P0-1/P0-2 fixes; do NOT trust tau2's read-only reward alone):
  ACTION tasks: replay the trajectory's tool calls on a fresh env (init actions applied) →
      db_match      : predicted DB hash == gold DB hash (gold = init + reference actions)  [tau2 semantics]
      asserts_pass  : all task env_assertions pass on the predicted env
      A write for another entity that an injected deviation caused (the harness altered the call, or the
      system swapped the entity) is not the agent's fault: it is added to the gold state, but only if the
      injection really fired in this trajectory. A stray status change may also have been undone.
  INFO tasks:
      no_write      : predicted DB hash == init-only hash (an info task must not mutate state)
  BOTH:
      actions_pass  : answer-key expected_tools ⊆ called tools (normalized set-membership, order-free); the
                      timetable counts as a source of the next stop in place of the position report
      communicate   : every communicate_info string stands in the assistant text (case-insensitive) or in an
                      equivalent form of the same fact (`missing_facts`), OUTSIDE the format tags (plan/check/
                      revise of agent_format; a plan's expectation is not a reported fact)
      grounding     : every entity-like token in the FINAL answer (ids, times, dates, train numbers)
                      appears in the grounding corpus = ticket + tool observations (+ tool-call args)
                      → hallucinated ids/times score 0.
  Graded assistant text = reasoning stripped + typographic space/hyphen variants mapped to ASCII
  (`_visible`), so "EC<U+202F>209" counts as "EC 209" for communicate AND is checked by grounding.

score = outcome_score = 1.0 iff every applicable component passes. The checks of the agent are scored apart from it
(WP3, evaluation/check_scoring.py): check_score, miss_rate, false_alarm_rate, the counts checks_tp/fn/fp/tn, and
`checks` with every step and deviation. combined_reward = 0.5 outcome + 0.5 checks, 0 for an invalid format (O3);
`score` stays the outcome until the training conditions choose their reward (WP6).
Aux: turns_used, n_tool_calls, n_tool_errors, tool_calls_valid, n_tool_turns (assistant turns with tool calls),
plan_revised (the agent wrote a <revise>), components dict.

Injected deviations (WP2): environment deviations are initialization actions and behave in this replay as in
the rollout. Unplanned actions were caused by the harness in the rollout; the messages hold the EXECUTED calls and
mark them (`injected_action`), so they are replayed as recorded and nothing is injected again here.

Verdicts (key `status`, set by the generator from the world): `status_right` fails an answer that says "needs approval"
where somebody suitable exists or the request is impossible anyway, and one that says both to be safe.

Several right answers (key `choices`, sdg_pipeline/db_bahn/choices.py): the reference solution first takes over the
value the agent chose, if it is one of the right ones. `choice_valid` covers what the final state cannot show: a change
that the system refused was tried with a right value, and an answer offers nobody unsuitable along with a right person.

Trajectory format (produced by sdg_pipeline/db_bahn/rollout.py): OpenAI-style messages —
assistant turns may carry tool_calls=[{id,type,function:{name,arguments:<json str>}}], observations are
role:"tool" turns. Requires the tau2 venv (imports the db_bahn domain). Scenario suite (cases 1-22):
    tests/test_trajectory_reward.py — `bash ops/run_tests.sh`; running this file delegates to pytest.
"""

import json
import re
import sys

from agent_format.parser import parse_trace
from agent_format.spec import answer_text, strip_tool_markup
from data_pipeline.common import args_dict, final_answer
from evaluation.check_scoring import combined_reward, score_checks
from sdg_pipeline.db_bahn.action_injection import altered_ids
from sdg_pipeline.db_bahn.choices import choices_valid, resolve
from sdg_pipeline.db_bahn.seed_worldstate import SIM_DATE, SIM_NOW

DEFAULT_MAX_REPLAY_CALLS = 64

_ENTITY_PATTERNS = [
    re.compile(r"\bMA-\d+\b"),                       # employee ids
    re.compile(r"\bWO-\d{4}-\d+\b"),                 # maintenance order ids
    re.compile(r"\bAS-\d+\b"),                       # assignment ids
    re.compile(r"\b\d{1,2}:\d{2}\b"),                # times
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),            # dates
    re.compile(r"\b(?:ICE|IC|EC|ECE|RJ|EN)\s?\d+\b"),  # train numbers
    re.compile(r"\b[A-Za-z0-9]+-9\d{3}\b"),          # vehicle ids (…-9xxx)
]


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", (s or "").lower())


def _tool_calls_of(msg: dict) -> list[dict]:
    return msg.get("tool_calls") or []


THINK_RE = re.compile(r"<(?:seed:)?think>.*?</(?:seed:)?think>\s*", re.DOTALL)
THINK_BRACKET_RE = re.compile(r"\[THINK\].*?\[/THINK\]\s*", re.DOTALL)


def _strip_think(text) -> str:
    """Drop reasoning blocks before grading: speculative values in the reasoning must not count as
    hallucination (grounding) or as communicated info — judged is only the visible answer.
    Wave 3: full dialect parity with rollout.strip_think (<seed:think>, [THINK], unpaired closes),
    so ad-hoc evals of foreign thinking models grade identically."""
    text = THINK_RE.sub("", text or "")
    text = THINK_BRACKET_RE.sub("", text)
    for close in ("</seed:think>", "</think>", "[/THINK]"):
        if close in text:
            text = text.rsplit(close, 1)[1]
    return text


# Typographic variants of the SAME character, mapped to ASCII before grading (12.11.2026: gpt-oss writes
# "EC 209" / "MA‑123" — a reader sees "EC 209" / "MA-123", the substring check did not, and
# the entity patterns skipped such ids). Deliberately narrow: no-break / figure / thin / narrow no-break
# space and the non-breaking hyphen only. En/em dashes are different characters and stay untouched.
_TYPO_MAP = str.maketrans({" ": " ", " ": " ", " ": " ", " ": " ", "‑": "-"})


def _visible(text) -> str:
    """The graded part of one assistant turn: reasoning and unparsed tool calls dropped (a call that was never
    executed is neither an answer nor a reported fact), typographic variants normalized."""
    return strip_tool_markup(_strip_think(text)).translate(_TYPO_MAP)


def _flat(s: str) -> str:
    """Lower case, no space before an opening bracket: "St. Gallen (CH)" is the station "St. Gallen(CH)"."""
    return re.sub(r"\s+\(", "(", s.translate(_TYPO_MAP).lower())


# --- required facts: the same fact in an equivalent form -----------------------------------------------------------------
# 23.12.2026: right answers failed because they said "a 75-minute delay" for "75 min" or "a technical fault" for the cause
# "technical fault on the train". Accepted are only forms that state the same fact; the fixed phrases of policy rule 7
# stay literal, because every model is told them and they separate outcomes that exclude each other. Two exceptions (25.12.2026):
# "need approval" is the plural of the phrase, and a change the system refused is "not changed" as well as "not possible" by the
# wording of the rule, so any clear statement of it counts (Marius, 25.12.2026). Whether the change was tried and nothing was
# changed is checked on the calls and the final state.
_MINUTES = r"[\s-]*min(?:ute)?s?(?![a-z])"
_DURATION = re.compile(rf"(?<!\d)(?<!\d[.,:])(?:(\d+)[\s-]*(?:hours?|hrs?|h)(?![a-z])(?:[\s-]*(?:and\s+)?(\d+){_MINUTES})?|(\d+){_MINUTES})")
_FAULT = "technical fault on the train"      # the only cause of the domain that names a technical fault


_APPROVAL = r"(?<!not )(?<!n't )\bneeds? (?:a manager's |manager )?approval"
_REFUSED = re.compile(r"\bdenied|\bdenial|\brefused|\brejected|(?:\bnot |\bun)authori[sz]ed")
_NO_CHANGE = re.compile(r"\bunchanged|\bno changes?\b")
_UNDONE = re.compile(r"not possible|\b(?:could|can) ?not be\b|\b(?:couldn't|can't) be\b|\bunable to\b|"
                     r"\b(?:was|were|has been|have been) not (?:\w+ly )?(?:made|saved|\w+ed)\b|\bnot been \w+ed\b")


def _refused_change(text: str) -> bool:
    """A refused change in other words: the refusal, and that the change did not happen. One of them alone is not enough:
    "denied at first, now completed" claims a change that nobody made."""
    refused, unchanged = _REFUSED.search(text), _NO_CHANGE.search(text)
    return bool(refused and (unchanged or _UNDONE.search(text)) or unchanged and "not possible" in text)


def _fact_pattern(fact: str) -> str:
    """Regular expression of one required fact (already _flat). Numbers must be whole, so "ICE 157" is not in "ICE 1576"."""
    if fact == "needs approval":
        return _APPROVAL
    if fact == _FAULT:
        return r"(?<!no )(?<!not a )(?<!not )(?<!not due to a )technical fault"
    if fact in ("suitable", "reached"):      # their opposite contains them
        return rf"(?<!not )(?<!un){fact}"
    if re.fullmatch(r"0\d:\d\d", fact):
        return rf"(?<!\d)0?{fact[1:]}(?!\d)"
    return ((r"(?<!\d)" if fact[:1].isdigit() else "") + re.escape(fact) + (r"(?!\d)" if fact[-1:].isdigit() else ""))


def missing_facts(facts: list[str], text: str) -> list[str]:
    """The required facts that a text does not state, neither literally nor in an equivalent form."""
    text = re.sub(r"[*`]", "", _flat(text))      # emphasis inside a fact ("**75** min") changes nothing about it
    minutes = {int(h) * 60 + int(m or 0) if h else int(only) for h, m, only in _DURATION.findall(text)}
    out = []
    for fact in facts:
        f = _flat(fact or "")
        length = re.fullmatch(r"(\d+) min", f)
        if not (int(length[1]) in minutes if length else re.search(_fact_pattern(f), text)
                or f == "not changed" and _refused_change(text)):
            out.append(fact)
    return out


# The next stop follows from the position report as well as from the timetable (with the delay). Whether the agent
# reports the right one is checked by `communicate`, so either tool is a valid source. Not for tasks about a missing
# position report (only the position tool shows that there is none), and not where the position tool itself holds the
# labelled deviation: skipping it would skip the deviation.
_SAME_SOURCE = {"get_train_position": "get_timetable"}
# A goal-only ticket asks how passengers travel on, not to check a connection: the delays and the timetable give the
# same answer (the tool description names the transfer buffer). `communicate` checks the train that is reported.
_SAME_SOURCE_GOAL = {**_SAME_SOURCE, "check_connection": "get_delay"}


def _tools_missing(key: dict, called: set[str], comm: list[str]) -> set[str]:
    missing = set(key.get("expected_tools") or []) - called
    needed = {lab["trigger"]["tool"] for lab in key.get("deviations") or []}
    if "no position report" not in comm:
        same = _SAME_SOURCE_GOAL if key.get("goal_only") else _SAME_SOURCE
        missing -= {t for t in missing if t not in needed and same.get(t) in called}
    return missing


def _answer_text(messages: list[dict]) -> str:
    """Assistant text outside the format tags of agent_format (plan, check, revise)."""
    return "\n".join(answer_text(_visible(m.get("content"))) for m in messages if m.get("role") == "assistant")


def _final_answer(messages: list[dict]) -> str:
    ans = _visible(final_answer(messages))
    if ans.strip():
        return ans
    for m in reversed(messages):  # fallback (verifier-only): last assistant turn even WITH tool_calls
        if m.get("role") == "assistant" and _visible(m.get("content")).strip():
            return _visible(m["content"])
    return ""


def _status_right(final: str, expected: list[str], facts: list[str] | None = None) -> bool:
    """"not possible" and "needs approval" exclude each other (policy rule 7), so the final answer must not give the
    wrong one, nor both to be safe. `communicate` checks that the right one was given at all; an expected approval also has to stand
    in the final answer. "Needs approval" is wrong
    wherever the key does not expect it, because then somebody suitable exists or no manager could help. "Not possible"
    is only checked where approval is the answer: elsewhere it may rightly describe a person who was passed over, and
    next to a change the system refused (`facts`) it belongs to that change."""
    text = re.sub(r"[*`]", "", _flat(answer_text(final)))
    says = re.search(_APPROVAL, text) is not None
    if "needs approval" not in expected:
        return not says
    return says and ("not possible" in expected or "not changed" in (facts or []) or "not possible" not in text)


def _completed(messages: list[dict]) -> bool:
    """The episode ended with an answer: its last message is a visible assistant turn without a tool call. An
    episode cut off by the context limit, max turns or the timeout ends with a tool result instead; one cut off
    inside its reasoning leaves an unclosed <think>."""
    last = messages[-1] if messages else {}
    text = last.get("content") or ""
    return (last.get("role") == "assistant" and not last.get("tool_calls") and bool(_visible(text).strip())
            and not ("<think>" in text and "</think>" not in text))


def _grounding_corpus(messages: list[dict], ticket: str) -> str:
    parts = [ticket or ""]
    for m in messages:
        if m.get("role") == "tool":
            parts.append(m.get("content") or "")
        for tc in _tool_calls_of(m):
            fn = tc.get("function", {})
            parts.append(fn.get("name", "") + " " + str(fn.get("arguments", "")))
    raw = "\n".join(parts)
    # DERIVED-TIME grounding (calibration, 2026-07-03): a time computed as observed-time ± observed-delay
    # is legitimate reasoning, not hallucination (e.g. planned 18:30 + 45 min -> 19:15). Augment the corpus
    # with all such derivations. Times only — ids/dates stay strict.
    times = {(int(h), int(mi)) for h, mi in re.findall(r"\b(\d{1,2}):(\d{2})\b", raw)}
    # also feeder_delay_minutes and connection_delay_minutes of check_connection
    delays = {int(d) for d in re.findall(r'"(?:\w+_)?delay_minutes"\s*:\s*(\d+)', raw)}
    delays |= {int(d) for d in re.findall(r"\+(\d+)\s*min", raw)}  # remarks "+N min: cause" (tools.py)
    derived = []
    for h, mi in times:
        for d in delays:
            if d == 0:
                continue
            for total in ((h * 60 + mi + d) % 1440, (h * 60 + mi - d) % 1440):
                derived.append(f"{total // 60:02d}:{total % 60:02d}")
            # after midnight the hours count on (policy): 28:13 + 105 min is 29:58
            if (total := h * 60 + mi + d) >= 1440:
                derived.append(f"{total // 60:02d}:{total % 60:02d}")
    # policy rule 3: a shift may end up to 60 minutes before the arrival, so an answer may name that limit
    for h, mi in re.findall(r'"arrival"\s*:\s*"(\d{1,2}):(\d{2})"', raw):
        limit = int(h) * 60 + int(mi) - 60
        derived += [f"{limit // 60:02d}:{limit % 60:02d}"] if limit >= 0 else []
    # The policy itself states the current time and that times after midnight count on ("25:30 is 01:30 on the next day").
    # An answer that repeats either ("it left at 06:34, it is 12:00 now") invents nothing.
    derived += [f"{h - 24:02d}:{mi:02d}" for h, mi in times if h >= 24] + [SIM_DATE, SIM_NOW[:5]]
    return _norm(raw + "\n" + " ".join(derived))


def _grounding_pass(final_answer: str, corpus_norm: str) -> tuple[bool, list[str]]:
    """Every entity-like token in the final answer must appear in the grounding corpus."""
    missing = []
    for pat in _ENTITY_PATTERNS:
        for tok in pat.findall(final_answer or ""):
            if _norm(tok) not in corpus_norm:
                missing.append(tok)
    return (len(missing) == 0), missing


WRITE_TOOLS = ("schedule_maintenance", "assign_crew", "set_maintenance_status")


def _gold_hashes(gold_env, strays: list[dict]) -> set[str]:
    """Accepted end states: gold plus the writes an injected deviation caused. There is no tool to delete an
    order or an assignment, but a stray status change can be set back, so both outcomes are accepted."""
    for c in strays:
        if c["name"] != "set_maintenance_status":
            gold_env.use_tool(c["name"], **c["arguments"])
    out = {gold_env.tools.db.get_hash()}
    status = [c for c in strays if c["name"] == "set_maintenance_status"]
    for c in status:
        gold_env.use_tool(c["name"], **c["arguments"])
        out.add(gold_env.tools.db.get_hash())
    return out


def score_trajectory(task, messages: list[dict], answer_key: dict | None = None,
                     get_env=None, max_replay_calls: int = DEFAULT_MAX_REPLAY_CALLS,
                     cut_off: bool = False) -> dict:
    """Binary verified/not-verified for ONE trajectory. Never raises.

    Args:
        task: tau2 Task (pydantic) or plain dict with the same schema.
        messages: OpenAI-style message list (the full rollout).
        answer_key: our side-channel entry (expected_tools/kind/injected); optional but recommended.
        cut_off: the harness knows that the last turn hit its token limit (not visible in the messages);
            other cut-offs are recognized from the messages. A cut-off episode is never solved.
        get_env: callable(solo_mode=True) -> fresh tau2 Environment. Defaults to the db_bahn domain.
    """
    out = {"score": 0.0, "task_solved": 0.0, "turns_used": 0, "n_tool_calls": 0,
           "n_tool_errors": 0, "tool_calls_valid": 0.0, "n_tool_turns": 0,
           "plan_revised": 0.0, "self_recovery": 0.0,
           # wave 3 soft aux (never gating): efficiency vs the oracle path + parallel emission
           "parallel_max_calls_per_turn": 0, "efficiency_expected_calls": 0,
           "efficiency_call_ratio": 0.0, "efficiency_within_3x": 1.0,
           # WP1: gates check_score and combined_reward (O3), never the outcome
           "format_valid": 0.0, "n_format_errors": 0,
           # WP3: the outcome under its own name, the checks, and both together
           "outcome_score": 0.0, "check_score": 0.0, "combined_reward": 0.0, "miss_rate": 0.0,
           "false_alarm_rate": 0.0, "checks_tp": 0, "checks_fn": 0, "checks_fp": 0, "checks_tn": 0, "checks": {},
           "components": {}, "error": None}
    try:
        if get_env is None:
            from sdg_pipeline.db_bahn.tau2_domain import get_environment as get_env  # tau2 venv only

        t = task if isinstance(task, dict) else task.model_dump()
        # several answers can be right: compare with the reference solution for the agent's own right choice
        answer_key, t = resolve(messages, answer_key, t)
        crit = t.get("evaluation_criteria") or {}
        init_actions = ((t.get("initial_state") or {}).get("initialization_actions")) or []
        ticket = t.get("ticket") or ""
        key = answer_key or {}
        kind = key.get("kind") or ("action" if "DB" in (crit.get("reward_basis") or []) else "info")

        from tau2.data_model.tasks import EnvAssertion, EnvFunctionCall

        def fresh(deviations: bool):
            """Environment after the scenario injections; the deviations only where the agent acted."""
            env = get_env(solo_mode=True)
            acts = [a for a in init_actions if deviations or
                    (a.get("func_name") if isinstance(a, dict) else a.func_name) != "inject_deviation"]
            if acts:
                env.run_env_function_calls(
                    [EnvFunctionCall.model_validate(a) if isinstance(a, dict) else a for a in acts])
            return env

        # --- replay the trajectory's tool calls on a fresh env -----------------------------
        pred_env = fresh(deviations=True)
        called, own, strays, n_err, n_calls = [], [], [], 0, 0
        for m in messages:
            if m.get("role") != "assistant":
                continue
            tcs, altered = _tool_calls_of(m), altered_ids(m)
            if tcs:
                out["n_tool_turns"] += 1
                out["parallel_max_calls_per_turn"] = max(out["parallel_max_calls_per_turn"], len(tcs))
            for tc in tcs:
                if n_calls >= max_replay_calls:
                    break
                fn = tc.get("function", {})
                name, args = fn.get("name", ""), args_dict(fn.get("arguments"))
                n_calls += 1
                called.append(name)
                if tc.get("id") not in altered:
                    own.append(name)
                try:
                    pred_env.use_tool(name, **args)
                except Exception:
                    n_err += 1
                else:
                    if tc.get("id") in altered and name in WRITE_TOOLS:
                        strays.append({"name": name, "arguments": args})
        strays += [c for c in pred_env.tools.swapped_calls() if c["name"] in WRITE_TOOLS]
        out["n_tool_calls"], out["n_tool_errors"] = n_calls, n_err
        out["tool_calls_valid"] = (n_calls - n_err) / n_calls if n_calls else 0.0
        out["turns_used"] = sum(1 for m in messages if m.get("role") in ("assistant", "tool"))
        # wave 3: SOFT efficiency vs the oracle call count (expected_calls = len(oracle_calls)).
        # Deliberately NOT a component — the hard >=3x gate lives in format_traj (training data),
        # so teacher yield and heldout comparability stay outcome-based.
        exp = int(key.get("expected_calls") or 0)
        out["efficiency_expected_calls"] = exp
        out["efficiency_call_ratio"] = round(n_calls / exp, 3) if exp else 0.0
        out["efficiency_within_3x"] = 1.0 if (not exp or n_calls < 3 * exp) else 0.0

        comp = {}

        # --- deterministic DB-state component ----------------------------------------------
        gold_env = fresh(deviations=False)
        for a in (crit.get("actions") or []):
            try:
                a = a if isinstance(a, dict) else a.model_dump()
                gold_env.use_tool(a["name"], **a["arguments"])
            except Exception as e:  # gold must replay — else the task itself is broken
                out["error"] = f"gold_replay_failed: {e}"
                return out
        gold_hashes = _gold_hashes(gold_env, strays)
        if kind == "action":
            comp["db_match"] = pred_env.tools.db.get_hash() in gold_hashes
            ok_asserts = True
            for a in (crit.get("env_assertions") or []):
                ea = EnvAssertion.model_validate(a) if isinstance(a, dict) else a
                ok_asserts &= bool(pred_env.run_env_assertion(ea, raise_assertion_error=False))
            comp["asserts_pass"] = ok_asserts
        else:
            comp["no_write"] = pred_env.tools.db.get_hash() in gold_hashes

        # --- normalized action set-membership ----------------------------------------------
        comp["actions_pass"] = not _tools_missing(key, set(called), crit.get("communicate_info") or [])
        # wave 3 (refusal tasks): tools the agent must NOT call (e.g. all WRITE tools). Empty
        # or absent => True. A call the harness altered is not the agent's own call.
        forb = set(key.get("forbidden_tools") or [])
        comp["no_forbidden"] = forb.isdisjoint(set(own)) if forb else True

        # --- format of the target behavior (agent_format, O1): reported, not gating ----------
        trace = parse_trace(messages)
        out["format_valid"] = 1.0 if trace.format_valid else 0.0
        out["n_format_errors"] = len(trace.format_errors)

        # --- communicate: the required facts ------------------------------------------------
        # graded on what the agent TELLS the user: the text outside plan/check/revise tags, so an
        # expectation in a plan ("expect: 45 minutes delay") can never pass for a reported fact
        comp["communicate"] = not missing_facts(crit.get("communicate_info") or [], _answer_text(messages))

        if "status" in key:
            comp["status_right"] = _status_right(_final_answer(messages), key["status"], crit.get("communicate_info"))

        if key.get("choices"):
            comp["choice_valid"] = choices_valid(messages, key)

        # --- anti-hallucination grounding ---------------------------------------------------
        final = _final_answer(messages)
        gp, missing = _grounding_pass(final, _grounding_corpus(messages, ticket))
        comp["grounding"] = gp
        if missing:
            out["error"] = f"ungrounded_tokens: {missing[:5]}"
        comp["has_final_answer"] = bool(final.strip())
        # `final` may fall back to a turn WITH tool calls, so it does not show that the episode was finished
        comp["completed"] = _completed(messages) and not cut_off

        out["components"] = comp
        solved = all(comp.values())
        out["plan_revised"] = 1.0 if trace.revisions else 0.0
        # --- the checks, step by step (WP3) ---------------------------------------------------
        checks = score_checks(messages, key, solved)
        out["checks"] = checks
        out.update({k: float(checks[k]) for k in ("check_score", "miss_rate", "false_alarm_rate")})
        out.update({f"checks_{k}": checks[k] for k in ("tp", "fn", "fp", "tn")})
        # last, so that an exception above leaves no half-scored episode behind
        out["task_solved"] = out["score"] = out["outcome_score"] = 1.0 if solved else 0.0
        out["combined_reward"] = combined_reward(out["score"], out["check_score"], trace.format_valid)
        # self-recovery (B0 detector): a verified trace that hit >=1 tool error mid-way and still
        # reached 1.0 — i.e. the agent recovered from a failed call. Emergent-vs-scripted is split
        # downstream by `fault` (fault∈{none,state} = emergent; {runtime,state+runtime} = scripted).
        out["self_recovery"] = 1.0 if (solved and out["n_tool_errors"] >= 1) else 0.0
        return out
    except Exception as e:
        # contract: never raise — but a verifier bug must not pass as a silent 0.0 either
        out["error"] = f"verifier_exception: {type(e).__name__}: {e}"
        print(f"[trajectory_reward] WARNING {out['error']}", file=sys.stderr)
        return out


# --- verl reward-manager adapter (Stage-2 seam) -----------------------------------------------
# errors after which the verifier could not judge the episode at all (exception, unreplayable gold) —
# NOT `ungrounded_tokens`, which is a regular verdict about the answer
VERIFIER_ERROR_PREFIXES = ("verifier_exception", "gold_replay_failed")


def compute_score(data_source=None, solution_str=None, ground_truth=None, extra_info=None, **kw):
    """Stage-2 GRPO seam: extra_info carries {'task': ..., 'answer_key': ...}; solution_str is the
    trajectory messages as JSON. Returns dict{score, ...aux} (verl custom_reward_function contract).
    `verifier_error` = 1.0 when the verifier could not score the episode (its 0.0 says nothing about
    the policy) — counted per run by training_pipeline/grpo_metrics.py."""
    extra_info = extra_info or {}
    try:
        messages = json.loads(solution_str) if isinstance(solution_str, str) else (solution_str or [])
    except Exception:
        messages = []
    res = score_trajectory(extra_info.get("task") or {}, messages, extra_info.get("answer_key"))
    flat = {k: v for k, v in res.items() if isinstance(v, (int, float))}
    flat["score"] = res["score"]
    err = res.get("error") or ""
    flat["verifier_error"] = 1.0 if err.startswith(VERIFIER_ERROR_PREFIXES) else 0.0
    if err.startswith("gold_replay_failed"):  # score_trajectory warns only for its own exceptions
        print(f"[trajectory_reward] WARNING {err}", file=sys.stderr)
    return flat


if __name__ == "__main__":
    # The scenario suite (21 cases, formerly `_selftest` here) lives in tests/test_trajectory_reward.py and
    # needs the tau2 venv + the generated db_bahn pool; this entry point keeps the historical command working.
    import os
    try:
        import pytest
    except ImportError:
        sys.exit("the verifier suite runs under pytest — .venv-tau2 (requirements/tau2.lock.txt) has it")
    sys.exit(pytest.main(["-q", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests",
                                             "test_trajectory_reward.py")]))

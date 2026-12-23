"""
agent_format/chat_template.py
=============================
Chat templates that hide part of the agent's own history from the model, and the patch for them.

The chat template of SmolLM3-3B renders only the text of an assistant message: earlier tool calls and earlier reasoning
are dropped without a warning, so the model reads results of calls it cannot see. It also writes today's date into every
system prompt, so the same ticket gives another prompt every day, against the fixed date of the policy. `patch` adds the
reasoning and the calls in the form the model itself writes them and fixes the date; everything else stays as published.
The patched file has to be used everywhere the model is used: serving, SFT and RL.

Stdlib only.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

DATE = "29 June 2026"       # the current day in the policy of the domain
_ANCHOR = re.compile(r"\{%-?\s*set content = message\.content if message\.content is string else (\"\"|'')\s*-?%\}")
_HISTORY = """
{%- if message.role == "assistant" -%}
{%- set history = namespace(calls="") -%}
{%- for call in message.tool_calls or [] -%}
{%- set f = call.function if call.function else call -%}
{%- set history.calls = history.calls + "\\n<tool_call>\\n{\\"name\\": \\"" + f.name + "\\", \\"arguments\\": " + (f.arguments if f.arguments is string else f.arguments | tojson) + "}\\n</tool_call>" -%}
{%- endfor -%}
{%- set thought = message.reasoning_content or message.reasoning or "" -%}
{%- set content = ("<think>\\n" + thought.strip() + "\\n</think>\\n\\n" if thought else "") + (content + history.calls).strip() -%}
{%- endif -%}"""


def read_template(model: Path) -> str | None:
    """The published template of a model folder."""
    if (p := model / "chat_template.jinja").exists():
        return p.read_text(encoding="utf-8")
    p = model / "tokenizer_config.json"
    t = json.loads(p.read_text(encoding="utf-8")).get("chat_template") if p.exists() else None
    return t if isinstance(t, str) else None


def patch(template: str) -> str | None:
    """The template with the full history of the agent and a fixed date; None if it is not built like that of SmolLM3."""
    if len(_ANCHOR.findall(template)) != 1 or "message.tool_calls" in template:
        return None
    out = _ANCHOR.sub(lambda m: m.group(0) + _HISTORY, template)
    return re.sub(r"strftime_now\([^()]*\)", f'"{DATE}"', out)

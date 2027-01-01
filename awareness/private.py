"""Content an app allows only to a model that does not train on it (``data_use``): read by one Nous call, no other.

Only Nous acts on ``data_use``; another provider, a fallback included, would get the text without the promise. So
that call both sorts the items and writes what the user is told, and no main model turn is given the text. When it
fails the items wait. To hand them to the main model instead, like everything else, make ``needed`` say False.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Mapping, Sequence

from agent.auxiliary_client import _NOUS_MODEL, call_llm, extract_content_or_reasoning
from awareness.sort import SYSTEM, TASK, json_reply, rows, verdict
from hermes_cli.config import load_config_readonly
from hermes_cli.models import check_nous_free_tier, get_nous_recommended_aux_model

_TIMEOUT = 90.0
_MESSAGE_TOKENS = 1500
_AND_WRITE = """

Do a second thing in the same reply: write the message the user gets now about the "needs_now" items.
{rules}
Reply with ONLY this JSON: {{"sorted": <the JSON above>, "message": "<the message, or empty when nothing is needs_now>"}}"""
_RULES = """\
One short headline, then 1 to 3 plain sentences: who it is from, what they need and by when. Give each item its own
headline. When "sender_check" does not say verified and the mail asks for money, a password, a code or a click, say that
the sender could not be confirmed. End an item that has a "link" with it, unchanged. End the message with one short
offer to help, such as drafting a reply. State only what the items say, without ids and technical words."""


def needed(items: Sequence[Mapping[str, Any]]) -> bool:
    return any(item["data_use"] for item in items)


def _model() -> str | None:
    """The one picked for this task when it is a Nous one, else what the Portal recommends for side tasks, else
    Nous' usual side model: the main model may be one Nous does not have, or a costly one. None (the main model)
    only for a free account, which may not use that side model."""
    auxiliary = (load_config_readonly() or {}).get("auxiliary")
    task = auxiliary.get(TASK) if isinstance(auxiliary, dict) else None
    chosen = task.get("model") if isinstance(task, dict) and task.get("provider") == "nous" else None
    if picked := chosen or get_nous_recommended_aux_model():
        return str(picked)
    return None if check_nous_free_tier() else _NOUS_MODEL


def _ask(system: str, user: str, items: Sequence[Mapping[str, Any]], max_tokens: int) -> str:
    # No task name: the task's own settings may point this call at another endpoint.
    response = call_llm(
        provider="nous", model=_model(), fallback=False, data_use={use for item in items for use in item["data_use"]},
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}], max_tokens=max_tokens,
        timeout=_TIMEOUT, reasoning_config={"enabled": False})
    return extract_content_or_reasoning(response).strip()


def sort_and_write(items: Sequence[Mapping[str, Any]], now: datetime) -> tuple[list[tuple[Mapping[str, Any], str, str]], str]:
    """``(item, state, reason)`` for every item and the message about those to tell now. Raises when the call fails."""
    answer = json_reply(_ask(SYSTEM + _AND_WRITE.format(rules=_RULES), rows(items, now), items,
                             1000 + _MESSAGE_TOKENS + 60 * len(items)))
    sorted_ = answer.get("sorted")
    if not isinstance(sorted_, dict):
        raise ValueError("the reply sorts nothing")
    return [(item, *verdict(sorted_.get(str(index)))) for index, item in enumerate(items)], str(answer.get("message") or "").strip()


def write(prompt: str, data: str, items: Sequence[Mapping[str, Any]]) -> str:
    """The message a main model would write from *prompt* and *data*. Raises when there is none."""
    if text := _ask(prompt, f"The script output:\n```json\n{data}\n```", items, _MESSAGE_TOKENS):
        return text
    raise ValueError("the reply is empty")


def ready(text: str) -> str:
    """A pre-check's output for a message that is written already (``cron/builtin.py``)."""
    return json.dumps({"wakeAgent": True, "message": text}, ensure_ascii=False)

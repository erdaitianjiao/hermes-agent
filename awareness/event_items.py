"""An app event's own fields as the Item polling would give, or as facts for any other type of event.

Fields sit in ``event`` and are missing when the app did not say. What is missing is never taken as good news:
a sender without a result is "not checked", and an event too thin to judge gives no Item, so the account is read.
"""

from __future__ import annotations

import json
from typing import Any, Mapping, Optional

from awareness.feeds import Item, Reader, clean_body, epoch, mail_item, rows_of, sender_check, slack_item

_TEXT_CHARS, _REST_CHARS = 1500, 2000
# The usual names, best first; "a.b" looks inside. An unknown type still has its fields in ``details``.
_FACTS: Mapping[str, tuple[str, ...]] = {
    "from": ("sender_name", "sender", "from", "organizer_name", "organizer_email", "actor.name", "creator.name", "author.name",
             "user.name", "user.login", "sender.login", "createdBy", "user"),
    "subject": ("subject", "title", "summary", "name", "issue.title", "pull_request.title", "data.title", "issue_title"),
    "text": ("message_text", "text", "body", "description", "comment.body", "content", "notes"),
    "where": ("channel_name", "repository.full_name", "team.name", "project.name", "location"),
}


def _at(event: Mapping[str, Any], path: str) -> Any:
    value: Any = event
    for part in path.split("."):
        value = value.get(part) if isinstance(value, Mapping) else None
    return value


def _words(event: Mapping[str, Any], path: str) -> str:
    value = _at(event, path)
    return str(value).strip() if isinstance(value, (str, int)) and not isinstance(value, bool) else ""


def _link(event: Mapping[str, Any]) -> str:
    link = _words(event, "link")
    return link if link.startswith("https://") and len(link) <= 500 and len(link.split()) == 1 else ""


def _with_link(item: Item, event: Mapping[str, Any]) -> Item:
    if not item.skip and (link := _link(event)):
        item.summary["link"] = link
    return item


def _gmail(event: Mapping[str, Any]) -> Optional[Item]:
    message_id, sender = _words(event, "message_id"), _words(event, "sender")
    labels = event.get("label_ids")
    if not message_id or not sender or not isinstance(labels, list) or not isinstance(event.get("message_text"), str):
        return None
    payload = event.get("payload")
    headers = [*({"name": name.replace("_", "-"), "value": _words(event, name)}
                 for name in ("list_unsubscribe", "list_id", "precedence") if _words(event, name)),
               *rows_of(payload.get("headers") if isinstance(payload, Mapping) else None)]
    auth = sender_check(_at(event, "auth.dmarc.result"), _at(event, "auth.dmarc.domain")) if event.get("auth") else None
    item = mail_item(Reader("gmail", None, lambda: True), message_id, {
        "labelIds": labels, "sender": sender, "subject": _words(event, "subject"), "messageText": event["message_text"],
        "messageTimestamp": event.get("message_timestamp"), "payload": {"headers": headers}, "senderCheck": auth})
    # A mailing list the user writes in is worth reading, and the event does not say whether this is a reply.
    return None if item.skip == "newsletter or bulk mail" else _with_link(item, event)


def _slack(event: Mapping[str, Any]) -> Optional[Item]:
    channel, ts, text = _words(event, "channel"), _words(event, "ts"), _words(event, "text")
    kind, user = _words(event, "channel_type"), _words(event, "user")
    at = epoch(ts) if ts else None
    if not channel or at is None or not kind:
        return None
    me, direct = _words(event, "connected_as.user_id"), kind in ("im", "mpim")
    # ``sent_by_app`` says nothing: a person who writes through an app has it too. No ``is_bot``: not looked up, so a person.
    skip = ("own message" if me and user == me else "bot message" if event.get("is_bot") is True
            else "" if direct or (me and f"<@{me}" in text) else "not to the user")
    return _with_link(slack_item(f"{channel}:{ts}", _words(event, "sender_name") or user,
                                 "" if direct else _words(event, "channel_name") or channel, text, at, skip), event)


_WATCHED = {"gmail": _gmail, "googlecalendar": lambda _event: None, "slack": _slack}


def watched_item(app: str, event: Mapping[str, Any]) -> Optional[Item]:
    """What polling the account would give for this event; None: read the account to know."""
    return _WATCHED[app](event) if app in _WATCHED and event else None


def facts(event: Mapping[str, Any]) -> dict[str, str]:
    """Any event, whatever its type, as short labelled texts."""
    found = {name: next((words for path in paths if (words := _words(event, path))), "") for name, paths in _FACTS.items()}
    found = {name: clean_body(words)[:_TEXT_CHARS] if name == "text" else words[:200] for name, words in found.items() if words}
    if event.get("auth"):
        found["sender_check"] = sender_check(_at(event, "auth.dmarc.result"), _at(event, "auth.dmarc.domain"))
    if link := _link(event):
        found["link"] = link
    if event:
        found["details"] = json.dumps(event, ensure_ascii=False, default=str)[:_REST_CHARS]
    return found

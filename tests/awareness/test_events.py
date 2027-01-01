"""App events over the real store, job file and feeds: same items as polling, and nothing told twice."""

import asyncio
import dataclasses
import json
import time
from types import SimpleNamespace

import pytest

from awareness import consent, private, sort, store, triggers
from gateway.app_events import AppEvent, AppItems, AppNotice, AppTrigger, take_app_items
from hermes_cli.config import load_config, save_config

GMAIL = "gmail@ca_1"


def event(number, *, what=triggers.WHAT, trigger="atrg_ours", session_key=None, data_use=("no_training",), app="gmail"):
    return AppEvent(
        id=f"dlv_{number}", event_id=f"evt_{number}", at="2026-12-30T16:33:00Z",
        trigger=AppTrigger(id=trigger, version=1, type="T", what=what, profile="default"), app=app, account_id="acct_1",
        account="work", chat=None, session_key=session_key, item=f"m{number}", not_checked=(),
        event={"subject": f"secret {number}"}, left_out=(), data_use=data_use)


def take(*items):
    return asyncio.run(take_app_items(None, AppItems("default", None, items)))


@pytest.fixture
def watched(apps, verdicts, fire, monkeypatch):
    """A watched Gmail account with Hermes' trigger, read once."""
    config = load_config()
    config.setdefault("tools", {})["connectors"] = {"watch": [GMAIL]}
    save_config(config)
    monkeypatch.setattr(triggers, "token_flags", lambda: {"connector-events"})
    monkeypatch.setattr(triggers, "ensure_trigger", lambda *_args, **_kwargs: SimpleNamespace(id="atrg_ours"))
    monkeypatch.setattr(triggers, "_account_name", lambda _account: "work")
    consent._ensure_job()
    assert fire() is None
    apps.calls.clear()
    return apps


def _subjects(data):
    return [item["subject"] for item in data["items"]] if data else None


def test_mail_heard_of_by_event_and_by_poll_is_told_once_and_polling_slows_down(watched, fire):
    watched.add("m1", source="gmail", subject="sign today", internalDate=time.time() * 1000)
    assert take(event(1)) and take(event(1))
    assert _subjects(fire()) == ["sign today"]
    watched.calls.clear()
    assert fire() is None and watched.calls == [], "events arrive, so nothing is polled"
    with store._write() as conn:
        conn.execute("UPDATE accounts SET last_check_at = last_check_at - 3600")
    watched.add("m2", source="gmail", subject="never announced", internalDate=(time.time() - 1800) * 1000)
    assert _subjects(fire()) == ["never announced"], "the slow check is the safety net"
    watched.calls.clear()
    assert fire() is None and watched.calls, "an event did not arrive, so polling is back"


def test_a_burst_is_sorted_in_one_call(watched, verdicts, fire, monkeypatch):
    calls, call = [], sort.call_llm
    monkeypatch.setattr(sort, "call_llm", lambda *args, **kwargs: calls.append(kwargs) or call(*args, **kwargs))
    for number in range(30):
        watched.add(f"m{number}", source="gmail", internalDate=time.time() * 1000)
        verdicts[f"m{number}"] = "digest"
    assert take(*(event(number) for number in range(30)))
    assert fire() is None
    assert len(calls) == 1 and store.count("digest") == 30


def test_what_nobody_watches_is_dropped_and_lost_access_keeps_the_watch(watched, fire, monkeypatch):
    store.save_trigger("atrg_gone", "gmail@ca_9", wanted=False)
    monkeypatch.setattr(triggers, "drop_unwanted", lambda: None)
    assert take(event(1, trigger="atrg_gone"))
    assert fire() is None and watched.calls and not store.items("new", 9) and not store.push_row(GMAIL).get("due_at")

    notice = AppNotice("ntc_1", "2026-12-30T18:00:00Z", "access_removed", "gmail", "acct_1", "work", ("atrg_ours",), (), "")
    watched.signed_out.add("gmail")
    assert take(notice)
    assert fire()["problems"] == [{"account": "gmail", "problem": "Run `hermes mcp login mail`."}]
    assert [account.key for account in consent.watched()] == [GMAIL]


@pytest.fixture
def nous(monkeypatch):
    """The one call that may read restricted text: what it was asked, and its answer or failure."""
    fake = SimpleNamespace(calls=[], down=False)

    def call(task=None, **kwargs):
        fake.calls.append({**kwargs, "task": task})
        if fake.down:
            raise TimeoutError("nous is down")
        sorts = '"sorted"' in kwargs["messages"][0]["content"]
        text = json.dumps({"sorted": {"0": ["needs_now", "why"]}, "message": "Dana needs you."}) if sorts else "Told."
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])

    monkeypatch.setattr(private, "needed", lambda items: any(item["data_use"] for item in items))
    monkeypatch.setattr(private, "call_llm", call)
    monkeypatch.setattr(private, "get_nous_recommended_aux_model", lambda: "nous/small")
    monkeypatch.setattr(sort, "call_llm", lambda *_args, **_kwargs: pytest.fail("restricted text went to another route"))
    return fake


def test_restricted_mail_is_sorted_and_written_up_by_one_nous_call_and_waits_when_it_fails(watched, fire, nous):
    watched.add("m1", source="gmail", subject="sign today", internalDate=time.time() * 1000)
    assert take(event(1))
    nous.down = True
    assert fire() is None and store.count("new") == 1
    nous.down = False
    assert fire() == "Dana needs you.", "no model of the run sees the mail"
    assert [(c["provider"], c["fallback"], c["data_use"]) for c in nous.calls] == [("nous", False, {"no_training"})] * 2


def test_what_the_user_asked_for_is_told_in_that_chat(watched, nous, monkeypatch):
    from awareness import asked

    chat = "agent:main:telegram:dm:1001"
    monkeypatch.setattr(asked, "_is_known_delivery_platform", lambda name: name == "telegram")
    wish = {"what": "Invoices", "trigger": "atrg_user", "session_key": chat}
    assert take(event(1, **wish), event(1, **{**wish, "what": "All mail"}))
    job = next(job for job in consent.jobs.load_jobs() if job["builtin"] == asked.BUILTIN)
    assert (job["deliver"], job["origin"]["chat_id"]) == ("origin", "1001")
    assert json.loads(asked.run_check({**job, "execution_id": "e1"})) == {"wakeAgent": True, "message": "Told."}
    [call] = nous.calls
    assert call["messages"][1]["content"].count("secret 1") == 2, "one event, in its subject and its details"


@pytest.mark.parametrize("fields, kept", [
    ({"sent_by_app": True}, True), ({"sent_by_app": True, "is_bot": True}, False),
    ({"sent_by_app": False, "user": "U_ME"}, False)])
def test_a_slack_message_is_dropped_for_its_sender_only_when_that_is_a_bot_or_the_user(fields, kept):
    from awareness.event_items import watched_item

    message = {"channel": "D1", "ts": "1767156938.862062", "channel_type": "im", "text": "ready?", "user": "U_DANA",
               "connected_as": {"user_id": "U_ME"}, **fields}
    assert (watched_item("slack", message).skip == "") is kept


def test_an_event_with_the_mail_in_it_is_the_item_polling_finds(watched, fire):
    mail = {"message_id": "m1", "label_ids": ["INBOX"], "sender": "Dana <dana@acme.example>", "subject": "sign today",
            "message_text": "hello", "message_timestamp": "2027-01-01T08:00:00Z", "link": "https://mail.google.com/x",
            "auth": {"dmarc": {"result": "pass", "domain": "acme.example"}}}
    full = dataclasses.replace(event(1), event=mail)
    unchecked = dataclasses.replace(event(2), event={**mail, "message_id": "m2", "auth": {"spf": {"result": "pass"}}})
    assert take(full, unchecked)
    told = fire()["items"]
    assert watched.calls == [], "the event said it all"
    assert [(i["sender_check"], i["link"]) for i in told] == [("verified acme.example", mail["link"]), ("not checked", mail["link"])]
    for number in (1, 2):
        watched.add(f"m{number}", source="gmail", subject="sign today")
    store.mark_due([GMAIL])
    assert fire() is None and watched.calls, "polled later, and not told again"

"""App events over the real store, job file and feeds: same items as polling, and nothing told twice."""

import asyncio
import dataclasses
import json
import time

import pytest

from awareness import consent, promises, sort, store, triggers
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
    monkeypatch.setattr(triggers, "_manage", lambda **arguments: {"id": "atrg_ours", "triggers": []})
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
    assert (calls[0]["provider"], calls[0]["fallback"]) == ("nous", False)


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


def test_what_the_user_asked_for_goes_to_that_chat_and_private_text_to_no_unpromised_model(watched, monkeypatch):
    from awareness import asked

    chat = "agent:main:telegram:dm:1001"
    monkeypatch.setattr(asked, "_is_known_delivery_platform", lambda name: name == "telegram")
    monkeypatch.setattr(promises, "job_route_promises", lambda _job: False)
    told = event(1, what="Invoices", trigger="atrg_user", session_key=chat)
    same = event(1, what="All mail", trigger="atrg_user2", session_key=chat)
    assert take(told, same, event(2, what="Issues", trigger="atrg_user3", session_key=chat, data_use=(), app="linear"))
    job = next(job for job in consent.jobs.load_jobs() if job["builtin"] == asked.BUILTIN)
    assert (job["deliver"], job["origin"]["chat_id"]) == ("origin", "1001")
    body = asked.run_check({**job, "execution_id": "e1"}).rpartition("\n")[0]
    invoices, issues = json.loads(body)
    assert (invoices["asked"], invoices["events"], invoices["arrived_but_not_read"]) == ("Invoices", [], 1)
    assert issues["events"][0]["subject"] == "secret 2" and "secret 1" not in body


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

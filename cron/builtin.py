"""Built-in pre-checks: Hermes code an agent job runs in process where another job runs a script file.

A job names one in its ``builtin`` field. Only ``create_job(builtin=...)`` called from Hermes code sets it:
the cronjob tool and the CLI have no such argument, ``update_job`` refuses it, and an unknown name is
rejected. The result is read like a script's (``wakeAgent`` gate, then prompt context). The agent run of
such a job never has tools, whatever the stored job says: the context is text strangers wrote.
"""

from __future__ import annotations

import importlib
import json
from typing import Any, Optional

from agent.message_metadata import DATA_USE
from agent.redact import redact_sensitive_text
from gateway.session_cron import current_execution
from persistence.conversation.messages import NewMessage
from persistence_assembly import open_persistence, profile_scope

# name -> module with ``run_check(job, cancel_event)``, the pre-check's output, and ``run_data_use(execution_id)``,
# what the apps that output came from require of the model reading it.
_CHECKS = {"awareness": "awareness.check", "awareness-asked": "awareness.asked"}


def validate_builtin(name: Optional[str]) -> Optional[str]:
    if name is not None and name not in _CHECKS:
        raise ValueError(f"Unknown built-in check {name!r}.")
    return name


def pre_check_source(job: dict) -> Optional[str]:
    """What runs before the agent: the job's script path, else its built-in check's name."""
    return job.get("script") or job.get("builtin")


def run_builtin(job: dict, cancel_event: Any = None) -> tuple[bool, str]:
    """The check's output. An exception propagates: the fire fails without starting the agent."""
    return True, redact_sensitive_text(_module(job).run_check(job, cancel_event))


def builtin_turn_fields(job: dict) -> dict[str, Any]:
    """``run_conversation`` arguments for this run: its prompt carries the apps' data-use requirements."""
    requires = _module(job).run_data_use(str(job.get("execution_id") or "")) if job.get("builtin") else ()
    return {"persist_user_display_metadata": {DATA_USE: sorted(requires)}} if requires else {}


def ready_message(job: dict, output: str) -> str:
    """The finished message of a check whose text the run's model may not read: ``"message"`` in its last line."""
    if not job.get("builtin"):
        return ""
    gate = json.loads(output.strip().rpartition("\n")[2])
    return str(gate.get("message") or "") if isinstance(gate, dict) else ""


def file_message(job: dict, text: str) -> None:
    """Put *text* into the run's own session, where the Inbox opens it. It keeps what the apps ask of a model that
    reads it, for the turn that follows when the user answers."""
    execution = current_execution()
    if execution is None:
        return
    requires = sorted(_module(job).run_data_use(str(job.get("execution_id") or execution[3] or "")))
    open_persistence(profile_scope()).messages.append(execution[1], NewMessage(
        role="assistant", content=text, display_metadata={DATA_USE: list(requires)} if requires else None))


def _module(job: dict) -> Any:
    return importlib.import_module(_CHECKS[validate_builtin(job["builtin"]) or ""])

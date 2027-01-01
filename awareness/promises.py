"""Which model may read content an app marked with ``data_use``, when nobody is there to choose.

A provider whose profile declares ``enforces_data_use`` sends the requirement with the request and serves it only
from a model that keeps it. Any other route, a custom endpoint included, made no such promise.
"""

from __future__ import annotations

import logging
from typing import Any, Iterable, Mapping, Optional

from agent.auxiliary_client import _main_route_target, _resolve_task_provider_model
from hermes_cli.config import load_config_readonly
from hermes_cli.runtime_provider import resolve_runtime_provider
from providers import get_provider_profile

logger = logging.getLogger(__name__)


def provider_promises(provider: Optional[str]) -> bool:
    profile = get_provider_profile(provider) if provider else None
    return profile is not None and profile.enforces_data_use


def aux_route(task: str) -> Optional[dict[str, Optional[str]]]:
    """``call_llm`` arguments that keep *task* on its own provider, or None when that one promises nothing."""
    provider, model, *_ = _resolve_task_provider_model(task)
    if provider == "auto":
        provider, model, *_ = _main_route_target({}, task)
    return {"provider": provider, "model": model} if provider_promises(provider) else None


def job_route_promises(job: Mapping[str, Any]) -> bool:
    """Whether the provider *job*'s agent run starts on promises it. Not knowing is no."""
    cron = (load_config_readonly() or {}).get("cron")
    default = cron.get("model_provider") if isinstance(cron, dict) else None
    try:
        runtime = resolve_runtime_provider(requested=job.get("provider") or default or None)
    except Exception as exc:  # health: allow BLE001 -- the run itself reports a route that cannot be resolved
        logger.info("Watched accounts: no model route to check (%s)", type(exc).__name__)
        return False
    return provider_promises(runtime.get("provider"))


def readable(item: Mapping[str, Any], promised: bool) -> bool:
    return promised or not item["data_use"]


def promising(chain: Optional[Iterable[dict[str, Any]]]) -> Optional[list[dict[str, Any]]]:
    return [entry for entry in chain or () if provider_promises(entry.get("provider"))] or None

"""Practical operational use cases built on ``contractnet``."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from ._validation import require_int
from .claims_triage_routing import (
    SLUG as CLAIMS_SLUG,
    SUMMARY as CLAIMS_SUMMARY,
    TITLE as CLAIMS_TITLE,
    AdjusterSpec,
    ClaimTask,
    build_claims_scenario,
    run_claims_triage,
)
from .federated_bid_gateway import (
    SLUG as EXCHANGE_SLUG,
    SUMMARY as EXCHANGE_SUMMARY,
    TITLE as EXCHANGE_TITLE,
    ComputeJobSpec,
    ExternalBidSubmission,
    WorkerNodeSpec,
    build_exchange_scenario,
    run_federated_exchange,
)
from .incident_failover_dispatch import (
    SLUG as INCIDENT_SLUG,
    SUMMARY as INCIDENT_SUMMARY,
    TITLE as INCIDENT_TITLE,
    IncidentTicket,
    ResponderSpec,
    build_incident_scenario,
    run_incident_failover,
)

USE_CASES: tuple[Mapping[str, str], ...] = (
    MappingProxyType(
        {
            "slug": CLAIMS_SLUG,
            "title": CLAIMS_TITLE,
            "summary": CLAIMS_SUMMARY,
            "module": f"use_cases/{CLAIMS_SLUG}.py",
        }
    ),
    MappingProxyType(
        {
            "slug": INCIDENT_SLUG,
            "title": INCIDENT_TITLE,
            "summary": INCIDENT_SUMMARY,
            "module": f"use_cases/{INCIDENT_SLUG}.py",
        }
    ),
    MappingProxyType(
        {
            "slug": EXCHANGE_SLUG,
            "title": EXCHANGE_TITLE,
            "summary": EXCHANGE_SUMMARY,
            "module": f"use_cases/{EXCHANGE_SLUG}.py",
        }
    ),
)


def list_use_cases() -> list[dict[str, str]]:
    """Return a defensive copy of registered use-case metadata."""
    return [dict(entry) for entry in USE_CASES]


def run_all_use_cases(seed: int = 42) -> dict[str, Any]:
    """Execute all three practical use cases deterministically with ``seed``."""
    require_int(seed, "seed")
    return {
        "seed": seed,
        "use_cases": [
            run_claims_triage(seed=seed),
            run_incident_failover(seed=seed),
            run_federated_exchange(seed=seed),
        ],
    }


__all__ = [
    "AdjusterSpec",
    "ClaimTask",
    "ComputeJobSpec",
    "ExternalBidSubmission",
    "IncidentTicket",
    "ResponderSpec",
    "USE_CASES",
    "WorkerNodeSpec",
    "build_claims_scenario",
    "build_exchange_scenario",
    "build_incident_scenario",
    "list_use_cases",
    "run_all_use_cases",
    "run_claims_triage",
    "run_federated_exchange",
    "run_incident_failover",
]

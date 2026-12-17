"""Strict input validation, defensive copying, and shared Market lookup helpers."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from contractnet.engine import Market


def require_int(
    value: Any,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    """Validate an exact integer (rejecting booleans and floats)."""
    if type(value) is not int:
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value}")
    return value


def require_non_empty_str(
    value: Any,
    name: str,
    *,
    strict_identifier: bool = False,
) -> str:
    """Validate a non-empty string (and reject surrounding whitespace on IDs)."""
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    if strict_identifier and value != value.strip():
        raise ValueError(f"{name} must not have leading or trailing whitespace: {value!r}")
    return value


def materialize_sequence(
    items: Any,
    name: str,
    *,
    allow_empty: bool = False,
) -> list[Any]:
    """Materialize an iterable of records while rejecting strings, bytes, and dicts."""
    if items is None or isinstance(items, (str, bytes, bytearray, dict)):
        raise ValueError(f"{name} must be an iterable of records, got {type(items).__name__}")
    if not isinstance(items, Iterable):
        raise ValueError(f"{name} must be an iterable of records, got {type(items).__name__}")
    materialized = list(items)
    if not allow_empty and not materialized:
        raise ValueError(f"{name} must not be empty")
    return materialized


def validate_offers_map(offers: Any, owner_name: str) -> dict[str, tuple[int, int]]:
    """Validate and copy a skill -> (cost, missing) mapping."""
    if not isinstance(offers, dict):
        raise ValueError(f"offers for '{owner_name}' must be a dict")
    cleaned: dict[str, tuple[int, int]] = {}
    for skill, pair in offers.items():
        skill_name = require_non_empty_str(
            skill, f"skill in offers for '{owner_name}'", strict_identifier=True
        )
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(
                f"offer for '{owner_name}' skill '{skill_name}' must be a (cost, missing) pair"
            )
        cost = require_int(pair[0], f"cost for '{owner_name}' skill '{skill_name}'", min_value=0)
        missing = require_int(
            pair[1], f"missing inputs for '{owner_name}' skill '{skill_name}'", min_value=0
        )
        cleaned[skill_name] = (cost, missing)
    return cleaned


def preferred_open_contract(
    market: Market,
    offers: dict[str, tuple[int, int]],
) -> tuple[str, int] | None:
    """Return ``(job_id, round_id)`` that ``Market.solicit`` would select, if any."""
    choices: list[tuple[int, int, str, int]] = []
    for contract in market.jobs.values():
        if contract.state != "open":
            continue
        call = contract.call
        if call.skill in offers:
            cost, _ = offers[call.skill]
            choices.append((cost, call.deadline, call.job, call.round_id))
    if not choices:
        return None
    _, _, job_id, round_id = min(choices)
    return (job_id, round_id)

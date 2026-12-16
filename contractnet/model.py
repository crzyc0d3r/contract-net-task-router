"""Typed messages and local state for two-sided selection."""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Announcement:
    job: str
    round_id: int
    summary: str
    skill: str
    fields: tuple[str, ...]
    deadline: int


@dataclass(frozen=True)
class Bid:
    job: str
    round_id: int
    provider: str
    missing: int | None
    cost: int | None


@dataclass(frozen=True)
class Provider:
    name: str
    # Skill -> (local processing cost, number of additional inputs required).
    offers: dict[str, tuple[int, int]]


@dataclass
class Contract:
    call: Announcement
    window: int
    limit: int
    bids: dict[str, Bid] = field(default_factory=dict)
    state: str = "open"
    winner: str | None = None
    result: str | None = None


@dataclass(frozen=True)
class Event:
    tick: int
    job: str
    round_id: int
    provider: str
    kind: str
    detail: str = ""

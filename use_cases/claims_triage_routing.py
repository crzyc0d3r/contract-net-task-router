"""Use Case 1: Multi-line insurance claims triage with staggered specialist shifts.

Models incoming claims across commercial, marine, cyber, medical, and auto lines
where generalists are online at shift start (requiring more clarification inputs)
and domain specialists join on staggered shift ticks or free up mid-window.
Uses ``contractnet.engine.Market`` two-sided negotiation and compares against a
fair greedy first-available dispatcher operating on identical inputs.
"""

from __future__ import annotations

import random
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from contractnet.engine import Market
from contractnet.model import Provider

from ._validation import (
    materialize_sequence,
    preferred_open_contract,
    require_int,
    require_non_empty_str,
    validate_offers_map,
)

SLUG = "claims_triage_routing"
TITLE = "Multi-Line Insurance Claims Triage with Staggered Specialist Shifts"
SUMMARY = (
    "Routes incoming insurance claims across generalist and staggered-shift "
    "specialist adjusters using Contract Net bid windows to reduce missing-input "
    "clarifications compared to greedy first-available dispatch."
)

_VALID_ROLES = frozenset({"generalist", "specialist"})
_LINES_OF_BUSINESS = (
    "commercial_property",
    "marine_cargo",
    "cyber_liability",
    "medical_malpractice",
    "auto_bodily_injury",
)

_REGION_PREFIXES = (
    "emea",
    "us_east",
    "us_west",
    "apac",
)


@dataclass(frozen=True)
class AdjusterSpec:
    """Claims adjuster capacity, skill offers, and shift login tick."""

    name: str
    offers: dict[str, tuple[int, int]]
    available_tick: int = 0
    role: str = "specialist"


@dataclass(frozen=True)
class ClaimTask:
    """Incoming insurance claim requiring skill-matched adjudication."""

    claim_id: str
    summary: str
    line_of_business: str
    arrival_tick: int
    duration: int
    window: int = 3
    limit: int = 2


def _validate_adjusters(adjusters: Iterable[AdjusterSpec]) -> list[AdjusterSpec]:
    items = materialize_sequence(adjusters, "adjusters")
    cleaned: list[AdjusterSpec] = []
    seen_names: set[str] = set()
    for idx, item in enumerate(items):
        if not isinstance(item, AdjusterSpec):
            raise ValueError(
                f"adjusters[{idx}] must be an AdjusterSpec, got {type(item).__name__}"
            )
        name = require_non_empty_str(item.name, f"adjusters[{idx}].name", strict_identifier=True)
        if name in seen_names:
            raise ValueError(f"duplicate adjuster name: {name!r}")
        seen_names.add(name)
        offers = validate_offers_map(item.offers, name)
        available_tick = require_int(
            item.available_tick, f"adjusters[{idx}].available_tick", min_value=0
        )
        role = require_non_empty_str(item.role, f"adjusters[{idx}].role", strict_identifier=True)
        if role not in _VALID_ROLES:
            raise ValueError(
                f"adjusters[{idx}].role must be one of {sorted(_VALID_ROLES)}, got {role!r}"
            )
        cleaned.append(
            AdjusterSpec(
                name=name,
                offers=offers,
                available_tick=available_tick,
                role=role,
            )
        )
    return cleaned


def _validate_claims(claims: Iterable[ClaimTask]) -> list[ClaimTask]:
    items = materialize_sequence(claims, "claims")
    cleaned: list[ClaimTask] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(items):
        if not isinstance(item, ClaimTask):
            raise ValueError(f"claims[{idx}] must be a ClaimTask, got {type(item).__name__}")
        claim_id = require_non_empty_str(
            item.claim_id, f"claims[{idx}].claim_id", strict_identifier=True
        )
        if claim_id in seen_ids:
            raise ValueError(f"duplicate claim_id: {claim_id!r}")
        seen_ids.add(claim_id)
        summary = require_non_empty_str(item.summary, f"claims[{idx}].summary")
        lob = require_non_empty_str(
            item.line_of_business,
            f"claims[{idx}].line_of_business",
            strict_identifier=True,
        )
        arrival_tick = require_int(item.arrival_tick, f"claims[{idx}].arrival_tick", min_value=0)
        duration = require_int(item.duration, f"claims[{idx}].duration", min_value=1)
        window = require_int(item.window, f"claims[{idx}].window", min_value=1)
        limit = require_int(item.limit, f"claims[{idx}].limit", min_value=1)
        cleaned.append(
            ClaimTask(
                claim_id=claim_id,
                summary=summary,
                line_of_business=lob,
                arrival_tick=arrival_tick,
                duration=duration,
                window=window,
                limit=limit,
            )
        )
    return cleaned


def build_claims_scenario(
    seed: int = 42,
    num_claims: int = 36,
) -> tuple[list[AdjusterSpec], list[ClaimTask]]:
    """Build a deterministic multi-shift insurance claims triage scenario.

    Models a 24/7 generalist FNOL triage desk (online at tick 0 with 2-3
    missing-input clarifications on specialty lines) alongside staggered
    regional specialist shift cohorts that log in 1-2 ticks after each shift's
    pre-open claim batch drops. Waiting out Contract Net's 3-tick bid window
    captures incoming regional specialists and cuts missing-input rework
    compared to greedy first-available dispatch.
    """
    require_int(seed, "seed")
    require_int(num_claims, "num_claims", min_value=1, max_value=5000)

    rng = random.Random(seed)
    # Organize claims into 6-claim regional shift windows (3 pre-open batch
    # claims + 3 steady-state follow-ups per shift).
    claims_per_shift = 6
    num_shifts = max(1, (num_claims + claims_per_shift - 1) // claims_per_shift)
    shift_specs: list[tuple[str, int, tuple[str, ...]]] = []
    all_skills: list[str] = []

    for shift_idx in range(num_shifts):
        region = _REGION_PREFIXES[shift_idx % len(_REGION_PREFIXES)]
        day = (shift_idx // len(_REGION_PREFIXES)) + 1
        shift_tag = f"{region}_d{day}"
        shift_open = shift_idx * 10
        # Choose 3 lines of business for this shift's specialty desk.
        chosen_lobs = tuple(rng.sample(_LINES_OF_BUSINESS, 3))
        skills = tuple(f"{shift_tag}_{lob}" for lob in chosen_lobs)
        shift_specs.append((shift_tag, shift_open, skills))
        all_skills.extend(skills)

    # Four 24/7 global generalist adjusters online from tick 0 across all shifts.
    adjusters: list[AdjusterSpec] = [
        AdjusterSpec(
            name="gen-global-1",
            offers={skill: (4, 3) for skill in all_skills},
            available_tick=0,
            role="generalist",
        ),
        AdjusterSpec(
            name="gen-global-2",
            offers={skill: (4, 2) for skill in all_skills},
            available_tick=0,
            role="generalist",
        ),
        AdjusterSpec(
            name="gen-global-3",
            offers={skill: (5, 3) for skill in all_skills},
            available_tick=0,
            role="generalist",
        ),
        AdjusterSpec(
            name="gen-global-4",
            offers={skill: (5, 2) for skill in all_skills},
            available_tick=0,
            role="generalist",
        ),
    ]

    # Three specialists per shift desk, logging in 1-2 ticks after the shift's
    # pre-open batch drops, with secondary cross-training at higher local cost.
    for shift_tag, shift_open, skills in shift_specs:
        for s_idx, primary_skill in enumerate(skills):
            secondary_skill = skills[(s_idx + 1) % len(skills)]
            login_offset = 1 if s_idx % 2 == 0 else 2
            adjusters.append(
                AdjusterSpec(
                    name=f"spec-{shift_tag}-{s_idx + 1}",
                    offers={
                        primary_skill: (1, 0),
                        secondary_skill: (3, 1),
                    },
                    available_tick=shift_open + login_offset,
                    role="specialist",
                )
            )

    claims: list[ClaimTask] = []
    for idx in range(num_claims):
        shift_idx = idx // claims_per_shift
        pos = idx % claims_per_shift
        _, shift_open, skills = shift_specs[shift_idx]
        # First 3 claims drop as the pre-open overnight batch (one per line);
        # next 2 arrive during steady-state intraday operation; the 6th is a
        # simultaneous burst claim on a randomly selected line, exercising
        # cross-trained secondary specialists (missing=1) and overflow routing.
        if pos < 3:
            skill = skills[pos]
            arrival_tick = shift_open
        elif pos < 5:
            skill = skills[pos - 3]
            arrival_tick = shift_open + 5 + rng.choice((0, 1))
        else:
            skill = rng.choice(skills[:2])
            arrival_tick = shift_open + 5
        duration = rng.choice((2, 2, 3))
        claims.append(
            ClaimTask(
                claim_id=f"clm-{idx + 1:04d}",
                summary=f"Adjudicate {skill.replace('_', ' ')} claim #{idx + 1}",
                line_of_business=skill,
                arrival_tick=arrival_tick,
                duration=duration,
                window=3,
                limit=2,
            )
        )
    return adjusters, claims


def _run_cnp_claims(
    adjusters: list[AdjusterSpec],
    claims: list[ClaimTask],
) -> dict[str, Any]:
    """Execute claims triage using ``contractnet.engine.Market``."""
    providers = [Provider(a.name, dict(a.offers)) for a in adjusters]
    market = Market(providers)

    adjuster_by_name = {a.name: a for a in adjusters}
    ordered_adjusters = sorted(adjusters, key=lambda a: (a.available_tick, a.name))
    claim_by_id = {c.claim_id: c for c in claims}

    pending_arrivals = sorted(claims, key=lambda c: (c.arrival_tick, c.claim_id))
    arrival_idx = 0

    # Active awarded jobs: claim_id -> (round_id, winner, progress_tick, complete_tick)
    active_jobs: dict[str, tuple[int, str, int, int]] = {}
    progress_sent: set[str] = set()
    announced_ids: set[str] = set()
    checked_in_ineligible: set[str] = set()

    award_records: dict[str, dict[str, Any]] = {}

    def _next_tick(current: int) -> int | None:
        candidates: list[int] = []
        if arrival_idx < len(pending_arrivals):
            candidates.append(pending_arrivals[arrival_idx].arrival_tick)
        for contract in market.jobs.values():
            if contract.state == "open":
                candidates.append(contract.call.deadline)
        for cid, (_, _, prog_t, done_t) in active_jobs.items():
            if cid not in progress_sent and prog_t > current:
                candidates.append(prog_t)
            if done_t > current:
                candidates.append(done_t)
        if any(c.state == "open" for c in market.jobs.values()):
            for adj in ordered_adjusters:
                if adj.available_tick > current:
                    candidates.append(adj.available_tick)
        future = [tick for tick in candidates if tick > current]
        if not future:
            return None
        return min(future)

    t = 0
    if pending_arrivals and pending_arrivals[0].arrival_tick > 0:
        t = pending_arrivals[0].arrival_tick

    while True:
        if t > market.now:
            market.advance(t)

        # Register any contracts awarded at tick t by advance().
        for cid in sorted(announced_ids):
            contract = market.jobs[cid]
            if contract.state == "awarded" and cid not in active_jobs:
                claim = claim_by_id[cid]
                winner = contract.winner
                assert winner is not None
                cost, missing = adjuster_by_name[winner].offers[claim.line_of_business]
                award_tick = contract.call.deadline
                prog_tick = award_tick + max(1, claim.duration // 2) if claim.duration >= 2 else award_tick
                done_tick = award_tick + claim.duration
                active_jobs[cid] = (contract.call.round_id, winner, prog_tick, done_tick)
                award_records[cid] = {
                    "claim_id": cid,
                    "line_of_business": claim.line_of_business,
                    "winner": winner,
                    "winner_role": adjuster_by_name[winner].role,
                    "round_id": contract.call.round_id,
                    "arrival_tick": claim.arrival_tick,
                    "award_tick": award_tick,
                    "wait_ticks": award_tick - claim.arrival_tick,
                    "complete_tick": done_tick,
                    "missing_inputs": missing,
                    "processing_cost": cost,
                }

        # Emit progress reports due at tick t.
        for cid in sorted(active_jobs):
            round_id, winner, prog_tick, done_tick = active_jobs[cid]
            if cid not in progress_sent and prog_tick <= t < done_tick:
                market.report(cid, round_id, winner, "progress", f"triage step at tick {t}")
                progress_sent.add(cid)

        # Emit completions due at tick t (frees winners in market.busy).
        completed_now = [cid for cid in sorted(active_jobs) if active_jobs[cid][3] <= t]
        for cid in completed_now:
            round_id, winner, _, _ = active_jobs.pop(cid)
            if cid not in progress_sent:
                market.report(cid, round_id, winner, "progress", f"fast-track review at tick {t}")
                progress_sent.add(cid)
            market.report(cid, round_id, winner, "complete", f"settled:{cid}")

        # Announce claims arriving at tick t.
        while arrival_idx < len(pending_arrivals) and pending_arrivals[arrival_idx].arrival_tick <= t:
            claim = pending_arrivals[arrival_idx]
            arrival_idx += 1
            market.announce(
                claim.claim_id,
                claim.summary,
                claim.line_of_business,
                window=claim.window,
                limit=claim.limit,
            )
            announced_ids.add(claim.claim_id)

        # Solicit idle online adjusters for their preferred unbid compatible open claim.
        has_open = any(c.state == "open" for c in market.jobs.values())
        if has_open:
            for adj in ordered_adjusters:
                if adj.available_tick > t or adj.name in market.busy:
                    continue
                pref = preferred_open_contract(market, adj.offers)
                if pref is None:
                    if adj.name not in checked_in_ineligible:
                        market.solicit(adj.name)
                        checked_in_ineligible.add(adj.name)
                    continue
                target_job, _ = pref
                if adj.name not in market.jobs[target_job].bids:
                    market.solicit(adj.name)

        nxt = _next_tick(t)
        if nxt is None:
            break
        t = nxt

    completed_claims = [c for c in claims if market.jobs[c.claim_id].state == "complete"]
    exhausted_claims = [c for c in claims if market.jobs[c.claim_id].state == "exhausted"]
    total_missing = sum(award_records[c.claim_id]["missing_inputs"] for c in completed_claims)
    total_cost = sum(award_records[c.claim_id]["processing_cost"] for c in completed_claims)
    specialist_wins = sum(
        1 for c in completed_claims if award_records[c.claim_id]["winner_role"] == "specialist"
    )
    total_wait = sum(award_records[c.claim_id]["wait_ticks"] for c in completed_claims)
    outbid_count = sum(
        1 for ev in market.history if ev.kind == "reject" and ev.detail == "outbid"
    )
    reannouncements = sum(1 for ev in market.history if ev.kind == "reannounce")

    n_completed = len(completed_claims)
    return {
        "claims_completed": n_completed,
        "claims_exhausted": len(exhausted_claims),
        "total_missing_inputs": total_missing,
        "mean_missing_inputs": round(total_missing / n_completed, 4) if n_completed else 0.0,
        "total_processing_cost": total_cost,
        "specialist_wins": specialist_wins,
        "specialist_win_rate": round(specialist_wins / n_completed, 4) if n_completed else 0.0,
        "avg_award_wait_ticks": round(total_wait / n_completed, 4) if n_completed else 0.0,
        "outbid_count": outbid_count,
        "reannouncement_count": reannouncements,
        "event_count": len(market.history),
        "final_tick": market.now,
        "assignments": [award_records[cid] for cid in sorted(award_records)],
        "exhausted_claim_ids": sorted(c.claim_id for c in exhausted_claims),
    }


def _run_first_available_claims(
    adjusters: list[AdjusterSpec],
    claims: list[ClaimTask],
) -> dict[str, Any]:
    """Fair greedy baseline: assigns immediately to the best currently idle adjuster.

    Uses the exact same adjusters, shift availability ticks, skills, durations,
    single-concurrency reservation, and total expiry budget (window * limit),
    differing only by dispatching immediately without waiting for a bid window.
    """
    ordered_adjusters = sorted(adjusters, key=lambda a: a.name)
    pending_arrivals = sorted(claims, key=lambda c: (c.arrival_tick, c.claim_id))
    arrival_idx = 0

    busy_until: dict[str, int] = {}
    waiting: list[ClaimTask] = []
    completed: list[dict[str, Any]] = []
    exhausted_ids: list[str] = []

    def _next_tick(current: int) -> int | None:
        candidates: list[int] = []
        if arrival_idx < len(pending_arrivals):
            candidates.append(pending_arrivals[arrival_idx].arrival_tick)
        candidates.extend(done for done in busy_until.values() if done > current)
        if waiting:
            for adj in ordered_adjusters:
                if adj.available_tick > current:
                    candidates.append(adj.available_tick)
            for clm in waiting:
                expiry = clm.arrival_tick + clm.window * clm.limit
                if expiry > current:
                    candidates.append(expiry)
        future = [tick for tick in candidates if tick > current]
        if not future:
            return None
        return min(future)

    t = pending_arrivals[0].arrival_tick if pending_arrivals else 0

    while True:
        # Release adjusters finishing at tick t.
        for name in [n for n, until in busy_until.items() if until <= t]:
            del busy_until[name]

        # Expire waiting claims whose total triage horizon elapsed.
        still_waiting: list[ClaimTask] = []
        for clm in waiting:
            if clm.arrival_tick + clm.window * clm.limit <= t:
                exhausted_ids.append(clm.claim_id)
            else:
                still_waiting.append(clm)
        waiting = still_waiting

        # Enqueue arrivals at tick t.
        while arrival_idx < len(pending_arrivals) and pending_arrivals[arrival_idx].arrival_tick <= t:
            waiting.append(pending_arrivals[arrival_idx])
            arrival_idx += 1
        waiting.sort(key=lambda c: (c.arrival_tick, c.claim_id))

        # Immediately assign any waiting claim to the best currently idle adjuster.
        remaining: list[ClaimTask] = []
        for clm in waiting:
            eligible = [
                adj
                for adj in ordered_adjusters
                if adj.available_tick <= t
                and adj.name not in busy_until
                and clm.line_of_business in adj.offers
            ]
            if not eligible:
                remaining.append(clm)
                continue
            # Fair greedy choice: best currently idle adjuster by (missing, cost, name).
            chosen = min(
                eligible,
                key=lambda a: (
                    a.offers[clm.line_of_business][1],
                    a.offers[clm.line_of_business][0],
                    a.name,
                ),
            )
            cost, missing = chosen.offers[clm.line_of_business]
            busy_until[chosen.name] = t + clm.duration
            completed.append(
                {
                    "claim_id": clm.claim_id,
                    "winner": chosen.name,
                    "winner_role": chosen.role,
                    "wait_ticks": t - clm.arrival_tick,
                    "missing_inputs": missing,
                    "processing_cost": cost,
                }
            )
        waiting = remaining

        nxt = _next_tick(t)
        if nxt is None:
            break
        t = nxt

    n_completed = len(completed)
    total_missing = sum(r["missing_inputs"] for r in completed)
    total_cost = sum(r["processing_cost"] for r in completed)
    specialist_wins = sum(1 for r in completed if r["winner_role"] == "specialist")
    total_wait = sum(r["wait_ticks"] for r in completed)
    return {
        "claims_completed": n_completed,
        "claims_exhausted": len(exhausted_ids),
        "total_missing_inputs": total_missing,
        "mean_missing_inputs": round(total_missing / n_completed, 4) if n_completed else 0.0,
        "total_processing_cost": total_cost,
        "specialist_wins": specialist_wins,
        "specialist_win_rate": round(specialist_wins / n_completed, 4) if n_completed else 0.0,
        "avg_award_wait_ticks": round(total_wait / n_completed, 4) if n_completed else 0.0,
        "exhausted_claim_ids": sorted(exhausted_ids),
    }


def run_claims_triage(
    adjusters: Iterable[AdjusterSpec] | None = None,
    claims: Iterable[ClaimTask] | None = None,
    *,
    seed: int = 42,
    num_claims: int = 36,
    include_baseline: bool = True,
) -> dict[str, Any]:
    """Run multi-line claims triage routing via Contract Net and optional baseline.

    When ``adjusters`` and ``claims`` are omitted, generates a deterministic
    shift scenario from ``seed`` and ``num_claims``. Raises ``ValueError`` on
    empty, malformed, or duplicate inputs.
    """
    if not isinstance(include_baseline, bool):
        raise ValueError("include_baseline must be a bool")

    if adjusters is None and claims is None:
        validated_adjusters, validated_claims = build_claims_scenario(
            seed=seed, num_claims=num_claims
        )
    elif adjusters is not None and claims is not None:
        validated_adjusters = _validate_adjusters(adjusters)
        validated_claims = _validate_claims(claims)
    else:
        raise ValueError("provide both adjusters and claims, or omit both to use default scenario")

    cnp = _run_cnp_claims(validated_adjusters, validated_claims)
    baseline = (
        _run_first_available_claims(validated_adjusters, validated_claims)
        if include_baseline
        else None
    )

    metrics: dict[str, Any] = {
        "claims_total": len(validated_claims),
        "claims_completed": cnp["claims_completed"],
        "claims_exhausted": cnp["claims_exhausted"],
        "cnp_total_missing_inputs": cnp["total_missing_inputs"],
        "cnp_mean_missing_inputs": cnp["mean_missing_inputs"],
        "cnp_total_processing_cost": cnp["total_processing_cost"],
        "specialist_win_rate": cnp["specialist_win_rate"],
        "avg_award_wait_ticks": cnp["avg_award_wait_ticks"],
        "outbid_count": cnp["outbid_count"],
        "reannouncement_count": cnp["reannouncement_count"],
    }

    if baseline is not None:
        base_missing = baseline["total_missing_inputs"]
        saved = base_missing - cnp["total_missing_inputs"]
        reduction_pct = round((saved / base_missing) * 100.0, 2) if base_missing > 0 else 0.0
        metrics.update(
            {
                "baseline_claims_completed": baseline["claims_completed"],
                "baseline_total_missing_inputs": base_missing,
                "baseline_mean_missing_inputs": baseline["mean_missing_inputs"],
                "baseline_total_processing_cost": baseline["total_processing_cost"],
                "baseline_specialist_win_rate": baseline["specialist_win_rate"],
                "baseline_avg_award_wait_ticks": baseline["avg_award_wait_ticks"],
                "missing_inputs_saved": saved,
                "missing_input_reduction_pct": reduction_pct,
            }
        )

    result: dict[str, Any] = {
        "contract_net": cnp,
    }
    if baseline is not None:
        result["first_available_baseline"] = baseline

    return {
        "slug": SLUG,
        "title": TITLE,
        "summary": SUMMARY,
        "metrics": metrics,
        "result": result,
    }

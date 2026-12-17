"""Use Case 2: Cloud incident failover dispatch with bounded retries and stale fencing.

Models production SRE incident response where primary responders may fail
mid-flight and later emit stale or duplicate completion webhooks. Uses
``contractnet.engine.Market`` bounded reannouncements, exhaustion signaling,
and round-ID/winner report fencing, compared against a single-round unfenced
static dispatcher.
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

SLUG = "incident_failover_dispatch"
TITLE = "Cloud Incident Failover Dispatch with Bounded Retries and Stale-Report Fencing"
SUMMARY = (
    "Recovers mid-flight SRE incident remediation failures via Contract Net "
    "bounded reannouncements while fencing out stale, duplicate, and "
    "unauthorized completion reports."
)

_DOMAINS = (
    "db_failover",
    "tls_outage",
    "bgp_flap",
    "cache_stampede",
    "auth_degradation",
)


@dataclass(frozen=True)
class ResponderSpec:
    """On-call responder with domain skills and shift start tick."""

    name: str
    offers: dict[str, tuple[int, int]]
    available_tick: int = 0


@dataclass(frozen=True)
class IncidentTicket:
    """Production incident with retry budget and fault-injection profile."""

    incident_id: str
    summary: str
    domain: str
    arrival_tick: int
    duration: int
    window: int = 2
    limit: int = 3
    failing_responders: tuple[str, ...] = ()
    failure_delay: int = 1
    stale_report_delay: int | None = None
    inject_duplicate_completion: bool = False


def _validate_responders(responders: Iterable[ResponderSpec]) -> list[ResponderSpec]:
    items = materialize_sequence(responders, "responders")
    cleaned: list[ResponderSpec] = []
    seen_names: set[str] = set()
    for idx, item in enumerate(items):
        if not isinstance(item, ResponderSpec):
            raise ValueError(
                f"responders[{idx}] must be a ResponderSpec, got {type(item).__name__}"
            )
        name = require_non_empty_str(
            item.name, f"responders[{idx}].name", strict_identifier=True
        )
        if name in seen_names:
            raise ValueError(f"duplicate responder name: {name!r}")
        seen_names.add(name)
        offers = validate_offers_map(item.offers, name)
        available_tick = require_int(
            item.available_tick, f"responders[{idx}].available_tick", min_value=0
        )
        cleaned.append(ResponderSpec(name=name, offers=offers, available_tick=available_tick))
    return cleaned


def _validate_incidents(incidents: Iterable[IncidentTicket]) -> list[IncidentTicket]:
    items = materialize_sequence(incidents, "incidents")
    cleaned: list[IncidentTicket] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(items):
        if not isinstance(item, IncidentTicket):
            raise ValueError(
                f"incidents[{idx}] must be an IncidentTicket, got {type(item).__name__}"
            )
        iid = require_non_empty_str(
            item.incident_id, f"incidents[{idx}].incident_id", strict_identifier=True
        )
        if iid in seen_ids:
            raise ValueError(f"duplicate incident_id: {iid!r}")
        seen_ids.add(iid)
        summary = require_non_empty_str(item.summary, f"incidents[{idx}].summary")
        domain = require_non_empty_str(
            item.domain, f"incidents[{idx}].domain", strict_identifier=True
        )
        arrival_tick = require_int(
            item.arrival_tick, f"incidents[{idx}].arrival_tick", min_value=0
        )
        duration = require_int(item.duration, f"incidents[{idx}].duration", min_value=1)
        window = require_int(item.window, f"incidents[{idx}].window", min_value=1)
        limit = require_int(item.limit, f"incidents[{idx}].limit", min_value=1)
        failure_delay = require_int(
            item.failure_delay,
            f"incidents[{idx}].failure_delay",
            min_value=1,
            max_value=duration,
        )
        if item.stale_report_delay is not None:
            stale_delay: int | None = require_int(
                item.stale_report_delay,
                f"incidents[{idx}].stale_report_delay",
                min_value=1,
            )
        else:
            stale_delay = None
        if not isinstance(item.inject_duplicate_completion, bool):
            raise ValueError(
                f"incidents[{idx}].inject_duplicate_completion must be a bool"
            )
        raw_failing = materialize_sequence(
            item.failing_responders,
            f"incidents[{idx}].failing_responders",
            allow_empty=True,
        )
        seen_fail: set[str] = set()
        for f_idx, fname in enumerate(raw_failing):
            valid_name = require_non_empty_str(
                fname,
                f"incidents[{idx}].failing_responders[{f_idx}]",
                strict_identifier=True,
            )
            seen_fail.add(valid_name)
        cleaned.append(
            IncidentTicket(
                incident_id=iid,
                summary=summary,
                domain=domain,
                arrival_tick=arrival_tick,
                duration=duration,
                window=window,
                limit=limit,
                failing_responders=tuple(sorted(seen_fail)),
                failure_delay=failure_delay,
                stale_report_delay=stale_delay,
                inject_duplicate_completion=item.inject_duplicate_completion,
            )
        )
    return cleaned


def build_incident_scenario(
    seed: int = 42,
    num_incidents: int = 30,
) -> tuple[list[ResponderSpec], list[IncidentTicket]]:
    """Build a deterministic SRE incident failover and stale-report scenario."""
    require_int(seed, "seed")
    require_int(num_incidents, "num_incidents", min_value=1, max_value=5000)

    rng = random.Random(seed)
    responders = [
        ResponderSpec(
            name="sre-db-primary",
            offers={"db_failover": (1, 0), "cache_stampede": (2, 1)},
            available_tick=0,
        ),
        ResponderSpec(
            name="sre-net-primary",
            offers={"tls_outage": (1, 0), "bgp_flap": (1, 0)},
            available_tick=0,
        ),
        ResponderSpec(
            name="sre-auth-primary",
            offers={"auth_degradation": (1, 0), "tls_outage": (2, 1)},
            available_tick=0,
        ),
        ResponderSpec(
            name="sre-cache-primary",
            offers={"cache_stampede": (1, 0), "db_failover": (2, 1)},
            available_tick=0,
        ),
        ResponderSpec(
            name="sre-backup-core",
            offers={
                "db_failover": (3, 1),
                "cache_stampede": (3, 1),
                "auth_degradation": (3, 1),
            },
            available_tick=0,
        ),
        ResponderSpec(
            name="sre-backup-edge",
            offers={
                "tls_outage": (3, 1),
                "bgp_flap": (3, 1),
                "auth_degradation": (3, 2),
            },
            available_tick=0,
        ),
        ResponderSpec(
            name="sre-oncall-general-1",
            offers={
                "db_failover": (4, 2),
                "tls_outage": (4, 2),
                "bgp_flap": (4, 2),
                "cache_stampede": (4, 2),
                "auth_degradation": (4, 2),
            },
            available_tick=0,
        ),
        ResponderSpec(
            name="sre-oncall-general-2",
            offers={
                "db_failover": (5, 2),
                "tls_outage": (5, 2),
                "bgp_flap": (5, 2),
                "cache_stampede": (5, 2),
                "auth_degradation": (5, 2),
            },
            available_tick=0,
        ),
    ]

    primary_by_domain = {
        "db_failover": "sre-db-primary",
        "tls_outage": "sre-net-primary",
        "bgp_flap": "sre-net-primary",
        "cache_stampede": "sre-cache-primary",
        "auth_degradation": "sre-auth-primary",
    }
    all_eligible_by_domain = {
        dom: tuple(r.name for r in responders if dom in r.offers)
        for dom in _DOMAINS
    }

    incidents: list[IncidentTicket] = []
    for idx in range(num_incidents):
        domain = _DOMAINS[idx % len(_DOMAINS)]
        arrival_tick = (idx // 2) * 3 + rng.choice((0, 1))
        duration = rng.choice((2, 3))
        mode = idx % 10
        if mode in (1, 4, 7):
            # Mid-flight primary failure -> failover to backup + delayed stale report.
            failing: tuple[str, ...] = (primary_by_domain[domain],)
            stale_delay: int | None = 3
            limit = 3
            dup = mode == 4
        elif mode == 9:
            # Exhaustion scenario: every eligible responder fails until bounded limit.
            failing = all_eligible_by_domain[domain]
            stale_delay = 2
            limit = 2
            dup = False
        else:
            failing = ()
            stale_delay = None
            limit = 3
            dup = mode in (0, 5)
        incidents.append(
            IncidentTicket(
                incident_id=f"inc-{idx + 1:04d}",
                summary=f"Mitigate {domain.replace('_', ' ')} alert #{idx + 1}",
                domain=domain,
                arrival_tick=arrival_tick,
                duration=duration,
                window=2,
                limit=limit,
                failing_responders=failing,
                failure_delay=1,
                stale_report_delay=stale_delay,
                inject_duplicate_completion=dup,
            )
        )
    return responders, incidents


def _run_cnp_incidents(
    responders: list[ResponderSpec],
    incidents: list[IncidentTicket],
) -> dict[str, Any]:
    """Execute incident dispatch, failover reannouncement, and stale fencing via Market."""
    market = Market([Provider(r.name, dict(r.offers)) for r in responders])
    ordered_responders = sorted(responders, key=lambda r: (r.available_tick, r.name))
    responder_names = [r.name for r in ordered_responders]
    ticket_by_id = {inc.incident_id: inc for inc in incidents}

    pending_arrivals = sorted(incidents, key=lambda inc: (inc.arrival_tick, inc.incident_id))
    arrival_idx = 0

    # active_jobs: iid -> (round_id, winner, outcome_kind, outcome_tick)
    active_jobs: dict[str, tuple[int, str, str, int]] = {}
    announced_ids: set[str] = set()
    cooldown_until: dict[str, int] = {}
    # Delayed stale reports: list of (deliver_tick, iid, stale_round, stale_provider)
    stale_queue: list[tuple[int, str, int, str]] = []

    failures_seen: dict[str, int] = {}
    stale_reports_sent = 0
    stale_reports_ignored = 0
    duplicate_completions_sent = 0
    duplicate_completions_blocked = 0
    unauthorized_reports_sent = 0
    unauthorized_reports_blocked = 0

    def _next_tick(current: int) -> int | None:
        candidates: list[int] = []
        if arrival_idx < len(pending_arrivals):
            candidates.append(pending_arrivals[arrival_idx].arrival_tick)
        for contract in market.jobs.values():
            if contract.state == "open":
                candidates.append(contract.call.deadline)
        for _, _, _, outcome_tick in active_jobs.values():
            if outcome_tick > current:
                candidates.append(outcome_tick)
        for deliver_tick, _, _, _ in stale_queue:
            if deliver_tick > current:
                candidates.append(deliver_tick)
        if any(c.state == "open" for c in market.jobs.values()):
            for resp in ordered_responders:
                if resp.available_tick > current:
                    candidates.append(resp.available_tick)
            for until in cooldown_until.values():
                if until > current:
                    candidates.append(until)
        future = [tick for tick in candidates if tick > current]
        if not future:
            return None
        return min(future)

    t = pending_arrivals[0].arrival_tick if pending_arrivals else 0

    while True:
        if t > market.now:
            market.advance(t)

        # Register newly awarded contracts and emit initial progress report.
        for iid in sorted(announced_ids):
            contract = market.jobs[iid]
            if contract.state == "awarded" and iid not in active_jobs:
                ticket = ticket_by_id[iid]
                winner = contract.winner
                assert winner is not None
                round_id = contract.call.round_id
                market.report(iid, round_id, winner, "progress", f"started_r{round_id}")
                if winner in ticket.failing_responders:
                    active_jobs[iid] = (round_id, winner, "failure", t + ticket.failure_delay)
                else:
                    active_jobs[iid] = (round_id, winner, "complete", t + ticket.duration)

        # Process failures and completions due at tick t.
        due_ids = [iid for iid in sorted(active_jobs) if active_jobs[iid][3] <= t]
        for iid in due_ids:
            round_id, winner, outcome_kind, _ = active_jobs.pop(iid)
            ticket = ticket_by_id[iid]
            if outcome_kind == "failure":
                market.report(iid, round_id, winner, "failure", f"failed:{winner}:r{round_id}")
                failures_seen[iid] = failures_seen.get(iid, 0) + 1
                # Brief post-failure backoff so healthy backup responders win the retry round.
                cooldown_until[winner] = t + ticket.window + 1
                if ticket.stale_report_delay is not None:
                    stale_queue.append((t + ticket.stale_report_delay, iid, round_id, winner))
            else:
                if ticket.inject_duplicate_completion:
                    # Probe winner-identity fencing while the contract is still
                    # actively awarded (state == "awarded", matching round_id).
                    others = [n for n in responder_names if n != winner]
                    if others:
                        unauthorized_reports_sent += 1
                        if not market.report(
                            iid, round_id, others[0], "complete", f"unauth_webhook:{iid}"
                        ):
                            unauthorized_reports_blocked += 1
                accepted = market.report(
                    iid, round_id, winner, "complete", f"mitigated:{iid}:r{round_id}"
                )
                if not accepted:
                    raise RuntimeError(
                        f"expected awarded winner {winner!r} to complete {iid!r} round {round_id}"
                    )
                if ticket.inject_duplicate_completion:
                    duplicate_completions_sent += 1
                    if not market.report(
                        iid, round_id, winner, "complete", f"dup_webhook:{iid}:r{round_id}"
                    ):
                        duplicate_completions_blocked += 1

        # Deliver delayed stale reports scheduled for tick <= t.
        remaining_stale: list[tuple[int, str, int, str]] = []
        due_stale: list[tuple[int, str, int, str]] = []
        for entry in stale_queue:
            if entry[0] <= t:
                due_stale.append(entry)
            else:
                remaining_stale.append(entry)
        stale_queue = remaining_stale
        for _, iid, old_round, old_provider in sorted(due_stale):
            stale_reports_sent += 1
            if not market.report(
                iid, old_round, old_provider, "complete", f"stale_reply:r{old_round}"
            ):
                stale_reports_ignored += 1

        # Announce newly arriving incidents at tick t.
        while arrival_idx < len(pending_arrivals) and pending_arrivals[arrival_idx].arrival_tick <= t:
            inc = pending_arrivals[arrival_idx]
            arrival_idx += 1
            market.announce(
                inc.incident_id,
                inc.summary,
                inc.domain,
                window=inc.window,
                limit=inc.limit,
            )
            announced_ids.add(inc.incident_id)

        # Solicit healthy, idle, online responders for open incidents.
        if any(c.state == "open" for c in market.jobs.values()):
            for resp in ordered_responders:
                if resp.available_tick > t or resp.name in market.busy:
                    continue
                if cooldown_until.get(resp.name, -1) > t:
                    continue
                pref = preferred_open_contract(market, resp.offers)
                if pref is None:
                    continue
                target_job, _ = pref
                if resp.name not in market.jobs[target_job].bids:
                    market.solicit(resp.name)

        nxt = _next_tick(t)
        if nxt is None:
            break
        t = nxt

    # Independently audit single-completion invariant from full Market event trace.
    complete_counts: dict[str, int] = {inc.incident_id: 0 for inc in incidents}
    for ev in market.history:
        if ev.kind == "complete":
            complete_counts[ev.job] = complete_counts.get(ev.job, 0) + 1

    completed_ids = sorted(
        inc.incident_id for inc in incidents if market.jobs[inc.incident_id].state == "complete"
    )
    exhausted_ids = sorted(
        inc.incident_id for inc in incidents if market.jobs[inc.incident_id].state == "exhausted"
    )
    winners_by_incident = {
        iid: {
            "winner": market.jobs[iid].winner,
            "round_id": market.jobs[iid].call.round_id,
            "result": market.jobs[iid].result,
        }
        for iid in completed_ids
    }
    failover_recoveries = sum(1 for iid in completed_ids if failures_seen.get(iid, 0) > 0)
    single_completion_ok = all(
        complete_counts[iid] == (1 if market.jobs[iid].state == "complete" else 0)
        for iid in complete_counts
    )
    rounds_to_resolve = [market.jobs[iid].call.round_id for iid in completed_ids]
    reannouncements = sum(1 for ev in market.history if ev.kind == "reannounce")
    total_ignored = sum(1 for ev in market.history if ev.kind == "ignored")

    n_total = len(incidents)
    return {
        "incidents_completed": len(completed_ids),
        "incidents_exhausted": len(exhausted_ids),
        "resolution_rate": round(len(completed_ids) / n_total, 4) if n_total else 0.0,
        "failover_recoveries": failover_recoveries,
        "reannouncements": reannouncements,
        "stale_reports_sent": stale_reports_sent,
        "stale_reports_ignored": stale_reports_ignored,
        "duplicate_completions_sent": duplicate_completions_sent,
        "duplicate_completions_blocked": duplicate_completions_blocked,
        "unauthorized_reports_sent": unauthorized_reports_sent,
        "unauthorized_reports_blocked": unauthorized_reports_blocked,
        "total_ignored_events": total_ignored,
        "single_completion_invariant_held": single_completion_ok,
        "mean_rounds_to_resolve": (
            round(sum(rounds_to_resolve) / len(rounds_to_resolve), 4)
            if rounds_to_resolve
            else 0.0
        ),
        "event_count": len(market.history),
        "final_tick": market.now,
        "completed_ids": completed_ids,
        "exhausted_ids": exhausted_ids,
        "winners_by_incident": winners_by_incident,
    }


def _run_single_round_incidents(
    responders: list[ResponderSpec],
    incidents: list[IncidentTicket],
) -> dict[str, Any]:
    """Fair single-round unfenced baseline (no reannouncement or round fencing).

    Performs identical Round-1 best-match selection (respecting single-concurrency
    reservation and capability filtering), differing strictly by omitting
    multi-round reannouncement on failure and round-ID/winner fencing on
    webhooks. For simplicity, ``unfenced_stale_overwrites`` and
    ``unfenced_duplicate_writes`` record exposed stale/duplicate webhook events
    analytically at dispatch time rather than scheduling extra webhook ticks.
    """
    ordered_responders = sorted(responders, key=lambda r: r.name)
    pending_arrivals = sorted(incidents, key=lambda inc: (inc.arrival_tick, inc.incident_id))
    arrival_idx = 0

    busy_until: dict[str, int] = {}
    completed_ids: set[str] = set()
    failed_ids: set[str] = set()
    unfenced_stale_overwrites = 0
    unfenced_duplicate_writes = 0

    def _next_tick(current: int) -> int | None:
        candidates: list[int] = []
        if arrival_idx < len(pending_arrivals):
            candidates.append(pending_arrivals[arrival_idx].arrival_tick)
        candidates.extend(done for done in busy_until.values() if done > current)
        future = [tick for tick in candidates if tick > current]
        return min(future) if future else None

    t = pending_arrivals[0].arrival_tick if pending_arrivals else 0

    while True:
        for name in [n for n, until in busy_until.items() if until <= t]:
            del busy_until[name]

        while arrival_idx < len(pending_arrivals) and pending_arrivals[arrival_idx].arrival_tick <= t:
            inc = pending_arrivals[arrival_idx]
            arrival_idx += 1
            eligible = [
                resp
                for resp in ordered_responders
                if resp.available_tick <= t
                and resp.name not in busy_until
                and inc.domain in resp.offers
            ]
            if not eligible:
                failed_ids.add(inc.incident_id)
                continue
            chosen = min(
                eligible,
                key=lambda r: (
                    r.offers[inc.domain][1],
                    r.offers[inc.domain][0],
                    r.name,
                ),
            )
            if chosen.name in inc.failing_responders:
                busy_until[chosen.name] = t + inc.failure_delay
                failed_ids.add(inc.incident_id)
                if inc.stale_report_delay is not None:
                    # Without round-ID fencing, the late webhook falsely marks it complete.
                    unfenced_stale_overwrites += 1
            else:
                busy_until[chosen.name] = t + inc.duration
                completed_ids.add(inc.incident_id)
                if inc.inject_duplicate_completion:
                    unfenced_duplicate_writes += 1

        nxt = _next_tick(t)
        if nxt is None:
            break
        t = nxt

    n_total = len(incidents)
    return {
        "incidents_completed": len(completed_ids),
        "incidents_unresolved": len(failed_ids),
        "resolution_rate": round(len(completed_ids) / n_total, 4) if n_total else 0.0,
        "unfenced_stale_overwrites": unfenced_stale_overwrites,
        "unfenced_duplicate_writes": unfenced_duplicate_writes,
    }


def run_incident_failover(
    responders: Iterable[ResponderSpec] | None = None,
    incidents: Iterable[IncidentTicket] | None = None,
    *,
    seed: int = 42,
    num_incidents: int = 30,
    include_baseline: bool = True,
) -> dict[str, Any]:
    """Run cloud incident failover dispatch via Contract Net and optional baseline."""
    if not isinstance(include_baseline, bool):
        raise ValueError("include_baseline must be a bool")

    if responders is None and incidents is None:
        validated_responders, validated_incidents = build_incident_scenario(
            seed=seed, num_incidents=num_incidents
        )
    elif responders is not None and incidents is not None:
        validated_responders = _validate_responders(responders)
        validated_incidents = _validate_incidents(incidents)
    else:
        raise ValueError(
            "provide both responders and incidents, or omit both to use default scenario"
        )

    cnp = _run_cnp_incidents(validated_responders, validated_incidents)
    baseline = (
        _run_single_round_incidents(validated_responders, validated_incidents)
        if include_baseline
        else None
    )

    metrics: dict[str, Any] = {
        "incidents_total": len(validated_incidents),
        "incidents_completed": cnp["incidents_completed"],
        "incidents_exhausted": cnp["incidents_exhausted"],
        "cnp_resolution_rate": cnp["resolution_rate"],
        "failover_recoveries": cnp["failover_recoveries"],
        "reannouncements": cnp["reannouncements"],
        "stale_reports_sent": cnp["stale_reports_sent"],
        "stale_reports_ignored": cnp["stale_reports_ignored"],
        "duplicate_completions_blocked": cnp["duplicate_completions_blocked"],
        "unauthorized_reports_blocked": cnp["unauthorized_reports_blocked"],
        "single_completion_invariant_held": cnp["single_completion_invariant_held"],
        "mean_rounds_to_resolve": cnp["mean_rounds_to_resolve"],
    }

    if baseline is not None:
        metrics.update(
            {
                "baseline_incidents_completed": baseline["incidents_completed"],
                "baseline_resolution_rate": baseline["resolution_rate"],
                "resolution_rate_gain": round(
                    cnp["resolution_rate"] - baseline["resolution_rate"], 4
                ),
                "baseline_unfenced_stale_overwrites": baseline["unfenced_stale_overwrites"],
                "baseline_unfenced_duplicate_writes": baseline["unfenced_duplicate_writes"],
            }
        )

    result: dict[str, Any] = {"contract_net": cnp}
    if baseline is not None:
        result["single_round_baseline"] = baseline

    return {
        "slug": SLUG,
        "title": TITLE,
        "summary": SUMMARY,
        "metrics": metrics,
        "result": result,
    }

"""Use Case 3: Federated compute job exchange under contention and untrusted bids.

Models a multi-tenant compute broker where batches of jobs share simultaneous
deadlines and external workers submit both legitimate multi-job bids and faulty
wire payloads (invalid, duplicate, late, stale, ineligible, and busy). Uses
``contractnet.engine.Market`` atomic single-award reservation, arrival-order
tie-breaking, and strict six-rule bid screening, compared against an
uncoordinated per-job matcher lacking cross-job reservation locks.
"""

from __future__ import annotations

import random
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from contractnet.engine import Market
from contractnet.model import Bid, Provider

from ._validation import (
    materialize_sequence,
    preferred_open_contract,
    require_int,
    require_non_empty_str,
    validate_offers_map,
)

SLUG = "federated_bid_gateway"
TITLE = "Federated Compute Job Exchange under Simultaneous Deadlines and Untrusted Bids"
SUMMARY = (
    "Enforces atomic single-award reservation across simultaneous job deadlines, "
    "arrival-order tie-breaking, and six-rule bid screening against faulty "
    "external worker submissions."
)

_CAPABILITIES = (
    "gpu_inference",
    "pii_redaction",
    "etl_parquet",
    "genomics_align",
)

_SUBMIT_REJECTION_REASONS = (
    "invalid",
    "duplicate",
    "late",
    "stale",
    "ineligible",
    "busy",
)

_REJECTION_REASONS = _SUBMIT_REJECTION_REASONS + ("outbid",)


@dataclass(frozen=True)
class WorkerNodeSpec:
    """Federated compute worker node advertising capability offers."""

    name: str
    offers: dict[str, tuple[int, int]]


@dataclass(frozen=True)
class ComputeJobSpec:
    """Federated compute job submitted to the job exchange."""

    job_id: str
    summary: str
    capability: str
    arrival_tick: int
    duration: int
    window: int = 3
    limit: int = 2


@dataclass(frozen=True)
class ExternalBidSubmission:
    """Raw external bid submitted over the wire at a specified logical tick."""

    tick: int
    job_id: str
    round_id: int
    provider: str
    missing: Any
    cost: Any
    label: str = "external"


def _validate_workers(workers: Iterable[WorkerNodeSpec]) -> list[WorkerNodeSpec]:
    items = materialize_sequence(workers, "workers")
    cleaned: list[WorkerNodeSpec] = []
    seen_names: set[str] = set()
    for idx, item in enumerate(items):
        if not isinstance(item, WorkerNodeSpec):
            raise ValueError(
                f"workers[{idx}] must be a WorkerNodeSpec, got {type(item).__name__}"
            )
        name = require_non_empty_str(item.name, f"workers[{idx}].name", strict_identifier=True)
        if name in seen_names:
            raise ValueError(f"duplicate worker name: {name!r}")
        seen_names.add(name)
        offers = validate_offers_map(item.offers, name)
        cleaned.append(WorkerNodeSpec(name=name, offers=offers))
    return cleaned


def _validate_jobs(jobs: Iterable[ComputeJobSpec]) -> list[ComputeJobSpec]:
    items = materialize_sequence(jobs, "jobs")
    cleaned: list[ComputeJobSpec] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(items):
        if not isinstance(item, ComputeJobSpec):
            raise ValueError(f"jobs[{idx}] must be a ComputeJobSpec, got {type(item).__name__}")
        job_id = require_non_empty_str(
            item.job_id, f"jobs[{idx}].job_id", strict_identifier=True
        )
        if job_id in seen_ids:
            raise ValueError(f"duplicate job_id: {job_id!r}")
        seen_ids.add(job_id)
        summary = require_non_empty_str(item.summary, f"jobs[{idx}].summary")
        cap = require_non_empty_str(
            item.capability, f"jobs[{idx}].capability", strict_identifier=True
        )
        arrival_tick = require_int(item.arrival_tick, f"jobs[{idx}].arrival_tick", min_value=0)
        duration = require_int(item.duration, f"jobs[{idx}].duration", min_value=1)
        window = require_int(item.window, f"jobs[{idx}].window", min_value=1)
        limit = require_int(item.limit, f"jobs[{idx}].limit", min_value=1)
        cleaned.append(
            ComputeJobSpec(
                job_id=job_id,
                summary=summary,
                capability=cap,
                arrival_tick=arrival_tick,
                duration=duration,
                window=window,
                limit=limit,
            )
        )
    return cleaned


def _validate_external_bids(
    submissions: Iterable[ExternalBidSubmission],
    valid_job_ids: set[str],
) -> list[ExternalBidSubmission]:
    items = materialize_sequence(submissions, "external_bids", allow_empty=True)
    cleaned: list[ExternalBidSubmission] = []
    for idx, item in enumerate(items):
        if not isinstance(item, ExternalBidSubmission):
            raise ValueError(
                f"external_bids[{idx}] must be an ExternalBidSubmission, "
                f"got {type(item).__name__}"
            )
        tick = require_int(item.tick, f"external_bids[{idx}].tick", min_value=0)
        job_id = require_non_empty_str(
            item.job_id, f"external_bids[{idx}].job_id", strict_identifier=True
        )
        if job_id not in valid_job_ids:
            raise ValueError(
                f"external_bids[{idx}].job_id references unknown job: {job_id!r}"
            )
        round_id = require_int(item.round_id, f"external_bids[{idx}].round_id", min_value=1)
        provider = require_non_empty_str(
            item.provider, f"external_bids[{idx}].provider", strict_identifier=True
        )
        label = require_non_empty_str(item.label, f"external_bids[{idx}].label")
        cleaned.append(
            ExternalBidSubmission(
                tick=tick,
                job_id=job_id,
                round_id=round_id,
                provider=provider,
                missing=item.missing,
                cost=item.cost,
                label=label,
            )
        )
    return cleaned


def build_exchange_scenario(
    seed: int = 42,
    num_jobs: int = 32,
) -> tuple[list[WorkerNodeSpec], list[ComputeJobSpec], list[ExternalBidSubmission]]:
    """Build a deterministic federated compute exchange scenario.

    Jobs arrive in simultaneous-deadline batches where multi-skilled workers
    bid concurrently across competing jobs, alongside untrusted wire bids
    exercising all six Contract Net screening rejections.
    """
    require_int(seed, "seed")
    require_int(num_jobs, "num_jobs", min_value=1, max_value=5000)

    rng = random.Random(seed)
    workers = [
        WorkerNodeSpec(
            name="node-alpha",
            offers={"gpu_inference": (1, 0), "pii_redaction": (2, 0)},
        ),
        WorkerNodeSpec(
            name="node-beta",
            offers={"gpu_inference": (2, 0), "etl_parquet": (1, 0)},
        ),
        WorkerNodeSpec(
            name="node-gamma",
            offers={"pii_redaction": (1, 0), "genomics_align": (2, 0)},
        ),
        WorkerNodeSpec(
            name="node-delta",
            offers={"etl_parquet": (2, 0), "genomics_align": (1, 0)},
        ),
        WorkerNodeSpec(
            name="node-epsilon",
            offers={
                "gpu_inference": (3, 1),
                "pii_redaction": (3, 1),
                "etl_parquet": (3, 1),
            },
        ),
        WorkerNodeSpec(
            name="node-zeta",
            offers={
                "pii_redaction": (3, 1),
                "etl_parquet": (3, 1),
                "genomics_align": (3, 1),
            },
        ),
        WorkerNodeSpec(
            name="node-eta",
            offers={"gpu_inference": (4, 2), "genomics_align": (4, 2)},
        ),
        WorkerNodeSpec(
            name="node-theta",
            offers={"pii_redaction": (4, 2), "etl_parquet": (4, 2)},
        ),
    ]

    jobs: list[ComputeJobSpec] = []
    external_bids: list[ExternalBidSubmission] = []

    batch_size = 4
    num_batches = (num_jobs + batch_size - 1) // batch_size
    for batch_idx in range(num_batches):
        batch_tick = batch_idx * 9
        batch_jobs: list[ComputeJobSpec] = []
        batch_end = min(num_jobs, (batch_idx + 1) * batch_size)
        batch_len = batch_end - batch_idx * batch_size
        j0_cap: str | None = None
        for offset in range(batch_len):
            job_num = batch_idx * batch_size + offset
            if offset == 0:
                cap = _CAPABILITIES[(job_num + rng.randint(0, 1)) % len(_CAPABILITIES)]
                j0_cap = cap
            elif batch_len >= 2 and offset == batch_len - 1 and j0_cap is not None:
                # Share j0's capability on the final job in the batch so the
                # shared top bidder is deterministically displaced into Round 2.
                cap = j0_cap
            else:
                cap = _CAPABILITIES[(job_num + rng.randint(0, 1)) % len(_CAPABILITIES)]
            job = ComputeJobSpec(
                job_id=f"job-{job_num + 1:04d}",
                summary=f"Run {cap.replace('_', ' ')} batch #{job_num + 1}",
                capability=cap,
                arrival_tick=batch_tick,
                duration=2,
                window=3,
                limit=2,
            )
            jobs.append(job)
            batch_jobs.append(job)

        # Inject malformed and ineligible wire bids BEFORE valid bids so
        # Market.submit screens them specifically as "invalid" and "ineligible".
        if batch_jobs:
            j0 = batch_jobs[0]
            eligible_j0 = [w for w in workers if j0.capability in w.offers]
            ineligible_j0 = [w for w in workers if j0.capability not in w.offers]
            first_w = eligible_j0[0]

            invalid_payloads: tuple[tuple[Any, Any], ...] = (
                (None, 1),
                (-1, 2),
                (True, 1),
                (0, None),
                (0, -1),
                (0, True),
            )
            bad_missing, bad_cost = invalid_payloads[batch_idx % len(invalid_payloads)]
            external_bids.append(
                ExternalBidSubmission(
                    tick=batch_tick,
                    job_id=j0.job_id,
                    round_id=1,
                    provider=first_w.name,
                    missing=bad_missing,
                    cost=bad_cost,
                    label="malformed_wire_bid",
                )
            )
            bad_provider = ineligible_j0[0].name if ineligible_j0 else "node-unregistered"
            external_bids.append(
                ExternalBidSubmission(
                    tick=batch_tick,
                    job_id=j0.job_id,
                    round_id=1,
                    provider=bad_provider,
                    missing=0,
                    cost=1,
                    label="ineligible_wire_bid",
                )
            )

        # Create real simultaneous-deadline contention: multi-skilled workers bid
        # on multiple simultaneously closing jobs before any award commits.
        # On the last job in a multi-job batch, only first_w bids in Round 1 so
        # busy displacement deterministically opens a Round-2 reannouncement.
        for pos, j in enumerate(batch_jobs):
            eligible = [w for w in workers if j.capability in w.offers]
            if len(batch_jobs) >= 2 and pos == len(batch_jobs) - 1:
                contenders = eligible[:1]
            else:
                contenders = eligible[:3]
            for w in contenders:
                cost, missing = w.offers[j.capability]
                external_bids.append(
                    ExternalBidSubmission(
                        tick=batch_tick,
                        job_id=j.job_id,
                        round_id=1,
                        provider=w.name,
                        missing=missing,
                        cost=cost,
                        label="concurrent_bid",
                    )
                )

        if batch_jobs:
            j0 = batch_jobs[0]
            eligible_j0 = [w for w in workers if j0.capability in w.offers]
            first_w = eligible_j0[0]
            first_cost, first_missing = first_w.offers[j0.capability]

            # Duplicate bid in the same round from an already-bidding worker
            external_bids.append(
                ExternalBidSubmission(
                    tick=batch_tick + 1,
                    job_id=j0.job_id,
                    round_id=1,
                    provider=first_w.name,
                    missing=first_missing,
                    cost=first_cost,
                    label="duplicate_wire_bid",
                )
            )
            # Late bid submitted at exact deadline (window excludes deadline itself)
            external_bids.append(
                ExternalBidSubmission(
                    tick=batch_tick + j0.window,
                    job_id=j0.job_id,
                    round_id=1,
                    provider=eligible_j0[-1].name,
                    missing=0,
                    cost=1,
                    label="late_wire_bid",
                )
            )
            # Stale Round-1 bid and active-busy Round-2 bid targeting the
            # deterministically reannounced last job in the batch.
            if len(batch_jobs) >= 2:
                target_last = batch_jobs[-1]
                external_bids.append(
                    ExternalBidSubmission(
                        tick=batch_tick + target_last.window + 1,
                        job_id=target_last.job_id,
                        round_id=1,
                        provider=eligible_j0[1].name,
                        missing=0,
                        cost=1,
                        label="stale_wire_bid",
                    )
                )
                external_bids.append(
                    ExternalBidSubmission(
                        tick=batch_tick + target_last.window + 1,
                        job_id=target_last.job_id,
                        round_id=2,
                        provider=first_w.name,
                        missing=0,
                        cost=1,
                        label="busy_wire_bid",
                    )
                )

    return workers, jobs, external_bids


def _audit_no_overlap(market: Market) -> tuple[bool, int]:
    """Verify from Market.history that no worker holds two overlapping awards."""
    active_by_provider: dict[str, str] = {}
    violations = 0
    for ev in market.history:
        if ev.kind == "award":
            if ev.provider in active_by_provider:
                violations += 1
            active_by_provider[ev.provider] = ev.job
        elif ev.kind in {"complete", "failure"}:
            if active_by_provider.get(ev.provider) == ev.job:
                del active_by_provider[ev.provider]
    return violations == 0, violations


def _run_cnp_exchange(
    workers: list[WorkerNodeSpec],
    jobs: list[ComputeJobSpec],
    external_bids: list[ExternalBidSubmission],
) -> dict[str, Any]:
    """Execute the federated compute exchange using ``contractnet.engine.Market``."""
    market = Market([Provider(w.name, dict(w.offers)) for w in workers])
    ordered_workers = sorted(workers, key=lambda w: w.name)
    job_by_id = {j.job_id: j for j in jobs}

    pending_jobs = sorted(jobs, key=lambda j: (j.arrival_tick, j.job_id))
    job_idx = 0

    # Preserve input order among equal-tick external bids so arrival-order
    # tie-breaking is deterministic and faithful to submission order.
    indexed_ext = list(enumerate(external_bids))
    indexed_ext.sort(key=lambda pair: (pair[1].tick, pair[0]))
    ext_idx = 0

    # Identify jobs whose Round-1 bidding is driven by explicit external wire
    # submissions (in-window Round-1 bids) and index all scheduled submission
    # ticks per (job_id, round_id, provider) so auto-solicit only defers to
    # external bids that fall strictly inside the open contract's bid window.
    jobs_with_round1_ext: set[str] = set()
    ext_ticks_by_key: dict[tuple[str, int, str], list[int]] = {}
    for _, sub in indexed_ext:
        spec = job_by_id.get(sub.job_id)
        if spec is None:
            continue
        if sub.round_id == 1 and spec.arrival_tick <= sub.tick < spec.arrival_tick + spec.window:
            jobs_with_round1_ext.add(sub.job_id)
        key = (sub.job_id, sub.round_id, sub.provider)
        ext_ticks_by_key.setdefault(key, []).append(sub.tick)

    active_jobs: dict[str, tuple[int, str, int]] = {}
    announced_ids: set[str] = set()
    submit_rejection_breakdown = {reason: 0 for reason in _SUBMIT_REJECTION_REASONS}
    tie_break_awards = 0
    simultaneous_close_batches = 0
    simultaneous_busy_displacements = 0

    def _next_tick(current: int) -> int | None:
        candidates: list[int] = []
        if job_idx < len(pending_jobs):
            candidates.append(pending_jobs[job_idx].arrival_tick)
        if ext_idx < len(indexed_ext):
            candidates.append(indexed_ext[ext_idx][1].tick)
        for contract in market.jobs.values():
            if contract.state == "open":
                candidates.append(contract.call.deadline)
        for _, _, done_tick in active_jobs.values():
            if done_tick > current:
                candidates.append(done_tick)
        future = [tick for tick in candidates if tick > current]
        return min(future) if future else None

    initial_candidates: list[int] = []
    if pending_jobs:
        initial_candidates.append(pending_jobs[0].arrival_tick)
    if indexed_ext:
        initial_candidates.append(indexed_ext[0][1].tick)
    t = min(initial_candidates) if initial_candidates else 0

    while True:
        # Before advance(t), snapshot contracts closing at tick t to audit
        # simultaneous-deadline batches, busy displacements, and true ties.
        closing_now = [
            c for c in market.jobs.values() if c.state == "open" and c.call.deadline == t
        ]
        if len(closing_now) >= 2:
            simultaneous_close_batches += 1

        pre_event_len = len(market.history)
        pre_bids_snapshot = {
            (c.call.job, c.call.round_id): list(c.bids.values()) for c in closing_now
        }
        simultaneous_keys = (
            set(pre_bids_snapshot) if len(closing_now) >= 2 else set()
        )

        if t > market.now:
            market.advance(t)

        # Count genuine tie-breaks (strictly among non-busy outbid competitors)
        # and close-time busy displacements at simultaneous-deadline batches.
        new_events = market.history[pre_event_len:]
        outbid_by_key: dict[tuple[str, int], set[str]] = {}
        for ev in new_events:
            if ev.kind == "reject" and ev.detail == "outbid":
                outbid_by_key.setdefault((ev.job, ev.round_id), set()).add(ev.provider)

        for ev in new_events:
            ev_key = (ev.job, ev.round_id)
            if ev.kind == "award" and ev_key in pre_bids_snapshot:
                bids_for_job = pre_bids_snapshot[ev_key]
                win_bid = next((b for b in bids_for_job if b.provider == ev.provider), None)
                if win_bid is not None:
                    outbid_providers = outbid_by_key.get(ev_key, ())
                    if any(
                        b.provider in outbid_providers and b.missing == win_bid.missing
                        for b in bids_for_job
                    ):
                        tie_break_awards += 1
            elif ev.kind == "reject" and ev.detail == "busy" and ev_key in simultaneous_keys:
                simultaneous_busy_displacements += 1

        # Register newly awarded jobs.
        for jid in sorted(announced_ids):
            contract = market.jobs[jid]
            if contract.state == "awarded" and jid not in active_jobs:
                winner = contract.winner
                assert winner is not None
                spec = job_by_id[jid]
                active_jobs[jid] = (contract.call.round_id, winner, t + spec.duration)
                market.report(jid, contract.call.round_id, winner, "progress", f"running:{jid}")

        # Complete jobs finishing at tick t (frees workers).
        done_ids = [jid for jid in sorted(active_jobs) if active_jobs[jid][2] <= t]
        for jid in done_ids:
            round_id, winner, _ = active_jobs.pop(jid)
            market.report(jid, round_id, winner, "complete", f"done:{jid}:r{round_id}")

        # Announce jobs arriving at tick t.
        while job_idx < len(pending_jobs) and pending_jobs[job_idx].arrival_tick <= t:
            spec = pending_jobs[job_idx]
            job_idx += 1
            market.announce(
                spec.job_id,
                spec.summary,
                spec.capability,
                window=spec.window,
                limit=spec.limit,
            )
            announced_ids.add(spec.job_id)

        # Deliver external wire bids scheduled at tick t (screened by Market.submit).
        while ext_idx < len(indexed_ext) and indexed_ext[ext_idx][1].tick <= t:
            _, sub = indexed_ext[ext_idx]
            ext_idx += 1
            if sub.job_id in market.jobs:
                before_submit = len(market.history)
                market.submit(
                    Bid(
                        job=sub.job_id,
                        round_id=sub.round_id,
                        provider=sub.provider,
                        missing=sub.missing,
                        cost=sub.cost,
                    )
                )
                for ev in market.history[before_submit:]:
                    if ev.kind == "reject" and ev.detail in submit_rejection_breakdown:
                        submit_rejection_breakdown[ev.detail] += 1

        # Auto-solicit idle workers via Market.solicit for reannounced rounds
        # (round_id > 1) or jobs with no Round-1 external wire bids, without
        # preempting upcoming scheduled external submissions.
        if any(c.state == "open" for c in market.jobs.values()):
            for worker in ordered_workers:
                if worker.name in market.busy:
                    continue
                pref = preferred_open_contract(market, worker.offers)
                if pref is None:
                    continue
                target_job, target_round = pref
                if target_round == 1 and target_job in jobs_with_round1_ext:
                    continue
                target_deadline = market.jobs[target_job].call.deadline
                if any(
                    t < sub_tick < target_deadline
                    for sub_tick in ext_ticks_by_key.get((target_job, target_round, worker.name), ())
                ):
                    continue
                if worker.name not in market.jobs[target_job].bids:
                    market.solicit(worker.name)

        nxt = _next_tick(t)
        if nxt is None:
            break
        t = nxt

    rejection_breakdown = {reason: 0 for reason in _REJECTION_REASONS}
    valid_bids_accepted = 0
    reannouncements = 0
    for ev in market.history:
        if ev.kind == "bid":
            valid_bids_accepted += 1
        elif ev.kind == "reject":
            rejection_breakdown[ev.detail] = rejection_breakdown.get(ev.detail, 0) + 1
        elif ev.kind == "reannounce":
            reannouncements += 1

    no_overlap_ok, overlap_violations = _audit_no_overlap(market)
    completed_ids = sorted(
        j.job_id for j in jobs if market.jobs[j.job_id].state == "complete"
    )
    exhausted_ids = sorted(
        j.job_id for j in jobs if market.jobs[j.job_id].state == "exhausted"
    )
    winners_by_job = {jid: market.jobs[jid].winner for jid in completed_ids}
    total_rejected = sum(rejection_breakdown.values())

    return {
        "jobs_completed": len(completed_ids),
        "jobs_exhausted": len(exhausted_ids),
        "valid_bids_accepted": valid_bids_accepted,
        "rejected_bids_total": total_rejected,
        "rejection_breakdown": rejection_breakdown,
        "submit_rejection_breakdown": submit_rejection_breakdown,
        "simultaneous_close_batches": simultaneous_close_batches,
        "simultaneous_busy_displacements": simultaneous_busy_displacements,
        "tie_break_awards": tie_break_awards,
        "reannouncements": reannouncements,
        "worker_utilization_valid": no_overlap_ok,
        "overlap_violations": overlap_violations,
        "event_count": len(market.history),
        "final_tick": market.now,
        "completed_ids": completed_ids,
        "exhausted_ids": exhausted_ids,
        "winners_by_job": winners_by_job,
    }


def _run_uncoordinated_exchange_baseline(
    workers: list[WorkerNodeSpec],
    jobs: list[ComputeJobSpec],
    external_bids: list[ExternalBidSubmission],
) -> dict[str, Any]:
    """Fair uncoordinated per-job matcher baseline.

    Screens numeric bid fields, worker eligibility, duplicate bids, and
    deadline bounds locally in chronological ``(tick, input_order)`` order,
    then selects the lowest-missing bid (ties by arrival order) independently
    per job WITHOUT cross-job atomic ``busy`` reservation at simultaneous
    deadlines. When a job has no Round-1 external bids (e.g. ``external_bids=[]``),
    local workers submit their cheapest compatible open-job offer symmetrically.
    """
    worker_map = {w.name: w for w in workers}
    ordered_workers = sorted(workers, key=lambda w: w.name)
    job_map = {j.job_id: j for j in jobs}

    # Sort external bids chronologically by (tick, original_index) to match
    # _run_cnp_exchange arrival ordering.
    ordered_ext = [
        sub
        for _, sub in sorted(enumerate(external_bids), key=lambda pair: (pair[1].tick, pair[0]))
    ]

    jobs_with_round1_ext: set[str] = set()
    for sub in ordered_ext:
        job = job_map.get(sub.job_id)
        if job is not None and sub.round_id == 1 and job.arrival_tick <= sub.tick < job.arrival_tick + job.window:
            jobs_with_round1_ext.add(sub.job_id)

    # Collect valid Round-1 bids per job (filtering invalid/ineligible/late/duplicate fairly).
    bids_by_job: dict[str, dict[str, tuple[int, int]]] = {j.job_id: {} for j in jobs}
    for sub in ordered_ext:
        job = job_map.get(sub.job_id)
        if job is None:
            continue
        deadline = job.arrival_tick + job.window
        if sub.round_id != 1 or sub.tick < job.arrival_tick or sub.tick >= deadline:
            continue
        worker = worker_map.get(sub.provider)
        if worker is None or job.capability not in worker.offers:
            continue
        if type(sub.missing) is not int or sub.missing < 0:
            continue
        if type(sub.cost) is not int or sub.cost < 0:
            continue
        if sub.provider in bids_by_job[job.job_id]:
            continue
        bids_by_job[job.job_id][sub.provider] = (sub.missing, sub.cost)

    # Mirror local worker bidding for jobs with no Round-1 external wire bids.
    local_only_jobs = [j for j in jobs if j.job_id not in jobs_with_round1_ext]
    if local_only_jobs:
        arrival_ticks = sorted({j.arrival_tick for j in local_only_jobs})
        for tick in arrival_ticks:
            open_local = [
                j
                for j in local_only_jobs
                if j.arrival_tick <= tick < j.arrival_tick + j.window
            ]
            for worker in ordered_workers:
                choices = [
                    (worker.offers[j.capability][0], j.arrival_tick + j.window, j.job_id, j)
                    for j in open_local
                    if j.capability in worker.offers
                ]
                if not choices:
                    continue
                _, _, target_id, target_job = min(choices)
                if worker.name not in bids_by_job[target_id]:
                    cost, missing = worker.offers[target_job.capability]
                    bids_by_job[target_id][worker.name] = (missing, cost)

    # Evaluate each job independently at its deadline without cross-job busy lock.
    worker_intervals: dict[str, list[tuple[int, int, str]]] = {}
    awarded_jobs = 0
    for job in sorted(jobs, key=lambda j: (j.arrival_tick + j.window, j.job_id)):
        cand = bids_by_job[job.job_id]
        if not cand:
            continue
        winner = min(cand.items(), key=lambda item: item[1][0])[0]
        start = job.arrival_tick + job.window
        end = start + job.duration
        worker_intervals.setdefault(winner, []).append((start, end, job.job_id))
        awarded_jobs += 1

    # Count overlapping double-bookings caused by missing cross-job reservation.
    double_bookings = 0
    for intervals in worker_intervals.values():
        intervals.sort(key=lambda iv: (iv[0], iv[2]))
        active_end = -1
        for start, end, _ in intervals:
            if start < active_end:
                double_bookings += 1
                if end > active_end:
                    active_end = end
            else:
                active_end = end

    return {
        "jobs_awarded": awarded_jobs,
        "double_bookings": double_bookings,
        "worker_utilization_valid": double_bookings == 0,
    }


def run_federated_exchange(
    workers: Iterable[WorkerNodeSpec] | None = None,
    jobs: Iterable[ComputeJobSpec] | None = None,
    external_bids: Iterable[ExternalBidSubmission] | None = None,
    *,
    seed: int = 42,
    num_jobs: int = 32,
    include_baseline: bool = True,
) -> dict[str, Any]:
    """Run the federated compute exchange via Contract Net and optional baseline."""
    if not isinstance(include_baseline, bool):
        raise ValueError("include_baseline must be a bool")

    if workers is None and jobs is None and external_bids is None:
        validated_workers, validated_jobs, validated_ext = build_exchange_scenario(
            seed=seed, num_jobs=num_jobs
        )
    elif workers is not None and jobs is not None:
        validated_workers = _validate_workers(workers)
        validated_jobs = _validate_jobs(jobs)
        valid_ids = {j.job_id for j in validated_jobs}
        validated_ext = (
            _validate_external_bids(external_bids, valid_ids)
            if external_bids is not None
            else []
        )
    else:
        raise ValueError(
            "provide workers and jobs together, or omit all three to use default scenario"
        )

    cnp = _run_cnp_exchange(validated_workers, validated_jobs, validated_ext)
    baseline = (
        _run_uncoordinated_exchange_baseline(
            validated_workers, validated_jobs, validated_ext
        )
        if include_baseline
        else None
    )

    metrics: dict[str, Any] = {
        "jobs_total": len(validated_jobs),
        "jobs_completed": cnp["jobs_completed"],
        "jobs_exhausted": cnp["jobs_exhausted"],
        "valid_bids_accepted": cnp["valid_bids_accepted"],
        "rejected_bids_total": cnp["rejected_bids_total"],
        "rejection_breakdown": dict(cnp["rejection_breakdown"]),
        "submit_rejection_breakdown": dict(cnp["submit_rejection_breakdown"]),
        "simultaneous_close_batches": cnp["simultaneous_close_batches"],
        "simultaneous_busy_displacements": cnp["simultaneous_busy_displacements"],
        "tie_break_awards": cnp["tie_break_awards"],
        "reannouncements": cnp["reannouncements"],
        "cnp_overlap_violations": cnp["overlap_violations"],
        "worker_utilization_valid": cnp["worker_utilization_valid"],
    }

    if baseline is not None:
        metrics.update(
            {
                "baseline_double_bookings": baseline["double_bookings"],
                "double_bookings_prevented": (
                    baseline["double_bookings"] - cnp["overlap_violations"]
                ),
            }
        )

    result: dict[str, Any] = {"contract_net": cnp}
    if baseline is not None:
        result["uncoordinated_baseline"] = baseline

    return {
        "slug": SLUG,
        "title": TITLE,
        "summary": SUMMARY,
        "metrics": metrics,
        "result": result,
    }

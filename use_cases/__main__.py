"""CLI runner for practical Contract Net use cases."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from typing import Any

from . import (
    run_all_use_cases,
    run_claims_triage,
    run_federated_exchange,
    run_incident_failover,
)

_RUNNERS: dict[str, Callable[..., dict[str, Any]]] = {
    "claims_triage_routing": run_claims_triage,
    "incident_failover_dispatch": run_incident_failover,
    "federated_bid_gateway": run_federated_exchange,
}


def _parse_int_arg(raw: str) -> int:
    try:
        return int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected integer, got {raw!r}") from exc


def _format_summary(payload: dict[str, Any]) -> str:
    lines = [f"Contract Net Practical Use Cases (seed={payload['seed']})", "=" * 68]
    for entry in payload["use_cases"]:
        slug = entry["slug"]
        title = entry["title"]
        metrics = entry["metrics"]
        lines.append(f"\n[{slug}] {title}")
        lines.append(f"  Summary: {entry['summary']}")
        if slug == "claims_triage_routing":
            lines.append(
                f"  Completed: {metrics['claims_completed']}/{metrics['claims_total']} "
                f"(exhausted={metrics['claims_exhausted']}, outbid={metrics['outbid_count']})"
            )
            lines.append(
                f"  Missing inputs: CNP={metrics['cnp_total_missing_inputs']} vs "
                f"Baseline={metrics['baseline_total_missing_inputs']} "
                f"(saved={metrics['missing_inputs_saved']}, "
                f"reduction={metrics['missing_input_reduction_pct']}%)"
            )
            lines.append(
                f"  Specialist win rate: CNP={metrics['specialist_win_rate']:.2%} vs "
                f"Baseline={metrics['baseline_specialist_win_rate']:.2%} "
                f"(avg wait={metrics['avg_award_wait_ticks']:.2f} ticks)"
            )
        elif slug == "incident_failover_dispatch":
            lines.append(
                f"  Resolved: CNP={metrics['incidents_completed']}/{metrics['incidents_total']} "
                f"({metrics['cnp_resolution_rate']:.2%}) vs "
                f"Baseline={metrics['baseline_incidents_completed']}/{metrics['incidents_total']} "
                f"({metrics['baseline_resolution_rate']:.2%})"
            )
            lines.append(
                f"  Failover recoveries: {metrics['failover_recoveries']} "
                f"(reannouncements={metrics['reannouncements']}, "
                f"exhausted={metrics['incidents_exhausted']})"
            )
            lines.append(
                f"  Fencing: stale ignored={metrics['stale_reports_ignored']}/"
                f"{metrics['stale_reports_sent']}, "
                f"duplicates blocked={metrics['duplicate_completions_blocked']}, "
                f"single_completion={metrics['single_completion_invariant_held']}"
            )
        elif slug == "federated_bid_gateway":
            brk = metrics["rejection_breakdown"]
            brk_text = ", ".join(f"{k}={brk[k]}" for k in sorted(brk))
            lines.append(
                f"  Completed: {metrics['jobs_completed']}/{metrics['jobs_total']} "
                f"(exhausted={metrics['jobs_exhausted']}, "
                f"simultaneous_batches={metrics['simultaneous_close_batches']})"
            )
            lines.append(
                f"  Reservation: CNP overlaps={metrics['cnp_overlap_violations']} vs "
                f"Baseline double-bookings={metrics['baseline_double_bookings']} "
                f"(prevented={metrics['double_bookings_prevented']})"
            )
            lines.append(
                f"  Bid screening: accepted={metrics['valid_bids_accepted']}, "
                f"rejected={metrics['rejected_bids_total']} ({brk_text})"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m use_cases",
        description="Run practical Contract Net task-routing use cases offline.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit structured JSON output.",
    )
    parser.add_argument(
        "--seed",
        type=_parse_int_arg,
        default=42,
        help="Deterministic random seed (default: 42).",
    )
    parser.add_argument(
        "--case",
        choices=sorted(_RUNNERS),
        default=None,
        help="Run a single use case by slug instead of all use cases.",
    )
    args = parser.parse_args(argv)

    if args.case is not None:
        payload = {
            "seed": args.seed,
            "use_cases": [_RUNNERS[args.case](seed=args.seed)],
        }
    else:
        payload = run_all_use_cases(seed=args.seed)

    if args.as_json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(_format_summary(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

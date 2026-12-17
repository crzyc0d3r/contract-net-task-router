"""Offline wall-clock, memory, and scaling benchmarks for Contract Net use cases.

Measures each practical use case across three workload scales (small, medium,
large) using ``time.perf_counter()`` with pre-built scenario fixtures outside
the timed loop, isolated ``tracemalloc`` peak memory profiling, separate fair
baseline latency measurement, and deterministic solution-quality metrics.
"""

from __future__ import annotations

import argparse
import copy
import functools
import gc
import json
import math
import statistics
import time
import tracemalloc
from collections.abc import Callable
from typing import Any

from use_cases._validation import require_int
from use_cases.claims_triage_routing import (
    SLUG as CLAIMS_SLUG,
    TITLE as CLAIMS_TITLE,
    _run_cnp_claims,
    _run_first_available_claims,
    _validate_adjusters,
    _validate_claims,
    build_claims_scenario,
    run_claims_triage,
)
from use_cases.federated_bid_gateway import (
    SLUG as EXCHANGE_SLUG,
    TITLE as EXCHANGE_TITLE,
    _run_cnp_exchange,
    _run_uncoordinated_exchange_baseline,
    _validate_external_bids,
    _validate_jobs,
    _validate_workers,
    build_exchange_scenario,
    run_federated_exchange,
)
from use_cases.incident_failover_dispatch import (
    SLUG as INCIDENT_SLUG,
    TITLE as INCIDENT_TITLE,
    _run_cnp_incidents,
    _run_single_round_incidents,
    _validate_incidents,
    _validate_responders,
    build_incident_scenario,
    run_incident_failover,
)

_WARMUP_RUNS = 2

_SCALES: dict[str, tuple[tuple[str, int], ...]] = {
    CLAIMS_SLUG: (("small", 18), ("medium", 36), ("large", 72)),
    INCIDENT_SLUG: (("small", 15), ("medium", 30), ("large", 60)),
    EXCHANGE_SLUG: (("small", 16), ("medium", 32), ("large", 64)),
}


def _percentile(sorted_samples: list[float], fraction: float) -> float:
    """Compute linear-interpolated percentile on non-empty sorted samples."""
    if len(sorted_samples) == 1:
        return sorted_samples[0]
    pos = (len(sorted_samples) - 1) * fraction
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_samples[lo]
    weight = pos - lo
    return sorted_samples[lo] + (sorted_samples[hi] - sorted_samples[lo]) * weight


def _time_callable(fn: Callable[[], Any], runs: int) -> dict[str, float]:
    """Run warmup iterations then measure wall-clock latency over ``runs`` calls."""
    for _ in range(_WARMUP_RUNS):
        fn()

    gc.collect()
    samples_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        samples_ms.append(elapsed_ms)

    samples_ms.sort()
    mean_ms = statistics.fmean(samples_ms)
    p50_ms = _percentile(samples_ms, 0.50)
    p95_ms = _percentile(samples_ms, 0.95)
    ops_per_sec = 1000.0 / mean_ms if mean_ms > 0.0 else 0.0
    return {
        "mean_ms": round(mean_ms, 4),
        "p50_ms": round(p50_ms, 4),
        "p95_ms": round(max(p95_ms, p50_ms), 4),
        "min_ms": round(samples_ms[0], 4),
        "max_ms": round(samples_ms[-1], 4),
        "ops_per_sec": round(ops_per_sec, 2),
    }


def _measure_peak_memory_kb(fn: Callable[[], Any]) -> float:
    """Measure peak Python heap allocation in KiB for one isolated execution."""
    gc.collect()
    tracemalloc.start()
    try:
        fn()
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return round(peak_bytes / 1024.0, 2)


def _benchmark_scale(
    *,
    scale_label: str,
    workload_size: int,
    cnp_fn: Callable[[], Any],
    baseline_fn: Callable[[], Any],
    quality_metrics: dict[str, Any],
    runs: int,
) -> dict[str, Any]:
    cnp_timing = _time_callable(cnp_fn, runs)
    base_timing = _time_callable(baseline_fn, runs)
    peak_memory_kb = _measure_peak_memory_kb(cnp_fn)
    baseline_peak_memory_kb = _measure_peak_memory_kb(baseline_fn)
    return {
        "scale": scale_label,
        "workload_size": workload_size,
        "runs": runs,
        "warmup_runs": _WARMUP_RUNS,
        "mean_ms": cnp_timing["mean_ms"],
        "p50_ms": cnp_timing["p50_ms"],
        "p95_ms": cnp_timing["p95_ms"],
        "min_ms": cnp_timing["min_ms"],
        "max_ms": cnp_timing["max_ms"],
        "ops_per_sec": cnp_timing["ops_per_sec"],
        "peak_memory_kb": peak_memory_kb,
        "baseline_mean_ms": base_timing["mean_ms"],
        "baseline_p50_ms": base_timing["p50_ms"],
        "baseline_p95_ms": base_timing["p95_ms"],
        "baseline_peak_memory_kb": baseline_peak_memory_kb,
        "quality_metrics": quality_metrics,
    }


def _bench_claims(runs: int, seed: int) -> dict[str, Any]:
    scaling: list[dict[str, Any]] = []
    for scale_label, n_claims in _SCALES[CLAIMS_SLUG]:
        raw_adjusters, raw_claims = build_claims_scenario(seed=seed, num_claims=n_claims)
        adjusters = _validate_adjusters(raw_adjusters)
        claims = _validate_claims(raw_claims)
        # Capture deterministic quality metrics once via public API outside timing loops.
        full = run_claims_triage(adjusters, claims, include_baseline=True)
        entry = _benchmark_scale(
            scale_label=scale_label,
            workload_size=n_claims,
            cnp_fn=functools.partial(_run_cnp_claims, adjusters, claims),
            baseline_fn=functools.partial(_run_first_available_claims, adjusters, claims),
            quality_metrics=full["metrics"],
            runs=runs,
        )
        scaling.append(entry)

    primary = next(s for s in scaling if s["scale"] == "medium")
    return {
        "slug": CLAIMS_SLUG,
        "title": CLAIMS_TITLE,
        "primary_scale": primary["scale"],
        "workload_size": primary["workload_size"],
        "runs": runs,
        "warmup_runs": _WARMUP_RUNS,
        "mean_ms": primary["mean_ms"],
        "p50_ms": primary["p50_ms"],
        "p95_ms": primary["p95_ms"],
        "min_ms": primary["min_ms"],
        "max_ms": primary["max_ms"],
        "ops_per_sec": primary["ops_per_sec"],
        "peak_memory_kb": primary["peak_memory_kb"],
        "baseline_mean_ms": primary["baseline_mean_ms"],
        "baseline_p50_ms": primary["baseline_p50_ms"],
        "baseline_p95_ms": primary["baseline_p95_ms"],
        "baseline_peak_memory_kb": primary["baseline_peak_memory_kb"],
        "quality_metrics": copy.deepcopy(primary["quality_metrics"]),
        "scaling": scaling,
    }


def _bench_incidents(runs: int, seed: int) -> dict[str, Any]:
    scaling: list[dict[str, Any]] = []
    for scale_label, n_incidents in _SCALES[INCIDENT_SLUG]:
        raw_responders, raw_incidents = build_incident_scenario(
            seed=seed, num_incidents=n_incidents
        )
        responders = _validate_responders(raw_responders)
        incidents = _validate_incidents(raw_incidents)
        full = run_incident_failover(responders, incidents, include_baseline=True)
        entry = _benchmark_scale(
            scale_label=scale_label,
            workload_size=n_incidents,
            cnp_fn=functools.partial(_run_cnp_incidents, responders, incidents),
            baseline_fn=functools.partial(_run_single_round_incidents, responders, incidents),
            quality_metrics=full["metrics"],
            runs=runs,
        )
        scaling.append(entry)

    primary = next(s for s in scaling if s["scale"] == "medium")
    return {
        "slug": INCIDENT_SLUG,
        "title": INCIDENT_TITLE,
        "primary_scale": primary["scale"],
        "workload_size": primary["workload_size"],
        "runs": runs,
        "warmup_runs": _WARMUP_RUNS,
        "mean_ms": primary["mean_ms"],
        "p50_ms": primary["p50_ms"],
        "p95_ms": primary["p95_ms"],
        "min_ms": primary["min_ms"],
        "max_ms": primary["max_ms"],
        "ops_per_sec": primary["ops_per_sec"],
        "peak_memory_kb": primary["peak_memory_kb"],
        "baseline_mean_ms": primary["baseline_mean_ms"],
        "baseline_p50_ms": primary["baseline_p50_ms"],
        "baseline_p95_ms": primary["baseline_p95_ms"],
        "baseline_peak_memory_kb": primary["baseline_peak_memory_kb"],
        "quality_metrics": copy.deepcopy(primary["quality_metrics"]),
        "scaling": scaling,
    }


def _bench_exchange(runs: int, seed: int) -> dict[str, Any]:
    scaling: list[dict[str, Any]] = []
    for scale_label, n_jobs in _SCALES[EXCHANGE_SLUG]:
        raw_workers, raw_jobs, raw_ext = build_exchange_scenario(
            seed=seed, num_jobs=n_jobs
        )
        workers = _validate_workers(raw_workers)
        jobs = _validate_jobs(raw_jobs)
        ext_bids = _validate_external_bids(raw_ext, {j.job_id for j in jobs})
        full = run_federated_exchange(workers, jobs, ext_bids, include_baseline=True)
        entry = _benchmark_scale(
            scale_label=scale_label,
            workload_size=n_jobs,
            cnp_fn=functools.partial(_run_cnp_exchange, workers, jobs, ext_bids),
            baseline_fn=functools.partial(
                _run_uncoordinated_exchange_baseline, workers, jobs, ext_bids
            ),
            quality_metrics=full["metrics"],
            runs=runs,
        )
        scaling.append(entry)

    primary = next(s for s in scaling if s["scale"] == "medium")
    return {
        "slug": EXCHANGE_SLUG,
        "title": EXCHANGE_TITLE,
        "primary_scale": primary["scale"],
        "workload_size": primary["workload_size"],
        "runs": runs,
        "warmup_runs": _WARMUP_RUNS,
        "mean_ms": primary["mean_ms"],
        "p50_ms": primary["p50_ms"],
        "p95_ms": primary["p95_ms"],
        "min_ms": primary["min_ms"],
        "max_ms": primary["max_ms"],
        "ops_per_sec": primary["ops_per_sec"],
        "peak_memory_kb": primary["peak_memory_kb"],
        "baseline_mean_ms": primary["baseline_mean_ms"],
        "baseline_p50_ms": primary["baseline_p50_ms"],
        "baseline_p95_ms": primary["baseline_p95_ms"],
        "baseline_peak_memory_kb": primary["baseline_peak_memory_kb"],
        "quality_metrics": copy.deepcopy(primary["quality_metrics"]),
        "scaling": scaling,
    }


def run_benchmarks(runs: int = 20, seed: int = 42) -> dict[str, Any]:
    """Execute all offline use-case benchmarks and return structured results."""
    require_int(runs, "runs", min_value=1, max_value=1000)
    require_int(seed, "seed")
    return {
        "seed": seed,
        "runs": runs,
        "warmup_runs": _WARMUP_RUNS,
        "benchmarks": [
            _bench_claims(runs=runs, seed=seed),
            _bench_incidents(runs=runs, seed=seed),
            _bench_exchange(runs=runs, seed=seed),
        ],
    }


def _format_table(payload: dict[str, Any]) -> str:
    lines = [
        f"Contract Net Use-Case Benchmarks (runs={payload['runs']}, seed={payload['seed']})",
        "=" * 97,
        (
            f"{'Use Case':28} {'Scale':11} {'Mean(ms)':>9} {'P50(ms)':>9} "
            f"{'P95(ms)':>9} {'Ops/s':>9} {'Peak(KB)':>9} {'Base(ms)':>9}"
        ),
        "-" * 97,
    ]
    for bench in payload["benchmarks"]:
        for sc in bench["scaling"]:
            label = f"{sc['scale']}({sc['workload_size']})"
            lines.append(
                f"{bench['slug']:28} {label:11} "
                f"{sc['mean_ms']:9.3f} {sc['p50_ms']:9.3f} {sc['p95_ms']:9.3f} "
                f"{sc['ops_per_sec']:9.1f} {sc['peak_memory_kb']:9.1f} "
                f"{sc['baseline_mean_ms']:9.3f}"
            )
        lines.append("-" * 97)
    return "\n".join(lines)


def _parse_int_arg(raw: str) -> int:
    try:
        return int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected integer, got {raw!r}") from exc


def _parse_positive_int_arg(raw: str) -> int:
    val = _parse_int_arg(raw)
    if val < 1 or val > 1000:
        raise argparse.ArgumentTypeError(f"runs must be between 1 and 1000, got {val}")
    return val


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks.bench_use_cases",
        description="Run offline latency, memory, and scaling benchmarks.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit structured JSON benchmark report.",
    )
    parser.add_argument(
        "--runs",
        type=_parse_positive_int_arg,
        default=20,
        help="Timed iterations per benchmark scale (1-1000, default: 20).",
    )
    parser.add_argument(
        "--seed",
        type=_parse_int_arg,
        default=42,
        help="Deterministic random seed (default: 42).",
    )
    args = parser.parse_args(argv)

    payload = run_benchmarks(runs=args.runs, seed=args.seed)
    if args.as_json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(_format_table(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# Contract Net task router

An invoice arrives before the specialist is online. Assigning it immediately to a generalist would require two extra inputs. This simulator waits for a three-tick bid window and picks a specialist who needs none. A second scenario shows how to recover when that specialist fails.

## Quickstart

Run from the repository root with Python 3.10 or newer. The examples need no packages, network access or keys.

```sh
python -m contractnet
python -m contractnet --fail
python -m unittest discover -s tests -v
```

With `--fail`, the second round awards the work to the generalist. The old specialist's late completion appears as `ignored`. Each trace line identifies its logical time, round and sender. Document results are synthetic messages.

## How selection works

A manager advertises a summary, required capability, bid fields and expiry. Each idle provider ranks compatible work by processing cost, deadline and job ID. The manager prefers the bid requesting the fewest additional inputs, breaking ties by arrival order. Providers and managers therefore make different decisions.

![Providers bid for announced work. Failed or unawarded jobs can enter another round.](docs/architecture.svg)

At simultaneous deadlines the smallest job ID closes first. Its winner becomes unavailable for competing awards. The bid window excludes the deadline itself. Reports must match the current job, round and winner. A retry opens a fresh bid window. The caller explicitly solicits providers again and advances time.

## Practical Use Cases

Three offline operational scenarios exercise `contractnet.engine.Market` and `contractnet.model` end to end without external packages or API keys:

1. **Multi-Line Insurance Claims Triage (`use_cases/claims_triage_routing.py`)**: Models a 24/7 generalist intake desk alongside staggered regional specialist shifts. Waiting through Contract Net's 3-tick bid window via `Market.announce`, `Market.solicit`, `Market.advance`, and `Market.report` captures incoming specialists and avoids cross-assignment cascades, cutting missing-input clarifications by 86.54% (7 vs. 52 across 36 claims) relative to a fair greedy first-available dispatcher that picks the best currently idle adjuster immediately.
2. **Cloud Incident Failover Dispatch (`use_cases/incident_failover_dispatch.py`)**: Simulates production SRE incident remediation with mid-flight responder failures, bounded retry exhaustion, and delayed or duplicate completion webhooks. Exercises `Market.report` progress/failure/complete lifecycles, automatic reannouncements (`round_id + 1`), and round-ID/winner fencing, raising resolution from 66.67% to 90.00% (27/30 resolved, 3 explicitly exhausted) while ignoring 12/12 stale reports and 9/9 duplicate completions.
3. **Federated Compute Job Exchange (`use_cases/federated_bid_gateway.py`)**: Runs multi-tenant compute batches with simultaneous deadlines and faulty wire bids. Directly exercises `Market.submit` screening across all six rejection rules (`invalid` including `None`, negative, and boolean payloads, `duplicate`, `late`, `stale`, `ineligible`, and `busy`, each hit on all 8/8 batches), arrival-order tie-breaking, and atomic cross-job reservation (`0` worker overlaps vs. `15` double-bookings in an uncoordinated per-job matcher).

Run all three scenarios (human-readable or structured JSON):

```sh
python -m use_cases
python -m use_cases --json --seed 42
python -m use_cases --case federated_bid_gateway --json
```

## Benchmarks

Run the offline benchmark harness across three workload scales (`small`, `medium`, `large`) with pre-built scenario fixtures excluded from timed loops, `time.perf_counter()` latency sampling (2 warmup + 20 timed runs by default), separate baseline latency measurement, and isolated `tracemalloc` peak heap profiling:

```sh
python -m benchmarks.bench_use_cases
python -m benchmarks.bench_use_cases --json --runs 20 --seed 42
```

Measured locally on Python 3.13 (Windows, `runs=20`, `seed=42`; `Ops/s` denotes full scenario executions per second; deterministic quality metrics are invariant across `PYTHONHASHSEED`, while wall-clock timings vary by host):

| Use Case | Scale (Tasks) | Mean (ms) | P50 (ms) | P95 (ms) | Ops/s | Peak (KB) | Baseline Mean (ms) | Deterministic Quality Outcome |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `claims_triage_routing` | small (18) | 0.557 | 0.557 | 0.565 | 1795.3 | 65.2 | 0.051 | 4 vs. 25 missing inputs (-84.0%) |
| `claims_triage_routing` | medium (36) | 1.601 | 1.599 | 1.615 | 624.8 | 131.5 | 0.109 | 7 vs. 52 missing inputs (-86.5%) |
| `claims_triage_routing` | large (72) | 5.100 | 5.097 | 5.140 | 196.1 | 259.1 | 0.270 | 11 vs. 100 missing inputs (-89.0%) |
| `incident_failover_dispatch` | small (15) | 0.602 | 0.602 | 0.609 | 1661.3 | 60.5 | 0.034 | 93.3% vs. 66.7% resolved; 5/5 stale ignored |
| `incident_failover_dispatch` | medium (30) | 1.329 | 1.327 | 1.341 | 752.5 | 115.1 | 0.066 | 90.0% vs. 66.7% resolved; 12/12 stale ignored |
| `incident_failover_dispatch` | large (60) | 3.073 | 3.071 | 3.095 | 325.4 | 214.7 | 0.129 | 90.0% vs. 66.7% resolved; 25/25 stale ignored |
| `federated_bid_gateway` | small (16) | 0.604 | 0.602 | 0.612 | 1654.9 | 71.6 | 0.034 | 0 overlaps vs. 8 baseline double-bookings |
| `federated_bid_gateway` | medium (32) | 1.340 | 1.336 | 1.360 | 746.3 | 138.0 | 0.068 | 0 overlaps vs. 15 baseline double-bookings |
| `federated_bid_gateway` | large (64) | 3.281 | 3.269 | 3.350 | 304.8 | 266.3 | 0.132 | 0 overlaps vs. 30 baseline double-bookings |

## Code map

| File | Responsibility |
| --- | --- |
| `contractnet/__init__.py` | Defines the package. |
| `contractnet/model.py` | Defines public messages, provider offers, mutable contract state and immutable trace events. |
| `contractnet/engine.py` | Uses the model to manage time, screen bids, reserve providers and process reports. |
| `contractnet/__main__.py` | Drives the invoice example and prints the event trace. |
| `use_cases/__init__.py` | Registers and exports the practical use-case runners and scenario builders. |
| `use_cases/__main__.py` | CLI entrypoint running all or selected use cases in text or `--json` format. |
| `use_cases/_validation.py` | Shared strict input validation, defensive copying, and open-contract lookup helpers. |
| `use_cases/claims_triage_routing.py` | Multi-line insurance claims triage comparing Contract Net bid windows against greedy first-available dispatch. |
| `use_cases/incident_failover_dispatch.py` | Cloud incident failover dispatch exercising bounded reannouncements, exhaustion, and stale-report fencing. |
| `use_cases/federated_bid_gateway.py` | Federated compute job exchange exercising simultaneous-deadline reservation, tie-breaking, and six-rule bid screening. |
| `benchmarks/__init__.py` | Exposes the offline benchmark suite entrypoint. |
| `benchmarks/bench_use_cases.py` | Multi-scale wall-clock, peak memory, and baseline benchmark harness supporting `--json`, `--runs`, and `--seed`. |
| `tests/__init__.py` | Identifies the test package. |
| `tests/test_engine.py` | Exercises selection, competing awards, time limits, retries and duplicate reports. |
| `tests/test_use_cases.py` | Verifies all three practical use cases, baselines, input validation, `PYTHONHASHSEED` determinism, and benchmarks. |

## Sources and scope

[Smith's Contract Net paper](https://publications.gc.ca/collections/collection_2025/rddc-drdc/D68-18-2-1982-eng.pdf) describes mutual selection and task announcements. This example uses its least-additional-information bid preference. Explicit rejection and completion or failure notifications draw on the [FIPA Contract Net specification](https://citeseerx.ist.psu.edu/document?doi=549b7fcda2d0b05ced04776ae38ba4f835921f6a&repid=rep1&type=pdf). The bounded retry policy and single-process logical clock are simulation choices. No wire transport or FIPA message encoding is required.

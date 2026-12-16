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

```mermaid
flowchart TD
    A[Announce work] --> B[Providers rank jobs]
    B --> C[Validate bids]
    C --> D{Available at deadline?}
    D -->|Yes| E[Award one and reject others]
    E --> F{Report}
    F -->|Progress| F
    F -->|Complete| G[Record result]
    F -->|Failure| H{Rounds left?}
    D -->|No| H
    H -->|Yes| A
    H -->|No| I[Exhausted]
```

At simultaneous deadlines the smallest job ID closes first. Its winner becomes unavailable for competing awards. The bid window excludes the deadline itself. Reports must match the current job, round and winner. A retry opens a fresh bid window. The caller explicitly solicits providers again and advances time.

## Code map

| File | Responsibility |
| --- | --- |
| `contractnet/__init__.py` | Defines the package. |
| `contractnet/model.py` | Defines public messages, provider offers, mutable contract state and immutable trace events. |
| `contractnet/engine.py` | Uses the model to manage time, screen bids, reserve providers and process reports. |
| `contractnet/__main__.py` | Drives the invoice example and prints the event trace. |
| `tests/__init__.py` | Identifies the test package. |
| `tests/test_engine.py` | Exercises selection, competing awards, time limits, retries and duplicate reports. |

## Sources and scope

[Smith's Contract Net paper](https://publications.gc.ca/collections/collection_2025/rddc-drdc/D68-18-2-1982-eng.pdf) describes mutual selection and task announcements. This example uses its least-additional-information bid preference. Explicit rejection and completion or failure notifications draw on the [FIPA Contract Net specification](https://citeseerx.ist.psu.edu/document?doi=549b7fcda2d0b05ced04776ae38ba4f835921f6a&repid=rep1&type=pdf). The bounded retry policy and single-process logical clock are simulation choices. No wire transport or FIPA message encoding is required.

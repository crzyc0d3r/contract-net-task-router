"""Demonstrate a late specialist and optional failure recovery."""
import argparse
from .engine import Market
from .model import Provider


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fail", action="store_true", help="fail the first award")
    args = parser.parse_args()
    market = Market([Provider("general", {"invoice": (4, 2)}),
                     Provider("specialist", {"invoice": (1, 0)}),
                     Provider("editor", {"proof": (2, 0)})])
    market.announce("inv-13", "Extract invoice totals", "invoice")
    market.solicit("editor")
    market.solicit("general")
    market.advance(2)
    market.solicit("specialist")
    market.advance(3)
    task = market.jobs["inv-13"]
    first = next(e.provider for e in market.history if e.kind == "bid")
    print(f"First available: {first}. Selected: {task.winner}.")
    market.report("inv-13", 1, task.winner, "progress", "read page 1")
    if args.fail:
        market.report("inv-13", 1, task.winner, "failure", "reader unavailable")
        market.solicit("general")
        market.advance(6)
        market.report("inv-13", 1, "specialist", "complete", "late reply")
    market.report("inv-13", task.call.round_id, task.winner, "complete", "USD 125.40")
    for e in market.history:
        print(f"t={e.tick} round={e.round_id} {e.kind:10} {e.provider:10} {e.detail}")


if __name__ == "__main__":
    main()

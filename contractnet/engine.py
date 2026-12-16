"""Contract Net negotiation on a synchronized, explicitly advanced clock."""
from dataclasses import replace
from .model import Announcement, Bid, Contract, Event, Provider


class Market:
    def __init__(self, providers: list[Provider]):
        self.providers = {p.name: p for p in providers}
        if len(self.providers) != len(providers):
            raise ValueError("duplicate provider")
        self.now = 0
        self.jobs: dict[str, Contract] = {}
        self.busy: dict[str, str] = {}
        self.history: list[Event] = []

    def _log(self, call, kind, provider="", detail=""):
        self.history.append(Event(self.now, call.job, call.round_id,
                                  provider, kind, detail))

    def announce(self, job, summary, skill, window=3, limit=2):
        if job in self.jobs or min(window, limit) < 1:
            raise ValueError("require unique job, positive window and round limit")
        call = Announcement(job, 1, summary, skill, ("missing", "cost"),
                            self.now + window)
        self.jobs[job] = Contract(call, window, limit)
        self._log(call, "announce", detail=summary)
        return call

    def solicit(self, name):
        """Each idle specialist proposes on its cheapest compatible open job."""
        provider = self.providers[name]
        choices = []
        for contract in self.jobs.values():
            if contract.state != "open":
                continue
            call = contract.call
            if name in self.busy:
                self._log(call, "busy", name)
            elif call.skill not in provider.offers:
                self._log(call, "ineligible", name)
            else:
                cost, missing = provider.offers[call.skill]
                choices.append((cost, call.deadline, call.job, missing, call))
        if not choices:
            return False
        cost, _, job, missing, call = min(choices)
        return self.submit(Bid(job, call.round_id, name, missing, cost))

    def submit(self, bid: Bid):
        contract = self.jobs[bid.job]
        call = contract.call
        provider = self.providers.get(bid.provider)
        if bid.round_id != call.round_id:
            reason = "stale"
        elif contract.state != "open" or self.now >= call.deadline:
            reason = "late"
        elif not provider or call.skill not in provider.offers:
            reason = "ineligible"
        elif bid.provider in self.busy:
            reason = "busy"
        elif bid.provider in contract.bids:
            reason = "duplicate"
        elif any(type(getattr(bid, f)) is not int or getattr(bid, f) < 0
                 for f in call.fields):
            reason = "invalid"
        else:
            contract.bids[bid.provider] = bid
            self._log(call, "bid", bid.provider, f"inputs needed={bid.missing}")
            return True
        self._log(replace(call, round_id=bid.round_id), "reject", bid.provider, reason)
        return False

    def _retry(self, contract, reason):
        call = contract.call
        contract.winner = None
        contract.bids.clear()
        if call.round_id >= contract.limit:
            contract.state = "exhausted"
            self._log(call, "exhausted", detail=reason)
            return
        contract.call = replace(call, round_id=call.round_id + 1,
                                deadline=self.now + contract.window)
        contract.state = "open"
        self._log(contract.call, "reannounce", detail=reason)

    def _close(self, contract):
        call = contract.call
        # Stable min and insertion-ordered bids preserve arrival order on ties.
        free = (b for b in contract.bids.values() if b.provider not in self.busy)
        winner = min(free, key=lambda b: b.missing, default=None)
        for bid in contract.bids.values():
            if bid != winner:
                reason = "busy" if bid.provider in self.busy else "outbid"
                self._log(call, "reject", bid.provider, reason)
        if winner is None:
            self._retry(contract, "no available bidder")
            return
        contract.state = "awarded"
        contract.winner = winner.provider
        self.busy[winner.provider] = call.job
        self._log(call, "award", winner.provider)

    def advance(self, tick):
        if tick < self.now:
            raise ValueError("clock cannot go backwards")
        while True:
            due = [c for c in self.jobs.values()
                   if c.state == "open" and c.call.deadline <= tick]
            if not due:
                break
            contract = min(due, key=lambda c: (c.call.deadline, c.call.job))
            self.now = contract.call.deadline
            self._close(contract)
        self.now = tick

    def report(self, job, round_id, provider, kind, detail):
        if kind not in {"progress", "failure", "complete"}:
            raise ValueError("invalid report type")
        c = self.jobs[job]
        if (c.state, c.call.round_id, c.winner) != ("awarded", round_id, provider):
            self._log(replace(c.call, round_id=round_id), "ignored", provider, kind)
            return False
        self._log(c.call, kind, provider, detail)
        if kind != "progress":
            del self.busy[provider]
            if kind == "failure":
                self._retry(c, detail)
            else:
                c.state, c.result = "complete", detail
        return True

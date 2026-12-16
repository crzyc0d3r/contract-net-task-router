import unittest
from contractnet.engine import Market
from contractnet.model import Bid, Provider


class NegotiationTests(unittest.TestCase):
    def setUp(self):
        self.m = Market([Provider("a", {"pdf": (4, 3), "txt": (1, 0)}),
                         Provider("b", {"pdf": (2, 1)}),
                         Provider("c", {"pdf": (1, 1)})])
        self.m.announce("p", "Extract pages", "pdf")
        self.c = self.m.jobs["p"]

    def test_wait_for_better_fit(self):
        self.m.solicit("a")
        self.m.advance(2)
        self.m.solicit("b")
        self.assertIsNone(self.c.winner)
        self.m.advance(3)
        self.assertEqual(self.c.winner, "b")
        self.assertEqual(self.m.history[-2].detail, "outbid")

    def test_tie_by_arrival(self):
        self.m.solicit("c")
        self.m.solicit("b")
        self.m.advance(3)
        self.assertEqual(self.c.winner, "c")

    def test_invalid_duplicate_and_late(self):
        self.assertFalse(self.m.submit(Bid("p", 1, "a", None, 2)))
        self.assertTrue(self.m.solicit("a"))
        self.assertFalse(self.m.solicit("a"))
        self.m.advance(3)
        self.assertFalse(self.m.submit(Bid("p", 1, "b", 0, 1)))
        self.assertEqual([e.detail for e in self.m.history if e.kind == "reject"],
                         ["invalid", "duplicate", "late"])

    def test_local_ranking_and_eligibility(self):
        self.m.announce("t", "Clean text", "txt")
        self.m.solicit("a")
        self.m.solicit("b")
        self.assertEqual(list(self.c.bids), ["b"])
        self.assertIn("a", self.m.jobs["t"].bids)
        self.assertIn("ineligible", [e.kind for e in self.m.history])

    def test_simultaneous_deadlines_and_busy(self):
        self.m.announce("z", "Clean text", "txt")
        self.m.submit(Bid("p", 1, "a", 3, 4))
        self.m.submit(Bid("z", 1, "a", 0, 1))
        self.m.advance(3)
        self.assertEqual(self.m.busy, {"a": "p"})
        self.assertEqual(self.m.jobs["z"].call.round_id, 2)
        self.assertFalse(self.m.solicit("a"))
        self.assertEqual(self.m.history[-1].kind, "busy")

    def test_exhausted_without_offers(self):
        self.m.advance(100)
        self.assertEqual(self.c.state, "exhausted")
        self.assertEqual(self.m.history[-1].tick, 6)
        with self.assertRaises(ValueError):
            self.m.advance(99)

    def test_recovery_and_single_completion(self):
        self.m.solicit("b")
        self.m.advance(3)
        self.assertTrue(self.m.report("p", 1, "b", "progress", "page 1"))
        self.assertFalse(self.m.report("p", 1, "c", "complete", "wrong provider"))
        self.m.report("p", 1, "b", "failure", "timeout")
        self.assertFalse(self.m.submit(Bid("p", 1, "a", 0, 0)))
        self.m.solicit("a")
        self.m.advance(6)
        self.assertFalse(self.m.report("p", 1, "b", "complete", "obsolete"))
        self.assertTrue(self.m.report("p", 2, "a", "complete", "verified"))
        self.assertFalse(self.m.report("p", 2, "a", "complete", "duplicate"))
        self.assertEqual(self.c.result, "verified")
        self.assertFalse(self.m.busy)
        self.assertEqual(sum(e.kind == "complete" for e in self.m.history), 1)

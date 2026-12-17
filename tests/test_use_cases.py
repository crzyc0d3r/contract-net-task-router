"""Comprehensive unit and regression tests for practical use cases and benchmarks."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import unittest
from pathlib import Path

from benchmarks.bench_use_cases import run_benchmarks
from use_cases import (
    USE_CASES,
    AdjusterSpec,
    ClaimTask,
    ComputeJobSpec,
    ExternalBidSubmission,
    IncidentTicket,
    ResponderSpec,
    WorkerNodeSpec,
    build_claims_scenario,
    build_exchange_scenario,
    build_incident_scenario,
    list_use_cases,
    run_all_use_cases,
    run_claims_triage,
    run_federated_exchange,
    run_incident_failover,
)
from use_cases.claims_triage_routing import _run_first_available_claims
from use_cases.federated_bid_gateway import _run_uncoordinated_exchange_baseline
from use_cases.incident_failover_dispatch import _run_single_round_incidents

REPO_ROOT = Path(__file__).resolve().parents[1]


def _offline_env(**extra: str) -> dict[str, str]:
    env = dict(os.environ)
    for key in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "AZURE_OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
    ):
        env.pop(key, None)
    env["PYTHONUTF8"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.update(extra)
    return env


class ClaimsTriageTests(unittest.TestCase):
    def test_default_scenario_beats_first_available_baseline(self):
        out = run_claims_triage(seed=42)
        self.assertEqual(out["slug"], "claims_triage_routing")
        m = out["metrics"]
        self.assertEqual(m["claims_total"], 36)
        self.assertEqual(m["claims_completed"], 36)
        self.assertEqual(m["claims_exhausted"], 0)
        self.assertEqual(m["baseline_claims_completed"], 36)
        # Contract Net's bid window captures staggered specialists and cuts rework.
        self.assertLess(m["cnp_total_missing_inputs"], m["baseline_total_missing_inputs"])
        self.assertGreaterEqual(m["missing_inputs_saved"], 35)
        self.assertGreaterEqual(m["missing_input_reduction_pct"], 75.0)
        self.assertGreater(m["specialist_win_rate"], m["baseline_specialist_win_rate"])
        self.assertGreaterEqual(m["specialist_win_rate"], 0.90)
        # Prove the greedy baseline genuinely uses online specialists (not a strawman).
        self.assertGreaterEqual(m["baseline_specialist_win_rate"], 0.30)
        self.assertLessEqual(m["baseline_total_missing_inputs"], 65)
        self.assertLess(m["cnp_total_processing_cost"], m["baseline_total_processing_cost"])
        self.assertGreater(m["outbid_count"], 0)
        # Transparent tradeoff: CNP waits for the bid window; greedy dispatches immediately.
        self.assertGreater(m["avg_award_wait_ticks"], m["baseline_avg_award_wait_ticks"])

    def test_bid_window_outbids_early_generalist_for_late_specialist(self):
        adjusters = [
            AdjusterSpec("gen-1", {"cyber": (4, 3)}, available_tick=0, role="generalist"),
            AdjusterSpec("spec-1", {"cyber": (1, 0)}, available_tick=2, role="specialist"),
        ]
        claims = [
            ClaimTask("clm-1", "Ransomware claim", "cyber", arrival_tick=0, duration=2, window=3, limit=2)
        ]
        out = run_claims_triage(adjusters, claims)
        m = out["metrics"]
        self.assertEqual(m["claims_completed"], 1)
        self.assertEqual(m["cnp_total_missing_inputs"], 0)
        self.assertEqual(m["baseline_total_missing_inputs"], 3)
        self.assertEqual(m["missing_inputs_saved"], 3)
        self.assertEqual(m["outbid_count"], 1)
        self.assertEqual(out["result"]["contract_net"]["assignments"][0]["winner"], "spec-1")
        self.assertEqual(out["result"]["contract_net"]["assignments"][0]["award_tick"], 3)

    def test_two_sided_local_cost_selection_avoids_cross_assignment(self):
        # Both specialists are online at t=0 with limit=1 (no Round-2 recovery):
        # only provider local-cost ranking in Market.solicit avoids contention
        # and awards both claims in Round 1 at tick 3 with total cost 2.
        adjusters = [
            AdjusterSpec("spec-a", {"line_a": (1, 0), "line_b": (5, 2)}, available_tick=0, role="specialist"),
            AdjusterSpec("spec-b", {"line_b": (1, 0), "line_a": (5, 2)}, available_tick=0, role="specialist"),
        ]
        claims = [
            ClaimTask("c1", "Claim A", "line_a", arrival_tick=0, duration=2, window=3, limit=1),
            ClaimTask("c2", "Claim B", "line_b", arrival_tick=0, duration=2, window=3, limit=1),
        ]
        out = run_claims_triage(adjusters, claims, include_baseline=False)
        m = out["metrics"]
        self.assertEqual(m["claims_completed"], 2)
        self.assertEqual(m["claims_exhausted"], 0)
        self.assertEqual(m["reannouncement_count"], 0)
        self.assertEqual(m["outbid_count"], 0)
        self.assertEqual(m["avg_award_wait_ticks"], 3.0)
        self.assertEqual(m["cnp_total_missing_inputs"], 0)
        self.assertEqual(m["cnp_total_processing_cost"], 2)
        assignments = out["result"]["contract_net"]["assignments"]
        self.assertEqual({a["claim_id"]: a["winner"] for a in assignments}, {"c1": "spec-a", "c2": "spec-b"})
        self.assertTrue(all(a["round_id"] == 1 and a["award_tick"] == 3 for a in assignments))

        # Pure local-cost differentiation when missing=0 on both skills for both adjusters.
        equal_missing_adj = [
            AdjusterSpec("spec-a", {"line_a": (1, 0), "line_b": (5, 0)}, available_tick=0, role="specialist"),
            AdjusterSpec("spec-b", {"line_b": (1, 0), "line_a": (5, 0)}, available_tick=0, role="specialist"),
        ]
        out_eq = run_claims_triage(equal_missing_adj, claims, include_baseline=False)
        self.assertEqual(out_eq["metrics"]["claims_completed"], 2)
        self.assertEqual(out_eq["metrics"]["cnp_total_processing_cost"], 2)
        self.assertEqual(out_eq["metrics"]["outbid_count"], 0)

        # Conflicting (cost, missing) tradeoff: providers MUST prioritize local
        # processing cost over missing-input count in Market.solicit.
        tradeoff_adj = [
            AdjusterSpec("spec-a", {"line_a": (1, 2), "line_b": (5, 0)}, available_tick=0, role="specialist"),
            AdjusterSpec("spec-b", {"line_b": (1, 2), "line_a": (5, 0)}, available_tick=0, role="specialist"),
        ]
        out_tradeoff = run_claims_triage(tradeoff_adj, claims, include_baseline=False)
        self.assertEqual(out_tradeoff["metrics"]["claims_completed"], 2)
        self.assertEqual(out_tradeoff["metrics"]["cnp_total_processing_cost"], 2)
        self.assertEqual(out_tradeoff["metrics"]["cnp_total_missing_inputs"], 4)
        self.assertEqual(
            {
                a["claim_id"]: a["winner"]
                for a in out_tradeoff["result"]["contract_net"]["assignments"]
            },
            {"c1": "spec-a", "c2": "spec-b"},
        )

    def test_baseline_is_fair_optimal_among_currently_idle_and_respects_expiry(self):
        adjusters = [
            AdjusterSpec("gen-worse", {"marine": (5, 3)}, available_tick=0, role="generalist"),
            AdjusterSpec("gen-better", {"marine": (3, 1)}, available_tick=0, role="generalist"),
        ]
        # Single claim with two idle adjusters MUST choose gen-better (missing=1, cost=3),
        # killing any degraded baseline that picks max() or arbitrary order.
        single_claim = [
            ClaimTask("c-single", "Hull survey", "marine", arrival_tick=0, duration=2, window=2, limit=1),
        ]
        base_single = _run_first_available_claims(adjusters, single_claim)
        self.assertEqual(base_single["claims_completed"], 1)
        self.assertEqual(base_single["total_missing_inputs"], 1)
        self.assertEqual(base_single["total_processing_cost"], 3)

        claims = [
            ClaimTask("c1", "Hull damage", "marine", arrival_tick=0, duration=5, window=2, limit=1),
            ClaimTask("c2", "Cargo spill", "marine", arrival_tick=0, duration=5, window=2, limit=1),
            # Arrives at t=0 while only 2 adjusters exist (busy until t=5), window*limit=2 -> expires at t=2.
            ClaimTask("c3", "Port delay", "marine", arrival_tick=0, duration=2, window=2, limit=1),
        ]
        base = _run_first_available_claims(adjusters, claims)
        self.assertEqual(base["claims_completed"], 2)
        self.assertEqual(base["claims_exhausted"], 1)
        self.assertEqual(base["exhausted_claim_ids"], ["c3"])
        self.assertEqual(base["total_missing_inputs"], 4)  # 1 + 3

    def test_ineligible_single_claim_exhausts_without_zero_division(self):
        adjusters = [AdjusterSpec("gen-1", {"auto": (2, 1)}, available_tick=0, role="generalist")]
        claims = [ClaimTask("clm-1", "Space claim", "aerospace", arrival_tick=100_000, duration=2, window=2, limit=2)]
        out = run_claims_triage(adjusters, claims)
        m = out["metrics"]
        self.assertEqual(m["claims_completed"], 0)
        self.assertEqual(m["claims_exhausted"], 1)
        self.assertEqual(m["specialist_win_rate"], 0.0)
        self.assertEqual(m["avg_award_wait_ticks"], 0.0)
        self.assertEqual(m["missing_input_reduction_pct"], 0.0)
        self.assertEqual(out["result"]["contract_net"]["exhausted_claim_ids"], ["clm-1"])

    def test_accepts_generators_and_prevents_input_output_aliasing(self):
        raw_offers = {"cyber": (1, 0)}
        adj_list = [AdjusterSpec("spec-1", raw_offers, available_tick=1, role="specialist")]
        clm_list = [ClaimTask("c1", "Alert", "cyber", arrival_tick=0, duration=2, window=3, limit=2)]
        out1 = run_claims_triage((a for a in adj_list), (c for c in clm_list))
        # Mutate caller dict and returned output; subsequent run must be unaffected.
        raw_offers["cyber"] = (99, 99)
        out1["metrics"]["claims_completed"] = -999
        out1["result"]["contract_net"]["assignments"].clear()

        adj_fresh = [AdjusterSpec("spec-1", {"cyber": (1, 0)}, available_tick=1, role="specialist")]
        out2 = run_claims_triage(adj_fresh, clm_list)
        self.assertEqual(out2["metrics"]["claims_completed"], 1)
        self.assertEqual(out2["metrics"]["cnp_total_missing_inputs"], 0)
        self.assertEqual(len(out2["result"]["contract_net"]["assignments"]), 1)

    def test_validation_rejects_malformed_inputs(self):
        good_adj = [AdjusterSpec("a1", {"cyber": (1, 0)}, available_tick=0, role="specialist")]
        good_clm = [ClaimTask("c1", "Claim", "cyber", arrival_tick=0, duration=1)]

        with self.assertRaises(ValueError):
            run_claims_triage([], good_clm)
        with self.assertRaises(ValueError):
            run_claims_triage(good_adj, [])
        with self.assertRaises(ValueError):
            run_claims_triage(good_adj, None)
        with self.assertRaises(ValueError):
            run_claims_triage(seed=True)  # bool-as-int trap
        with self.assertRaises(ValueError):
            run_claims_triage(num_claims=0)
        with self.assertRaises(ValueError):
            run_claims_triage(num_claims=True)
        with self.assertRaises(ValueError):
            run_claims_triage(include_baseline="yes")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            run_claims_triage("not-a-list", good_clm)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            run_claims_triage(
                [AdjusterSpec("dup", {"cyber": (1, 0)}), AdjusterSpec("dup", {"cyber": (2, 1)})],
                good_clm,
            )
        with self.assertRaises(ValueError):
            run_claims_triage(
                [AdjusterSpec(" a1 ", {"cyber": (1, 0)})],
                good_clm,
            )
        with self.assertRaises(ValueError):
            run_claims_triage(
                [AdjusterSpec("a1", {"cyber": (True, 0)})],  # type: ignore[dict-item]
                good_clm,
            )
        with self.assertRaises(ValueError):
            run_claims_triage(
                [AdjusterSpec("a1", {"cyber": (1, 0)}, role="unknown")],
                good_clm,
            )
        with self.assertRaises(ValueError):
            run_claims_triage(
                good_adj,
                [ClaimTask("c1", "Claim", "cyber", arrival_tick=-1, duration=1)],
            )
        with self.assertRaises(ValueError):
            run_claims_triage(
                good_adj,
                [ClaimTask("c1", "Claim", "cyber", arrival_tick=0, duration=1, window=0)],
            )
        with self.assertRaises(ValueError):
            run_claims_triage(
                good_adj,
                [ClaimTask("c1", "Claim", "cyber", arrival_tick=0, duration=True)],  # type: ignore[arg-type]
            )


class IncidentFailoverTests(unittest.TestCase):
    def test_default_scenario_recovers_failures_and_fences_stale_reports(self):
        out = run_incident_failover(seed=42)
        self.assertEqual(out["slug"], "incident_failover_dispatch")
        m = out["metrics"]
        self.assertEqual(m["incidents_total"], 30)
        self.assertEqual(m["incidents_completed"], 27)
        self.assertEqual(m["incidents_exhausted"], 3)
        self.assertEqual(m["incidents_completed"] + m["incidents_exhausted"], m["incidents_total"])
        self.assertGreater(m["cnp_resolution_rate"], m["baseline_resolution_rate"])
        self.assertGreaterEqual(m["resolution_rate_gain"], 0.20)
        self.assertGreaterEqual(m["failover_recoveries"], 5)
        self.assertGreater(m["reannouncements"], 0)
        self.assertGreater(m["stale_reports_sent"], 0)
        self.assertEqual(m["stale_reports_ignored"], m["stale_reports_sent"])
        self.assertGreater(m["duplicate_completions_blocked"], 0)
        self.assertGreater(m["unauthorized_reports_blocked"], 0)
        self.assertTrue(m["single_completion_invariant_held"])
        self.assertGreater(m["mean_rounds_to_resolve"], 1.0)
        # Verify baseline metrics differentiate unfenced single-round behavior.
        self.assertGreater(m["baseline_unfenced_stale_overwrites"], 0)
        self.assertGreater(m["baseline_unfenced_duplicate_writes"], 0)

    def test_explicit_failover_stale_ignore_and_exhaustion(self):
        responders = [
            ResponderSpec("sre-primary", {"db": (1, 0)}, available_tick=0),
            ResponderSpec("sre-backup", {"db": (2, 1)}, available_tick=0),
        ]
        incidents = [
            IncidentTicket(
                incident_id="inc-recover",
                summary="Primary DB crash",
                domain="db",
                arrival_tick=0,
                duration=2,
                window=2,
                limit=3,
                failing_responders=("sre-primary",),
                failure_delay=1,
                stale_report_delay=3,
                inject_duplicate_completion=True,
            ),
            IncidentTicket(
                incident_id="inc-exhaust",
                summary="Unrecoverable quorum loss",
                domain="db",
                arrival_tick=10,
                duration=2,
                window=2,
                limit=2,
                failing_responders=("sre-primary", "sre-backup"),
                failure_delay=1,
                stale_report_delay=2,
                inject_duplicate_completion=False,
            ),
        ]
        out = run_incident_failover(responders, incidents)
        m = out["metrics"]
        cnp = out["result"]["contract_net"]
        base = out["result"]["single_round_baseline"]
        self.assertEqual(cnp["completed_ids"], ["inc-recover"])
        self.assertEqual(cnp["exhausted_ids"], ["inc-exhaust"])
        self.assertEqual(
            cnp["winners_by_incident"]["inc-recover"],
            {"winner": "sre-backup", "round_id": 2, "result": "mitigated:inc-recover:r2"},
        )
        self.assertEqual(m["failover_recoveries"], 1)
        self.assertEqual(m["stale_reports_sent"], 3)
        self.assertEqual(m["stale_reports_ignored"], 3)
        self.assertEqual(m["duplicate_completions_blocked"], 1)
        self.assertEqual(m["unauthorized_reports_blocked"], 1)
        self.assertTrue(m["single_completion_invariant_held"])
        # Baseline fails both because primary fails on round 1 with no reannouncement.
        self.assertEqual(base["incidents_completed"], 0)
        self.assertEqual(base["unfenced_stale_overwrites"], 2)

    def test_round_id_fencing_blocks_same_winner_stale_report_during_later_round(self):
        # Solo responder fails Round 1 (t=4), sits out Round 2 on cooldown (until t=7),
        # re-wins Round 3 (t=8), and receives its own delayed Round-1 completion at t=9
        # while state=='awarded' and winner=='sre-solo'. ONLY round_id fencing blocks it.
        responders = [ResponderSpec("sre-solo", {"db": (1, 0)}, available_tick=0)]
        incidents = [
            IncidentTicket(
                incident_id="inc-round-fence",
                summary="Same-responder cross-round stale webhook",
                domain="db",
                arrival_tick=0,
                duration=3,
                window=2,
                limit=3,
                failing_responders=("sre-solo",),
                failure_delay=2,
                stale_report_delay=5,
                inject_duplicate_completion=False,
            )
        ]
        out = run_incident_failover(responders, incidents, include_baseline=False)
        m = out["metrics"]
        self.assertEqual(m["incidents_completed"], 0)
        self.assertEqual(m["incidents_exhausted"], 1)
        self.assertEqual(m["stale_reports_sent"], 2)
        self.assertEqual(m["stale_reports_ignored"], 2)
        self.assertTrue(m["single_completion_invariant_held"])

    def test_baseline_resolves_healthy_incidents_fairly(self):
        responders = [ResponderSpec("sre-1", {"tls": (1, 0)})]
        incidents = [
            IncidentTicket("inc-ok", "Cert renew", "tls", arrival_tick=0, duration=2, window=2, limit=2)
        ]
        base = _run_single_round_incidents(responders, incidents)
        self.assertEqual(base["incidents_completed"], 1)
        self.assertEqual(base["incidents_unresolved"], 0)
        self.assertEqual(base["resolution_rate"], 1.0)
        self.assertEqual(base["unfenced_stale_overwrites"], 0)

    def test_validation_rejects_bad_incident_inputs(self):
        good_resp = [ResponderSpec("r1", {"db": (1, 0)})]
        good_inc = [IncidentTicket("i1", "Outage", "db", arrival_tick=0, duration=2)]

        with self.assertRaises(ValueError):
            run_incident_failover([], good_inc)
        with self.assertRaises(ValueError):
            run_incident_failover(good_resp, [])
        with self.assertRaises(ValueError):
            run_incident_failover(good_resp, None)
        with self.assertRaises(ValueError):
            run_incident_failover(seed=False)
        with self.assertRaises(ValueError):
            run_incident_failover(num_incidents=-3)
        with self.assertRaises(ValueError):
            run_incident_failover(
                good_resp,
                [IncidentTicket("i1", "Outage", "db", arrival_tick=0, duration=2, failure_delay=3)],
            )
        with self.assertRaises(ValueError):
            run_incident_failover(
                good_resp,
                [IncidentTicket("i1", "Outage", "db", arrival_tick=0, duration=2, stale_report_delay=0)],
            )
        with self.assertRaises(ValueError):
            run_incident_failover(
                good_resp,
                [
                    IncidentTicket(
                        "i1",
                        "Outage",
                        "db",
                        arrival_tick=0,
                        duration=2,
                        inject_duplicate_completion=1,  # type: ignore[arg-type]
                    )
                ],
            )
        with self.assertRaises(ValueError):
            run_incident_failover(
                good_resp,
                [
                    IncidentTicket("i1", "A", "db", arrival_tick=0, duration=2),
                    IncidentTicket("i1", "B", "db", arrival_tick=1, duration=2),
                ],
            )


class FederatedExchangeTests(unittest.TestCase):
    def test_default_scenario_prevents_double_bookings_and_screens_all_six_rules(self):
        out = run_federated_exchange(seed=42)
        self.assertEqual(out["slug"], "federated_bid_gateway")
        m = out["metrics"]
        self.assertEqual(m["jobs_total"], 32)
        self.assertEqual(m["jobs_completed"], 32)
        self.assertEqual(m["jobs_exhausted"], 0)
        self.assertTrue(m["worker_utilization_valid"])
        self.assertEqual(m["cnp_overlap_violations"], 0)
        self.assertGreaterEqual(m["baseline_double_bookings"], 12)
        self.assertEqual(m["double_bookings_prevented"], m["baseline_double_bookings"])
        self.assertEqual(m["simultaneous_close_batches"], 8)
        self.assertGreater(m["simultaneous_busy_displacements"], 0)
        self.assertGreater(m["tie_break_awards"], 0)
        self.assertEqual(m["reannouncements"], 8)
        # Every single Contract Net Market.submit screening rule MUST fire directly
        # (including active-busy rejections separate from _close displacements).
        sub_brk = m["submit_rejection_breakdown"]
        for reason in ("invalid", "duplicate", "late", "stale", "ineligible", "busy"):
            self.assertEqual(sub_brk[reason], 8, f"expected Market.submit {reason!r} == 8")
        brk = m["rejection_breakdown"]
        for reason in ("invalid", "duplicate", "late", "stale", "ineligible", "busy", "outbid"):
            self.assertGreater(brk[reason], 0, f"expected total rejection {reason!r} > 0")
        self.assertGreater(brk["busy"], sub_brk["busy"])

    def test_simultaneous_deadline_reservation_and_arrival_tie_break(self):
        workers = [
            WorkerNodeSpec("w-first", {"gpu": (2, 0)}),
            WorkerNodeSpec("w-second", {"gpu": (1, 0)}),
        ]
        # Two jobs closing at exact same tick t=3.
        jobs = [
            ComputeJobSpec("job-a", "Batch A", "gpu", arrival_tick=0, duration=2, window=3, limit=2),
            ComputeJobSpec("job-b", "Batch B", "gpu", arrival_tick=0, duration=2, window=3, limit=2),
        ]
        # w-first bids BEFORE w-second on both jobs with equal missing=0.
        ext = [
            ExternalBidSubmission(0, "job-a", 1, "w-first", 0, 2),
            ExternalBidSubmission(1, "job-a", 1, "w-second", 0, 1),
            ExternalBidSubmission(0, "job-b", 1, "w-first", 0, 2),
            ExternalBidSubmission(1, "job-b", 1, "w-second", 0, 1),
        ]
        out = run_federated_exchange(workers, jobs, ext)
        m = out["metrics"]
        self.assertEqual(m["jobs_completed"], 2)
        self.assertEqual(m["cnp_overlap_violations"], 0)
        # Uncoordinated baseline awards w-first to BOTH job-a and job-b!
        self.assertEqual(m["baseline_double_bookings"], 1)
        self.assertEqual(m["double_bookings_prevented"], 1)
        # Market closes job-a first (w-first wins by arrival order), then marks
        # w-first busy on job-b so w-second wins job-b cleanly without duplicate noise.
        self.assertEqual(
            out["result"]["contract_net"]["winners_by_job"],
            {"job-a": "w-first", "job-b": "w-second"},
        )
        self.assertEqual(m["rejection_breakdown"]["duplicate"], 0)
        self.assertEqual(m["rejection_breakdown"]["busy"], 1)
        self.assertEqual(m["rejection_breakdown"]["outbid"], 1)
        # Only job-a had a free tied rival (w-second); job-b's rival w-first was busy.
        self.assertEqual(m["tie_break_awards"], 1)

    def test_delayed_in_window_external_bids_preserve_arrival_order_and_wire_values(self):
        # Alphabetical worker order ("a-late" < "z-early") opposes arrival order
        # (z-early at t=1 < a-late at t=2): delayed external bids must win without
        # being hijacked by eager alphabetical auto-solicit at t=0.
        workers = [
            WorkerNodeSpec("a-late", {"gpu": (1, 0)}),
            WorkerNodeSpec("z-early", {"gpu": (1, 0)}),
        ]
        jobs = [ComputeJobSpec("job-tie", "Tie check", "gpu", arrival_tick=0, duration=1, window=3, limit=1)]
        ext = [
            ExternalBidSubmission(1, "job-tie", 1, "z-early", 0, 1),
            ExternalBidSubmission(2, "job-tie", 1, "a-late", 0, 1),
        ]
        out = run_federated_exchange(workers, jobs, ext, include_baseline=False)
        self.assertEqual(out["metrics"]["jobs_completed"], 1)
        self.assertEqual(out["metrics"]["tie_break_awards"], 1)
        self.assertEqual(out["metrics"]["rejection_breakdown"]["duplicate"], 0)
        self.assertEqual(
            out["result"]["contract_net"]["winners_by_job"],
            {"job-tie": "z-early"},
        )

        # Custom wire-bid missing values at t=1 must not be overwritten by local offers at t=0.
        workers2 = [
            WorkerNodeSpec("w1", {"gpu": (1, 0)}),
            WorkerNodeSpec("w2", {"gpu": (2, 0)}),
        ]
        ext2 = [
            ExternalBidSubmission(1, "job-tie", 1, "w1", 5, 1),
            ExternalBidSubmission(1, "job-tie", 1, "w2", 1, 2),
        ]
        out2 = run_federated_exchange(workers2, jobs, ext2, include_baseline=False)
        self.assertEqual(out2["metrics"]["rejection_breakdown"]["duplicate"], 0)
        self.assertEqual(out2["result"]["contract_net"]["winners_by_job"], {"job-tie": "w2"})

    def test_zero_tie_count_when_rival_is_busy_and_baseline_chronological_invariance(self):
        # Busy-only displacement must NOT be counted as a tie-break award.
        workers = [
            WorkerNodeSpec("w1", {"gpu": (1, 0), "etl": (1, 0)}),
            WorkerNodeSpec("w2", {"etl": (2, 0)}),
        ]
        jobs = [
            ComputeJobSpec("job-a", "GPU batch", "gpu", arrival_tick=0, duration=2, window=3, limit=2),
            ComputeJobSpec("job-b", "ETL batch", "etl", arrival_tick=0, duration=2, window=3, limit=2),
        ]
        ext = [
            ExternalBidSubmission(0, "job-a", 1, "w1", 0, 1),
            ExternalBidSubmission(0, "job-b", 1, "w1", 0, 1),
            ExternalBidSubmission(1, "job-b", 1, "w2", 0, 2),
        ]
        out = run_federated_exchange(workers, jobs, ext)
        self.assertEqual(out["metrics"]["rejection_breakdown"]["outbid"], 0)
        self.assertEqual(out["metrics"]["rejection_breakdown"]["busy"], 1)
        self.assertEqual(out["metrics"]["tie_break_awards"], 0)

        # Reversing distinct-tick external_bids must leave BOTH CNP and baseline identical.
        workers_ord = [
            WorkerNodeSpec("w-early", {"gpu": (2, 0)}),
            WorkerNodeSpec("w-late", {"gpu": (1, 0)}),
            WorkerNodeSpec("w-other", {"gpu": (3, 0)}),
        ]
        jobs_ord = [
            ComputeJobSpec("job-1", "J1", "gpu", arrival_tick=0, duration=2, window=3, limit=2),
            ComputeJobSpec("job-2", "J2", "gpu", arrival_tick=0, duration=2, window=3, limit=2),
        ]
        ext_chrono = [
            ExternalBidSubmission(0, "job-1", 1, "w-early", 0, 2),
            ExternalBidSubmission(2, "job-1", 1, "w-late", 0, 1),
            ExternalBidSubmission(0, "job-2", 1, "w-early", 0, 2),
            ExternalBidSubmission(1, "job-2", 1, "w-other", 0, 3),
        ]
        out_fwd = run_federated_exchange(workers_ord, jobs_ord, ext_chrono)
        out_rev = run_federated_exchange(workers_ord, jobs_ord, list(reversed(ext_chrono)))
        self.assertEqual(out_fwd["metrics"], out_rev["metrics"])
        self.assertEqual(out_fwd["metrics"]["baseline_double_bookings"], 1)

        # Duplicate-worker unsorted bids [tick=2, tick=0] must still accept the tick=0 bid.
        ext_dup_unsorted = [
            ExternalBidSubmission(2, "job-1", 1, "w-early", 9, 2),
            ExternalBidSubmission(0, "job-1", 1, "w-early", 0, 2),
            ExternalBidSubmission(1, "job-1", 1, "w-late", 1, 1),
            ExternalBidSubmission(0, "job-2", 1, "w-early", 0, 2),
        ]
        out_dup_u = run_federated_exchange(workers_ord, jobs_ord, ext_dup_unsorted)
        out_dup_s = run_federated_exchange(
            workers_ord, jobs_ord, sorted(ext_dup_unsorted, key=lambda b: b.tick)
        )
        self.assertEqual(out_dup_u["metrics"], out_dup_s["metrics"])
        self.assertEqual(out_dup_u["metrics"]["baseline_double_bookings"], 1)

        # Empty external_bids=[] must still award jobs symmetrically in both CNP and baseline.
        out_local = run_federated_exchange(workers, jobs, [])
        self.assertEqual(out_local["metrics"]["jobs_completed"], 2)
        self.assertEqual(out_local["result"]["uncoordinated_baseline"]["jobs_awarded"], 2)

    def test_late_external_bids_do_not_suppress_auto_solicit_and_staggered_displacements_excluded(self):
        # Round-1 local-solicit job with a late wire bid (at deadline or far after)
        # must still complete via auto-solicit while rejecting the late bid.
        w_one = [WorkerNodeSpec("w1", {"gpu": (1, 0)})]
        j_one = [ComputeJobSpec("job-1", "J1", "gpu", arrival_tick=0, duration=1, window=3, limit=1)]
        for late_tick in (3, 50):
            out_r1 = run_federated_exchange(
                w_one,
                j_one,
                [ExternalBidSubmission(late_tick, "job-1", 1, "w1", 0, 1)],
            )
            self.assertEqual(out_r1["metrics"]["jobs_completed"], 1)
            self.assertEqual(out_r1["metrics"]["jobs_exhausted"], 0)
            self.assertEqual(out_r1["metrics"]["submit_rejection_breakdown"]["late"], 1)
            self.assertEqual(out_r1["result"]["uncoordinated_baseline"]["jobs_awarded"], 1)

        # Round-2 recovery after simultaneous-deadline busy displacement must NOT be
        # blocked by a post-deadline Round-2 late bid from the backup worker.
        w_two = [
            WorkerNodeSpec("w1", {"gpu": (1, 0)}),
            WorkerNodeSpec("w2", {"gpu": (2, 0)}),
        ]
        j_two = [
            ComputeJobSpec("job-a", "A", "gpu", arrival_tick=0, duration=4, window=3, limit=2),
            ComputeJobSpec("job-b", "B", "gpu", arrival_tick=0, duration=2, window=3, limit=2),
        ]
        base_ext = [
            ExternalBidSubmission(0, "job-a", 1, "w1", 0, 1),
            ExternalBidSubmission(0, "job-b", 1, "w1", 0, 1),
        ]
        for late_tick in (6, 50):
            out_r2 = run_federated_exchange(
                w_two,
                j_two,
                base_ext + [ExternalBidSubmission(late_tick, "job-b", 2, "w2", 0, 2)],
                include_baseline=False,
            )
            self.assertEqual(out_r2["metrics"]["jobs_completed"], 2)
            self.assertEqual(out_r2["metrics"]["jobs_exhausted"], 0)
            self.assertEqual(
                out_r2["result"]["contract_net"]["winners_by_job"],
                {"job-a": "w1", "job-b": "w2"},
            )
            self.assertEqual(out_r2["metrics"]["submit_rejection_breakdown"]["late"], 1)

        # Staggered (non-simultaneous) deadline displacement must NOT increment
        # simultaneous_busy_displacements when simultaneous_close_batches == 0.
        w_stag = [
            WorkerNodeSpec("w1", {"gpu": (1, 0), "etl": (1, 0)}),
            WorkerNodeSpec("w2", {"etl": (2, 0)}),
        ]
        j_stag = [
            ComputeJobSpec("job-early", "Early", "gpu", arrival_tick=0, duration=3, window=2, limit=1),
            ComputeJobSpec("job-later", "Later", "etl", arrival_tick=0, duration=2, window=3, limit=1),
        ]
        ext_stag = [
            ExternalBidSubmission(0, "job-early", 1, "w1", 0, 1),
            ExternalBidSubmission(0, "job-later", 1, "w1", 0, 1),
            ExternalBidSubmission(0, "job-later", 1, "w2", 0, 2),
        ]
        out_stag = run_federated_exchange(w_stag, j_stag, ext_stag, include_baseline=False)
        self.assertEqual(out_stag["metrics"]["simultaneous_close_batches"], 0)
        self.assertEqual(out_stag["metrics"]["simultaneous_busy_displacements"], 0)
        self.assertEqual(out_stag["metrics"]["rejection_breakdown"]["busy"], 1)

    def test_screens_bool_none_negative_late_stale_busy_and_pre_announcement_bids(self):
        workers = [
            WorkerNodeSpec("w1", {"etl": (1, 0)}),
            WorkerNodeSpec("w2", {"gpu": (1, 0)}),
        ]
        # j1 closes at t=4 (awarded to w1, who is busy t=4..7); j2 opens at t=4
        # so w1's bid on j2 at t=5 directly exercises Market.submit's busy check.
        jobs = [
            ComputeJobSpec("j1", "ETL job 1", "etl", arrival_tick=2, duration=3, window=2, limit=1),
            ComputeJobSpec("j2", "ETL job 2", "etl", arrival_tick=4, duration=1, window=2, limit=1),
        ]
        ext = [
            ExternalBidSubmission(0, "j1", 1, "w1", 0, 1),       # pre-announcement (safely ignored)
            ExternalBidSubmission(2, "j1", 1, "w1", None, 1),    # invalid missing (None)
            ExternalBidSubmission(2, "j1", 1, "w1", -1, 1),      # invalid missing (negative)
            ExternalBidSubmission(2, "j1", 1, "w1", True, 1),    # invalid missing (bool-as-int)
            ExternalBidSubmission(2, "j1", 1, "w1", 0, None),    # invalid cost (None)
            ExternalBidSubmission(2, "j1", 1, "w1", 0, -1),      # invalid cost (negative)
            ExternalBidSubmission(2, "j1", 1, "w1", 0, True),    # invalid cost (bool-as-int)
            ExternalBidSubmission(2, "j1", 1, "w2", 0, 1),       # ineligible (wrong skill)
            ExternalBidSubmission(2, "j1", 1, "ghost", 0, 1),    # ineligible (unknown worker)
            ExternalBidSubmission(2, "j1", 2, "w1", 0, 1),       # stale (wrong round)
            ExternalBidSubmission(3, "j1", 1, "w1", 0, 1),       # valid bid so j1 awards to w1 at t=4
            ExternalBidSubmission(3, "j1", 1, "w1", 0, 1),       # duplicate bid in same round
            ExternalBidSubmission(4, "j1", 1, "w1", 0, 1),       # late (at exact deadline t=4)
            ExternalBidSubmission(5, "j2", 1, "w1", 0, 1),       # busy (w1 actively executing j1)
        ]
        out = run_federated_exchange(workers, jobs, ext)
        sub_brk = out["metrics"]["submit_rejection_breakdown"]
        self.assertEqual(sub_brk["invalid"], 6)
        self.assertEqual(sub_brk["ineligible"], 2)
        self.assertEqual(sub_brk["stale"], 1)
        self.assertEqual(sub_brk["duplicate"], 1)
        self.assertEqual(sub_brk["late"], 1)
        self.assertEqual(sub_brk["busy"], 1)
        # j2 had no idle bidder while w1 was busy, so j2 exhausts cleanly.
        self.assertEqual(out["result"]["contract_net"]["winners_by_job"], {"j1": "w1"})
        self.assertEqual(out["result"]["contract_net"]["exhausted_ids"], ["j2"])
        # Baseline filters invalid/ineligible/late locally, awarding only j1 (and j2 via w1).
        base = _run_uncoordinated_exchange_baseline(workers, jobs, ext)
        self.assertEqual(base["jobs_awarded"], 2)
        self.assertEqual(base["double_bookings"], 1)

    def test_validation_rejects_bad_exchange_inputs(self):
        good_w = [WorkerNodeSpec("w1", {"etl": (1, 0)})]
        good_j = [ComputeJobSpec("j1", "ETL", "etl", arrival_tick=0, duration=1)]

        with self.assertRaises(ValueError):
            run_federated_exchange([], good_j, [])
        with self.assertRaises(ValueError):
            run_federated_exchange(good_w, [], [])
        with self.assertRaises(ValueError):
            run_federated_exchange(good_w, None, None)
        with self.assertRaises(ValueError):
            run_federated_exchange(seed=True)
        with self.assertRaises(ValueError):
            run_federated_exchange(num_jobs=0)
        with self.assertRaises(ValueError):
            run_federated_exchange(
                good_w,
                good_j,
                [ExternalBidSubmission(0, "unknown-job", 1, "w1", 0, 1)],
            )
        with self.assertRaises(ValueError):
            run_federated_exchange(
                good_w,
                good_j,
                [ExternalBidSubmission(-1, "j1", 1, "w1", 0, 1)],
            )
        with self.assertRaises(ValueError):
            run_federated_exchange(
                good_w,
                good_j,
                [ExternalBidSubmission(0, "j1", 0, "w1", 0, 1)],
            )


class DeterminismCliAndBenchmarkTests(unittest.TestCase):
    def test_registry_defensive_copy_and_repeated_run_isolation(self):
        # Module-level USE_CASES entries must be read-only mappings.
        with self.assertRaises(TypeError):
            USE_CASES[0]["slug"] = "corrupted"  # type: ignore[index]

        meta1 = list_use_cases()
        self.assertEqual(len(meta1), 3)
        meta1[0]["slug"] = "corrupted"
        meta2 = list_use_cases()
        self.assertEqual(
            [m["slug"] for m in meta2],
            ["claims_triage_routing", "incident_failover_dispatch", "federated_bid_gateway"],
        )

        # Scenario builders must be deterministic and return fresh lists on each call.
        a1, c1 = build_claims_scenario(seed=42, num_claims=12)
        a2, c2 = build_claims_scenario(seed=42, num_claims=12)
        self.assertEqual((a1, c1), (a2, c2))
        self.assertIsNot(a1, a2)
        r1, i1 = build_incident_scenario(seed=42, num_incidents=10)
        r2, i2 = build_incident_scenario(seed=42, num_incidents=10)
        self.assertEqual((r1, i1), (r2, i2))
        w1, j1, e1 = build_exchange_scenario(seed=42, num_jobs=8)
        w2, j2, e2 = build_exchange_scenario(seed=42, num_jobs=8)
        self.assertEqual((w1, j1, e1), (w2, j2, e2))

        run1 = run_all_use_cases(seed=42)
        run2 = run_all_use_cases(seed=42)
        self.assertEqual(run1, run2)
        # Mutate run1 heavily and verify run3 matches run2 exactly.
        run1["use_cases"][0]["metrics"]["claims_completed"] = -1
        run1["use_cases"].pop()
        run3 = run_all_use_cases(seed=42)
        self.assertEqual(run2, run3)

    def test_use_cases_cli_json_and_hashseed_determinism(self):
        p1 = subprocess.run(
            [sys.executable, "-B", "-m", "use_cases", "--json", "--seed", "42"],
            cwd=str(REPO_ROOT),
            env=_offline_env(PYTHONHASHSEED="1"),
            capture_output=True,
            text=True,
            check=False,
        )
        p2 = subprocess.run(
            [sys.executable, "-B", "-m", "use_cases", "--json", "--seed", "42"],
            cwd=str(REPO_ROOT),
            env=_offline_env(PYTHONHASHSEED="42"),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(p1.returncode, 0, p1.stderr)
        self.assertEqual(p2.returncode, 0, p2.stderr)
        self.assertEqual(p1.stdout, p2.stdout)

        parsed = json.loads(p1.stdout)
        self.assertEqual(len(parsed["use_cases"]), 3)
        self.assertEqual(
            [u["slug"] for u in parsed["use_cases"]],
            ["claims_triage_routing", "incident_failover_dispatch", "federated_bid_gateway"],
        )

        # Single-case CLI and cp437-safe human-readable summary
        p_txt = subprocess.run(
            [sys.executable, "-B", "-m", "use_cases"],
            cwd=str(REPO_ROOT),
            env=_offline_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(p_txt.returncode, 0, p_txt.stderr)
        p_txt.stdout.encode("cp437")  # Must be strictly cp437/ASCII-safe.

        p_one = subprocess.run(
            [sys.executable, "-B", "-m", "use_cases", "--json", "--case", "federated_bid_gateway"],
            cwd=str(REPO_ROOT),
            env=_offline_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(p_one.returncode, 0, p_one.stderr)
        one_data = json.loads(p_one.stdout)
        self.assertEqual(len(one_data["use_cases"]), 1)
        self.assertEqual(one_data["use_cases"][0]["slug"], "federated_bid_gateway")

    def test_benchmark_api_schema_scaling_and_validation(self):
        report = run_benchmarks(runs=3, seed=42)
        self.assertEqual(report["runs"], 3)
        self.assertEqual(report["seed"], 42)
        benches = report["benchmarks"]
        self.assertEqual(len(benches), 3)
        self.assertEqual(
            [b["slug"] for b in benches],
            ["claims_triage_routing", "incident_failover_dispatch", "federated_bid_gateway"],
        )
        for entry in benches:
            self.assertGreater(entry["mean_ms"], 0.0)
            self.assertGreater(entry["p50_ms"], 0.0)
            self.assertGreaterEqual(entry["p95_ms"], entry["p50_ms"])
            self.assertGreater(entry["ops_per_sec"], 0.0)
            self.assertGreater(entry["peak_memory_kb"], 0.0)
            self.assertGreater(entry["baseline_mean_ms"], 0.0)
            self.assertGreater(entry["baseline_p50_ms"], 0.0)
            self.assertGreaterEqual(entry["baseline_p95_ms"], entry["baseline_p50_ms"])
            self.assertGreater(entry["baseline_peak_memory_kb"], 0.0)
            for field in (
                "mean_ms",
                "p50_ms",
                "p95_ms",
                "ops_per_sec",
                "peak_memory_kb",
                "baseline_mean_ms",
                "baseline_p50_ms",
                "baseline_p95_ms",
                "baseline_peak_memory_kb",
            ):
                self.assertTrue(math.isfinite(entry[field]))
            scales = entry["scaling"]
            self.assertEqual([s["scale"] for s in scales], ["small", "medium", "large"])
            # Top-level quality_metrics must not alias the medium scaling dict.
            self.assertIsNot(entry["quality_metrics"], scales[1]["quality_metrics"])
            if "rejection_breakdown" in entry["quality_metrics"]:
                self.assertIsNot(
                    entry["quality_metrics"]["rejection_breakdown"],
                    scales[1]["quality_metrics"]["rejection_breakdown"],
                )
            sizes = [s["workload_size"] for s in scales]
            self.assertEqual(sizes, sorted(sizes))
            self.assertGreater(sizes[2], sizes[0])
            for s in scales:
                self.assertGreater(s["mean_ms"], 0.0)
                self.assertGreaterEqual(s["p95_ms"], s["p50_ms"])
                self.assertGreater(s["peak_memory_kb"], 0.0)

        with self.assertRaises(ValueError):
            run_benchmarks(runs=0)
        with self.assertRaises(ValueError):
            run_benchmarks(runs=True)
        with self.assertRaises(ValueError):
            run_benchmarks(seed=False)

    def test_benchmark_cli_json_hashseed_quality_determinism_and_error_handling(self):
        p1 = subprocess.run(
            [sys.executable, "-B", "-m", "benchmarks.bench_use_cases", "--json", "--runs", "3", "--seed", "7"],
            cwd=str(REPO_ROOT),
            env=_offline_env(PYTHONHASHSEED="1"),
            capture_output=True,
            text=True,
            check=False,
        )
        p2 = subprocess.run(
            [sys.executable, "-B", "-m", "benchmarks.bench_use_cases", "--json", "--runs", "3", "--seed", "7"],
            cwd=str(REPO_ROOT),
            env=_offline_env(PYTHONHASHSEED="42"),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(p1.returncode, 0, p1.stderr)
        self.assertEqual(p2.returncode, 0, p2.stderr)
        d1 = json.loads(p1.stdout)
        d2 = json.loads(p2.stdout)
        q1 = [(b["slug"], b["quality_metrics"], [s["quality_metrics"] for s in b["scaling"]]) for b in d1["benchmarks"]]
        q2 = [(b["slug"], b["quality_metrics"], [s["quality_metrics"] for s in b["scaling"]]) for b in d2["benchmarks"]]
        self.assertEqual(q1, q2)

        # Plain-text table must be cp437/ASCII-safe.
        p_txt = subprocess.run(
            [sys.executable, "-B", "-m", "benchmarks.bench_use_cases", "--runs", "2"],
            cwd=str(REPO_ROOT),
            env=_offline_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(p_txt.returncode, 0, p_txt.stderr)
        p_txt.stdout.encode("cp437")

        # Invalid --runs must exit with non-zero code.
        p_bad = subprocess.run(
            [sys.executable, "-B", "-m", "benchmarks.bench_use_cases", "--runs", "0"],
            cwd=str(REPO_ROOT),
            env=_offline_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(p_bad.returncode, 0)


if __name__ == "__main__":
    unittest.main()

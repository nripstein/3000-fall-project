"""Focused checks of the boundary search, independent integral and CSV merge."""

import json
import unittest
from collections import Counter
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiment1.run import read_rows
from experiment1.src.objective import Target, evaluate
from experiment2.continuation import Probe, audit, solve, trace
from experiment2.direct_check import check, integrate
from experiment2.refine import ABSENT, DETECTED, RESULTS, merge, read_tables, refine, summarize


class ContinuationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.targets, _, _, cls.known = read_tables(RESULTS/"qualified/validated")

    def test_direct_integral_and_derivatives(self):
        target = Target(.866, 3)
        theta = np.array([2.7, .4])
        for alpha in (.08, .28, .84):
            actual = integrate(theta, alpha, target.w, target.mu)
            expected = evaluate(target, alpha, theta, nodes=512)
            self.assertAlmostEqual(actual[0], expected.value, places=11)
            np.testing.assert_allclose(actual[1], expected.gradient, atol=1e-11)
            np.testing.assert_allclose(actual[2], expected.hessian, atol=1e-11)

    def test_coincident_fits_are_not_a_switch(self):
        x = self.known[3000][865].copy()
        x[2:4] = x[:2]
        self.assertIsNone(solve(Target(.865, 3), x))

    def test_narrow_switch_and_neighbor(self):
        probes = list(trace(3000, self.known[3000], 1))
        self.assertEqual([p.key[0] for p in probes[-2:]], [866, 867])
        self.assertTrue(probes[-2].candidate)
        self.assertFalse(probes[-1].candidate)
        result, events = audit((probes[-2], False))
        self.assertEqual(result["status"], DETECTED, result)
        self.assertAlmostEqual(events[0]["alpha"], .28228624016, places=8)
        self.assertLess(result["diff_left"], 0)
        self.assertGreater(result["diff_right"], 0)
        # Reversing the labels still gives a tie but the wrong sign on both sides.
        event = events[0]
        swapped = [dict(p, order_left=p["order_right"], order_right=p["order_left"])
                   for p in event["members"]]
        with self.assertRaisesRegex(ValueError, "Independent integration failed"):
            check(Target(.866, 3), dict(event, members=swapped))

    def test_duplicate_stationary_fits_do_not_change_the_winner(self):
        probe = list(trace(2200, self.known[2200], 1))[-1]
        self.assertEqual(probe.key, (783, 2200))
        result, events = audit((probe, False))
        self.assertEqual(result["status"], ABSENT, result)
        self.assertEqual(events, [])
        self.assertGreater(result["probe_orders"], 8)

    def test_uncertain_fit_is_reported(self):
        probe = Probe((866, 3000), "continuation", self.known[3000][865], True)
        with patch("experiment2.continuation.verify", side_effect=ValueError("bad fit")):
            result, events = audit((probe, False))
        self.assertEqual(result["status"], "unresolved")
        self.assertEqual(events, [])
        with self.assertRaises(ValueError):
            merge({}, [], [], [(result, events)])

    def test_merge_keeps_old_events_and_separates_supplement(self):
        k = (866, 3000)
        targets = {k: self.targets[k].copy()}
        events = [dict(kind="local_crossing", event_id="w866_mu3000:0")]
        old = dict(events[0])
        existing = dict(target="w866_mu3000", w=.866, mu=3., status=DETECTED, method="continuation")
        new = dict(target="w942_mu5000", w=.942, mu=5., status=ABSENT, method="edge_scan")
        merge(targets, events, [], [(existing, [dict(alpha=.28, kind="transition", members=[])]),
                                    (new, [])])
        self.assertEqual(events[0], old)
        self.assertNotEqual(events[1]["event_id"], old["event_id"])
        self.assertEqual(targets[k]["previous_status"], ABSENT)
        self.assertEqual(summarize(targets)["refinement"]["detected"], 1)
        self.assertEqual(summarize(targets)["supplemental"]["no_detection"], 1)

    def test_refuses_to_overwrite_existing_results(self):
        with TemporaryDirectory() as tmp:
            file = Path(tmp)/"targets.csv"
            file.write_text("original")
            with self.assertRaisesRegex(ValueError, "empty"):
                refine(Path(tmp), Path(tmp), jobs=1)
            self.assertEqual(file.read_text(), "original")


class SavedResultsTests(unittest.TestCase):
    """Regression checks for the published tables without running the whole sweep."""

    def test_saved_tables(self):
        directory = RESULTS/"refined"
        previous = RESULTS/"qualified/validated"
        targets, events, members, _ = read_tables(directory)
        for name, rows in [("events.csv", events), ("event_members.csv", members)]:
            original = read_rows(previous/name)
            self.assertEqual(original, rows[:len(original)])
        counts = summarize(targets)
        self.assertEqual(counts, json.loads((directory/"summary.json").read_text())["panels"])
        self.assertEqual([(v["targets"], v["detected"]) for v in counts.values()],
                         [(2550, 1524), (459, 283), (6, 1)])
        self.assertEqual(counts["base"]["bimodal_no_detection"], 783)

    def test_saved_crossings_and_boundaries(self):
        directory = RESULTS/"refined"
        checks = read_rows(directory/"audit.csv")
        self.assertEqual(Counter(r["status"] for r in checks), {DETECTED: 56, ABSENT: 48})
        for row in checks:
            if row["status"] == DETECTED:
                error = 2*float(row["max_H_error"])
                self.assertLess(float(row["diff_left"]), -error)
                self.assertGreater(float(row["diff_right"]), error)
                self.assertLess(abs(float(row["diff_alpha"])), 1e-10)
                self.assertGreater(float(row["min_eig"]), 0.)
                self.assertLess(float(row["max_grad"]), 1e-9)
            if row["panel"] == "supplemental":
                self.assertGreaterEqual(int(row["sweep_orders"]), 201)
        changes = read_rows(directory/"boundary_brackets.csv")
        self.assertEqual(len(changes), 48)
        negatives = set()
        for row in changes:
            self.assertAlmostEqual(float(row["w_right"])-float(row["w_left"]), .001)
            side = "left" if row["status_left"] == ABSENT else "right"
            negatives.add((row["w_"+side], row["mu"]))
        self.assertEqual(negatives, {(r["w"], r["mu"]) for r in checks if r["status"] == ABSENT})


if __name__ == "__main__":
    unittest.main()

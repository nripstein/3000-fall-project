"""Regression checks for the modality and transition conventions."""

import unittest

import numpy as np

from experiment1.src.objective import Target
from experiment1.src.search import Minimum
from experiment2.model import jumps, modality
from experiment2.search import RegimeScan


class RegimeTests(unittest.TestCase):
    def test_target_modality(self):
        self.assertEqual(modality(.50, 1.), "boundary")
        self.assertEqual(modality(.80, 1.), "unimodal")
        self.assertEqual(modality(.99, 2.), "unimodal")
        self.assertEqual(modality(.99, 3.), "bimodal")
        self.assertEqual(modality(.01, 3.), "bimodal")

    def test_reflected_distance(self):
        first, last = dict(m=-3, s=1), dict(m=3, s=1)
        self.assertEqual(jumps(Target(.5, 3), first, last)["w2"], 0)
        self.assertEqual(jumps(Target(.6, 3), first, last)["w2"], 6)

    def test_screen_retains_multiple_lowest_exchanges(self):
        scan = RegimeScan(Target(.6, 3), 96)
        for alpha, middle in [(0., 2.), (.25, .5), (.5, 2.), (.75, 2.)]:
            values = [1., middle, 3.8-alpha]
            scan.cells[alpha] = [
                Minimum(np.array([float(branch), 0.]), value, 1e-12, 0., 1., 1., 0., 0.,
                        96, branch=branch, symmetry=branch)
                for branch, value in enumerate(values)]
        # A crossing between two branches above the lowest fit is not a screen event.
        scan.cells[.75][2].value = 1.5
        events = scan.transitions(verify=False)
        self.assertEqual(events, [{"left": 0., "right": .25}, {"left": .25, "right": .5}])


if __name__ == "__main__":
    unittest.main()

import unittest

import numpy as np

from uad_renewal.population import population
from uad_renewal.population_search import discover


class PopulationTests(unittest.TestCase):
    def flags(self, trace, flexible=True):
        return {r["a"] for r in discover(*trace, flexible=flexible)[1] if r["flag"]}

    def test_selective_transfer(self):
        for coupled in (True, False):
            trace, truth, _ = population(7000, coupled=coupled)
            self.assertEqual(self.flags(trace), {truth[m]["a"] for m in ("active", "distributed")})
            self.assertNotEqual(truth["distributed"]["q"], truth["distributed"]["sent"])

    def test_identical_values(self):
        base, truth, _ = population(7001)
        prior, _, _ = population(7001, twin=True)
        routine, _, _ = population(7001, routine=True)
        np.testing.assert_array_equal(base[0], prior[0])
        np.testing.assert_array_equal(base[0], routine[0])
        self.assertEqual(base[1], routine[1])
        self.assertEqual(self.flags(base)-self.flags(prior), {truth["active"]["a"]})
        self.assertEqual(self.flags(base), self.flags(routine))

    def test_no_contrast(self):
        trace, _, _ = population(7002, perfect=True)
        self.assertEqual(self.flags(trace), set())

    def test_missing_leaf(self):
        (x, e), truth, _ = population(7003)
        del e[truth["active"]["delivery"]]
        self.assertNotIn(truth["active"]["a"], self.flags((x, e), False))
        self.assertIn(truth["active"]["a"], self.flags((x, e)))

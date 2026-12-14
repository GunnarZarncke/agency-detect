import unittest

import numpy as np

from uad_renewal.trace_rank import strongest
from uad_renewal.trace_search import scan
from uad_renewal.trace_stress import FORMS, workload


class StressTests(unittest.TestCase):
    def test_equivalent_behavior(self):
        def agreement(x, i, j):
            rate = (x[i] == x[j]).mean()
            return max(rate, 1-rate)
        rates = set()
        for form in FORMS:
            (x, _), [(b, q, a, c, p, y)] = workload(42, 1024, form=form)
            rates.add((agreement(x, b, q), agreement(x, p, y)))
        self.assertEqual(len(rates), 1)

    def test_identical_outcomes_abstain(self):
        (x, e), truth = workload(56, 1024, 4, sharing="both", overlap=1)
        hits, count, _ = scan(x, e, indexed=True)
        self.assertEqual(count, 16)
        self.assertEqual(len(hits), 16)
        self.assertFalse(strongest(x, hits))

    def test_index_assumption(self):
        trace, truth = workload(55, 1024, form="alias_b")
        self.assertEqual(scan(*trace)[0][0][0], truth[0])
        self.assertFalse(scan(*trace, indexed=True)[0])

    def test_prior_equivalence(self):
        for form in FORMS:
            (x, _), _ = workload(43, 1024, form=form)
            (y, _), _ = workload(43, 1024, form=form, control="prior")
            np.testing.assert_array_equal(x, y)

    def test_no_contrast(self):
        trace, _ = workload(10, 4096, select=1.)
        self.assertFalse(scan(*trace)[0])

import unittest

import numpy as np

from uad_renewal.chain_discovery import discover_chain, SLOTS
from uad_renewal.chain_world import simulate
from uad_renewal.selector import relay_batch, infer
from uad_renewal.software import software_trace


class RelayTests(unittest.TestCase):
    def test_overlap(self):
        for substitution in (False, True):
            left, right = relay_batch(7, 16, .25, 2, "targeted", substitution=substitution)
            same = (left[0] == right[0]).all(axis=(1, 2, 3))
            expected = left[3]["disagree"].sum(1) <= (4 if substitution else 2)
            np.testing.assert_array_equal(same, expected)
            for x, sender, source, truth in (left, right):
                found = infer(x, sender, threshold=2 if substitution else 0,
                              candidates=truth["proposals"])
                np.testing.assert_array_equal(found, np.where(expected, -1, source))

    def test_permutation_and_bypass(self):
        raw, labels = simulate(42, "learner")
        np.testing.assert_array_equal(raw, simulate(42, "bypass")[0])
        result = discover_chain(raw[:, ::-1])
        self.assertTrue(result["chain"])
        for role in SLOTS:
            self.assertEqual(result[role], raw.shape[1]-1-labels[role])

    def test_api_twins(self):
        x, _, e, _ = software_trace(42, "learner", 32)
        y, _, f, _ = software_trace(42, "prior", 32)
        np.testing.assert_array_equal(x, y)
        self.assertNotEqual(e, f)
        for a, b in zip(e, f):
            self.assertEqual((a.operation, a.actor, a.address, a.message),
                             (b.operation, b.actor, b.address, b.message))

import unittest

import numpy as np

from uad_renewal.free_discovery import discover, information, pulses, selection
from uad_renewal.free_world import generate


class FreeTests(unittest.TestCase):
    def test_information_xor(self):
        a = np.array([0, 0, 1, 1])
        c = np.array([0, 1, 0, 1])
        self.assertEqual(information(0*a, a, a ^ c)[0], 0.)
        self.assertEqual(information(0*a, a, a ^ c, c)[0], 1.)

    def test_query_marginal(self):
        b = np.repeat([0, 1], 100)
        q = np.tile([0]*8+[1, 2], 20)
        stats = selection(b, q, np.eye(3))
        self.assertGreater(stats["match"], 1/3+.05)
        self.assertAlmostEqual(stats["excess"], 0.)
        self.assertEqual(selection(b, b, np.eye(3))["p"], .002)

    def test_retimed_and_recoded(self):
        for seed in range(71, 76):
            x, truth, period = generate(seed, "learner")
            self.assertEqual(pulses(x)[0], period)
            r = discover(x, relay=True)
            self.assertEqual(r["copies"][truth["query"]], [truth["selector"]])
            self.assertTrue(r["selected"])

    def test_no_test_values_in_search(self):
        x, _, _ = generate(74, "learner")
        first = discover(x)
        x[len(x)//2:] = np.where(x[len(x)//2:], 1, 0)
        second = discover(x)
        for key in ("alternatives", "parents", "copies", "pattern"):
            self.assertEqual(first[key], second[key])
        self.assertFalse(second["selected"])

    def test_ambiguity_preserved(self):
        x, truth, _ = generate(77, "twin")
        self.assertEqual(len(discover(x)["copies"][truth["query"]]), 2)

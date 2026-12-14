import unittest

import numpy as np

from uad_renewal.evaluate import score_recovery
from uad_renewal.recovery import local_strength, recovery
from uad_renewal.recovery_world import simulate_recovery


class RecoveryTests(unittest.TestCase):
    def test_partial_strength(self):
        blocks = np.random.default_rng(42).normal(size=(8, 32, 5))
        expected = []
        for b in blocks:
            a = np.column_stack((b[:-1], np.ones(31)))
            y = b[1:, 1]

            def rss(x):
                return np.sum((y - x @ np.linalg.lstsq(x, y, rcond=None)[0])**2)

            expected.append(1 - rss(a) / rss(np.delete(a, 0, axis=1)))
        np.testing.assert_allclose(local_strength(blocks, 0, 1), expected, atol=1e-7)

    def test_indistinguishable_mechanisms(self):
        x, truth = simulate_recovery("repair")
        y, common = simulate_recovery("common")
        np.testing.assert_array_equal(x, y)
        result = recovery(x)
        self.assertEqual(score_recovery(result, truth)["predictive"], [1, 0, 0])
        self.assertEqual(score_recovery(result, common)["causal"], [0, 1, 0])

    def test_column_blindness(self):
        x, _ = simulate_recovery("repair")
        order = np.random.default_rng(0).permutation(x.shape[1])
        transformed = x[:, order] * np.arange(-8, 0) + 10
        self.assertEqual(order[recovery(transformed)["selected"]].tolist(),
                         recovery(x)["selected"])

    def test_no_visible_repair(self):
        for case in ("stable", "passive", "hidden"):
            x, _ = simulate_recovery(case)
            self.assertFalse(recovery(x)["selected"])

    def test_future_cannot_change_training(self):
        x, _ = simulate_recovery("repair")
        a = recovery(x)
        x[len(x)//2:] *= -1
        b = recovery(x)
        self.assertTrue(a["evidence"])
        self.assertEqual([r["train"] for r in a["evidence"]],
                         [r["train"] for r in b["evidence"]])
        self.assertEqual(a["unresolved"], b["unresolved"])

    def test_short_traces(self):
        with self.assertRaises(ValueError):
            recovery(np.zeros((100, 8)))

    def test_horizon(self):
        x, _ = simulate_recovery("repair")
        self.assertEqual(recovery(x), recovery(x, 32, 64))
        self.assertTrue(recovery(x, 24, 64)["evidence"])
        with self.assertRaises(ValueError):
            recovery(x, 32, 16)

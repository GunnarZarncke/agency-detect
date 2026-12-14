import unittest

import numpy as np

from uad_renewal.discover import discover
from uad_renewal.evaluate import score
from uad_renewal.world import CASES, simulate


class ObservationalTests(unittest.TestCase):
    def test_paired_visibility(self):
        for case in CASES:
            raw, _ = simulate(case)
            hidden, _ = simulate(case, hide_activity=True)
            binary = ((raw == 0) | (raw == 1)).all(axis=0)
            self.assertEqual(binary.sum(), 4)
            np.testing.assert_array_equal(raw[:, ~binary], hidden)

    def test_columns_have_no_assigned_roles(self):
        raw, _ = simulate("pando")
        order = np.random.default_rng(99).permutation(raw.shape[1])
        a = discover(raw)
        b = discover(raw[:, order] * 5 + 2)
        np.testing.assert_allclose(np.array(a["gain"])[np.ix_(order, order)],
                                   b["gain"], atol=1e-10)
        for key in ("edges", "renewal", "communication", "transmission"):
            self.assertEqual(set(map(tuple, a[key])),
                             {(order[i], order[j]) for i, j in b[key]})

    def test_independent_of_time_shuffled_signals(self):
        raw, _ = simulate("pando")
        shuffled = np.random.default_rng(11).permutation(raw)
        self.assertFalse(discover(shuffled)["renewal"])

    def test_support(self):
        for hidden in (True, False):
            for case in CASES:
                raw, truth = simulate(case, hide_activity=hidden)
                result = discover(raw)
                expected = 4 if case == "pando" else 0
                self.assertEqual(score(result, truth)["renewal"], [expected, 0, 0])
                self.assertEqual(bool(result["closure"]), bool(expected))
                if case == "copies":
                    self.assertTrue(result["integrated_control"])

    def test_exact_refit(self):
        raw, _ = simulate("common", steps=512)
        gain = np.array(discover(raw)["gain"])
        z = (raw - raw[:256].mean(0)) / raw[:256].std(0)

        def mse(x):
            train = x[:255]
            w = np.linalg.solve(train.T @ train + np.eye(x.shape[1]),
                                train.T @ z[1:256])
            return ((z[257:] - x[256:-1] @ w)**2).mean(0)

        baseline = mse(z)
        for i in range(z.shape[1]):
            np.testing.assert_allclose(gain[i], mse(np.delete(z, i, 1)) - baseline,
                                       atol=1e-10)

    def test_no_trial_axis(self):
        with self.assertRaises(ValueError):
            discover(np.zeros((40, 100, 8)))

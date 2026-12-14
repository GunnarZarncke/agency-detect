import unittest

import numpy as np

from uad_renewal.discover import discover
from uad_renewal.world import CASES, protocols, record


class BenchmarkTests(unittest.TestCase):
    def test_controls(self):
        for case in CASES[:-1]:
            with self.subTest(case=case):
                result = discover(record(case, 7)[0])
                self.assertFalse(any(v for k, v in result.items() if k != "evidence"))
                passed = {e["test"] for e in result["evidence"] if e["passed"]}
                if case == "delay":
                    self.assertIn("early_trace", passed)
                if case == "copies":
                    self.assertTrue({"turnover", "construction", "recovery"} <= passed)
                if case == "passive":
                    self.assertIn("recovery", passed)

    def test_permuted_networks(self):
        for seed in range(10):
            x, truth = record("pando", seed)
            result = discover(x)
            for key in ("renewal", "continuity", "transmission"):
                self.assertEqual(result[key], sorted(truth))
            for key in ("communication", "integrated_control"):
                self.assertEqual(result[key], sorted((j, i) for i, j in truth))
            self.assertEqual(result["closure"], [(0, 1, 2, 3)])

    def test_mute_has_no_effect(self):
        x, truth = record("pando", 8)
        arms = list(protocols())
        for row, arm in enumerate(arms):
            if arm[-1] >= 0:
                x[row] = x[arms.index(arm[:-1] + (-1,))]
        result = discover(x)
        self.assertFalse(result["communication"])
        self.assertEqual(result["renewal"], sorted(truth))
        self.assertTrue(result["integrated_control"])

    def test_no_construction_evidence(self):
        x, _ = record("pando", 9)
        x[..., 1] = 0
        result = discover(x)
        self.assertFalse(result["renewal"])
        self.assertFalse(result["closure"])
        self.assertTrue(result["transmission"])

    def test_held_out_null(self):
        x, _ = record("pando", 10)
        x[:, 32:] = x[0, 32:]
        self.assertFalse(discover(x)["renewal"])

    def test_replay(self):
        np.testing.assert_array_equal(record("common", 11)[0], record("common", 11)[0])

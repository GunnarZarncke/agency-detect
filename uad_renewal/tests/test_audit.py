import unittest

import numpy as np

from uad_renewal.audit import features, vote
from uad_renewal.probes import observe
from uad_renewal.simulations.transfer import transfer


class AuditTests(unittest.TestCase):
    def test_signature_is_anonymous(self):
        v = transfer(250, "forward", 0, "reference").views["control"].values
        recoded = v[::-1].copy()
        recoded[::2] ^= 1
        np.testing.assert_array_equal(features(v), features(recoded))

    def test_shortcut(self):
        def decision(shift):
            views = [transfer(250, "forward", side, shift).views["control"] for side in range(2)]
            return vote(features(t.values)[-1] < 1 for t in views)

        self.assertEqual(decision("reference"), "forward")
        self.assertEqual(decision("duplicate"), "common")
        self.assertEqual(decision("fresh"), "?")

    def test_transfer(self):
        for shift in ("reference", "fresh", "duplicate"):
            t = transfer(250, "forward", 0, shift)
            e = observe(t.views["control"])
            self.assertEqual(e.path, t.path)
            np.testing.assert_array_equal(e.episodes, t.active)

    def test_boundary_metrics(self):
        try:
            from uad_renewal.boundary_audit import score
        except ModuleNotFoundError as e:
            if e.name not in ("agency_detect", "sklearn"):
                raise
            self.skipTest("requires agency-detect and scikit-learn")
        self.assertEqual(score([{1, 2}, {3}], {1, 2}), (1., 1.))
        self.assertEqual(score([{1, 2}, {3, 4}], {1, 2}), (2/3, 1.))

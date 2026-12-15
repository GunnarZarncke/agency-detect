import unittest

import numpy as np

from uad_renewal import discover
from uad_renewal.replacement import search, switches
from uad_renewal.simulations.replacement import simulate


class ReplacementTests(unittest.TestCase):
    def test_equal_observations_distinct_effects(self):
        live, shadow = (simulate(0, case=k) for k in ("live", "shadow"))
        np.testing.assert_array_equal(live.trace.values, shadow.trace.values)
        self.assertEqual(live.trace.edges, shadow.trace.edges)
        self.assertEqual((live.effect, shadow.effect), (.6, 0))

    def test_recoding_and_episodes(self):
        t = simulate(0)
        values, edges = t.trace
        recoded = values ^ (np.arange(len(values))[:, None] % 2)
        self.assertEqual([p for p, _ in switches(recoded)], [t.switches[0][:4]])
        hit, = search(recoded, edges)
        self.assertEqual(hit.path, t.switches[0])
        np.testing.assert_array_equal(hit.episodes, t.episodes)
        self.assertTrue(hit.modeled)
        self.assertLess(hit.shift, .1)

    def test_controls(self):
        read = simulate(0, case="read")
        self.assertTrue(discover(*read.trace).hits)
        self.assertFalse(search(*read.trace))
        noise = simulate(0, case="disturbance")
        self.assertFalse(search(*noise.trace)[0].modeled)
        self.assertFalse(search(*noise.trace, orient_by_model=True))
        self.assertGreater(search(*simulate(0, case="drift").trace)[0].shift, .1)
        self.assertEqual(len(search(*simulate(0, case="alias").trace)), 2)

    def test_orientation(self):
        t = simulate(0, case="frequent")
        np.testing.assert_array_equal(search(*t.trace)[0].episodes, ~t.episodes)
        hit, = search(*t.trace, orient_by_model=True)
        self.assertEqual(hit.path, t.switches[0])
        np.testing.assert_array_equal(hit.episodes, t.episodes)

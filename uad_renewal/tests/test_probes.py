import unittest

import numpy as np

from uad_renewal.probes import classify, observe
from uad_renewal.simulations.probes import simulate


class ProbeTests(unittest.TestCase):
    def test_graphs_are_opaque(self):
        for graph in ("forward", "reverse", "common"):
            pair = []
            for side in (0, 1):
                port = simulate(100, 4096, graph, side)
                baseline = simulate(100, 4096, "forward", side)
                self.assertEqual(port.views["control"].edges, baseline.views["control"].edges)
                observed = observe(port.views["values"])
                self.assertEqual(observed.path, port.path)
                np.testing.assert_array_equal(observed.episodes, port.active)
                pair.append(observed)
            self.assertEqual(classify(pair, "switch"), graph)

    def test_control_and_partial_dependence(self):
        for form in ("partial", "clamp", "distributed", "branch"):
            port = simulate(100, 4096, "forward", 0, form)
            result = observe(port.views["control"])
            self.assertEqual(result.path, port.path)
            np.testing.assert_array_equal(result.episodes, port.active)
            if form == "branch":
                self.assertFalse(observe(port.views["operands"]).path)

    def test_replay_equivalence(self):
        live = simulate(100, 4096, "forward", 0)
        replay = simulate(100, 4096, "forward", 0, policy="replay")
        np.testing.assert_array_equal(live.views["values"].values, replay.views["values"].values)
        self.assertEqual(live.views["operands"].edges, replay.views["operands"].edges)
        self.assertIn(live.reuse, observe(live.views["reads"]).models)
        self.assertIn(replay.reuse, observe(replay.views["operands"]).models)
        self.assertNotIn(replay.reuse, observe(replay.views["reads"]).models)

    def test_passive_abstention(self):
        pair = [observe(simulate(100, 4096, "common", s, "passive").views["control"])
                for s in (0, 1)]
        self.assertEqual(classify(pair, "switch"), "?")

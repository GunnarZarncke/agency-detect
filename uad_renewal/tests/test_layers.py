import unittest

import numpy as np

from uad_renewal.baselines import (candidates, discretize, gaussian_cmi,
                                   lagged_mi, readout)
from uad_renewal.discover import discover
from uad_renewal.evaluate import compare
from uad_renewal.functions import interpret
from uad_renewal.structure import conditional, structure
from uad_renewal.world import CASES, simulate


class LayerTests(unittest.TestCase):
    def test_graph_is_role_free(self):
        x, _ = simulate("pando", steps=1024)
        graph = structure(*conditional(x))
        self.assertFalse(set(graph) & set(interpret(graph)))
        self.assertEqual(discover(x), dict(graph, **interpret(graph)))

    def test_annotated_edges(self):
        for case, count in zip(CASES, [7, 4, 7, 16, 4, 32]):
            for hidden in (False, True):
                x, truth = simulate(case, steps=100, hide_activity=hidden)
                edges = truth["direct"]
                self.assertEqual(len(edges), count - hidden * (7 if case == "common" else 4))
                self.assertTrue(all(i != j and max(i, j) < x.shape[1] for i, j in edges))

    def test_common_driver(self):
        rng = np.random.default_rng(1)
        a = rng.normal(size=4096)
        b = a + rng.normal(size=len(a)) * .2
        x = np.column_stack((a, b, np.roll(a, 1) + rng.normal(size=len(a)) * .2))
        self.assertGreater(lagged_mi(discretize(x))[1, 2], .1)
        self.assertLess(gaussian_cmi(x)[1, 2], .005)
        self.assertGreater(gaussian_cmi(x)[0, 2], .1)

    def test_all_methods_and_holdout(self):
        x, truth = simulate("passive", steps=512, hide_activity=True)
        changed = x.copy()
        changed[384:] *= -1
        methods = set()
        for name, scores, _ in candidates(x[:384]):
            methods.add(name)
            self.assertTrue(np.isfinite(scores).all())
            graph = readout(x, scores)
            self.assertEqual(graph["weights"], readout(changed, scores)["weights"])
            metrics = compare(scores, graph, interpret(graph), truth)
            self.assertIsNone(metrics["ap"])
            self.assertEqual(metrics["direct"][0], 0)
        self.assertEqual(len(methods), 6)

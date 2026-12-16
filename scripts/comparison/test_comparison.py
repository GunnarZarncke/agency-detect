import unittest

import numpy as np
from agency_detect.detection import build_similarity_matrix
from agent_spotlight.config import SpotlightConfig
from agent_spotlight.proposal import _score_single_cluster
from learn_agents.learn_agents import discretize_trace_columns
from methods import similarity, spotlight, cut, fuse
from run import evaluate
from uad_worm.score import RoleAssignment


class ComparisonTests(unittest.TestCase):
    def test_mi(self):
        x = np.random.default_rng(16).normal(size=(150, 6))
        x[2:, 1] = x[:-2, 0]
        ref, _ = build_similarity_matrix(discretize_trace_columns(x), 3)
        np.testing.assert_allclose(similarity(x), ref, atol=1e-12)

    def test_proposal(self):
        rng = np.random.default_rng(17)
        x = np.repeat(rng.normal(size=(150, 3)), 3, axis=1)+.2*rng.normal(size=(150, 9))
        sim = similarity(x)
        best = max(cut(sim, 3), key=lambda g: _score_single_cluster(x, list(g), SpotlightConfig())[0])
        self.assertEqual(spotlight(x, sim)[0], best)
        self.assertEqual(len(fuse([(0, 1), (2,), (3, 4)], sim)), 2)

    def test_matching(self):
        g = (0, 1, 2)
        r = RoleAssignment(sensors=[0], internal=[1], actions=[2])
        result = evaluate(np.array([0, 0, 0, 1, 1, 1, -1]),
                          np.array(["sensor", "internal", "action"]*2+["world"]),
                          [g, g], {g: (0, 0, r)})
        np.testing.assert_allclose(result, [2, .5, .5, .5, 2/3, .5])

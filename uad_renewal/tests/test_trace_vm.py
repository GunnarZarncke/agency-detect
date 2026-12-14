import unittest

import numpy as np

from uad_renewal.trace_search import scan, tail, raw_views
from uad_renewal.trace_vm import MODES, execute


class TraceTests(unittest.TestCase):
    def test_exact_match_tail(self):
        b = np.array([0]*4+[1]*4, dtype=np.int8)
        self.assertAlmostEqual(tail(b, b, np.arange(2)), 1/70)
        self.assertFalse(tail(b, 1-b, np.arange(2)))

    def test_prior_has_identical_values(self):
        (x, e), t = execute(16, 1024, ["cached"])
        (y, f), u = execute(16, 1024, ["prior"])
        np.testing.assert_array_equal(x, y)
        self.assertEqual(list(e), list(f))
        self.assertEqual(raw_views(x, list(e)), raw_views(y, list(f)))
        self.assertNotEqual(e, f)
        self.assertEqual(scan(x, e)[0], [(t[0][1], 3)])
        self.assertFalse(scan(y, f)[0])

    def test_mixed_jobs(self):
        counts = []
        for shared in (False, True):
            (x, e), truth = execute(92, 2048, MODES, shared)
            hits, count, _ = scan(x, e)
            counts.append(count)
            self.assertEqual(hits, [(truth[i][1], d) for i, d in enumerate((1, 3, 5))])
        self.assertGreater(counts[1], counts[0])

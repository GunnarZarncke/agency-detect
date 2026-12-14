import unittest

import numpy as np

from uad_renewal.info_search import discover
from uad_renewal.population import population
from uad_renewal.trace_stress import workload, FORMS, EXTRA_FORMS


class InformationSearchTests(unittest.TestCase):
    def test_exact_dispatch_under_reordering(self):
        for form in FORMS:
            (v, edges), truth = workload(8000, 1024, form=form)
            remaining = dict(edges)
            order = {}
            while remaining:
                j = next(j for j in reversed(remaining) if set(remaining[j]) <= order.keys())
                order[j] = remaining.pop(j)
            hits, _, _ = discover(1-v, order)
            self.assertEqual([ids for ids, _ in hits], truth, form)

    def test_no_provenance_shortcut(self):
        for form in FORMS + EXTRA_FORMS:
            for control in ("prior", "random"):
                x, _ = workload(8000, 1024, form=form, control=control)
                self.assertFalse(discover(*x)[0], (control, form))
        x, _ = workload(8000, 1024, form="private_mask")
        self.assertFalse(discover(*x)[0])

    def test_fused_representation(self):
        for form, size in (("masked", 1), ("fused", 2), ("three_share", 0)):
            x, truth = workload(8000, 1024, form=form)
            hits, _, _ = discover(*x)
            self.assertEqual(hits[0][0], truth[0])
            self.assertEqual(len(hits[0][1]), size)

    def test_population(self):
        for view in ({}, {"coupled": True}, {"late": True}):
            x, labels, _ = population(8000, **view)
            hits, _, _ = discover(*x)
            self.assertEqual({ids[2] for ids, _ in hits},
                             {labels[m]["a"] for m in ("active", "distributed")})

    def test_equivalent_signals_do_not_replace_missing_edges(self):
        (x, e), truth = workload(8000, 1024, form="copies")
        p = truth[0][-2]
        erased = dict(e)
        erased[p] = e[p][1:]
        self.assertFalse(discover(np.copy(x), erased)[0])

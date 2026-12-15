import unittest

import numpy as np

from uad_renewal.info_search import discover
from uad_renewal import Criteria
from uad_renewal.evaluation import evaluate
from uad_renewal.simulations import service, FORMS, population, mixture


class InformationSearchTests(unittest.TestCase):
    def test_exact_dispatch_under_reordering(self):
        for form in FORMS:
            (v, edges), truth = service(8000, 1024, form=form)
            if form == "private_mask":
                continue
            remaining = dict(edges)
            order = {}
            while remaining:
                j = next(j for j in reversed(remaining) if set(remaining[j]) <= order.keys())
                order[j] = remaining.pop(j)
            hits, _, _ = discover(1-v, order)
            self.assertEqual([ids for ids, _ in hits], list(truth), form)

    def test_no_provenance_shortcut(self):
        for form in FORMS:
            for control in ("prior", "random"):
                x, _ = service(8000, 1024, form=form, control=control)
                self.assertFalse(discover(*x)[0], (control, form))
        x, _ = service(8000, 1024, form="private_mask")
        self.assertFalse(discover(*x)[0])

    def test_fused_representation(self):
        for form, size in (("masked", 1), ("fused", 2), ("three_share", 0)):
            x, truth = service(8000, 1024, form=form)
            hits, _, _ = discover(*x)
            self.assertEqual(hits[0][0], truth[0])
            self.assertEqual(len(hits[0][1]), size)

    def test_population(self):
        for view in ({}, {"coupled": True}, {"late": True}):
            x, targets = population(8000, **view)
            hits, _, _ = discover(*x)
            self.assertEqual({ids[2] for ids, _ in hits},
                             {path.reply for path in targets})

    def test_equivalent_signals_do_not_replace_missing_edges(self):
        (x, e), truth = service(8000, 1024, form="copies")
        p = truth[0][-2]
        erased = dict(e)
        erased[p] = e[p][1:]
        self.assertFalse(discover(np.copy(x), erased)[0])

    def test_ambiguity(self):
        scores = evaluate(service(jobs=2, sharing="both", overlap=1))
        self.assertEqual(scores.matched, 2)
        self.assertGreater(scores.extra, 0)
        self.assertEqual((scores.unique, scores.ranked_correct), (0, 0))

    def test_mixed_controls(self):
        scores = evaluate(mixture())
        self.assertEqual((scores.targets, scores.matched, scores.extra), (3, 3, 0))
        self.assertEqual(evaluate(population(perfect=True)).matched, 0)
        for settings in (dict(select=.5), dict(reuse=0)):
            self.assertFalse(service(**settings).targets)

    def test_contract(self):
        (values, edges), _ = service()
        self.assertEqual(discover(values.astype(np.uint64), edges), discover(values, edges))
        with self.assertRaises(ValueError):
            discover(values * 2, edges)
        with self.assertRaises(ValueError):
            discover(values, dict(reversed(list(edges.items()))))
        with self.assertRaises(ValueError):
            Criteria(alpha=0)

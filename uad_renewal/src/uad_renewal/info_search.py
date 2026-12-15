"""Partial-order search for selective acquisition and cross-context use."""
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from typing import List, NamedTuple, Tuple

import numpy as np

from .statistics import information, selection


@dataclass(frozen=True)
class Criteria:
    """Fixed before inspecting the test half. Information thresholds are in bits."""
    min_cell: int = 4
    agreement_margin: float = .1
    gain_contrast: float = .1
    selection_margin: float = .05
    alpha: float = .01
    transfer: float = .60
    reuse: float = .01

    def __post_init__(self):
        if not isinstance(self.min_cell, int) or self.min_cell < 1:
            raise ValueError("min_cell must be a positive integer")
        if not (0 < self.alpha <= 1 and 0 <= self.agreement_margin <= .5
                and 0 <= self.selection_margin <= .5 and .5 <= self.transfer <= 1
                and 0 <= self.gain_contrast <= 1 and 0 <= self.reuse <= 1):
            raise ValueError("invalid search thresholds")


class Path(NamedTuple):
    state: int
    dispatch: int
    reply: int
    context: int
    prediction: int
    outcome: int


class Hit(NamedTuple):
    path: Path
    witness: Tuple[int, ...]


class Result(NamedTuple):
    hits: List[Hit]
    candidates: int
    tested: int


def ancestry(train, edges):
    """Preserve physical paths. Link equivalent signals only along ancestry."""
    ancestors, representative = {}, {}
    keys = {}
    for i, args in edges.items():
        parents = set(args)
        for j in args:
            parents.update(ancestors[j])
        ancestors[i] = parents
        keys[i] = np.packbits(train[i] ^ train[i, 0]).tobytes()
        matches = {representative[j] for j in parents if keys[j] == keys[i]}
        representative[i] = next(iter(matches)) if len(matches) == 1 else i
    return ancestors, representative


def paths(train, edges):
    ancestors, rep = ancestry(train, edges)
    time = {i: t for t, i in enumerate(edges)}
    upstream = {i: {rep[j] for j in nodes} for i, nodes in ancestors.items()}
    index = defaultdict(list)
    for y, nodes in upstream.items():
        if rep[y] != y:
            continue
        for i, j in combinations(sorted(nodes), 2):
            if i not in upstream[j] and j not in upstream[i]:
                index[i, j].append(y)
    for p, nodes in ancestors.items():
        if rep[p] != p:
            continue
        for a in nodes:
            if rep[a] != a:
                continue
            # The last equivalent predecessor denotes the physical dispatch.
            dispatch = {}
            for j in sorted(ancestors[a], key=time.get):
                dispatch[rep[j]] = j
            for root, q in dispatch.items():
                for b in upstream[root]:
                    for c in upstream[p] - upstream[a] - {a}:
                        if a in upstream[c]:
                            continue
                        for y in index.get(tuple(sorted((b, c))), ()):
                            if y != p and root not in upstream[y] and y not in upstream[p]:
                                yield Path(b, q, a, c, p, y)


def witness(x, edges, a, p, cut, min_cell):
    """Smallest input subset reconstructing the reply by a trained lookup."""
    for size in (1, 2):
        for args in combinations(edges[p], size):
            code = x[args[0]].astype(int)
            if size == 2:
                code = 2*code + x[args[1]]
            cells = np.bincount(2*code[:cut]+x[a, :cut], minlength=2**(size+1)).reshape(-1, 2)
            if cells.min(1).sum() or cells.sum(1).min() < min_cell:
                continue
            if np.array_equal(cells.argmax(1)[code[cut:]], x[a, cut:]):
                return args
    return ()


def _validate(values, edges):
    if values.ndim != 2 or values.shape[1] < 2:
        raise ValueError("expected registers by executions with at least two executions")
    if not ((values == 0) | (values == 1)).all():
        raise ValueError("register values must be binary")
    seen = set()
    for node, parents in edges.items():
        if not isinstance(node, (int, np.integer)) or not 0 <= node < len(values):
            raise ValueError("register outside the value matrix")
        if not seen.issuperset(parents):
            raise ValueError("record all operands before their consumers")
        seen.add(node)


def _fit(train, ids, criteria):
    b, q, a, c, p, y = (train[j] for j in ids)
    agreement = (p == y).mean()
    if abs(agreement-.5) < criteria.agreement_margin:
        return None
    state = 2*b + q
    if np.bincount(state, minlength=4).min() < criteria.min_cell:
        return None
    gain = information(state, a, y, c).reshape(2, 2)
    if np.ptp(gain, axis=1).min() < criteria.gain_contrast:
        return None
    return agreement >= .5, gain.argmax(1)


def _accept(test, ids, model, criteria, limit):
    direction, preference = model
    b, q, a, c, p, y = (test[j] for j in ids)
    prob = selection(b, q, preference, criteria.selection_margin)
    if prob is None or prob > limit:
        return False
    correct = (p == y) == direction
    for context in (0, 1):
        mask = c == context
        if mask.sum() < criteria.min_cell or correct[mask].mean() <= criteria.transfer:
            return False
    return information(0, a, p, c)[0] > criteria.reuse


def discover(values, edges, *, criteria=Criteria()):
    """Search an ordered binary trace. No labels or job boundaries are inputs."""
    values = np.asarray(values)
    _validate(values, edges)
    values = values.astype(np.int8, copy=False)
    cut = values.shape[1] // 2
    train, test = values[:, :cut], values[:, cut:]
    tests = []
    count = 0
    for count, ids in enumerate(paths(train, edges), start=1):
        model = _fit(train, ids, criteria)
        if model is not None:
            tests.append((ids, model))
    hits = []
    for ids, model in tests:
        if _accept(test, ids, model, criteria, criteria.alpha / len(tests)):
            inputs = witness(values, edges, ids.reply, ids.prediction, cut, criteria.min_cell)
            hits.append(Hit(ids, inputs))
    return Result(hits, count, len(tests))

"""Partial-order search for selective acquisition and cross-context use."""
from collections import defaultdict
from itertools import combinations

import numpy as np

from .free_discovery import information
from .trace_search import tail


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
                                yield b, q, a, c, p, y


def witness(x, edges, a, p, cut):
    """Smallest input subset reconstructing the reply by a trained lookup."""
    for size in (1, 2):
        for args in combinations(edges[p], size):
            code = x[args[0]].astype(int)
            if size == 2:
                code = 2*code + x[args[1]]
            cells = np.bincount(2*code[:cut]+x[a, :cut], minlength=2**(size+1)).reshape(-1, 2)
            if cells.min(1).sum() or cells.sum(1).min() < 4:
                continue
            if np.array_equal(cells.argmax(1)[code[cut:]], x[a, cut:]):
                return args
    return ()


def discover(values, edges):
    cut = values.shape[1]//2
    train = values[:, :cut].astype(int)
    tests = []
    count = 0
    for ids in paths(train, edges):
        count += 1
        b, q, a, c, p, y = (train[j] for j in ids)
        direction = (p == y).mean() >= .5
        if abs((p == y).mean()-.5) < .1:
            continue
        code = 3*b+q
        if np.bincount(code, minlength=5)[[0, 1, 3, 4]].min() < 4:
            continue
        gain = information(code, a, y, c).reshape(3, 3)[:2, :2]
        if np.ptp(gain, axis=1).min() < .1:
            continue
        tests.append((ids, direction, gain.argmax(1)))
    hits = []
    for ids, direction, preference in tests:
        b, q, a, c, p, y = (values[j, cut:] for j in ids)
        prob = tail(b, q, preference)
        if prob is False or prob > .01/len(tests):
            continue
        correct = (p == y) == direction
        if not all(((c == k).sum() >= 4 and correct[c == k].mean() > .6)
                   for k in (0, 1)):
            continue
        reuse = information(0*a, a, p, c)[0]
        if reuse > .01:
            hits.append((ids, witness(values, edges, ids[2], ids[4], cut)))
    return hits, count, len(tests)

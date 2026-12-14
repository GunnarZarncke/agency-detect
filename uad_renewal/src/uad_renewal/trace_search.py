"""Observational search over anonymous, time-ordered operand records."""
from math import exp, lgamma

import numpy as np

from .free_discovery import information


def tail(b, q, preference):
    """Exact binary match test with fixed margins, one-sided."""
    predicted = preference[b]
    n = len(q)
    r, s = int(predicted.sum()), int(q.sum())
    overlap = int(predicted @ q)
    excess = 2*(overlap-r*s/n)/n
    if excess <= .05:
        return False

    def choose(a, k):
        return lgamma(a+1)-lgamma(k+1)-lgamma(a-k+1)
    norm = choose(n, s)
    return sum(exp(choose(r, k)+choose(n-r, s-k)-norm)
               for k in range(overlap, min(r, s)+1))


def candidates(train, edges, indexed):
    children = {i: [] for i in edges}
    joins = {}
    for j, args in edges.items():
        if indexed and len(args) == 2:
            joins.setdefault(frozenset(args), []).append(j)
        for i in args:
            children[i].append(j)
    time = {i: t for t, i in enumerate(edges)}
    for p, args in edges.items():
        if len(args) != 2:
            continue
        m, c = sorted(args, key=time.get)
        depth = 1
        while len(edges[m]) == 1:
            q, = edges[m]
            same = train[m] == train[q]
            if not (same.all() or not same.any()):
                break
            m = q
            depth += 1
        if len(edges[m]) != 1:
            continue
        q, = edges[m]
        for b in edges[q]:
            outputs = joins.get(frozenset((b, c)), ()) if indexed else children[c]
            for y in outputs:
                if time[y] > time[p]:
                    yield (b, q, m, c, p, y), depth


def scan(values, edges, indexed=False):
    """Return all accepted paths and depth-specific subsets, controlling across paths."""
    cut = values.shape[1]//2
    train = values[:, :cut].astype(int)
    tests = []
    count = 0
    for ids, depth in candidates(train, edges, indexed):
        count += 1
        b, q, a, c, p, y = (train[i] for i in ids)
        if abs((p == y).mean()-.5) < .1:
            continue
        code = 3*b+q
        if np.bincount(code, minlength=5)[[0, 1, 3, 4]].min() < 4:
            continue
        gain = information(code, a, y, c).reshape(3, 3)[:2, :2]
        if np.ptp(gain, axis=1).min() < .1:
            continue
        tests.append((ids, depth, gain.argmax(1)))
    hits = []
    for ids, depth, preference in tests:
        b, q = ids[:2]
        prob = tail(values[b, cut:], values[q, cut:], preference)
        if prob is not False and prob <= .01/len(tests):
            hits.append((ids, depth))
    return hits, count, len(tests)


def raw_views(values, order):
    """Reuse the previous free search, supplying only synchronized register samples."""
    from .free_discovery import graph, indirect_paths, search
    cut = values.shape[1]//2
    x = values.astype(int)
    kept = []
    for i in order:
        if not any((x[i, :cut] == x[j, :cut]).all() or
                   (x[i, :cut] != x[j, :cut]).all() for j in kept):
            kept.append(i)
    results = {}
    for view, cols in (("fine", list(order)), ("coarse", kept)):
        data = x[cols]
        ticks = np.arange(len(cols))
        parents, pairs = graph(data[:, :cut], ticks)
        for depth in (1, 2, 3):
            paths = indirect_paths(parents, ticks, depth)
            tied = search(data[:, :cut], ticks, pairs, paths)
            key = view + str(depth)
            results[key] = None
            if tied:
                (b, q, a, y, c), gain = max(tied, key=lambda row: (
                    row[0][0], row[0][1], -row[0][2], row[0][3]))
                pref = gain[:, :2].argmax(1)
                prob = tail(data[b, cut:], data[q, cut:], pref)
                if prob is not False and prob <= .01/6:
                    results[key] = (cols[b], cols[q], cols[a])
    return results

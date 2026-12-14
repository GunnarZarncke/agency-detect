"""Periodic categorical signals, predictive graph and a selection statistic."""
from itertools import combinations

import numpy as np


def pulses(raw):
    """Infer a common cycle from repeated activity masks in the training prefix."""
    active = raw[:len(raw)//2] != 0
    period = next((p for p in range(1, len(active)//3+1)
                   if len(raw) % p == 0 and np.array_equal(active[p:], active[:-p])), None)
    if period is None or not active[:period].any(0).all():
        raise ValueError("no complete repeating activity mask")
    ticks = active[:period].argmax(0)
    values = raw.reshape(-1, period, raw.shape[1])[:, ticks, np.arange(len(ticks))]
    if values.min() < 1 or values.max() > 3:
        raise ValueError("expected pulse values 1..3")
    return period, ticks, values.T.astype(int)-1


def entropy(x):
    counts = np.bincount(x)
    p = counts[counts > 0] / len(x)
    return -p @ np.log2(p)


def graph(train, ticks):
    """Minimum BIC categorical predictors with up to two earlier parents."""
    n = train.shape[1]
    sizes = [len(np.unique(v)) for v in train]
    cache = {(): 0.}
    def h(ids):
        key = tuple(sorted(ids))
        if key not in cache:
            code = 0
            for i in key:
                code = 3*code + train[i]
            cache[key] = entropy(code)
        return cache[key]

    parents, pairs = {}, []
    for j, t in enumerate(ticks):
        earlier = np.flatnonzero(ticks < t).tolist()
        best, choices = 0., [()]
        for k in (1, 2):
            for ids in combinations(earlier, k):
                mi = h((j,)) + h(ids) - h(ids+(j,))
                cells = int(np.prod([sizes[i] for i in ids]))
                score = mi - (cells-1)*(sizes[j]-1)*np.log2(n)/(2*n)
                if score > best + 1e-10:
                    best, choices = score, [ids]
                elif abs(score-best) < 1e-10:
                    choices.append(ids)
                if k == 1 and cells > 1 and sizes[j] > 1:
                    b = ids[0]
                    if np.count_nonzero(np.bincount(3*train[b]+train[j]) >= 12) == cells*sizes[j]:
                        pairs.append((mi, b, j))
        parents[j] = choices
    return parents, sorted(pairs, reverse=True)


def information(code, a, y, c=0):
    """Empirical I(a;y | c) per earlier joint state, in bits."""
    counts = np.bincount(27*code + 9*c + 3*a + y, minlength=243).reshape(9, 3, 3, 3)
    total = counts.sum((2, 3), keepdims=True)
    denom = counts.sum(2, keepdims=True)*counts.sum(3, keepdims=True)
    ratio = np.maximum(1, counts*total)/np.maximum(1, denom)
    return (counts*np.log2(ratio)).sum((1, 2, 3))/np.maximum(1, total.sum((1, 2, 3)))


def indirect_paths(parents, ticks, depth=2):
    ancestors = {}
    paths = set()
    for j in sorted(parents, key=ticks.__getitem__):
        direct = {i for ids in parents[j] for i in ids}
        distance = {i: 1 for i in direct}
        for i in direct:
            for k, length in ancestors[i].items():
                distance[k] = max(distance.get(k, 0), length + 1)
        paths.update((k, j) for k, length in distance.items() if length >= depth)
        ancestors[j] = distance
    return paths


def search(train, ticks, pairs, paths):
    """Rank by excess information relative to independent earlier signals."""
    top = -np.inf
    tied = []
    for _, b, q in pairs[:6]:
        code = 3*train[b]+train[q]
        joint = np.bincount(code, minlength=9).reshape(3, 3)/len(code)
        weights = (joint - np.outer(joint.sum(1), joint.sum(0))).ravel()
        later = np.flatnonzero(ticks > ticks[q]).tolist()
        for a in later:
            for y in later:
                if (a, y) not in paths:
                    continue
                middle = [i for i in later if ticks[a] < ticks[i] < ticks[y]]
                for c in [None]+middle:
                    gain = information(code, train[a], train[y], 0 if c is None else train[c])
                    score = float(weights @ gain)
                    if score > top + 1e-10:
                        top, tied = score, []
                    if abs(score-top) < 1e-10:
                        tied.append(((b, q, a, y, c), gain.reshape(3, 3)))
    return tied


def selection(b, q, gain, permutations=499):
    """Fixed training preference, exact permutation mean, Monte Carlo upper tail."""
    preferred = gain.argmax(1)[b]
    observed = int((preferred == q).sum())
    expected = np.bincount(preferred, minlength=3) @ np.bincount(q, minlength=3)/len(q)
    rng = np.random.default_rng(413)
    ge = sum((preferred == rng.permutation(q)).sum() >= observed for _ in range(permutations))
    return dict(match=observed/len(q), excess=float((observed-expected)/len(q)),
                p=(1+ge)/(1+permutations))


def discover(raw, relay=False, depth=2):
    period, ticks, x = pulses(raw)
    cut = x.shape[1]//2
    parents, pairs = graph(x[:, :cut], ticks)
    copies = {j: [i for i in np.flatnonzero(ticks < ticks[j]).tolist()
                  if entropy(3*x[i, :cut]+x[j, :cut])-entropy(x[j, :cut]) < 1e-10
                  and abs(entropy(x[i, :cut])-entropy(x[j, :cut])) < 1e-10]
              for j in parents}
    if relay:
        pairs = [(score, b, q) for score, b, q in pairs
                 if any(ticks[b] < ticks[i] for i in copies[q])]
    tied = search(x[:, :cut], ticks, pairs, indirect_paths(parents, ticks, depth))
    result = dict(period=period, copies=copies, parents=parents, alternatives=[ids for ids, _ in tied],
                  selected=False, uniform=False)
    if not tied:
        return result
    # Canonical representative of equivalent copies, without semantic labels.
    (b, q, a, y, c), gain = max(tied, key=lambda r: tuple(ticks[i] * sign for i, sign
                               in zip(r[0], (1, 1, -1, 1))))
    test = x[:, cut:]
    stats = selection(test[b], test[q], gain)
    result.update(stats, pattern=[b, q, a, y, c],
                  selected=stats["excess"] > .05 and stats["p"] <= .01,
                  uniform=stats["match"] > 1/len(np.unique(x[q, :cut]))+.05)
    return result

"""Blind search. Paired calls probe opposite sides of the same anonymous system."""
from typing import NamedTuple

import numpy as np

from . import discover


class Evidence(NamedTuple):
    path: tuple
    episodes: np.ndarray
    ratio: float
    models: tuple
    gains: tuple


def strength(x, y):
    return abs(2*np.mean(x == y)-1)


def locate(values, edges):
    """Fit loss of old and gain of new dependence, allowing imperfect copying."""
    cut = values.shape[1] // 2
    train = values[:, :cut]
    ids = set(range(len(train)))
    candidates = []
    for g in ids:
        mask = train[g] == int(train[g].mean() < .5)
        if min(mask.sum(), (~mask).sum()) < 32:
            continue
        def association(group):
            z = 2.*train[:, group]-1
            return abs(z @ z.T / z.shape[1])
        off, on = association(~mask), association(mask)
        for x in ids - {g}:
            parents = ids if edges is None else set(edges[x])
            if g not in parents:
                continue
            pool = parents - {g, x}
            for d in pool:
                loss = off[d, x]-on[d, x]
                if off[d, x] < .95 or loss < .25:
                    continue
                for q in pool - {d}:
                    gain = on[q, x]-off[q, x]
                    if gain > .25 and off[q, x] < .15:
                        candidates.append((loss+gain, (g, d, q, x)))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    if len(candidates) > 1 and candidates[0][0]-candidates[1][0] < .02:
        return None
    g, d, q, x = candidates[0][1]
    pool = ids - {g, d, q, x} if edges is None else {j for j in ids if x in edges[j]}
    if not pool:
        return None
    a = max(pool, key=lambda j: strength(train[d], train[j]))
    if strength(train[d], train[a]) < .2:
        return None
    active = values[g] == int(train[g].mean() < .5)
    # A second enable may concentrate compliance within one subpopulation.
    first = active[:cut]
    best = .45
    extra = None
    for j in (ids if edges is None else set(edges[x])) - {g, d, q, x, a}:
        split = [first & (train[j] == k) for k in (0, 1)]
        if min(s.sum() for s in split) < 32:
            continue
        scores = [strength(train[q, s], train[x, s]) - strength(train[d, s], train[x, s])
                  for s in split]
        if abs(scores[0]-scores[1]) > best:
            best = abs(scores[0]-scores[1])
            extra = (j, np.argmax(scores))
    if extra is not None:
        active &= values[extra[0]] == extra[1]
    return (g, d, q, x, a), active


def contrast(values, path, active):
    """Held-out absolute Wald ratio. Requires a valid assignment instrument."""
    _, _, q, x, a = path
    use = active & (np.arange(len(active)) >= len(active)//2)
    if use.sum() < 64:
        return np.nan
    first = strength(values[q, use], values[x, use])
    return strength(values[q, use], values[a, use])/first if first > .2 else np.nan


def improvement(values, path):
    """Predict future masked answer with and without the reply, in bits/lane."""
    b, q, a, c, _, y = values[list(path)]
    cut = len(y)//2

    def loss(code):
        counts = np.bincount(2*code[:cut]+y[:cut], minlength=32).reshape(-1, 2)+1
        probs = counts/counts.sum(1, keepdims=True)
        return -np.log2(probs[code[cut:], y[cut:]]).mean()

    prior = 4*b + 2*q + c
    return loss(prior)-loss(2*prior+a)


def observe(trace):
    values, edges = trace
    found = locate(values, edges)
    models = () if edges is None else tuple(h.path for h in discover(values, edges).hits)
    gains = tuple(improvement(values, p) for p in models)
    if not found:
        return Evidence((), np.zeros(values.shape[1], bool), np.nan, models, gains)
    path, active = found
    return Evidence(path, active, contrast(values, path, active), models, gains)


def classify(pair, method):
    """Closed three-graph family. Ambiguous and missing evidence lead to abstention."""
    signs = []
    for e in pair:
        if method == "model":
            signs.append(bool(e.models))
            continue
        if not np.isfinite(e.ratio) or .18 <= e.ratio <= .32:
            return "?"
        linked = any((p.dispatch, p.reply) == (e.path[2], e.path[4]) and gain > .02
                     for p, gain in zip(e.models, e.gains))
        if method == "joint" and e.ratio > .32 and not linked:
            return "?"
        signs.append(e.ratio > .32)
    if not any(signs):
        return "?" if method == "model" else "common"
    return {(True, False): "forward", (False, True): "reverse"}.get(tuple(signs), "?")

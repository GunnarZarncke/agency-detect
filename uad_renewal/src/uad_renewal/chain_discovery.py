"""Observational path scoring for aligned, eight-tick categorical exchanges."""
from itertools import product

import numpy as np


SLOTS = dict(branch=0, selector=1, query=2, answer=3, memory=4, context=5,
             prediction=6, outcome=7)


def losses(target, predictors, cut):
    """Laplace-smoothed categorical log loss with train-only cell counts."""
    key = np.zeros(len(target), dtype=int)
    for x in predictors:
        key = key * 4 + x - 1
    counts = np.ones((4 ** len(predictors), 4))
    np.add.at(counts, (key[:cut], target[:cut]-1), 1)
    probs = counts / counts.sum(1, keepdims=True)
    return -np.log2(probs[key, target-1])


def gains(values, cut):
    b, _, q, a, m, c, p, y = values
    def gain(target, given, extra):
        return losses(target, given, cut) - losses(target, given + [extra], cut)
    return gain(y, [b, q, c], a), gain(a, [b, q], m), gain(p, [b, q, c], m)


def fit(values, cut):
    b, _, q, a, m, c, p, y = values
    info, retention, reuse = gains(values, cut)
    preference = {}
    choices = np.unique(q)
    if len(choices) < 2:
        return None
    for branch in np.unique(b):
        cells = [info[(b == branch) & (q == choice)] for choice in choices]
        if min(map(len, cells)) < 24:
            return None
        preference[int(branch)] = int(choices[np.argmax([cell.mean() for cell in cells])])
    score = info.mean() + retention.mean() + reuse.mean() + (p == y).mean()
    return float(score), preference


def discover_chain(x, channels=None):
    """Only slot order, positive category codes and synchronized clock are assumed."""
    episodes = np.asarray(x, dtype=int).reshape(-1, 8, x.shape[1])
    if episodes.min() < 0 or episodes.max() > 4:
        raise ValueError("expected idle 0 or categories 1..4")
    cut = len(episodes)//2
    train = episodes[:cut]
    pools = {}
    for name, tick in SLOTS.items():
        active = (train[:, tick] > 0).all(0)
        if name == "context":
            active &= (train[:, 4] == 0).all(0)
        if name == "memory":
            active &= (train[:, 4] == train[:, 5]).all(0)
        pools[name] = np.flatnonzero(active).tolist()
        if channels is not None and name in channels:
            pools[name] = [channels[name]]

    def signals(data, ids):
        return [data[:, tick, col] for tick, col in zip(SLOTS.values(), ids)]

    best = None
    for ids in product(*pools.values()):
        values = signals(train, ids)
        if not np.array_equal(values[1], values[2]):
            continue
        model = fit(values, cut)
        if model is None:
            continue
        score, preference = model
        if best is None or score > best[0] + 1e-10:
            best = (score, ids, preference)
            ambiguous = False
        elif abs(score-best[0]) < 1e-10:
            ambiguous = True
    if best is None or ambiguous:
        return dict(status="ambiguous" if best else "unresolved", chain=False)
    _, ids, preference = best
    values = signals(episodes, ids)
    b, selector, q, a, m, c, p, y = (v[cut:] for v in values)
    selected = float(np.mean([preference.get(int(i)) == j for i, j in zip(b, q)]))
    info, retention, reuse = [float(v[cut:].mean()) for v in gains(values, cut)]
    accuracy = float((p == y).mean())
    copied = float((selector == q).mean())
    chance = np.bincount(y).max()/len(y)
    detected = (selected > 1/len(np.unique(values[2][:cut])) + .05 and
                min(info, retention, reuse) > .04 and accuracy > chance+.05 and copied == 1)
    return dict(zip(SLOTS, ids), status="scored", chain=bool(detected),
                selected=selected, gain=info, retention=retention, reuse=reuse,
                accuracy=accuracy, copied=copied, preference=preference)

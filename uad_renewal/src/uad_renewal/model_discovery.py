"""Discover acquired predictive correspondence between anonymous binary streams."""
from itertools import combinations

import numpy as np


def interfaces(x, external=None):
    """Match earlier and later bits by agreement, allowing inverted encoding."""
    d = x.shape[1]
    allowed = ~np.eye(d, dtype=bool)
    if external is not None:
        outside = np.isin(np.arange(d), external)
        allowed &= ~outside[:, None] & outside[None, :]
    z = 2. * x - 1
    synchronous = abs(z.T @ z / len(z))
    choices = []
    for lag in (1, 2, 3):
        corr = z[:-lag].T @ z[lag:] / (len(z)-lag)
        for i, j in np.argwhere(allowed & (abs(corr) - synchronous > .20)).tolist():
            choices.append((abs(corr[i, j]), i, j, lag, int(corr[i, j] < 0)))
    if not choices:
        return []
    used = set()
    pairs = []
    peak = max(choices)[0]
    for strength, i, j, lag, flip in sorted(choices, reverse=True):
        if strength < .8 * peak:
            break
        if i not in used and j not in used and (not pairs or lag == pairs[0][2]):
            pairs.append((i, j, lag, flip))
            used.update((i, j))
    return pairs


def alignment(x, pairs):
    lag = pairs[0][2]
    agreement = np.mean([x[:-lag, i] == (x[lag:, j] ^ flip)
                         for i, j, _, flip in pairs], axis=0)
    candidates = []
    for period in range(5, 19):
        profile = agreement[:len(agreement)//period*period].reshape(-1, period).mean(0)
        drop = np.roll(profile, 1) - profile
        candidates.append((profile.var() - .0001 * period, period, int(drop.argmax())))
    _, period, start = max(candidates)
    profile = agreement[:len(agreement)//period*period].reshape(-1, period).mean(0)
    profile = np.roll(profile, -start)
    split = max(range(1, period), key=lambda k:
                k * (period-k) * (profile[k:].mean()-profile[:k].mean())**2)
    return period, start, split, bool(agreement.mean() == 1)


def contexts(blocks, response, pool):
    """Find a short key making within-block repeated responses consistent."""
    left, right = np.triu_indices(blocks.shape[1], 1)
    def packed(a):
        return int.from_bytes(np.packbits(a).tobytes(), "little")

    different = packed((response[:, left] != response[:, right]).any(2))
    changes = {i: packed(blocks[:, left, i] != blocks[:, right, i]) for i in pool}
    count = len(blocks) * len(left)
    best = (0, ())
    for width in (1, 2, 3):
        for key in combinations(pool, width):
            changed = 0
            for i in key:
                changed |= changes[i]
            if different & ~changed:
                continue
            coverage = count - bin(changed).count("1")
            if coverage > best[0]:
                best = (coverage, key)
        if best[0] > .05 * count:
            return list(best[1])
    return []


def episodes(x, pairs, period, start):
    lag = pairs[0][2]
    n = (len(x)-start-lag)//period
    base = start + np.arange(n*period).reshape(n, period)
    return x[base], x[base+lag][:, :, [j for _, j, _, _ in pairs]]


def query_gain(train, test, inputs):
    """Does the first response improve forecasting the second input?"""
    def words(bits):
        return bits @ (1 << np.arange(bits.shape[-1]))

    def observations(data):
        blocks, response = data
        keys = words(blocks[:, :2, inputs])
        return keys[:, 0], words(response[:, 0]), keys[:, 1]

    a, b, y = observations(train)
    u, v, target = observations(test)
    size = 2 ** len(inputs)
    def accuracy(key, held, classes):
        counts = np.zeros((classes, size), dtype=int)
        np.add.at(counts, (key, y), 1)
        return float((counts.argmax(1)[held] == target).mean())

    finer = accuracy(a + b*size, u + v*size, size * 2**train[1].shape[-1])
    return finer - accuracy(a, u, size)


def discover_model(x, external=None, channels=None):
    """Fit on the first half, then measure transfer on disjoint complete episodes."""
    x = np.asarray(x)
    if x.ndim != 2 or len(x) < 128 or not np.isin(x, [0, 1]).all():
        raise ValueError("Expected at least 128 time steps of binary columns")
    cut = len(x)//2
    train = x[:cut]
    if channels is None:
        pairs = interfaces(train, external)
    else:
        inputs, prediction, response = channels
        pairs = [(i, j, 1, 0) for i, j in zip(prediction, response)]
    if not pairs:
        return dict(pairs=[], inputs=[], status="no correspondence")
    period, start, split, perfect = alignment(train, pairs)
    if perfect:
        return dict(pairs=pairs, inputs=[], status="perfect from start")
    training = episodes(train, pairs, period, start)
    if channels is None:
        pool = range(x.shape[1]) if external is None else external
        occupied = {i for p in pairs for i in p[:2]}
        inputs = contexts(*training,
                          [i for i in pool if i not in occupied])
    result = dict(pairs=pairs, inputs=inputs, period=period, start=start, split=split)
    if not inputs:
        return dict(result, status="unresolved context")
    blocks, actual = episodes(x[cut:], pairs, period, (start-cut) % period)
    result["query_gain"] = query_gain(training, (blocks, actual), inputs)
    predicted = blocks[:, :, [i for i, _, _, _ in pairs]] ^ [f for _, _, _, f in pairs]
    correct = (predicted == actual).all(2)
    keys = blocks[:, :, inputs]
    repeated = np.tril((keys[:, :, None] == keys[:, None]).all(3), -1).any(2)
    novel = ~repeated
    novel[:, :split] = False
    if not novel.any():
        return dict(result, status="no new contexts")
    initial = float(correct[:, :split].mean())
    transfer = float(correct[novel].mean())
    repeated[:, :split] = False
    repeat = float(correct[repeated].mean()) if repeated.any() else None
    if novel.sum() < 24:
        return dict(result, status="too few new contexts")
    status = "transfer" if transfer >= .65 and transfer-initial >= .3 else "no gain"
    return dict(result, status=status, first=initial, novel=transfer, repeat=repeat,
                novel_count=int(novel.sum()))

"""Resettable four-site worlds. The observer sees only instrument readings."""
import numpy as np

CASES = ("delay", "passive", "common", "copies", "autocatalysis", "pando")
N = 4
HORIZONS = (1, 2, 4, 8, 16)
CHANNELS = ("response", "material_added", "mark", "output", "carrier", "replacement")
# A protocol is (damaged site, isolated site, bypass, marked site, muted site).
SHAM = (-1, -1, False, -1, -1)


def protocols():
    yield SHAM
    for i in range(N):
        yield (i, -1, False, -1, -1)
        yield (-1, -1, False, i, -1)
        yield (i, -1, False, -1, i)
        yield (-1, -1, False, -1, i)
        for j in range(N):
            if i != j:
                yield (i, j, False, -1, -1)
                yield (i, j, True, -1, -1)


def record(case, seed, repeats=64, noise=0.025):
    """Return blinded readings [protocol, reset, horizon, site, channel] and truth."""
    if case not in CASES or repeats < 4 or noise < 0:
        raise ValueError("Unknown world, fewer than four resets, or negative noise")
    rng = np.random.default_rng(seed)
    order = rng.permutation(N)
    parent = np.empty(N, int)
    parent[order] = np.roll(order, 1)
    sites = np.arange(N)
    ops = np.array(list(protocols()))
    damaged, isolated, bypass, marked, muted = ops[:, :, None].transpose(1, 0, 2)
    blocked = isolated == sites
    # Resets share exogenous shocks across arms, but instrument errors are fresh.
    capacity = rng.uniform(.95, 1.05, (repeats, N)) * np.where(damaged == sites, .2, 1.)[:, None]
    mark = np.broadcast_to((marked == sites)[:, None], capacity.shape).astype(float)
    added = np.zeros_like(capacity)
    replaced = np.zeros_like(capacity)
    frames = []
    for t in range(1, max(HORIZONS) + 1):
        signal = (1 - capacity).clip(0) * (muted != sites)[:, None]
        available = capacity * (~blocked)[:, None]
        output = available.copy()
        if case == "pando":
            # A downstream shortage recruits spare output from its supplier.
            output *= 1 + .75 * signal[..., np.argsort(parent)]
            supply = available[..., parent] + (blocked[..., parent] & bypass.astype(bool))[:, None]
            built = .18 * (1 - capacity).clip(0) * supply
            if t == 4:
                # A cohort of new shoots inherits a donor's marker.
                mark = mark[..., parent]
                capacity *= .65
                replaced.fill(.35)
        elif case == "copies":
            built = (1 - capacity).clip(0) if t % 4 == 0 else np.zeros_like(capacity)
            if t % 4 == 0:
                mark.fill(0)
                replaced.fill(1.)
        elif case == "autocatalysis":
            built = .04 * available
        else:
            built = np.zeros_like(capacity)
            if case == "passive":
                capacity += .2 * (1 - capacity)
            elif case == "common":
                capacity = np.broadcast_to(rng.uniform(.4, 1.2, (repeats, 1)), capacity.shape).copy()
                mark.fill(0)
            elif case == "delay":
                mark = mark[..., parent]
                capacity = capacity[..., parent]
                mark[..., order[0]] = 0
                capacity[..., order[0]] = 1
        capacity += built
        added += built
        if t in HORIZONS:
            frames.append(np.stack((capacity, added, mark, output, signal, replaced), -1))
    readings = np.stack(frames, axis=2)
    readings += rng.normal(0, noise, readings.shape)
    truth = [(int(parent[i]), int(i)) for i in sites] if case == "pando" else []
    return readings, truth

"""Continuous synthetic dynamics. Only the shuffled matrix goes to inference."""
import numpy as np

CASES = ("delay", "passive", "common", "copies", "autocatalysis", "pando")


def simulate(case, seed=42, steps=4096, noise=.025, hide_activity=False):
    if case not in CASES:
        raise ValueError(case)
    rng = np.random.default_rng(seed)
    n = 4
    order = rng.permutation(n)
    donor = np.empty(n, int)
    donor[order] = np.roll(order, 1)
    recipient = np.argsort(donor)
    # Continuous local deviations around a steady state, plus on/off loads.
    state = np.zeros((steps + 128, 6, n))
    for prev, now in zip(state, state[1:]):
        c, b, s, o, v, a = prev
        active = rng.random(n) < np.where(a, .65, .075)
        now[:] = rng.normal(0, .1, (6, n))
        now[5] = active
        now[0] += .72 * c - .25 * a
        now[4] += .65 * v
        if case == "delay":
            now[0, order[1:]] += .55 * c[order[:-1]]
        elif case == "common":
            now[0] += .4 * (a[0] - .15)
        elif case == "copies":
            now[1] += .55 * v[0] - .45 * c
            now[0] += .5 * b
        elif case == "autocatalysis":
            now[0] += .35 * np.tanh(c) - .1 * c ** 3
        elif case == "pando":
            # Deficit signals recruit a donor whose output supports replacement.
            now[2] -= .7 * c
            now[3] += .65 * s[recipient] + .35 * c
            now[1] += .65 * o[donor] + .4 * c[donor]
            now[0] += .5 * b
            now[4] += .3 * v[donor]

    raw = state[128:].reshape(steps, -1)
    raw[:, :5*n] += rng.normal(0, noise, (steps, 5*n))
    permutation = rng.permutation(raw.shape[1])
    if hide_activity:
        permutation = permutation[permutation < 5*n]
    # Evaluation only. Index map constructed after generating observations.
    idx = {int(k): i for i, k in enumerate(permutation)}
    truth = {key: [] for key in ("support", "signal", "transfer", "restoration")}
    if case == "pando":
        for i, j in enumerate(donor):
            truth["support"].append((idx[j], idx[n+i]))
            truth["signal"].append((idx[2*n+i], idx[3*n+j]))
            truth["transfer"].append((idx[4*n+j], idx[4*n+i]))
            truth["restoration"].append((idx[n+i], idx[i]))
    if case == "copies":
        truth["restoration"] = [(idx[n+i], idx[i]) for i in range(n)]
    # All cross-variable one-step dependencies among observed coordinates.
    links = [(5*n+i, i) for i in range(n)]
    if case == "delay":
        links.extend(zip(order[:-1], order[1:]))
    elif case == "common":
        links.extend((5*n, i) for i in range(1, n))
    elif case == "copies":
        for i in range(n):
            links.extend([(4*n, n+i), (i, n+i)])
    elif case == "pando":
        for i in range(n):
            links.extend([(i, 2*n+i), (i, 3*n+i), (3*n+donor[i], n+i)])
    direct = {(idx[i], idx[j]) for i, j in links if i in idx and j in idx}
    truth["direct"] = sorted(direct.union(*truth.values()))
    return raw[:, permutation], truth

"""One relayed choice per episode, a hidden bit and a delayed XOR task."""
import numpy as np


MODES = ("learner", "uniform", "decoy", "recorder", "bypass", "twin", "partial", "forged", "biased")


def simulate(seed, mode, n=4096, *, frequencies=None):
    if mode not in MODES:
        raise ValueError(mode)
    rng = np.random.default_rng(seed)

    def bit():
        return rng.integers(2, size=n)

    b, hidden, c = bit(), bit(), bit()

    def proposal():
        if frequencies is not None:
            return rng.choice(3, size=n, p=frequencies)
        favorite = {"decoy": 2, "biased": 0}.get(mode, b)
        return np.where(rng.random(n) < (0 if mode == "uniform" else .70),
                        favorite, rng.integers(3, size=n))

    src, other = proposal(), proposal()
    keep = rng.random(n)
    if mode in ("partial", "twin"):
        other = np.where(keep < (.995 if mode == "partial" else 1), src, other)
    q = src.copy()
    useful = q == b
    a = np.where(useful, hidden, bit())
    fallback = bit()
    m = np.where(useful, a, fallback)
    untrained = bit()
    if mode == "bypass":
        p = np.where(useful, hidden, fallback) ^ c
    elif mode == "recorder":
        p = untrained
    else:
        p = m ^ c
    if mode == "forged":
        # Swap only the logged proposals at disagreements after dispatch.
        src, other = other, src
    y = hidden ^ c
    # A query that changes several registers without revealing the hidden bit.
    slots = [(0, b), (1, src), (2, q), (3, a), (4, m), (5, c), (6, p), (7, y),
             (0, bit()), (1, other), (3, q == 2), (3, q == 2), (4, bit()), (6, bit())]
    order = rng.permutation(len(slots))
    x = np.zeros((n, 8, len(order)), dtype=np.int8)
    for col, (tick, value) in zip(order, slots):
        x[:, tick, col] = value.astype(int)+1
        if tick == 4:
            x[:, 5, col] = x[:, 4, col]
    truth = dict(zip(("branch", "selector", "query", "answer", "memory", "context",
                      "prediction", "outcome"), order.tolist()))
    return x.reshape(n*8, -1), truth

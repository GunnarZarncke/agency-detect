"""Re-time and independently recode benchmark signals before observation."""
import numpy as np

from .chain_world import simulate
from .software import transfer_trace, software_trace


def generate(seed, mode, n=4096):
    rng = np.random.default_rng(seed + 50000)
    if mode.startswith("api_"):
        raw, truth, *_ = software_trace(seed, mode[4:], n)
    elif mode.startswith("map_"):
        raw, truth = transfer_trace(seed, mode[4:], n)
    else:
        raw, truth = simulate(seed, mode, n)
    old = raw.reshape(n, 8, -1)
    period = int(rng.integers(11, 21))
    ticks = np.sort(rng.choice(period, 8, replace=False))
    width = old.shape[2]
    extra = int(rng.integers(2, 6))
    order = rng.permutation(width + extra)
    x = np.zeros((n, period, len(order)), dtype=np.int8)

    def put(col, tick, values):
        duration = min(period-tick, int(rng.integers(1, 4)))
        codes = rng.permutation([1, 2, 3])
        x[:, tick:tick+duration, order[col]] = codes[values.astype(int)-1, None]

    for j in range(width):
        t = np.flatnonzero(old[0, :, j])[0]
        put(j, ticks[t], old[:, t, j])
    noise = rng.integers(1, 4, n)
    for j in range(extra):
        put(width+j, rng.integers(period), noise if j < 2 else rng.integers(1, 3, n))
    return x.reshape(-1, len(order)), {k: int(order[v]) for k, v in truth.items()}, period

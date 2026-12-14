"""Blind, conditional one-step prediction on a single time series."""
import numpy as np


def discover(x, threshold=.005):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or len(x) < 12 or not np.isfinite(x).all():
        raise ValueError("Expected a finite time-by-variable matrix")
    cut = len(x) // 2
    z = (x - x[:cut].mean(0)) / np.maximum(x[:cut].std(0), 1e-10)
    train, target = z[:cut-1], z[1:cut]
    valid, future = z[cut:-1], z[cut+1:]
    precision = np.linalg.inv(train.T @ train + np.eye(x.shape[1]))
    weights = precision @ train.T @ target
    error = future - valid @ weights
    # Rank-one ridge deletion gives the exact fit excluding each predictor.
    residual = (valid @ precision) / precision.diagonal()
    gain = (2 * weights * (residual.T @ error) / len(error)
            + weights**2 * (residual**2).mean(0)[:, None])
    adjacency = gain > threshold
    persistent = np.flatnonzero(adjacency.diagonal()).tolist()
    np.fill_diagonal(adjacency, False)
    groups = components(adjacency)
    edges = np.argwhere(adjacency).tolist()
    # Enumerate signed feedback loops up to four edges, modulo cyclic rotation.
    loops = []

    def extend(path, sign):
        for j in np.flatnonzero(adjacency[path[-1]]).tolist():
            polarity = sign * np.sign(weights[path[-1], j])
            if j == path[0] and polarity < 0:
                loops.append(path)
            elif len(path) < 4 and j > path[0] and j not in path:
                extend(path + [j], polarity)

    for i in range(len(adjacency)):
        extend([i], 1)
    # Orient a four-stage feedback candidate at its unique inhibitory edge.
    circuits = []
    for loop in loops:
        if len(loop) == 4:
            negative = [k for k, i in enumerate(loop) if weights[i, loop[(k+1) % 4]] < 0]
            if len(negative) == 1:
                k = negative[0]
                circuits.append(loop[k:] + loop[:k])
    support = np.zeros_like(adjacency)
    renewal = set()
    for source, *_ in circuits:
        for dest, _, _, builder in circuits:
            if source != dest and adjacency[source, builder] and weights[source, builder] > 0:
                support[source, dest] = True
                renewal.add((source, builder))

    retained = set(persistent)
    transfers = [(i, j) for i, j in edges if i in retained and j in retained
                 and weights[i, j] > 0]
    return dict(edges=edges, groups=groups, continuity=persistent,
                integrated_control=loops, renewal=sorted(renewal),
                closure=components(support), transmission=transfers,
                communication=sorted({(s, o) for _, s, o, _ in circuits}),
                gain=gain.tolist(), weights=weights.tolist())


def components(adjacency):
    paths = adjacency.copy()
    for k in range(len(paths)):
        paths |= paths[:, k, None] & paths[k, None, :]
    return sorted({tuple(np.flatnonzero(row).tolist()) for row in paths & paths.T
                     if row.sum() > 1})

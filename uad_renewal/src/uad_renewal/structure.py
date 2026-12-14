"""Blind, conditional one-step prediction on a single time series."""
import numpy as np


def conditional(x, cut=None):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or len(x) < 12 or not np.isfinite(x).all():
        raise ValueError("Expected a finite time-by-variable matrix")
    if cut is None:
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
    return gain, weights


def structure(gain, weights, threshold=.005):
    adjacency = gain > threshold
    persistent = np.flatnonzero(adjacency.diagonal()).tolist()
    np.fill_diagonal(adjacency, False)
    groups = components(adjacency)
    edges = np.argwhere(adjacency).tolist()
    return dict(edges=edges, groups=groups, persistent=persistent,
                gain=gain.tolist(), weights=weights.tolist())


def components(adjacency):
    paths = adjacency.copy()
    for k in range(len(paths)):
        paths |= paths[:, k, None] & paths[k, None, :]
    return sorted({tuple(np.flatnonzero(row).tolist()) for row in paths & paths.T
                     if row.sum() > 1})

"""Structure estimators. No simulator, site identities or evaluation labels."""
from contextlib import redirect_stdout
from io import StringIO

import numpy as np

from .structure import conditional, structure


def discretize(x):
    cuts = np.quantile(x, [.25, .5, .75], axis=0)
    return (x[:, None, :] > cuts).sum(1)


def lagged_mi(bins):
    n = bins.shape[1]
    one_hot = np.eye(4)[bins].reshape(len(bins), -1)
    scores = []
    for lag in (1, 2, 3):
        p = (one_hot[:-lag].T @ one_hot[lag:]).reshape(n, 4, n, 4) / (len(bins)-lag)
        independent = p.sum(1, keepdims=True) * p.sum(3, keepdims=True)
        ratio = np.divide(p, independent, out=np.ones_like(p), where=p > 0)
        scores.append((p * np.log(ratio)).sum((1, 3)))
    return np.max(scores, axis=0)


def blanket(bins):
    from agency_detect import AgentDetector

    records = [dict(enumerate(row)) for row in bins]
    with redirect_stdout(StringIO()):
        clusters = AgentDetector().detect_agents(records)
    scores = np.zeros((bins.shape[1], bins.shape[1]))
    groups = []
    for key, cluster in clusters.items():
        if key != "env":
            ids = cluster["variables"]
            groups.append(ids)
            scores[np.ix_(ids, ids)] = 1
    return scores, groups


def gaussian_cmi(x):
    # Partial correlations of each X_t with each Y_t+1 given all other X_t.
    z = (x - x.mean(0)) / np.maximum(x.std(0), 1e-10)
    train, target = z[:-1], z[1:]
    inverse = np.linalg.inv(train.T @ train + 1e-8 * np.eye(z.shape[1]))
    w = inverse @ train.T @ target
    rss = ((target - train @ w)**2).sum(0)
    return .5 * np.log1p(w**2 / inverse.diagonal()[:, None] / np.maximum(rss, 1e-10))


def predictive_subspace(x):
    """Reduced-rank regression learned from next-step targets on the first half."""
    cut = len(x) // 2
    z = (x - x[:cut].mean(0)) / np.maximum(x[:cut].std(0), 1e-10)
    train, target = z[:cut-1], z[1:cut]
    valid, future = z[cut:-1], z[cut+1:]
    precision = np.linalg.inv(train.T @ train + np.eye(z.shape[1]))
    w = precision @ train.T @ target
    _, _, vt = np.linalg.svd(train @ w, full_matrices=False)
    basis = vt[:max(1, z.shape[1] // 3)]
    decoder = w @ basis.T @ basis
    error = future - valid @ decoder
    # Delete one input at a time with the learned output subspace fixed.
    residual = valid @ precision / precision.diagonal()
    return (2 * decoder * (residual.T @ error) / len(error)
            + decoder**2 * (residual**2).mean(0)[:, None])


def candidates(x):
    bins = discretize(x)
    yield "lagged_mi", lagged_mi(bins), {}
    yield "gaussian_cmi", gaussian_cmi(x), {}
    scores, groups = blanket(bins)
    yield "blanket", scores, {"validated_groups": groups}
    scales = []
    for width in (1, 2, 4):
        blocks = x[:len(x)//width*width].reshape(-1, width, x.shape[1])
        scales.append(conditional(blocks.mean(1))[0])
    yield "ridge", scales[0], {}
    yield "multiscale", np.max(scales, axis=0), {
        "width": (2**np.argmax(scales, axis=0)).tolist()}
    yield "learned", predictive_subspace(x), {}


def readout(x, scores):
    """Shared signed one-step model, with self plus three best inputs and ties."""
    ranks = scores.copy()
    np.fill_diagonal(ranks, 0)
    mask = (ranks > 0) & (ranks >= np.sort(ranks, axis=0)[-3])
    np.fill_diagonal(mask, True)
    cut = 3 * len(x) // 4
    gain = np.zeros_like(scores)
    weights = np.zeros_like(scores)
    for j in range(len(scores)):
        ids = np.flatnonzero(mask[:, j])
        local_gain, local_weights = conditional(x[:, ids], cut)
        k = ids.tolist().index(j)
        gain[ids, j] = local_gain[:, k]
        weights[ids, j] = local_weights[:, k]
    return structure(gain, weights)

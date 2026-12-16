"""Common temporal discovery adapters. Inputs contain observations only."""
from itertools import combinations

import numpy as np
from scipy.stats import rankdata
from sklearn.cluster import AgglomerativeClustering

from agent_spotlight.config import SpotlightConfig
from hierarchical_spotlight.config import HierarchicalConfig
from hierarchical_spotlight.fusion import _component_sets
from learn_agents.learn_agents import discretize_trace_columns
from uad_worm.score import blanket_loss_for_members, _external_pcs, gaussian_cmi


def similarity(x, bins=8, lag=3):
    """Lag-max discrete MI via batched contingency tables."""
    z = np.eye(bins)[discretize_trace_columns(x, bins)].reshape(len(x), -1)
    n = x.shape[1]
    result = np.zeros((n, n))
    for k in range(lag+1):
        a, b = z[:len(x)-k], z[k:]
        p = (a.T @ b).reshape(n, bins, n, bins)/len(a)
        independent = p.sum(1, keepdims=True)*p.sum(3, keepdims=True)
        mi = (p*np.log(np.maximum(p, 1e-30)/np.maximum(independent, 1e-30))).sum((1, 3))
        result = np.maximum(result, np.maximum(mi, mi.T))
    np.fill_diagonal(result, 0)
    return result


def directional(x):
    """Gaussian I(source_t; target_next | target_t), strongest direction."""
    r = np.corrcoef(x[:-1].T, x[1:].T)
    n = x.shape[1]
    now, cross = r[:n, :n], r[:n, n:]
    memory = cross.diagonal()
    partial = (cross-now*memory)/np.sqrt(np.maximum(1e-12, (1-now**2)*(1-memory**2)))
    np.fill_diagonal(partial, 0)
    return np.maximum(abs(partial), abs(partial.T))


def cut(sim, k):
    labels = AgglomerativeClustering(n_clusters=k, metric="precomputed",
                                     linkage="complete").fit_predict(sim.max()-sim)
    return [tuple(np.flatnonzero(labels == i)) for i in range(k)]


def cohesion(sim, g):
    return sim[np.ix_(g, g)].sum()/(len(g)*(len(g)-1))


def spotlight(x, sim):
    """Serial MI-cluster mode with cached MI and residual-size K."""
    cfg = SpotlightConfig()
    left = np.arange(len(sim))
    chunks = []
    while len(left) >= 3:
        groups = [tuple(left[list(g)]) for g in cut(sim[np.ix_(left, left)], max(1, len(left)//3))
                  if len(g) >= 3]
        if not groups:
            break
        def score(g):
            signal = x[:, g].mean(1)
            persistence = np.corrcoef(signal[1:], signal[:-1])[0, 1]
            rest = np.setdiff1d(left, g)
            contingency = similarity(np.column_stack((signal, x[:, rest].mean(1))))[0, 1] if len(rest) else 0
            value = max(0, persistence)+contingency+cfg.within_mi_weight*cohesion(sim, g)
            return value*np.sqrt(len(g)) if cfg.cluster_score == "precursor_x_size" else value
        chosen = max(groups, key=score)
        chunks.append(chosen)
        left = np.setdiff1d(left, chosen)
    return chunks


def fuse(chunks, sim):
    threshold = HierarchicalConfig().min_cross_mi
    edges = [(i, j) for i, j in combinations(range(len(chunks)), 2)
             if sim[np.ix_(chunks[i], chunks[j])].mean() >= threshold]
    return [tuple(sorted(v for i in component for v in chunks[i]))
            for component in _component_sets(len(chunks), edges)]


def validate(x, g):
    size = len(g)//3
    loss, roles = blanket_loss_for_members(x, g, n_sensors=size, n_actions=size)
    ext = _external_pcs(x, np.setdiff1d(np.arange(x.shape[1]), g), 6)
    autonomy = gaussian_cmi(x[1:, g], x[:-1, g], ext[:-1])/len(g)
    return loss/len(roles.internal), autonomy, roles


def discover(trace):
    x, valid = np.split(trace, 2)
    sim = similarity(x)
    k = max(2, len(sim)//7)
    mi = [g for g in cut(sim, k) if len(g) >= 3]
    direction = directional(x)
    directed = [g for g in cut(direction, k) if len(g) >= 3]
    spot = spotlight(x, sim)
    fused = fuse(spot, sim)
    groups = {"MI": mi, "direction": directed, "spot": spot, "fusion": fused}
    for label, matrix in (("MI", sim), ("direction", direction)):
        for divisor in (5, 3):
            groups[label+str(divisor)] = [g for g in cut(matrix, len(sim)//divisor) if len(g) >= 3]
    groups["fine_fused"] = fuse(groups["MI3"], sim)
    pool = list(dict.fromkeys(mi+spot))
    checks = {g: validate(valid, g) for g in set().union(*groups.values())}
    loss, autonomy = np.array([checks[g][:2] for g in pool]).T
    for name, scores in (("cohesion", [-cohesion(sim, g) for g in pool]),
                         ("blanket", loss), ("autonomy", -autonomy),
                         ("both", rankdata(loss)+rankdata(-autonomy))):
        groups[name] = [pool[i] for i in np.argsort(scores, kind="stable")[:k]]
    return groups, checks

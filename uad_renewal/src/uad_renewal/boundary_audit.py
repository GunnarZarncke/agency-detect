"""One program versus its environment. Evaluate boundary clustering only."""
from collections import defaultdict
from itertools import combinations

import numpy as np
from sklearn.cluster import AgglomerativeClustering

from agency_detect.detection import build_similarity_matrix, filter_weak_connections
from .audit import GRAPHS
from .probes import observe
from .simulations.transfer import SHIFTS, transfer

METHODS = ("plain", "operands", "shift", "model", "both", "shuffled", "links_model")


def partitions(trace, seed, k):
    v, edges = trace
    sim, _ = build_similarity_matrix(v.T, max_lag=0)
    result = observe(trace)
    shift = [result.path] if result.path else []
    models = result.models
    links = [(i, j) for i in edges for j in edges[i]]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(v))
    shuffled = [perm[list(path)] for path in shift + list(models)]
    for paths in ([], links, shift, models, shift + list(models), shuffled, links + list(models)):
        weights = sim.copy()
        for path in paths:
            for i, j in combinations(path, 2):
                weights[i, j] = weights[j, i] = sim.max()
        distance = 1 - weights/(weights.max()+1e-12)
        labels = AgglomerativeClustering(n_clusters=k, metric="precomputed",
                                         linkage="complete").fit_predict(distance)
        groups = defaultdict(list)
        for i, label in enumerate(labels):
            groups[label].append(i)
        groups, _ = filter_weak_connections(groups, list(range(len(v))), weights)
        yield [set(g) for g in groups.values()]


def score(groups, target):
    # All other registers are unassigned, so merging them also costs precision.
    pairs = lambda n: n*(n-1)//2
    overlap = sum(pairs(len(g & target)) for g in groups)
    f1 = 2*overlap/(pairs(len(target))+sum(pairs(len(g)) for g in groups))
    best = max((len(g & target)/len(g | target) for g in groups), default=0.)
    return f1, best


def main():
    print("shift k include_reply", *METHODS, "links_model-minus-operands_SE")
    for shift in SHIFTS:
        for k in ((2, 3, 4) if shift == "reference" else (2,)):
            scores = []
            for seed in range(300, 320):
                for graph in GRAPHS:
                    side = seed % 2
                    t = transfer(seed, graph, side, shift)
                    groups = list(partitions(t.views["control"], seed, k))
                    b, q, a, c, p, _ = t.reuse
                    scores.append([[score(g, target) for g in groups]
                                   for target in ({b, q, c, p}, {b, q, c, p, a})])
            for include, row in enumerate(np.mean(scores, axis=0)):
                f1 = np.array(scores)[:, include, :, 0]
                delta = (f1[:, -1]-f1[:, 1]).reshape(-1, len(GRAPHS)).mean(1)
                print(shift, k, include, *(f"{f:.3f}/{j:.3f}" for f, j in row),
                      f"{delta.mean():+.3f}/{delta.std(ddof=1)/np.sqrt(len(delta)):.3f}", flush=True)


if __name__ == "__main__":
    main()

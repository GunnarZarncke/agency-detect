"""Baselines and transfer tests. Only endpoint diagnostics receive target IDs."""
import numpy as np

from .probes import classify, observe, strength
from .simulations.probes import FORMS, POLICIES, simulate
from .simulations.transfer import SHIFTS, transfer

GRAPHS = ("forward", "reverse", "common")


def features(values):
    z = 2.*values-1
    matrix = abs(z @ z.T / z.shape[1])
    return np.sort(matrix[np.triu_indices(len(z), 1)])


def vote(flags):
    return {(True, False): "forward", (False, True): "reverse",
            (False, False): "common"}.get(tuple(flags), "?")


def prototype():
    groups = [[], []]
    for seed in range(100, 110):
        for graph in GRAPHS:
            for side in range(2):
                v = simulate(seed, 4096, graph, side).views["values"].values
                groups[int(graph == GRAPHS[side])].append(features(v)[-20:])
    return np.array([np.mean(group, axis=0) for group in groups])


def evaluate(ports, centers):
    traces = [t.views["control"] for t in ports]
    signatures = [features(t.values) for t in traces]
    blind = [observe(t) for t in traces]
    raw = [observe(t._replace(edges=None)) for t in traces]
    return [
        vote(strength(t.views["control"].values[t.path[3]],
                      t.views["control"].values[t.path[4]]) > .48 for t in ports),
        vote(f[-1] < 1 for f in signatures),
        vote(np.argmin(np.linalg.norm(centers-f[-20:], axis=1)) == 1 for f in signatures),
        classify(raw, "switch"), classify(blind, "switch"), classify(blind, "joint")
    ], [np.mean([e.path == t.path and t.active.any() for t, e in zip(ports, pair)])
        for pair in (raw, blind)]


def main():
    centers = prototype()
    print("case endpoints duplicate centroid raw control joint raw_ID control_ID")
    cases = [(f, "selective") for f in FORMS]+[("hard", p) for p in POLICIES[1:]]
    for form, policy in cases + [(None, s) for s in SHIFTS]:
        results, ids = [], []
        for seed in range(200, 230):
            for graph in GRAPHS:
                ports = [simulate(seed, 4096, graph, side, form, policy) if form
                         else transfer(seed, graph, side, policy) for side in (0, 1)]
                decisions, hits = evaluate(ports, centers)
                results.append([1 if d == graph else 0 if d == "?" else -1 for d in decisions])
                ids.append(hits)
        print((form or "new")+"-"+policy,
              *(f"{sum(r == 1)}/{sum(r == -1)}" for r in np.array(results).T),
              *np.round(np.mean(ids, axis=0), 3), flush=True)


if __name__ == "__main__":
    main()

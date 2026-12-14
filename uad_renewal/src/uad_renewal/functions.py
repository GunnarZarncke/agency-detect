"""Interpret a predictive graph without simulator annotations."""
import numpy as np

from .structure import components


def interpret(graph):
    weights = np.asarray(graph["weights"])
    adjacency = np.zeros_like(weights, dtype=bool)
    edges = graph["edges"]
    persistent = graph["persistent"]
    for i, j in edges:
        adjacency[i, j] = True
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
    return dict(continuity=persistent, integrated_control=loops,
                renewal=sorted(renewal), closure=components(support),
                transmission=transfers,
                communication=sorted({(s, o) for _, s, o, _ in circuits}))

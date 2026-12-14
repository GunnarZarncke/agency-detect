"""Only this scoring step sees the simulator's reference links."""


def score(result, truth):
    scores = {}
    for key, reference in (("renewal", "support"), ("communication", "signal"),
                           ("transmission", "transfer")):
        found = set(map(tuple, result[key]))
        expected = set(truth[reference])
        scores[key] = [len(found & expected), len(found - expected), len(expected - found)]
    return scores


def compare(scores, graph, functions, truth):
    import numpy as np
    from sklearn.metrics import average_precision_score

    expected = set(truth["direct"])
    found = set(map(tuple, graph["edges"]))
    upper = np.triu_indices(len(scores), 1)
    labels = [(i, j) in expected or (j, i) in expected for i, j in zip(*upper)]
    strength = np.maximum(scores, scores.T)[upper]
    ap = float(average_precision_score(labels, strength)) if any(labels) else None
    return dict(ap=ap, direct=[len(expected & found), len(found - expected),
                               len(expected - found)], **score(functions, truth))


def score_recovery(result, truth):
    found = set(map(tuple, result["selected"]))
    scores = {}
    for key in ("predictive", "causal"):
        expected = set(map(tuple, truth[key]))
        scores[key] = [len(found & expected), len(found - expected), len(expected - found)]
    return scores

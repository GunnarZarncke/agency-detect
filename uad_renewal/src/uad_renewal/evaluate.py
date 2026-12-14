"""Only this scoring step sees the simulator's reference links."""


def score(result, truth):
    scores = {}
    for key, reference in (("renewal", "support"), ("communication", "signal"),
                           ("transmission", "transfer")):
        found = set(map(tuple, result[key]))
        expected = set(truth[reference])
        scores[key] = [len(found & expected), len(found - expected), len(expected - found)]
    return scores

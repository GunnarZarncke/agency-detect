"""Diagnostic ranking of already accepted outcome links."""
from collections import defaultdict


def strongest(values, hits):
    """Keep the uniquely highest absolute binary agreement for each prefix."""
    groups = defaultdict(list)
    for ids, _ in hits:
        p, y = ids[-2:]
        matches = (values[p] == values[y]).sum()
        groups[ids[:-1]].append((abs(2*matches-values.shape[1]), ids))
    winners = set()
    for scores in groups.values():
        best = max(score for score, _ in scores)
        top = [ids for score, ids in scores if score == best]
        if len(top) == 1:
            winners.add(top[0])
    return winners

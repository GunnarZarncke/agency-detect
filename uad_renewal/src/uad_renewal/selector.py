"""Fixed-clock relay with erasures or substitutions and anonymous channels."""
from math import comb

import numpy as np


def bayes_error(n, disagreement, budget, strategy, substitution=False):
    """Equal-prior selector error for the specified channel."""
    d = disagreement
    def mass(m, k):
        return comb(m, k) * d**k * (1-d)**(m-k)

    if strategy == "targeted":
        cutoff = min(n, 2*budget) if substitution else budget
        return .5 * sum(mass(n, k) for k in range(cutoff+1))
    if substitution:
        # The alternative proposal also differs by exactly budget flips
        # iff the edited and unedited sets have equal disagreement counts.
        return .5 * sum(mass(budget, k) * mass(n-budget, k)
                        for k in range(min(budget, n-budget)+1))
    return .5 * (1-d)**(n-budget)


def relay_batch(seed, n, d, budget, strategy, trials=256, substitution=False):
    """Paired selector worlds share proposals, distractors and masks."""
    rng = np.random.default_rng(seed)
    shape = (trials, n)
    branch, hidden, guess = rng.integers(2, size=(3, trials, n))
    disagree = rng.random(shape) < d
    common = branch ^ (rng.random(shape) < .1)
    first = np.where(disagree, rng.integers(2, size=shape), common)
    second = first ^ disagree
    proposals = np.stack([first, second], axis=-1)
    priority = rng.random(shape)
    if strategy == "targeted":
        priority -= disagree
    erased = np.zeros(shape, bool)
    np.put_along_axis(erased, priority.argsort(axis=1)[:, :budget], True, axis=1)

    # Each row has an earlier proposal tick and a later send tick. Roles
    # occupy stable columns with a common permutation over both ticks.
    raw = rng.integers(2, size=(trials, n, 2, 10), dtype=np.int8)
    raw[:, :, 0, :2] = proposals
    raw[:, :, 0, 3] = branch
    order = rng.random((trials, 10)).argsort(axis=1)
    ids = order.argsort(axis=1)
    for selected in (0, 1):
        chosen = proposals[:, :, selected]
        if substitution:
            edited = erased
            if strategy == "targeted":
                alternate = disagree & (disagree.cumsum(axis=1) % 2 != selected)
                edited = alternate & (alternate.cumsum(axis=1) <= budget)
            sent = chosen ^ edited
        else:
            sent = np.where(erased, 2, chosen)
        useful = sent == branch
        forecast = np.where(useful, hidden, guess)
        raw[:, :, 1, 2] = sent
        trace = np.take_along_axis(raw, order[:, None, None, :], axis=3)
        # A message logger sees the emitting port. Value provenance also
        # records the source port consumed before the relay may edit.
        yield trace, ids[:, 2], ids[:, selected], dict(
            useful=useful, accuracy=forecast == hidden, proposals=ids[:, :2],
            disagree=disagree, erasures=sent == 2, selected=selected,
            altered=sent != chosen
        )


def infer(trace, send_port=None, source_port=None, threshold=0, exact=False, candidates=None):
    """Search for unique cross-column copies at the next tick, allowing edits."""
    if source_port is not None:
        return source_port
    before, after = trace[:, :, 0, :], trace[:, :, 1, :]
    valid = after != 2
    # Count disagreements for every earlier/later pair by matrix multiplication.
    a = before.astype(float)
    mismatches = a.transpose(0, 2, 1) @ np.where(valid, 1-2*after, 0)
    mismatches += (after == 1).sum(axis=1)[:, None, :]
    matches = mismatches == threshold if exact else mismatches <= threshold
    matches &= valid.any(axis=1)[:, None, :]
    matches &= ~np.eye(before.shape[2], dtype=bool)
    if send_port is not None:
        matches &= (np.arange(after.shape[2]) == send_port[:, None])[:, None, :]
    possible = matches.any(axis=2)
    if candidates is not None:
        possible &= (np.arange(possible.shape[1]) == candidates[:, :, None]).any(axis=1)
    return np.where(possible.sum(axis=1) == 1, possible.argmax(axis=1), -1)

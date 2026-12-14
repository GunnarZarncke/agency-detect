"""Binary rules with two probes whose usefulness depends on an earlier answer."""
import numpy as np

from .model_world import bits

POLICIES = ("informative", "independent", "uninformative")


def query_trace(policy, seed, count=4096):
    if policy not in POLICIES:
        raise ValueError(policy)
    rng = np.random.default_rng(seed)
    branch, hidden, random_query = rng.integers(2, size=(3, count))
    override = rng.random(count) < .2
    guesses = rng.integers(2, size=(count, 8))
    noise = rng.integers(2, size=(count * 8, 3))
    if policy == "independent":
        choice = random_query
    else:
        choice = np.where(override, random_query, branch ^ (policy == "uninformative"))
    useful = choice == branch
    query = np.full((count, 8), 3)
    query[:, 0] = 0
    query[:, 1] = 1 + choice
    answer = np.broadcast_to(hidden[:, None], query.shape).copy()
    answer[:, 0] = branch
    answer[:, 1] = np.where(useful, hidden, 0)
    # Store only the information from the first two answers. Later outcomes
    # are public evaluation signals and the process cannot update from them.
    guesses[:, 2:] = np.where(useful[:, None], answer[:, 1:2], guesses[:, 2:3])
    mask = rng.integers(2, size=query.shape)
    mask[:, :2] = 0
    answer ^= mask
    guesses ^= mask
    delayed = np.roll(answer.ravel(), 1)
    delayed[0] = 0
    trace = np.column_stack((bits(query.ravel(), 2), mask.ravel(), guesses.ravel(), delayed, noise))
    order = rng.permutation(trace.shape[1])
    ids = np.argsort(order)
    offset = int(rng.integers(8))
    metadata = dict(inputs=ids[:3].tolist(), prediction=[int(ids[3])],
                    response=[int(ids[4])], period=8, start=(-offset) % 8)
    return trace[offset:, order].astype(np.int8), metadata

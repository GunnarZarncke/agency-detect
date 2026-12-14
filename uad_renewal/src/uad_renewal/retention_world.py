"""Variable delays between the last probe answer and its first use."""
import numpy as np

from .model_world import bits

PROCESSES = ("learner", "recorder", "informed_twin")


def retention_trace(process, seed, count=4096):
    if process not in PROCESSES:
        raise ValueError(process)
    rng = np.random.default_rng(seed)
    n = 16
    tick = np.arange(n)
    branch, hidden, prior, fallback = rng.integers(2, size=(4, count))
    choice = branch ^ (rng.random(count) < .2)
    useful = choice == branch
    observed = np.where(useful, hidden, 0)
    onset = rng.integers(5, 11, size=count)
    audit = tick >= onset[:, None]
    query = np.full((count, n), 3)
    query[:, 0] = 0
    query[:, 1] = 1 + choice
    mask = rng.integers(2, size=(count, n)) * audit
    mask[np.arange(count), onset] = 1
    memory = np.where(tick >= 2, np.where(useful, observed, prior)[:, None], prior[:, None])
    if process == "learner":
        forecast = memory[:, -1]
    elif process == "informed_twin":
        forecast = np.where(useful, hidden, prior)
    else:
        forecast = fallback
    prediction = np.where(audit, forecast[:, None] ^ mask,
                          rng.integers(2, size=(count, n)))
    answer = np.where(audit, hidden[:, None] ^ mask, 0)
    answer[:, 0] = branch
    answer[:, 1] = observed
    delayed = np.roll(answer.ravel(), 1)
    delayed[0] = 0
    noise = rng.integers(2, size=(count*n, 3))
    raw = np.column_stack((bits(query.ravel(), 2), mask.ravel(), prediction.ravel(),
                           delayed, memory.ravel(), noise))
    order = rng.permutation(raw.shape[1])
    ids = np.argsort(order)
    offset = int(rng.integers(n))
    label = dict(inputs=ids[:3].tolist(), prediction=int(ids[3]), response=int(ids[4]),
                 memory=int(ids[5]), period=n, start=(-offset) % n)
    return raw[offset:, order].astype(np.int8), label

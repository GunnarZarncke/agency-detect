"""Find binary input switches, then separately test reuse and response stability."""
from itertools import permutations
from typing import NamedTuple

import numpy as np

from . import discover


class Switch(NamedTuple):
    path: tuple
    episodes: np.ndarray
    modeled: bool
    shift: float
    contrast: float


def switches(values, edges=None):
    """Yield (gate, ordinary, override, target) with a minority-branch mask."""
    values = np.asarray(values, dtype=np.int8)
    cut = values.shape[1] // 2
    ids = set(range(len(values)))
    for g in ids:
        freq = values[g, :cut].mean()
        if freq == .5:
            continue
        active = values[g] == int(freq < .5)
        # Signed agreement for every signal pair in each branch and split.
        groups = []
        for mask in (~active, active):
            parts = []
            for split in (np.arange(len(mask)) < cut, np.arange(len(mask)) >= cut):
                v = 2*values[:, mask & split].astype(float)-1
                if v.shape[1] < 32:
                    break
                parts.append(v @ v.T / v.shape[1])
            if len(parts) != 2:
                break
            groups.append((abs(parts[0]) >= .9) & (np.sign(parts[0])*parts[1] >= .9))
        if len(groups) != 2:
            continue
        for x in ids - {g}:
            parents = ids if edges is None else set(edges.get(x, ()))
            if g not in parents:
                continue
            pool = parents - {g, x}
            for d, q in permutations(pool, 2):
                if not (groups[0][x, d] and groups[1][x, q]):
                    continue
                code = 4*active + 2*values[d] + values[q]
                if all(np.bincount(v, minlength=8).min() >= 8
                       for v in (code[:cut], code[cut:])):
                    yield (g, d, q, x), active


def search(values, edges, *, orient_by_model=False):
    """Contrast is descriptive, in observed coding. No causal direction is certified."""
    links = {(h.path.dispatch, h.path.reply) for h in discover(values, edges).hits}
    cut = values.shape[1] // 2
    test = values[:, cut:]
    hits = []
    for path, active in switches(values, edges):
        g, d, q, x = path
        mask = active[cut:]
        for a, operands in edges.items():
            if x not in operands:
                continue
            cells = [[test[a, (test[x] == i) & (mask == j)] for i in (0, 1)]
                     for j in (0, 1)]
            if min(len(cell) for row in cells for cell in row) < 8:
                continue
            if orient_by_model and ((q, a) in links) == ((d, a) in links):
                continue
            rates = np.array([[cell.mean() for cell in row] for row in cells])
            reverse = orient_by_model and (d, a) in links
            oriented = (g, q, d, x) if reverse else path
            if reverse:
                rates = rates[::-1]
            hits.append(Switch(oriented + (a,), ~active if reverse else active,
                               (oriented[2], a) in links,
                               abs(rates[1]-rates[0]).max(), rates[1, 1]-rates[1, 0]))
    return hits

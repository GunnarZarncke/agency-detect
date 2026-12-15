"""Vector register machine. Each lane is an independent execution."""
from typing import Dict, NamedTuple, Tuple

import numpy as np

from ..info_search import Path


class Trace(NamedTuple):
    values: np.ndarray
    edges: Dict[int, Tuple[int, ...]]


class Example(NamedTuple):
    """Only trace is passed to the observer."""
    trace: Trace
    targets: Tuple[Path, ...]


class Machine:
    def __init__(self):
        self.values = []
        self.operands = []

    def step(self, op, *regs):
        value = op(*(self.values[i] for i in regs))
        self.operands.append(regs)
        self.values.append(value)
        return len(self.values)-1

    def trace(self, rng):
        order = rng.permutation(len(self.values)).tolist()
        values = np.empty((len(order), len(self.values[0])), dtype=np.int8)
        edges = {}
        for j, i in enumerate(order):
            values[i] = self.values[j] ^ rng.integers(2)
            edges[i] = tuple(order[k] for k in self.operands[j])
        return Trace(values, edges), order

    def example(self, rng, targets):
        trace, order = self.trace(rng)
        return Example(trace, tuple(Path(*(order[j] for j in path)) for path in targets))


MODES = ("compact", "cached", "layered", "random", "biased", "prior", "replay", "recorder")


def mixture(seed=0, n=1024, modes=MODES, *, shared=False):
    """Opaque service exposes one of two bits. Later task masks the requested bit."""
    if not modes or n < 2:
        raise ValueError("need at least one program and two executions")
    rng = np.random.default_rng(seed)
    vm = Machine()
    def bit():
        return rng.integers(2, size=n, dtype=np.int8)
    def copy(x):
        return x.copy()
    jobs = []
    for mode in modes:
        if mode not in MODES:
            raise ValueError(mode)
        table = np.stack([bit(), bit()])
        noise = bit()
        explore = rng.random(n) < .3
        def choose(x):
            if mode == "random":
                return noise
            return np.where(explore, noise, 0 if mode == "biased" else x)
        b = vm.step(bit)
        q = vm.step(choose, b)
        a = vm.step(lambda x: table[x, np.arange(n)], q)
        m = a
        for _ in range({"compact": 0, "layered": 4}.get(mode, 2)):
            m = vm.step(copy, m)
        jobs.append((mode, b, q, a, m, table))
    common = vm.step(bit) if shared else None
    outputs = []
    for mode, b, q, a, m, table in jobs:
        c = common if shared else vm.step(bit)
        if mode == "prior":
            p = vm.step(lambda x, z: table[x, np.arange(n)] ^ z, q, c)
        elif mode in ("replay", "recorder"):
            archive = bit()
            p = vm.step(lambda z: archive ^ z, c) if mode == "replay" else vm.step(bit)
        else:
            p = vm.step(np.bitwise_xor, m, c)
        outputs.append((mode, b, q, a, c, p, table))
    truth = []
    for mode, b, q, a, c, p, table in outputs:
        y = vm.step(lambda x, z: table[x, np.arange(n)] ^ z, b, c)
        if mode in {"compact", "cached", "layered"}:
            truth.append((b, q, a, c, p, y))
    return vm.example(rng, truth)

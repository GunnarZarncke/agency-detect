"""One opaque service with an ordinary input and a possible override."""
from typing import NamedTuple

import numpy as np

from .machine import Machine, Trace


CASES = ("live", "read", "disturbance", "drift", "endogenous", "shadow", "alias", "frequent")


class Trial(NamedTuple):
    trace: Trace
    switches: tuple
    episodes: np.ndarray
    polarity: int
    effect: float


def simulate(seed, n=4096, case="live"):
    if case not in CASES or n < 2:
        raise ValueError((case, n))
    rng = np.random.default_rng(seed)
    vm = Machine()

    def bit():
        return rng.integers(2, size=n, dtype=np.int8)

    def source(v):
        return vm.step(lambda: v)

    state, ordinary, gate, latent, context = bit(), bit(), rng.random(n) < (.65 if case == "frequent" else .35), bit(), bit()
    explore = rng.random(n) < .30
    query = np.where(explore, latent if case == "endogenous" else bit(), state)
    if case == "disturbance":
        query = bit()
    # Potential replies share their noise across evaluations of the same input.
    slope = .30 if case == "endogenous" else .60
    base = .10 + .50*latent if case == "endogenous" else .20
    table = np.stack([rng.random(n) < base + slope*i for i in (0, 1)]).astype(np.int8)
    lanes = np.arange(n)
    b, d, g = source(state), source(ordinary), source(gate)
    q = vm.step(lambda _: query, b)
    gates = [g]
    if case == "alias":
        gates.append(source(gate.copy()))
    source(bit())
    x = vm.step(lambda u, v, f, *copies: v if case == "read" else np.where(f, u, v), q, d, *gates)
    shadow = np.where(gate, query, ordinary)

    def respond(value):
        index = shadow if case == "shadow" else value
        return table[index, lanes] ^ (gate if case == "drift" else 0)

    if case == "read":
        a = vm.step(respond, q)
    else:
        a = vm.step(respond, x)
    c = source(context)
    vm.step(np.bitwise_xor, a, c)
    vm.step(lambda i, j: table[i, lanes] ^ j, b, c)
    trace, ids = vm.trace(rng)
    polarity = 1 if trace.values[ids[x], 0] == vm.values[x][0] else -1
    if trace.values[ids[a], 0] != vm.values[a][0]:
        polarity *= -1
    targets = () if case == "read" else (tuple(ids[i] for i in (g, d, q, x, a)),)
    effect = 0. if case in ("shadow", "read") else (-slope if case == "drift" else slope)
    return Trial(trace, targets, gate if targets else np.zeros(n, bool), polarity, effect)

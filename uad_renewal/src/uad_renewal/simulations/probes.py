"""One anonymous port of a paired binary causal benchmark."""
from typing import NamedTuple

import numpy as np

from .machine import Machine, Trace


FORMS = ("hard", "partial", "clamp", "distributed", "branch", "passive")
POLICIES = ("selective", "random", "fixed", "replay", "endogenous", "hidden")
LEVELS = ("values", "operands", "reads", "control")


class Port(NamedTuple):
    views: dict
    path: tuple
    active: np.ndarray
    reuse: tuple


def simulate(seed, n, graph, side, form="hard", policy="selective"):
    if (form not in FORMS or policy not in POLICIES or side not in (0, 1)
            or graph not in ("forward", "reverse", "common") or n < 128):
        raise ValueError((form, policy, graph, side, n))
    rng = np.random.default_rng([seed, side])
    vm = Machine()

    def bit():
        return rng.integers(2, size=n, dtype=np.int8)

    def root(value):
        return vm.step(lambda: value)

    # Natural pair has uniform margins and P(equal)=.8 in every graph.
    cause = bit()
    effect = cause ^ (rng.random(n) < .2)
    if graph == "common":
        error = (1 - np.sqrt(.6)) / 2
        pair = (cause ^ (rng.random(n) < error), cause ^ (rng.random(n) < error))
    else:
        rng.random((2, n))  # pair random streams across graph families
        pair = (cause, effect) if graph == "forward" else (effect, cause)
    driver = graph == ("forward", "reverse")[side]
    natural, other = pair[side], pair[1-side]
    # Resample the unobserved potential reply once per lane.
    alternative = (1-natural) ^ (rng.random(n) < .2)
    state, fresh, context = bit(), bit(), bit()
    query = np.where(rng.random(n) < .30, fresh, state)
    if policy == "random":
        query = fresh
    if policy == "endogenous":
        query = np.where(rng.random(n) < .65, cause, query)
    gate = rng.random(n) < .4
    if policy == "hidden" and side == 0:
        query = np.where(gate & (rng.random(n) < .65), cause, query)
    second = rng.random(n) < .7
    enabled = gate & second if form == "distributed" else gate
    comply = rng.random(n) < .60 if form == "partial" else np.ones(n, bool)
    b, d, g, h = map(root, (state, natural, gate, second))
    q = vm.step(lambda _: query, b)

    def assign(old, request, flag, *extra):
        if form == "passive":
            return old
        if extra:
            flag = flag & extra[0]
        new = old | request if form == "clamp" else request
        return np.where(flag & comply, new, old)

    x = vm.step(assign, d, q, g, *((h,) if form == "distributed" else ()))

    def environment(value):
        return np.where(value == natural, other, alternative) if driver else other

    # A call argument is visible even if the opaque environment ignores it.
    a = vm.step(environment, x)
    c = root(context)
    cached = environment(assign(natural, query, gate, *((second,) if form == "distributed" else ()))).copy()

    def predict(reply, mask, source):
        if policy == "fixed":
            return source ^ mask
        if policy == "replay":
            return cached ^ mask
        return reply ^ mask

    p = vm.step(predict, a, c, b)
    y = vm.step(lambda target, mask: environment(target) ^ mask, b, c)
    root(bit())
    trace, ids = vm.trace(rng)
    operands = dict(trace.edges)
    if form == "branch":
        operands[ids[x]] = (ids[d], ids[q])
    reads = dict(operands)
    reads[ids[p]] = (ids[a], ids[c])
    if policy == "fixed":
        reads[ids[p]] = (ids[b], ids[c])
    if policy == "replay":
        reads[ids[p]] = (ids[c],)
    control = dict(reads)
    control[ids[x]] = trace.edges[ids[x]]
    views = {level: Trace(trace.values, edges) for level, edges in
             zip(LEVELS, (None, operands, reads, control))}
    path = tuple(ids[i] for i in (g, d, q, x, a))
    reuse = tuple(ids[i] for i in (b, q, a, c, p, y))
    return Port(views, path, enabled if form != "passive" else np.zeros(n, bool), reuse)

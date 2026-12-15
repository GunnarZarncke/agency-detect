"""Fresh paired data generator for the frozen f4b9c77 observer."""
import numpy as np

from .machine import Machine
from .probes import Port


SHIFTS = ("reference", "small", "rare", "majority", "noisy", "weak", "xor",
          "fresh", "duplicate", "joint")


def transfer(seed, graph, side, shift):
    if shift not in SHIFTS:
        raise ValueError(shift)
    rng = np.random.default_rng([side, seed, 917])
    n = 512 if shift in ("small", "joint") else 4096
    error = .38 if shift in ("weak", "joint") else .2

    def draw(p=.5):
        return (rng.random(n) < p).astype(np.int8)

    # Symmetric fair binary channels can be sampled conditional on either end.
    driver = graph == ("forward", "reverse")[side]
    if graph == "common":
        u = draw()
        flip = (1-np.sqrt(1-2*error))/2
        old, other = u ^ draw(flip), u ^ draw(flip)
    else:
        old = draw()
        other = old ^ draw(error)
    counter = 1-old ^ draw(error)
    vm = Machine()

    def root(v):
        return vm.step(lambda: v)

    b, d = root(draw()), root(old)
    rate = .08 if shift in ("rare", "joint") else .7 if shift == "majority" else .4
    gate = draw(rate)
    g = root(gate)
    extra = root(draw())
    q = vm.step(lambda v: v ^ draw(.15), b)
    enabled = gate ^ vm.values[extra] if shift == "xor" else gate
    noise = draw(.05 if shift in ("noisy", "joint") else 0)
    parents = (g, extra) if shift == "xor" else (g,)
    x = vm.step(lambda v, w, *flags: np.where(np.bitwise_xor.reduce(flags), w, v) ^ noise,
                d, q, *parents)

    def reply(v):
        return np.where(v == old, other, counter) if driver else other

    a = vm.step(reply, x)
    c = root(draw())
    p = vm.step(np.bitwise_xor, a, c)

    def evaluate(v, mask):
        if shift == "fresh":
            return (v ^ draw(error) if driver else draw()) ^ mask
        return reply(v) ^ mask

    y = vm.step(evaluate, b, c)
    nuisance = root(draw())
    if shift == "duplicate":
        vm.step(np.copy, nuisance)
    trace, ids = vm.trace(rng)
    return Port({"control": trace}, tuple(ids[i] for i in (g, d, q, x, a)),
                enabled.astype(bool), tuple(ids[i] for i in (b, q, a, c, p, y)))

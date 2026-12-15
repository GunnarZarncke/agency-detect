"""Service programs with configurable signal strength, representation and sharing."""
import numpy as np

from .machine import Machine


FORMS = ("base", "inverted", "copies", "early", "alias_b", "alias_c",
         "relay", "split", "masked", "ternary", "combined",
         "fused", "three_share", "private_mask")


def service(seed=0, n=1024, jobs=1, *, form="base", sharing="private", overlap=0.,
             select=.85, reuse=1., control="live"):
    """Vary sharing of registers and of service contents independently."""
    if jobs < 1 or n < 2:
        raise ValueError("need at least one job and two executions")
    if not all(0 <= value <= 1 for value in (overlap, select, reuse)):
        raise ValueError("probabilities must be in [0, 1]")
    if form not in FORMS or sharing not in ("private", "mask", "both"):
        raise ValueError((form, sharing))
    if control not in ("live", "prior", "random"):
        raise ValueError(control)
    if sharing != "private" and form in ("early", "combined", "private_mask"):
        raise ValueError("this form requires private context registers")
    if sharing == "both" and form == "split":
        raise ValueError("split constructs its own state register")
    vm = Machine()
    rng = np.random.default_rng(seed)

    def bits():
        return rng.integers(2, size=n, dtype=np.int8)

    def constant(v):
        return vm.step(lambda: v)

    def alias(i):
        return vm.step(np.copy, i)

    common = np.stack([bits(), bits()])
    b0, c0 = bits(), bits()
    shared_b = constant(b0) if sharing == "both" else None
    pending = []
    for _ in range(jobs):
        local = np.stack([bits(), bits()])
        table = np.where(rng.random(n) < overlap, common, local)
        bv, cv, key, fallback = bits(), bits(), bits(), bits()
        flip = rng.random(n) >= (.5 if control == "random" else select)
        use = rng.random(n) < reuse
        if form == "split":
            left, right = constant(key), constant(key ^ bv)
            b = vm.step(np.bitwise_xor, left, right)
        else:
            b = shared_b if shared_b is not None else constant(bv)
        early = constant(cv) if form in ("early", "combined") else None
        q = vm.step(lambda x: x ^ flip, b)
        if form in ("relay", "combined"):
            q = alias(q)
        a = vm.step(lambda x: table[x, np.arange(n)], q)
        m = a
        if form == "inverted":
            m = vm.step(lambda x: 1-x, a)
        elif form == "copies":
            for _ in range(8):
                m = alias(m)
        elif form in ("masked", "combined"):
            k = constant(key)
            m = vm.step(np.bitwise_xor, vm.step(np.bitwise_xor, a, k), k)
        shares = ()
        if form in ("fused", "three_share"):
            shares = (constant(key),)
            if form == "three_share":
                shares += (constant(bits()),)
            for share in shares:
                m = vm.step(np.bitwise_xor, m, share)
        pending.append((b, q, a, m, table, cv, early, use, fallback, shares))
    shared_c = constant(c0) if sharing != "private" else None
    outputs = []
    for b, q, a, m, table, cv, early, use, fallback, shares in pending:
        c = early if early is not None else shared_c
        if c is None:
            c = constant(cv)
        if control == "prior":
            p = vm.step(lambda x, z: table[x, np.arange(n)] ^ z, q, c)
        elif shares:
            def combine(*args):
                return np.where(use, np.bitwise_xor.reduce(args[:-1]), fallback) ^ args[-1]
            p = vm.step(combine, m, *shares, c)
        else:
            p = vm.step(lambda x, z: np.where(use, x ^ int(form == "inverted"),
                                               fallback) ^ z, m, c)
        outputs.append((b, q, a, c, p, table))
    truth = []
    for b, q, a, c, p, table in outputs:
        i = alias(b) if form == "alias_b" else b
        j = alias(c) if form in ("alias_c", "combined") else c
        if form == "private_mask":
            # Same external input sampled independently by two instruments.
            j = constant(vm.values[c].copy())
        if form == "ternary":
            k = constant(bits())
            y = vm.step(lambda x, z, w: (table[x, np.arange(n)] ^ w) ^ (z ^ w), i, j, k)
        else:
            y = vm.step(lambda x, z: table[x, np.arange(n)] ^ z, i, j)
        truth.append((b, q, a, c, p, y))
    positive = control == "live" and select > .5 and reuse > 0
    return vm.example(rng, truth if positive else ())

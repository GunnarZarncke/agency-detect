"""Interleaved clients of a binary service with periodically refreshed offsets."""
import numpy as np

from .trace_vm import Machine


POLICIES = ("consumer", "cache", "passive", "random", "active", "controller",
            "prior", "distributed")


def population(seed, n=2048, *, perfect=False, coupled=False, twin=False, routine=False, late=False):
    rng = np.random.default_rng(seed)
    vm = Machine()
    def bits():
        return rng.integers(2, size=n, dtype=np.int8)

    def put(v):
        return vm.step(lambda: v)

    def stage():
        return rng.permutation(len(POLICIES))

    # Each execution begins a new rule period. Both calls see the same offsets.
    common = np.stack([bits(), bits()])
    shared = put(bits()) if coupled else None
    clients = []
    for mode in POLICIES:
        local = np.stack([bits(), bits()])
        table = np.where(rng.random(n) < .35, common, local)
        target, noise, guess = bits(), rng.random(n), bits()
        clients.append(dict(mode=mode, table=table, target=target, noise=noise, guess=guess))

    for i in stage():
        d = clients[i]
        mode, noise = d["mode"], d["noise"]
        b = shared if coupled else put(d["target"])
        if mode == "passive":
            q = put((noise < .5).astype(np.int8))
        elif mode == "random":
            q = vm.step(lambda x: x ^ (noise < .5), b)
        elif mode == "controller":
            # Increase corrective action following a failed tracking step.
            def track(x):
                out = np.empty_like(x)
                error = 0
                for j, value in enumerate(x):
                    out[j] = value ^ int(noise[j] < (.05 if error else .25))
                    error = int(out[j] != value)
                return out
            q = vm.step(track, b)
        else:
            q = vm.step(lambda x: x ^ (noise < (0 if perfect else .15)), b)
        d.update(b=b, q=q, sent=q)
        if mode == "distributed":
            d["sent"] = vm.step(np.copy, q)

    for i in stage():
        d = clients[i]
        table = d["table"]
        a = vm.step(lambda x: table[x, np.arange(n)], d["sent"])
        d["delivery"] = vm.step(np.copy, a)
        write = vm.step(np.copy, a)
        d["store"] = write
        if d["mode"] == "distributed":
            write = vm.step(np.copy, write)
        d.update(a=a, write=write)
    context = bits()
    if late:
        for i in stage():
            clients[i]["read"] = vm.step(np.copy, clients[i]["write"])
    c = put(context)
    for i in stage():
        d = clients[i]
        mode, table, guess = d["mode"], d["table"], d["guess"]
        m = d["read"] if late else vm.step(np.copy, d["write"])
        if mode == "consumer":
            # The first response was delivered immediately. No cross-call use.
            p = vm.step(lambda z: guess ^ z, c)
        elif mode == "cache":
            p = vm.step(lambda x, z: np.where(z == 0, x, guess), m, c)
        elif mode == "controller":
            p = vm.step(np.copy, m)
        elif mode == "active" and routine:
            # Convert the input bit to a requested output convention.
            formats = np.array([[0, 1], [1, 0]], dtype=np.int8)
            p = vm.step(lambda x, z: formats[z, x], m, c)
        elif mode == "prior" or (mode == "active" and twin):
            p = vm.step(lambda x, z: table[x, np.arange(n)] ^ z, d["sent"], c)
        else:
            p = vm.step(np.bitwise_xor, m, c)
        d.update(m=m, p=p)
    for i in stage():
        d = clients[i]
        table = d["table"]
        d["y"] = vm.step(lambda x, z: table[x, np.arange(n)] ^ z, d["b"], c)

    trace, order = vm.trace(rng)
    truth = {}
    for d in clients:
        mode = d["mode"]
        ids = {k: order[d[k]] for k in ("b", "q", "sent", "a", "delivery", "store", "write", "m", "p", "y")}
        group = set(ids.values()) - ({order[shared]} if coupled else set())

        ids["same"] = vm.values[d["b"]] == vm.values[d["sent"]]
        ids["correct"] = vm.values[d["p"]] == vm.values[d["y"]]
        ids.update(c=order[c], group=group, client=group-{ids["a"], ids["y"], ids["b"]})
        truth[mode] = ids
    return trace, truth, vm.values[c]

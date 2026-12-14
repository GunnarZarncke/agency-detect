"""Transfer worlds for the unchanged eight-tick observer."""
import numpy as np

from .probe_events import Event


def _trace(rng, signals):
    slots = dict(branch=0, selector=1, other=1, query=2, answer=3, memory=4,
                 context=5, prediction=6, outcome=7)
    n = len(signals["branch"])
    raw = np.zeros((n, 8, len(slots) + 2), dtype=int)
    indices = rng.permutation(raw.shape[2]).tolist()
    labels = dict(zip(slots, indices))
    for name, col in labels.items():
        raw[:, slots[name], col] = signals[name]
    raw[:, 5, labels["memory"]] = signals["memory"]
    raw[:, 3, indices[-2]] = rng.permutation(signals["answer"])
    raw[:, 4:6, indices[-1]] = rng.permutation(signals["memory"])[:, None]
    return raw.reshape(-1, raw.shape[2]), labels


def transfer_trace(seed, policy, count=4096):
    """Three independently offset affine maps on Z/3. Probe at x=0."""
    rng = np.random.default_rng(seed)
    b, other, guess = rng.integers(0, 3, (3, count))
    offsets = rng.integers(0, 3, (count, 3))
    c = rng.integers(1, 3, count)
    q = np.where((rng.random(count) < .7) & (policy != "random"), (b+1)%3, guess)
    a = offsets[np.arange(count), q]
    m = (2*a+1)%3
    recorded = (rng.integers(0, 3, count) + 2*c)%3
    value = (2*(m-1))%3
    if policy == "prior":
        value = offsets[np.arange(count), q]
    p = recorded if policy == "replay" else (value + 2*c)%3
    y = (offsets[np.arange(count), (b+1)%3] + 2*c)%3
    return _trace(rng, dict(branch=b+1, selector=q+1, other=other+1, query=q+1,
                            answer=a+1, memory=m+1, context=c, prediction=p+1,
                            outcome=y+1))


class FormatAPI:
    """Each service can support text, JSON or both."""
    def __init__(self, flags):
        self.flags = flags

    def capabilities(self, service):
        return self.flags[service-1]

    def accepts(self, service, fmt):
        return bool(self.capabilities(service) & fmt)


def software_trace(seed, policy, count=4096):
    rng = np.random.default_rng(seed)
    agent, service, sink, cache = map(int, rng.permutation(4))
    branch, other, candidate, context = rng.integers(1, 3, (4, count))
    q = np.where((rng.random(count) < .6) & (policy != "random"), branch, candidate)
    live, archive = rng.integers(1, 4, (2, count, 2))
    recorded = [FormatAPI(flags).accepts(endpoint, fmt)
                for flags, endpoint, fmt in zip(archive, q, context)]
    events, truth = [], []
    signals = dict(branch=branch, selector=q, other=other, query=q, context=context,
                   answer=[], memory=[], prediction=[], outcome=[])

    def emit(*args, **kwargs):
        events.append(Event(*args, **kwargs))
        return len(events)-1

    for i, (target, endpoint, fmt) in enumerate(zip(branch, q, context)):
        api = FormatAPI(live[i])
        emit("send", agent, service, i)
        flags = api.capabilities(endpoint)
        reply = emit("send", service, agent, i)
        storage = {cache: flags}
        write = emit("write", agent, cache, sources=(reply,))
        retrieved = storage[cache]
        read = emit("read", agent, cache)
        if policy == "prior":
            prediction = bool(live[i, endpoint-1] & fmt)
            sources = ()
        elif policy == "replay":
            prediction = recorded[i]
            sources = ()
        else:
            prediction = bool(retrieved & fmt)
            sources = (read,)
        output = emit("send", agent, sink, sources=sources)
        truth.append((reply, agent, write, read, output))
        signals["answer"].append(flags)
        signals["memory"].append(retrieved)
        signals["prediction"].append(1+prediction)
        signals["outcome"].append(1+api.accepts(target, fmt))
    return _trace(rng, signals) + (events, truth)

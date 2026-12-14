"""Instrument synthetic probe executions with ordinary message and storage events."""
from dataclasses import dataclass

import numpy as np

from .retention_world import retention_trace


@dataclass(frozen=True)
class Event:
    operation: str
    actor: int
    address: int
    message: int = -1
    sources: tuple = ()


def add_exchange(events, rng, issuer, learner, service, sink, store, *,
                 useful, path, peer=None, relay=None):
    """Emit the events of one acquisition and subsequent prediction."""
    def emit(operation, actor, address, message=-1, sources=()):
        events.append(Event(operation, actor, address, message, sources))
        return len(events)-1

    message = int(rng.integers(1 << 60))
    emit("send", issuer, service, message)
    answer = emit("send", service, learner, message)
    write = emit("write", learner, store, sources=(answer,) if useful else ())
    if relay is not None:
        recorder, address = relay
        copy = emit("send", learner, recorder, sources=(answer,))
        write = emit("write", recorder, address, sources=(copy,) if useful else ())
        store = address
    reader = learner if peer is None else peer
    read = emit("read", reader, store)
    prediction = emit("send", reader, sink, sources=(read,) if path == "read" else ())
    return dict(answer=answer, issuer=issuer, write=write, prediction=prediction,
                useful=bool(useful), carries=bool(useful and path == "read"))


def single_run(seed, process, count=256):
    # Reuse actual 4e trajectories. Scheduler and shadow-read controls preserve
    # every observed signal, including the learner's predictions.
    raw, label = retention_trace(
        "recorder" if process == "recorder" else
        "informed_twin" if process in ("informed", "shadow_read") else "learner",
        seed, count,
    )
    rng = np.random.default_rng(seed)
    learner, service, sink, scheduler, store = map(int, rng.permutation(5))
    events, truth = [], []
    rows = np.arange(label["start"], len(raw)-label["period"], label["period"])
    for row in rows:
        bit_a, bit_b = label["inputs"][:2]
        choice = int(raw[row+1, bit_b]) * 2 + int(raw[row+1, bit_a]) - 1
        useful = choice == raw[row+1, label["response"]]
        issuer = scheduler if process == "scheduled" else learner
        item = add_exchange(events, rng, issuer, learner, service, sink, store,
                            useful=useful, path="read" if process in ("learner", "scheduled") else "")
        if process == "informed":
            # The informed control bypasses memory. The shadow-read control
            # makes the same read as the learner and ignores its value.
            events[item["prediction"]-1] = Event("read", learner, scheduler)
        truth.append(item)
    return raw, events, truth


def shared_run(seed, count=256):
    rng = np.random.default_rng(seed)
    a, b, service, sink, recorder, store_a, store_b, store_copy = map(int, rng.permutation(8))
    events, truth = [], []
    for _ in range(count):
        # Both learners talk to the same service. Either can consume the
        # other's answer through a recorder, including reads by the other
        # learner. Actions for the two conversations overlap.
        first = len(events)
        scenes = [(a, store_a, b), (b, store_b, a)]
        rng.shuffle(scenes)
        segments = []
        for i, (learner, own_store, other) in enumerate(scenes):
            begin = len(events)
            share = i == 0 and rng.random() < .5
            item = add_exchange(events, rng, learner, learner, service, sink, own_store,
                                useful=rng.random() < .8, path="read",
                                peer=other if share else None,
                                relay=(recorder, store_copy) if share else None)
            segments.append(list(range(begin, len(events))))
            truth.append(dict(item, shared=share))
        # Interleave acquisition; retain commit order for writes and reads.
        front = segments[0][:2] + segments[1][:2]
        rest = segments[0][2:] + segments[1][2:]
        interleaved = front + rest
        inverse = {old: first+offset for offset, old in enumerate(interleaved)}
        old_events = events[first:]
        events[first:] = [
            Event(e.operation, e.actor, e.address, e.message,
                  tuple(inverse[s] for s in e.sources))
            for idx in interleaved for e in (old_events[idx-first],)
        ]
        for item in truth[-2:]:
            for key in ("answer", "write", "prediction"):
                item[key] = inverse[item[key]]
    return events, truth

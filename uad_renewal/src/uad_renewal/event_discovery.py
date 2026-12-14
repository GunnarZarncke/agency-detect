"""Recover candidate exchanges and answer-to-output paths from event metadata."""


def discover_events(events, view):
    """Each view reads only the fields available at its instrumentation level."""
    pairs, answers, latest, stored = {}, {}, {}, {}
    dependencies = {}
    for idx, event in enumerate(events):
        if event.operation == "send" and event.message >= 0:
            previous = pairs.get(event.message)
            if previous is None:
                pairs[event.message] = event
            elif previous.address == event.actor:
                answers[idx] = previous.actor
        if view == "messages":
            continue
        if event.operation == "write":
            latest[event.address] = idx
        elif event.operation == "read" and event.address in latest:
            stored[idx] = latest[event.address]
        if view == "flow":
            parents = event.sources + ((stored[idx],) if idx in stored else ())
            roots = {idx} if idx in answers else set()
            for parent in parents:
                roots.update(dependencies[parent])
            dependencies[idx] = roots
    return answers, stored, dependencies

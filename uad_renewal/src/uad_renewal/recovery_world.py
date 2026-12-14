"""Continuous traces with spontaneous loss and restoration of a dependency."""
import numpy as np

WORLDS = ("repair", "passive", "stable", "common", "hidden")


def simulate_recovery(case, seed=0, steps=65536):
    if case not in WORLDS:
        raise ValueError(case)
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(steps, 8))
    shocks, starts, returns = rng.random((3, steps))
    down = False
    remaining = 0
    for t in range(steps - 1):
        if not down and shocks[t] < .008 and case != "stable":
            down = True
        if down and not remaining and starts[t] < .018:
            remaining = 40
        pulse = remaining > 0
        # The observed switch is an actuator in repair, a readout in common.
        switch = pulse
        x[t, 2] += 2 * switch
        if down:
            trigger = pulse if case == "common" else switch
            if case == "passive":
                if returns[t] < .011:
                    down = False
                    remaining = 0
            elif trigger and remaining == 1:
                down = False
        remaining = max(0, remaining - 1)
        if not down:
            # Unit marginal variance in both regimes. Only the coupling changes.
            x[t+1, 1] = .9 * x[t, 0] + np.sqrt(.19) * x[t+1, 1]
    # An unrelated stable link and a persistent background process.
    x[1:, 4] = .8 * x[:-1, 3] + .6 * x[1:, 4]
    x[:, 5] = np.convolve(x[:, 5], np.ones(15) / np.sqrt(15), mode="full")[:steps]
    order = rng.permutation(x.shape[1])
    if case == "hidden":
        order = order[order != 2]
    ids = {int(v): i for i, v in enumerate(order)}
    triple = (ids.get(2), ids[0], ids[1])
    return x[:, order], dict(predictive=[triple] if case in ("repair", "common") else [],
                             causal=[triple] if case == "repair" else [])

"""Find the interface from the recurring query schedule and early responses."""
import numpy as np


def probe_interface(train, periods=range(5, 19)):
    candidates = []
    for period in periods:
        profile = train[:len(train)//period*period].reshape(-1, period, train.shape[1]).mean(0)
        for start in range(period):
            phases = np.roll(profile, -start, axis=0)
            switches = np.flatnonzero(
                (phases[0] < .05) & (phases[1] > .2) & (phases[1] < .8)
                & (phases[2:].mean(0) > .95)
            )
            if len(switches) == 2:
                candidates.append((period, start, switches))
    if not candidates:
        return None
    period, start, switches = min(candidates, key=lambda row: row[0])
    rows = np.arange(start, len(train)-period, period)
    choice = train[rows+1, switches[0]]
    outside = sorted(set(range(train.shape[1])) - set(switches))
    strongest = None
    for lag in (1, 2, 3):
        for col in outside:
            branch = train[rows+lag, col]
            answer = train[rows+lag+1, col]
            cells = [answer[(branch == b) & (choice == q)] for b in (0, 1) for q in (0, 1)]
            if min(map(len, cells)) < 24:
                continue
            means = np.array([cell.mean() for cell in cells])
            score = np.sort(means)[2:].mean() - np.sort(means)[:2].mean()
            if score >= .25 and (strongest is None or score > strongest[0]):
                strongest = (score, col, lag)
        if strongest is not None:
            break
    if strongest is None:
        return None
    _, response, lag = strongest
    return period, start, switches.tolist(), response, lag


def prediction_channels(train, probe):
    """Match repeated masked predictions after freezing the probe interface."""
    period, start, switches, response, lag = probe
    rows = np.arange(start, len(train)-period, period)
    ticks = rows[:, None] + np.arange(2, period)
    other = sorted(set(range(train.shape[1])) - set(switches) - {response})
    candidates = []
    for mask in other:
        if train[rows[:, None] + np.arange(2), mask].any():
            continue
        for prediction in other:
            if prediction == mask:
                continue
            decoded = train[ticks, prediction] ^ train[ticks, mask]
            score = (decoded == decoded[:, :1]).mean()
            candidates.append((score, mask, prediction))
    if not candidates or max(candidates)[0] < .95:
        return None
    _, mask, prediction = max(candidates)
    return switches + [mask], (prediction, response, lag, 0)

"""Score answer retention and reuse across a gap in anonymous traces."""
import numpy as np

from .query_discovery import log_loss, probability
from .query_interface import probe_interface


def readouts(x, probe, mask):
    period, start, switches, response, lag = probe
    rows = np.arange(start, len(x)-period, period)
    mask_bits = x[rows[:, None] + np.arange(period), mask]
    onset = np.argmax(mask_bits, axis=1)
    valid = (onset > lag + 2) & (onset < period-lag)
    rows, onset = rows[valid], onset[valid]
    choice = x[rows+1, switches[0]]
    branch = x[rows+lag, response]
    return (2*branch + choice, x[rows+lag+1, response],
            x[rows+lag, :], x[rows+onset-1, :], rows+onset+1)


def discover_retention(x):
    cut = len(x)//2
    train, test = x[:cut], x[cut:]
    probe = probe_interface(train)
    if probe is None:
        return dict(status="unresolved probe interface")
    period, start, switches, response, lag = probe
    rows = np.arange(start, len(train)-period, period)
    tail = rows[:, None] + np.arange(period-5, period)
    outside = sorted(set(range(x.shape[1])) - set(switches) - {response})
    outputs = []
    for mask in outside:
        if train[rows[:, None] + np.arange(4), mask].any():
            continue
        for pred in outside:
            if pred != mask:
                decoded = train[tail, pred] ^ train[tail, mask]
                consistency = (decoded == decoded[:, :1]).mean()
                outputs.append((consistency, mask, pred))
    if not outputs or max(outputs)[0] < .95:
        return dict(status="unresolved prediction stream")
    _, mask, pred = max(outputs)
    training = readouts(train, probe, mask)
    test_probe = (period, (start-cut) % period, switches, response, lag)
    testing = readouts(test, test_probe, mask)
    context, answer, prior, retained, audit = training
    ctx, ans, pre, mem, tick = testing
    if min(len(context), len(ctx)) < 100:
        return dict(status="insufficient complete episodes")

    def fit_retention(c, a, p, m, col):
        key = 2*c + p[:, col]
        base = probability(key, a, 8)
        extra = probability(2*key + m[:, col], a, 16)
        return base, extra

    def retention_gain(fit, c, a, p, m, col):
        key = 2*c + p[:, col]
        base, extra = fit
        return float((log_loss(base[key], a) -
                      log_loss(extra[2*key + m[:, col]], a)).mean())

    fits = {col: fit_retention(context, answer, prior, retained, col)
            for col in outside if col not in (mask, pred)}
    column = max(fits, key=lambda col:
                 retention_gain(fits[col], context, answer, prior, retained, col))
    retention = retention_gain(fits[column], ctx, ans, pre, mem, column)
    p_train = train[audit, pred]
    p_test = test[tick, pred]
    target = test[tick+lag, response]
    key = 4*context + 2*prior[:, column] + train[audit, mask]
    kt = 4*ctx + 2*pre[:, column] + test[tick, mask]
    base = probability(key, p_train, 16)
    extra = probability(2*key + retained[:, column], p_train, 32)
    reuse = (log_loss(base[kt], p_test) -
             log_loss(extra[2*kt + mem[:, column]], p_test)).mean()
    return dict(status="scored", period=period, start=start, response=response,
                mask=mask, prediction=pred, memory=column, lag=lag,
                retention=retention, reuse=float(reuse),
                accuracy=float((p_test == target).mean()), samples=len(tick))

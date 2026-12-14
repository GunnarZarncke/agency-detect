"""Second-order prediction on anonymous time series."""
import numpy as np

from .structure import conditional


def local_strength(blocks, source, target):
    """Squared partial correlation of a lagged pair within each block."""
    a = blocks[:, :-1]
    y = blocks[:, 1:, target]
    a = a - a.mean(1, keepdims=True)
    y = y - y.mean(1, keepdims=True)
    at = a.transpose(0, 2, 1)
    inv = np.linalg.inv(at @ a + 1e-7 * np.eye(a.shape[2]))
    residual = (a @ inv[:, :, source, None])[:, :, 0]
    residual_y = y - (a @ inv @ (at @ y[:, :, None]))[:, :, 0]
    extra = (residual * y).sum(1)**2 / np.maximum((residual**2).sum(1), 1e-12)
    return extra / np.maximum(extra + (residual_y**2).sum(1), 1e-12)


def forecast(features, outcome, train, test):
    z = features - features[train].mean(0)
    z /= np.maximum(features[train].std(0), 1e-8)
    mean = outcome[train].mean()
    a = z[train]
    coef = np.linalg.solve(a.T @ a + 5 * np.eye(a.shape[1]),
                           a.T @ (outcome[train] - mean))
    return (outcome[test] - mean - z[test] @ coef)**2


def recovery(x, width=32, horizon=None):
    """Return candidate (predictor, source, target) triples and diagnostics."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Expected finite time-by-variable data")
    if horizon is None:
        horizon = 2 * width
    if width < 1 or horizon < width:
        raise ValueError("Forecast block must not overlap the current block")
    n = len(x) // width
    if width < x.shape[1] + 6 or n < 64:
        raise ValueError("Need at least 64 blocks and enough rows per local regression")
    cut = n // 2
    past = x[:cut*width]
    gain, _ = conditional(past)
    z = (x - past.mean(0)) / np.maximum(past.std(0), 1e-8)
    blocks = z[:n*width].reshape(n, width, -1)
    offset, shift = divmod(horizon, width)
    if n - offset < 2:
        raise ValueError("Horizon exceeds the trace")
    future_blocks = z[shift:shift+(n-1)*width].reshape(n-1, width, -1)
    means = blocks.mean(1)
    rows, selected, abstain = [], [], []
    for i, j in np.argwhere(gain > .01).tolist():
        if i == j:
            continue
        d = local_strength(blocks, i, j)
        high = np.quantile(d[:cut], .8)
        # One forecast at the first deep drop following a strong block.
        events = []
        armed = False
        for t in range(2, n-offset-int(shift > 0)):
            if t == cut:
                armed = False
            if d[t] >= .8 * high:
                armed = True
            elif armed and d[t] < .45 * high:
                events.append(t)
                armed = False
        t = np.array(events, dtype=int)
        train, test = t + offset + int(shift > 0) < cut, t >= cut + 2
        if high < .25 or min(train.sum(), test.sum()) < 24:
            abstain.append([i, j, int(train.sum()), int(test.sum())])
            continue
        future = local_strength(future_blocks, i, j) if shift else d
        outcome = future[t+offset] - d[t]
        history = np.column_stack((d[t], d[t-1], d[t-2]))
        full = np.column_stack((means[t], history))
        error = forecast(full, outcome, train, test)
        base = forecast(history, outcome, train, test)
        for k in range(x.shape[1]):
            if k in (i, j):
                continue
            reduced = forecast(np.delete(full, k, axis=1), outcome, train, test)
            delta = reduced - error
            se = delta.std(ddof=1) / np.sqrt(len(delta))
            triple = [k, i, j]
            passed = (delta.mean() > 3 * se and delta.mean() > .005
                      and error.mean() < base.mean() and outcome[test].mean() > 0)
            rows.append(dict(triple=triple, train=int(train.sum()), test=len(delta),
                             gain=float(delta.mean()), se=float(se),
                             history_mse=float(base.mean()), full_mse=float(error.mean()),
                             mean_rebound=float(outcome[test].mean())))
            if passed:
                selected.append(triple)
    return dict(selected=selected, evidence=rows, unresolved=abstain)

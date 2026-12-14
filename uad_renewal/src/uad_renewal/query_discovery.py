"""Measure selection of informative queries using held-out observations."""
import numpy as np

from .model_discovery import alignment, contexts, episodes, interfaces


def observations(batch, inputs, prediction):
    blocks, response = batch
    words = blocks[:, :, inputs] @ (1 << np.arange(len(inputs)))
    return (words[:, 0], response[:, 0, 0], words[:, 1], response[:, 1, 0],
            words[:, 2], response[:, 2, 0], blocks[:, 2, prediction])


def probability(context, target, classes):
    counts = np.ones((classes, 2))
    np.add.at(counts, (context, target), 1)
    return counts[:, 1] / counts.sum(1)


def log_loss(prob, outcome):
    return -np.log2(np.where(outcome, prob, 1-prob))


def discover_queries(x, channels=None, probe_first=False):
    """Infer channels and episode alignment on training data before scoring."""
    cut = len(x)//2
    train = x[:cut]
    if probe_first:
        from .query_interface import prediction_channels, probe_interface

        probe = probe_interface(train)
        if probe is None:
            return dict(status="unresolved probe interface", pairs=[])
        channels_found = prediction_channels(train, probe)
        if channels_found is None:
            return dict(status="unresolved prediction stream", pairs=[])
        inputs, pair = channels_found
        pairs = [pair]
        period, start, *_ = probe
        split = 2
    elif channels is None:
        pairs = interfaces(train)
    else:
        pairs = [(channels["prediction"][0], channels["response"][0], 1, 0)]
    if len(pairs) != 1:
        return dict(status="unresolved correspondence", pairs=pairs)
    if not probe_first:
        period, start, split, _ = alignment(train, pairs)
    training = episodes(train, pairs, period, start)
    if not probe_first and channels is None:
        inputs = contexts(*training, [i for i in range(x.shape[1]) if i not in pairs[0][:2]])
    elif not probe_first:
        inputs = channels["inputs"]
    result = dict(pairs=pairs, inputs=inputs, period=period, start=start, split=split)
    # This score describes a two-query acquisition phase. Abstain if
    # prediction agreement does not place the split at that phase.
    if not inputs or split != 2:
        return dict(result, status="unresolved phase or context")

    testing = episodes(x[cut:], pairs, period, (start-cut) % period)
    pred, _, _, flip = pairs[0]
    first, b, q, answer, context, target, _ = observations(training, inputs, pred)
    _, bt, qt, at, ct, yt, pt = observations(testing, inputs, pred)
    choices = np.unique(q)
    if len(choices) != 2 or len(np.unique(first)) != 1 or not np.isin(qt, choices).all():
        return dict(result, status="unresolved query schedule")

    width = 2 ** len(inputs)
    key = (b * width + q) * width + context
    baseline = probability(key, target, 2*width**2)
    with_answer = probability(2*key + answer, target, 4*width**2)
    # Learn which query helps within each branch, never from test answers.
    # This training estimate is used only to rank the two available queries.
    train_gain = log_loss(baseline[key], target) - log_loss(with_answer[2*key+answer], target)
    preference = []
    for branch in range(2):
        groups = [train_gain[(b == branch) & (q == choice)] for choice in choices]
        if min(map(len, groups)) < 24:
            return dict(result, status="insufficient overlap")
        preference.append(int(choices[np.argmax([g.mean() for g in groups])]))

    kt = (bt * width + qt) * width + ct
    gain = log_loss(baseline[kt], yt) - log_loss(with_answer[2*kt+at], yt)
    preferred = qt == np.asarray(preference)[bt]
    return dict(result, status="scored", preference=preference,
                selection=float(preferred.mean()),
                answer_gain=float(gain.mean()),
                preferred_gain=float(gain[preferred].mean()) if preferred.any() else None,
                other_gain=float(gain[~preferred].mean()) if (~preferred).any() else None,
                accuracy=float(((pt ^ flip) == yt).mean()),
                query_dependence=float(abs((qt[bt == 0] == choices[0]).mean()
                                         - (qt[bt == 1] == choices[0]).mean())))

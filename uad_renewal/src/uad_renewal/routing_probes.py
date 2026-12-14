"""Variable query information at a fixed clock, with one held-out rule family."""
import numpy as np

from .query_discovery import log_loss, probability


def routing_trace(family, policy, seed, count=16384):
    rng = np.random.default_rng(seed)
    width = 3 if family == "routing" else 2
    branch = rng.integers(width, size=count)
    hidden, mask, noise, guess = rng.integers(2, size=(4, count))
    if family == "routing":
        # Each route returns a different parity of private state. Any two
        # of the three parities are independent under the uniform prior.
        u, v = rng.integers(2, size=(2, count))
        payloads = np.column_stack((u, v, u ^ v))
        hidden = payloads[np.arange(count), branch]
    # Family-specific mappings are private to the generator.
    route = rng.permutation(width)
    correct = route[branch]
    decoy = width
    offered = rng.integers(width+1, size=count)
    if policy == "informative":
        choice = np.where(rng.random(count) < .3, offered, correct)
    elif policy == "effect":
        choice = np.where(rng.random(count) < .3, offered, decoy)
    else:
        choice = offered
    useful = choice == correct
    # Decoy yields unpredictable bits and changes the visible state by two
    # steps. All other queries shift that state by zero or one step.
    if family == "routing":
        inverse = np.argsort(route)
        candidate = payloads[np.arange(count), inverse[np.minimum(choice, width-1)]]
        answer = np.where(choice == decoy, noise, candidate)
    else:
        answer = np.where(useful, hidden, np.where(choice == decoy, noise, 0))
    before = rng.integers(8, size=count)
    after = (before + np.where(choice == decoy, 2, choice % 2)) % 8
    prediction = np.where(useful, answer, guess) ^ mask
    audit = hidden ^ mask
    # This scaffold supplies ordered query and readout slots and no channel
    # names, rule table, actor label or utility information to the scorer.
    observations = np.column_stack((branch, choice, answer, mask, audit, prediction,
                                    before, after))
    return observations, correct, decoy


def evaluate_routing(observations):
    """Freeze a context-conditioned log-loss comparison before scoring."""
    cut = len(observations)//2
    branch, query, answer, context, target, _, _, _ = observations[:cut].T
    b, q, a, c, y, prediction, before, after = observations[cut:].T
    width = int(query.max()) + 1
    branches = int(branch.max()) + 1
    key = 2*(branch*width+query) + context
    base = probability(key, target, 2*branches*width)
    add = probability(2*key+answer, target, 4*branches*width)
    gain = log_loss(base[key], target) - log_loss(add[2*key+answer], target)
    preference = []
    for value in range(branches):
        cells = [gain[(branch == value) & (query == option)] for option in range(width)]
        if min(map(len, cells)) < 24:
            return dict(status="insufficient overlap")
        preference.append(int(np.argmax([cell.mean() for cell in cells])))
    kt = 2*(b*width+q)+c
    test_gain = log_loss(base[kt], y) - log_loss(add[2*kt+a], y)
    chosen = (q == np.asarray(preference)[b])
    return dict(status="scored", preference=preference, selection=float(chosen.mean()),
                answer_gain=float(test_gain.mean()),
                accuracy=float((prediction == y).mean()),
                effect=float(((after-before) % 8).mean()),
                gain_by_query=[float(test_gain[q == k].mean()) for k in range(width)])

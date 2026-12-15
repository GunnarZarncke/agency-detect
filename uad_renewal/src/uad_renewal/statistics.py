"""Binary conditional information and fixed-margin selection."""
from math import exp, lgamma

import numpy as np


def information(state, a, y, context):
    """I(A;Y | context) in bits for each binary (B,Q) cell encoded as 2*B+Q."""
    code = 8*state + 4*context + 2*a + y
    counts = np.bincount(code, minlength=32).reshape(4, 2, 2, 2)
    total = counts.sum((2, 3), keepdims=True)
    denom = counts.sum(2, keepdims=True) * counts.sum(3, keepdims=True)
    ratio = np.maximum(1, counts*total) / np.maximum(1, denom)
    return (counts*np.log2(ratio)).sum((1, 2, 3)) / np.maximum(1, total.sum((1, 2, 3)))


def _log_choose(n, k):
    return lgamma(n+1) - lgamma(k+1) - lgamma(n-k+1)


def selection(b, q, preference, min_excess):
    """One-sided hypergeometric probability, or None below the margin."""
    predicted = preference[b]
    n = len(q)
    r, s = int(predicted.sum()), int(q.sum())
    overlap = int(predicted @ q)
    if 2*(overlap-r*s/n)/n <= min_excess:
        return None
    norm = _log_choose(n, s)
    return sum(exp(_log_choose(r, k) + _log_choose(n-r, s-k) - norm)
               for k in range(overlap, min(r, s)+1))

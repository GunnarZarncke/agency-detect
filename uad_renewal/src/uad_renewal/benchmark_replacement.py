"""Run paired seeds. All ground truth is restricted to this scoring module."""
import numpy as np

from .replacement import search, switches
from .simulations.replacement import CASES, simulate


def score(trial):
    raw = list(switches(trial.trace.values))
    hits = search(*trial.trace)
    oriented = search(*trial.trace, orient_by_model=True)
    expected = trial.switches
    matched = [h for h in hits if h.path in expected]
    return (any(p == t[:4] for p, _ in raw for t in expected),
            len(raw), len(hits), bool(matched), len(hits) == 1 and bool(matched),
            any(h.modeled for h in matched), any(h.shift <= .10 for h in matched),
            any(h.modeled and h.shift <= .10 for h in matched),
            np.mean(hits[0].episodes == trial.episodes) if len(hits) == 1 else np.nan,
            matched[0].contrast*trial.polarity if matched else np.nan,
            len(oriented), any(h.path in expected and np.array_equal(h.episodes, trial.episodes)
                               for h in oriented))


def main():
    print("n case raw_match raw_count count match unique modeled stable joint episode_accuracy contrast oriented_count oriented_match effect")
    for n in (1024, 4096):
        for case in CASES:
            trials = [simulate(seed, n, case) for seed in range(100)]
            rows = np.array([score(t) for t in trials])
            print(n, case, *(round(float(np.nanmean(c)), 4) if np.isfinite(c).any()
                             else "-" for c in rows.T), trials[0].effect, flush=True)


if __name__ == "__main__":
    main()

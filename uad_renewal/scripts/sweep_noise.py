"""Pool edge counts for paired visibility conditions over ten trajectory seeds."""
import numpy as np

from uad_renewal.discover import discover
from uad_renewal.evaluate import score
from uad_renewal.world import CASES, simulate


def main():
    for noise in (.025, .10, .25):
        for hidden in (False, True):
            counts = {}
            for seed in range(10):
                for case in CASES:
                    x, truth = simulate(case, seed, noise=noise, hide_activity=hidden)
                    for key, row in score(discover(x), truth).items():
                        counts.setdefault(key, np.zeros(3, dtype=int))
                        counts[key] += row
            print(noise, "hidden" if hidden else "visible",
                  {k: v.tolist() for k, v in counts.items()}, flush=True)


if __name__ == "__main__":
    main()

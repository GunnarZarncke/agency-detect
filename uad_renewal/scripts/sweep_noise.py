"""Sensitivity of cross-site renewal recovery to independent sensor noise."""
from uad_renewal.discover import discover
from uad_renewal.world import CASES, record


def main():
    print("noise tp fp fn")
    for noise in (.025, .25, .5):
        tp = fp = fn = 0
        for seed in range(10):
            for case in CASES:
                x, truth = record(case, seed, noise=noise)
                found = set(discover(x)["renewal"])
                tp += len(found.intersection(truth))
                fp += len(found.difference(truth))
                fn += len(set(truth) - found)
        print(noise, tp, fp, fn)


if __name__ == "__main__":
    main()

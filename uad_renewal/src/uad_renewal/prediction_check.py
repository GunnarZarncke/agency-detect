"""Evaluation-only paired comparison of program performance on causal ports."""
import numpy as np

from .probes import improvement
from .simulations.probes import POLICIES, simulate


def performance(t):
    values = t.views["values"].values
    p, y = values[list(t.reuse[-2:])]
    cut = len(y)//2
    direction = (p[:cut] == y[:cut]).mean() >= .5
    accuracy = ((p[cut:] == y[cut:]) == direction).mean()
    return np.array([accuracy, improvement(values, t.reuse)])


def main():
    print("policy accuracy passive delta paired_se gain_bits passive_bits")
    for policy in POLICIES:
        scores = []
        for seed in range(100, 150):
            ports = []
            for side, graph in enumerate(("forward", "reverse")):
                ports.append([performance(simulate(seed, 4096, graph, side, form, policy))
                              for form in ("hard", "passive")])
            scores.append(np.mean(ports, axis=0))
        data = np.array(scores)
        delta = data[:, 0, 0] - data[:, 1, 0]
        acc, gain = data.mean(0).T
        print(policy, *(f"{v:.4f}" for v in (*acc, delta.mean(),
                                            delta.std(ddof=1)/np.sqrt(len(delta)), *gain)))


if __name__ == "__main__":
    main()

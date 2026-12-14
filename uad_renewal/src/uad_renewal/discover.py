"""Operational contrasts. No case names or latent topology enter inference."""
import numpy as np

from .world import N, SHAM, protocols


def discover(readings, threshold=.1):
    trials = dict(zip(protocols(), readings))
    sham = trials[SHAM]
    split = len(sham) // 2
    evidence = []
    links = []
    reach = np.eye(N, dtype=bool)

    def test(name, src, dst, values):
        confirm = values[split:]
        mean = confirm.mean()
        se = confirm.std(ddof=1) / np.sqrt(len(confirm))
        screen = values[:split].mean()
        passed = bool(screen > threshold and mean - 2 * se > threshold)
        evidence.append(dict(test=name, source=src, target=dst, screen=float(screen),
                             mean=float(mean), se=float(se), passed=passed))
        return passed

    for i in range(N):
        hurt = trials[i, -1, False, -1, -1]
        tag = trials[-1, -1, False, i, -1] - sham
        muted = trials[i, -1, False, -1, i]
        quiet = trials[-1, -1, False, -1, i]
        test("turnover", i, i, sham[:, 2, i, 5])
        test("late_response", i, i, sham[:, -1, i, 0])
        recovery = test("recovery", i, i, hurt[:, -1, i, 0] - hurt[:, 0, i, 0])
        material = test("construction", i, i, hurt[:, -1, i, 1] - sham[:, -1, i, 1])
        for j in range(N):
            if i == j:
                continue
            cut = trials[i, j, False, -1, -1]
            rescue = trials[i, j, True, -1, -1]
            loss = test("support", j, i, hurt[:, -1, i, 0] - cut[:, -1, i, 0])
            build = test("build_loss", j, i, hurt[:, -1, i, 1] - cut[:, -1, i, 1])
            restored = test("rescue", j, i, rescue[:, -1, i, 0] - cut[:, -1, i, 0])
            if recovery and material and loss and build and restored:
                links.append((j, i))
                reach[j, i] = True
            test("compensation", i, j, hurt[:, 0, j, 3] - sham[:, 0, j, 3])
            test("signal", i, j, (hurt[:, 0, j, 3] - muted[:, 0, j, 3])
                 - (sham[:, 0, j, 3] - quiet[:, 0, j, 3]))
            test("early_trace", i, j, tag[:, 0, j, 2])
            test("transfer", i, j, tag[:, 2, j, 2])
            test("retention", i, j, tag[:, -1, j, 2])

    for k in range(N):
        reach |= reach[:, k, None] & reach[k, None, :]
    groups = sorted({tuple(np.flatnonzero(row).tolist()) for row in reach & reach.T
                     if row.sum() > 1})

    def edges(name):
        return {(e["source"], e["target"]) for e in evidence
                if e["test"] == name and e["passed"]}

    control = edges("compensation")
    transmission = {(i, j) for i, j in edges("transfer") if (j, j) in edges("turnover")}
    continuing = {(i, j) for i, j in edges("retention") & transmission
                  if (j, j) in edges("late_response")}
    return dict(continuity=sorted(continuing),
                integrated_control=sorted(control), renewal=sorted(links),
                closure=groups, transmission=sorted(transmission),
                communication=sorted(control & edges("signal")), evidence=evidence)

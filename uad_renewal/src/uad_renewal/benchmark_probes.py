"""Paired benchmark. Only this evaluator uses labels or assignment metadata."""
from collections import defaultdict

import numpy as np

from .probes import Evidence, classify, contrast, improvement, observe
from .simulations.probes import FORMS, LEVELS, POLICIES, simulate


def score(seed, n, graph, form, policy):
    ports = [simulate(seed, n, graph, i, form, policy) for i in range(2)]
    oracle = [Evidence(t.path, t.active, contrast(t.views["values"].values, t.path, t.active),
                       (), ()) for t in ports]
    for level in LEVELS:
        pair = [observe(t.views[level]) for t in ports]
        metrics = {}
        for label, decision in (("switch", classify(pair, "switch")),
                                ("model", classify(pair, "model")),
                                ("joint", classify(pair, "joint")),
                                ("labels", classify(oracle, "switch"))):
            metrics[label] = float(decision == graph)
            metrics[label+"_wrong"] = float(decision not in (graph, "?"))
        for side, (e, t) in enumerate(zip(pair, ports)):
            metrics["driver"] = graph == ("forward", "reverse")[side]
            metrics["found"] = float(bool(e.path))
            metrics["exact"] = float(e.path == t.path and t.active.any())
            metrics["f1"] = 2*(e.episodes & t.active).sum()/max(1, e.episodes.sum()+t.active.sum())
            metrics["strict"] = float(t.reuse in e.models)
            metrics["any_model"] = float(bool(e.models))
            metrics["gain"] = improvement(t.views[level].values, t.reuse)
            metrics["linked"] = float(any((p.dispatch, p.reply) == (e.path[2], e.path[4])
                                          and gain > .02 for p, gain in zip(e.models, e.gains))
                                      if e.path else False)
            yield level, metrics.copy()


def main():
    cells = [(f, "selective") for f in FORMS] + [("hard", p) for p in POLICIES[1:]]
    names = ("found exact f1 strict any_model gain linked switch switch_wrong model "
             "model_wrong joint joint_wrong labels labels_wrong").split()
    print("form policy level", *names, "driver_gain driver_strict null_strict")
    for form, policy in cells:
        rows = defaultdict(list)
        for seed in range(100, 150):
            for graph in ("forward", "reverse", "common"):
                for level, metrics in score(seed, 4096, graph, form, policy):
                    rows[level].append(metrics)
        for level, group in rows.items():
            means = [np.mean([r[k] for r in group]) for k in names]
            for k, driver in (("gain", True), ("strict", True), ("strict", False)):
                means.append(np.mean([r[k] for r in group if r["driver"] == driver]))
            print(form, policy, level, *(f"{v:.3f}" for v in means), flush=True)


if __name__ == "__main__":
    main()

"""Reproducible, paired comparison on the same anonymized observations."""
import argparse
import json
from pathlib import Path

import numpy as np

from uad_renewal.baselines import candidates, readout
from uad_renewal.evaluate import compare
from uad_renewal.functions import interpret
from uad_renewal.world import CASES, simulate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/renewal/comparison"))
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    results = []
    for seed in range(args.seeds):
        for case in CASES:
            for hidden in (False, True):
                x, truth = simulate(case, seed, hide_activity=hidden)
                run = f"{seed}_{case}_{'hidden' if hidden else 'visible'}"
                np.save(args.out / run, x)
                details = {}
                for name, scores, extra in candidates(x[:3*len(x)//4]):
                    graph = readout(x, scores)
                    functions = interpret(graph)
                    metrics = compare(scores, graph, functions, truth)
                    results.append(dict(run=run, method=name, **metrics))
                    details[name] = dict(scores=scores.tolist(), graph=graph,
                                         functions=functions, **extra)
                details["reference"] = truth
                (args.out / (run + ".json")).write_text(json.dumps(details))
                print(run, flush=True)
    summary = {}
    for method in sorted({r["method"] for r in results}):
        rows = [r for r in results if r["method"] == method]
        aps = [r["ap"] for r in rows if r["ap"] is not None]
        totals = {k: np.sum([r[k] for r in rows], axis=0).tolist()
                  for k in ("direct", "renewal", "communication", "transmission")}
        summary[method] = dict(ap=float(np.mean(aps)), ranked=len(aps), **totals)
        print(method, summary[method])
    report = dict(count_order=["TP", "FP", "FN"], summary=summary, runs=results)
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

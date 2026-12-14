"""Run continuous observational benchmarks from the repository root."""
import argparse
import json
from pathlib import Path

import numpy as np

from uad_renewal.discover import discover
from uad_renewal.evaluate import score
from uad_renewal.world import CASES, simulate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=4096)
    parser.add_argument("--noise", type=float, default=.025)
    parser.add_argument("--out", type=Path, default=Path("results/renewal/observational"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(seed=args.seed, steps=args.steps, noise=args.noise,
                  score_order=["tp", "fp", "fn"], runs={})
    for case in CASES:
        for hidden in (False, True):
            name = case + ("_hidden" if hidden else "_visible")
            raw, truth = simulate(case, args.seed, args.steps, args.noise, hidden)
            np.save(args.out / name, raw)
            result = discover(raw)
            scores = score(result, truth)
            print(name, scores, "closure", result["closure"])
            report["runs"][name] = dict(result, scores=scores, reference=truth)
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

"""Run from the repository root with PYTHONPATH=uad_renewal/src."""
import argparse
import json
from pathlib import Path

import numpy as np

from uad_renewal.discover import discover
from uad_renewal.world import CASES, CHANNELS, HORIZONS, protocols, record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=64)
    parser.add_argument("--noise", type=float, default=.025)
    parser.add_argument("--out", type=Path, default=Path("results/renewal/first_six"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(seed=args.seed, repeats=args.repeats, noise=args.noise, cases={})
    for case in CASES:
        x, truth = record(case, args.seed, args.repeats, args.noise)
        result = discover(x)
        found, expected = set(result["renewal"]), set(truth)
        scores = dict(tp=len(found & expected), fp=len(found - expected),
                      fn=len(expected - found))
        print(case, scores, "closure", result["closure"])
        report["cases"][case] = dict(result, expected=truth, scores=scores)
        np.savez_compressed(args.out / case, readings=x, protocols=list(protocols()),
                            horizons=HORIZONS, channels=CHANNELS)
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

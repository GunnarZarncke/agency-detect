"""Evaluate second-order discovery on fresh seeds and the original six worlds."""
import argparse
import json
from pathlib import Path

from uad_renewal.evaluate import score_recovery
from uad_renewal.recovery import recovery
from uad_renewal.recovery_world import WORLDS, simulate_recovery
from uad_renewal.world import CASES, simulate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/renewal/recovery"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(count_order=["TP", "FP", "FN"], runs={}, original={}, summary={})
    for case in WORLDS:
        for seed in range(3, 23):
            x, truth = simulate_recovery(case, seed)
            protocols = [(w, 2*w) for w in (24, 32, 48, 64)]
            protocols += [(w, 64) for w in (24, 48, 64)]
            for width, horizon in protocols:
                result = recovery(x, width, horizon)
                scores = score_recovery(result, truth)
                report["runs"][f"{case}_{seed}_{width}_{horizon}"] = dict(
                    result, scores=scores, reference=truth)
                row = report["summary"].setdefault(f"{case}_{width}_{horizon}",
                    dict(predictive=[0]*3, causal=[0]*3, no_evidence=0))
                for key, counts in scores.items():
                    row[key] = [a+b for a, b in zip(row[key], counts)]
                row["no_evidence"] += int(not result["evidence"])
    for case in CASES:
        for hidden in (False, True):
            for steps in (4096, 65536):
                raw, _ = simulate(case, steps=steps, hide_activity=hidden)
                report["original"][f"{case}_{hidden}_{steps}"] = recovery(raw)
    for name, row in report["summary"].items():
        print(name, row)
    print("Original traces with scored candidates:",
          sum(bool(r["evidence"]) for r in report["original"].values()))
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

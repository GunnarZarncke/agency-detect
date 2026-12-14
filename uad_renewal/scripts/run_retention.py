"""Evaluate retention and later reuse across variable gaps."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from uad_renewal.retention_discovery import discover_retention
from uad_renewal.retention_world import PROCESSES, retention_trace


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/renewal/retention"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    summary = {}
    with (args.out / "runs.jsonl").open("w") as log:
        for process in PROCESSES:
            rows = []
            for seed in range(1, 21):
                trace, labels = retention_trace(process, seed)
                result = discover_retention(trace)
                result["exact"] = (
                    all(result.get(k) == labels[k] for k in
                        ("period", "start", "memory", "response", "prediction"))
                    and result.get("mask") == labels["inputs"][2]
                    and result.get("lag") == 1
                )
                if process == "informed_twin":
                    learner, _ = retention_trace("learner", seed)
                    result["identical_to_learner"] = bool(np.array_equal(trace, learner))
                rows.append(result)
                log.write(json.dumps(dict(process=process, seed=seed, result=result,
                                          reference=labels)) + "\n")
            stats = dict(status=dict(Counter(r["status"] for r in rows)),
                         exact=sum(r["exact"] for r in rows))
            for metric in ("retention", "reuse", "accuracy"):
                values = [r[metric] for r in rows if r["status"] == "scored"]
                if values:
                    stats[metric] = dict(mean=float(np.mean(values)),
                                         minimum=min(values), maximum=max(values))
            if process == "informed_twin":
                stats["identical_to_learner"] = sum(r["identical_to_learner"] for r in rows)
            summary[process] = stats
    text = json.dumps(summary, indent=2)
    (args.out / "summary.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()

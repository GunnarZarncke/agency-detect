"""Blind versus known-interface recovery of a complete observational path."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from uad_renewal import chain_discovery
from uad_renewal.chain_world import MODES, simulate


def summarize(rows):
    resolved = [r for r in rows if r["status"] == "scored"]
    metrics = ("selected", "gain", "retention", "reuse", "accuracy")
    return dict(
        worlds=len(rows), abstain=len(rows)-len(resolved),
        wrong_selector=sum(not r["correct"]["selector"] for r in resolved),
        role_hits={k: sum(r["correct"][k] for r in rows) for k in chain_discovery.SLOTS},
        all_roles=sum(all(r["correct"].values()) for r in rows),
        detected=sum(r["chain"] for r in rows),
        complete=sum(r["complete"] for r in rows),
        means_scored={k: float(np.mean([r[k] for r in resolved])) for k in metrics}
        if resolved else {},
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/renewal/chain"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    summary = dict(
        observer_sha256=hashlib.sha256(Path(chain_discovery.__file__).read_bytes()).hexdigest(),
        episodes=4096, train=2048, results={})
    with (args.out / "worlds.jsonl").open("w") as f:
        for mode in MODES:
            groups = {"blind": [], "interface": []}
            for seed in range(101, 121):
                x, truth = simulate(seed, mode)
                if mode == "bypass":
                    np.testing.assert_array_equal(x, simulate(seed, "learner")[0])
                interface = {k: v for k, v in truth.items() if k not in ("selector", "memory")}
                for view, known in (("blind", None), ("interface", interface)):
                    row = chain_discovery.discover_chain(x, known)
                    correct = {k: v == row.get(k) for k, v in truth.items()}
                    row.update(seed=seed, mode=mode, view=view, correct=correct,
                               complete=row["chain"] and all(correct.values()))
                    groups[view].append(row)
                    print(json.dumps(row), file=f)
            summary["results"][mode] = {k: summarize(v) for k, v in groups.items()}
            print(mode, summary["results"][mode]["blind"])
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()

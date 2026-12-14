"""Evaluation-only calibration and forecast diagnostics from comparison records."""
import argparse
import json
from pathlib import Path

import numpy as np


def audit(folder):
    grouped = {}
    for path in sorted(folder.glob("*.npy")):
        x = np.load(path)
        cut = 3 * len(x) // 4
        z = (x - x[:cut].mean(0)) / np.maximum(x[:cut].std(0), 1e-10)
        train = z[:cut-1]
        ar = (train * z[1:cut]).sum(0) / ((train**2).sum(0) + 1)
        baseline = ((z[cut+1:] - z[cut:-1] * ar)**2).mean()
        run = json.loads(path.with_suffix(".json").read_text())
        truth = run.pop("reference")
        labels = np.zeros((x.shape[1], x.shape[1]), int)
        for i, j in truth["direct"]:
            labels[i, j] = 1
        mask = ~np.eye(len(labels), dtype=bool)
        for name, result in run.items():
            graph = result["graph"]
            error = z[cut+1:] - z[cut:-1] @ np.asarray(graph["weights"])
            gain = np.asarray(graph["gain"])[mask]
            buckets = np.digitize(gain, [.005, .02, .10])
            grouped.setdefault(name, []).append(
                (path.stem.split("_")[0], buckets, labels[mask],
                 float(1 - (error**2).mean() / baseline), not graph["edges"]))
    summary = {}
    for method, rows in grouped.items():
        seeds = {row[0] for row in rows}
        if len(seeds) < 2:
            raise ValueError("Calibration requires at least two independent seeds")
        counts = np.zeros((4, 2), int)
        errors = []
        for seed in sorted(seeds):
            fit = np.zeros_like(counts)
            for s, bins, y, _, _ in rows:
                if s != seed:
                    np.add.at(fit, (bins, y), 1)
            probability = (fit[:, 1] + 1) / (fit.sum(1) + 2)
            for s, bins, y, _, _ in rows:
                if s == seed:
                    errors.extend((probability[bins] - y)**2)
                    np.add.at(counts, (bins, y), 1)
        summary[method] = dict(mean_skill=float(np.mean([r[3] for r in rows])),
                               empty_graphs=sum(r[4] for r in rows),
                               brier=float(np.mean(errors)), bins=counts.tolist())
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    result = audit(folder)
    (folder / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    for method, row in result.items():
        print(method, row)

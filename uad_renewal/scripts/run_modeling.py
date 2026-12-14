"""Measure transfer and input selection on paired synthetic histories."""
import argparse
from collections import Counter
from itertools import permutations
import json
from pathlib import Path

import numpy as np

from uad_renewal.model_discovery import discover_model
from uad_renewal.model_world import PROCESSES, tables, trace


def observations(x, meta):
    channels = [meta[key] for key in ("inputs", "prediction", "response")]
    return dict(A=discover_model(x, channels=channels),
                B=discover_model(x, external=meta["external"]),
                C=discover_model(x))


def exact(result, meta):
    expected = set(zip(meta["prediction"], meta["response"]))
    return (set(result["inputs"]) == set(meta["inputs"])
            and {(i, j) for i, j, _, _ in result["pairs"]} == expected
            and all(lag == 1 for _, _, lag, _ in result["pairs"])
            and result.get("period") == meta["period"]
            and result.get("start") == meta["start"])


def reference(family):
    """Enumerate possible rules left after any ordered distinct query prefix."""
    outputs = tables(family)
    sizes = []
    for length in range(1, outputs.shape[1]+1):
        counts = set()
        for prefix in permutations(range(outputs.shape[1]), length):
            _, freq = np.unique(outputs[:, prefix], axis=0, return_counts=True)
            counts.update(freq.tolist())
        sizes.append(sorted(counts))
        if counts == {1}:
            break
    return dict(initial=len(outputs), remaining=sizes)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/renewal/modeling"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    families = ("xor", "affine")
    theory = {family: reference(family) for family in families}
    (args.out / "reference.json").write_text(json.dumps(theory, indent=2) + "\n")
    summary = {}
    with (args.out / "runs.jsonl").open("w") as log:
        for family in families:
            for visible in (False, True):
                for process in PROCESSES:
                    results = []
                    for seed in range(1, 21):
                        x, meta = trace(family, process, seed, visible)
                        if process in ("passive", "delayed"):
                            fixed, _ = trace(family, "fixed", seed, visible)
                            identical = np.array_equal(x, fixed)
                        else:
                            identical = None
                        views = observations(x, meta)
                        for row in views.values():
                            row["exact"] = exact(row, meta)
                        results.append(views)
                        log.write(json.dumps(dict(family=family, visible=visible,
                                                  process=process, seed=seed,
                                                  views=views, identical_to_fixed=identical, reference=meta)) + "\n")
                    key = f"{family}_{'visible' if visible else 'implicit'}_{process}"
                    summary[key] = {}
                    for level in "ABC":
                        rows = [r[level] for r in results]
                        stats = dict(status=dict(Counter(r["status"] for r in rows)),
                                     exact=sum(r["exact"] for r in rows))
                        for metric in ("first", "novel", "repeat", "query_gain"):
                            values = [r[metric] for r in rows if r.get(metric) is not None]
                            if values:
                                stats[metric] = dict(n=len(values), mean=float(np.mean(values)))
                        summary[key][level] = stats
                    print(key, [summary[key][k]["status"].get("transfer", 0) for k in "ABC"],
                          summary[key]["C"]["exact"], flush=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()

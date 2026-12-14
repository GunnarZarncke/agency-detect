"""Run step 4c with known interface columns and with a shuffled matrix alone."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from uad_renewal.query_discovery import discover_queries
from uad_renewal.query_world import POLICIES, query_trace


def summarize(rows):
    summary = dict(status=dict(Counter(row["status"] for row in rows)),
                   exact=sum(row["exact"] for row in rows))
    for metric in ("selection", "answer_gain", "preferred_gain", "other_gain",
                   "accuracy", "query_dependence"):
        values = [row[metric] for row in rows if row["status"] == "scored"
                  and row[metric] is not None]
        if values:
            summary[metric] = dict(mean=float(np.mean(values)),
                                   minimum=min(values), maximum=max(values))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/renewal/query_selection"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    summary = {}
    with (args.out / "runs.jsonl").open("w") as log:
        for policy in POLICIES:
            results = {"known": [], "blind": [], "probe_first": []}
            for seed in range(1, 21):
                trace, metadata = query_trace(policy, seed)
                for observer in results:
                    channels = metadata if observer == "known" else None
                    row = discover_queries(trace, channels, probe_first=observer == "probe_first")
                    pair = (metadata["prediction"][0], metadata["response"][0], 1, 0)
                    row["exact"] = (
                        row["pairs"] == [pair]
                        and set(row.get("inputs", [])) == set(metadata["inputs"])
                        and all(row.get(k) == metadata[k] for k in ("start", "period"))
                    )
                    results[observer].append(row)
                    log.write(json.dumps(dict(policy=policy, seed=seed, observer=observer,
                                              result=row, reference=metadata)) + "\n")
            summary[policy] = {view: summarize(rows) for view, rows in results.items()}
    text = json.dumps(summary, indent=2)
    (args.out / "summary.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()

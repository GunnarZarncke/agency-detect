"""Fresh attribution check after detecting many correlated paths."""
import argparse
import json
from pathlib import Path

from uad_renewal.info_search import discover
from uad_renewal.trace_rank import strongest
from uad_renewal.trace_stress import workload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/renewal/info_rank"))
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=False)
    with (out/"runs.jsonl").open("w") as log:
        for seed in range(8401, 8421):
            for h in (0., .75, .95, .99, 1.):
                (x, e), truth = workload(seed, 1024, 16, sharing="both", overlap=h)
                hits, _, _ = discover(x, e)
                winners = strongest(x, hits)
                targets = set(truth)
                print(json.dumps(dict(seed=seed, overlap=h, hits=len(hits),
                                      correct=len(winners & targets),
                                      wrong=len(winners-targets),
                                      unresolved=len(targets)-len(winners))), file=log)

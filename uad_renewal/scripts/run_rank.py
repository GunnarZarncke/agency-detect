"""Fresh paired runs for outcome ranking in correlated service pools."""
import argparse
import json
from pathlib import Path

from uad_renewal.trace_rank import strongest
from uad_renewal.trace_search import scan
from uad_renewal.trace_stress import workload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/renewal/rank"))
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=False)
    with (out/"runs.jsonl").open("w") as log:
        for jobs in (4, 16, 64):
            for n in (256, 1024, 4096):
                for overlap in (.75, .95, .99, 1.):
                    for seed in range(6401, 6406):
                        (x, e), truth = workload(seed, n, jobs, sharing="both", overlap=overlap)
                        hits, count, _ = scan(x, e, indexed=True)
                        winners = strongest(x, hits)
                        expected = set(truth)
                        row = dict(seed=seed, n=n, jobs=jobs, overlap=overlap, candidates=count,
                                   hits=len(hits), available=sum(ids in expected for ids, _ in hits),
                                   correct=len(winners & expected), wrong=len(winners-expected),
                                   unresolved=jobs-len(winners))
                        print(json.dumps(row), file=log, flush=True)


if __name__ == "__main__":
    main()

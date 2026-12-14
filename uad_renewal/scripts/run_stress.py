"""Frozen-observer evaluation. Labels enter only after discovery."""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

from uad_renewal.trace_stress import FORMS, workload
from uad_renewal.trace_search import raw_views, scan


def cases():
    for seed in range(6101, 6106):
        for jobs in (4, 16, 64):
            for sharing in ("private", "mask", "both"):
                yield "width", seed, 1024, dict(jobs=jobs, sharing=sharing)
        for overlap in (0., .25, .5, .65, .75, .9, 1.):
            yield "overlap", seed, 1024, dict(jobs=16, sharing="both", overlap=overlap)
    for seed in range(6201, 6241):
        for n in (128, 512, 2048, 8192):
            for select in (.5, .525, .55, .575, .6, .7, .85, .95, 1.):
                yield "select", seed, n, dict(select=select)
            for reuse in (0., .1, .2, .25, .3, .5, .75, 1.):
                yield "reuse", seed, n, dict(reuse=reuse)
    for seed in range(6301, 6321):
        for form in FORMS:
            for control in ("live", "prior", "random"):
                yield "form", seed, 1024, dict(form=form, control=control)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/renewal/stress"))
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=False)
    with (out/"runs.jsonl").open("w") as log:
        for axis, seed, n, params in cases():
            (x, e), truth = workload(seed, n, **params)
            base = dict(axis=axis, seed=seed, n=n, **params)
            if axis == "form":
                views = raw_views(x, list(e))
                raw = {k: ("exact" if v == truth[0][:3] else "other" if v else "none")
                       for k, v in views.items()}
                print(json.dumps(dict(base, view="raw", raw=raw)), file=log)
            for indexed in (False, True) if axis not in ("select", "reuse") else (False,):
                start = perf_counter()
                hits, count, tested = scan(x, e, indexed)
                ms = 1000*(perf_counter()-start)
                found = {ids for ids, _ in hits}
                targets = set(truth)
                degree = Counter(ids[:5] for ids in found)
                unique = {ids for ids in found if degree[ids[:5]] == 1}
                row = dict(base, view="index" if indexed else "broad", ms=ms,
                           candidates=count, tested=tested, matched=len(found & targets),
                           wrong=len(found-targets), unique=len(unique & targets),
                           unique_wrong=len(unique-targets))
                print(json.dumps(row), file=log)


if __name__ == "__main__":
    main()

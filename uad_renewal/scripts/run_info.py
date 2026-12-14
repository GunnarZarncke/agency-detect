"""Paired frozen and transitive search. All labels stay in the scorer."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from collections import Counter

from uad_renewal.info_search import discover
from uad_renewal.population import population
from uad_renewal.trace_search import scan
from uad_renewal.trace_stress import workload, FORMS, EXTRA_FORMS
from uad_renewal.trace_vm import execute, MODES


def cases():
    for seed in range(8101, 8121):
        for form in FORMS + EXTRA_FORMS:
            for policy in ("live", "prior", "random"):
                x, t = workload(seed, 1024, form=form, control=policy)
                yield "form", seed, form, policy, x, t if policy == "live" else []
        for view in ("standard", "coupled", "perfect", "twin", "routine", "late", "pruned"):
            (v, e), labels, _ = population(seed, **({view: True} if view not in ("standard", "pruned") else {}))
            if view == "pruned":
                used = {i for args in e.values() for i in args}
                e = {j: args for j, args in e.items() if j in used or len(args) != 1}
            modes = ("distributed",) if view == "twin" else ("active", "distributed")
            t = [tuple(labels[m][k] for k in ("b", "sent", "a", "c", "p", "y")) for m in modes]
            yield "population", seed, view, "", (v, e), t
        for n in (64, 128, 256, 512, 1024, 4096, 16384):
            x, t = execute(seed, n, MODES)
            yield "samples", seed, n, "", x, [ids for mode, ids in t if mode in MODES[:3]]
    for seed in range(8201, 8206):
        for jobs in (8, 16, 32, 64, 128, 256):
            for shared in (False, True):
                x, t = execute(seed, 1024, MODES*(jobs//8), shared)
                yield "width", seed, jobs, "shared" if shared else "private", x, [
                    ids for mode, ids in t if mode in MODES[:3]]
        for jobs in (4, 16, 64):
            for overlap in (0., .75, .99, 1.):
                x, t = workload(seed, 1024, jobs, sharing="both", overlap=overlap)
                yield "overlap", seed, jobs, overlap, x, t
    for seed in range(8301, 8341):
        for n in (128, 512, 2048, 8192):
            for axis, levels in (("select", (.5, .525, .55, .575, .6, .7, .85, .95, 1.)),
                                 ("reuse", (0., .1, .2, .25, .3, .5, .75, 1.))):
                for value in levels:
                    x, t = workload(seed, n, **{axis: value})
                    yield axis, seed, n, value, x, t


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/renewal/info"))
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=False)
    methods = [("broad", scan), ("indexed", lambda v, e: scan(v, e, True)), ("info", discover)]
    with (out/"runs.jsonl").open("w") as log:
        for axis, seed, level, variant, trace, truth in cases():
            for method, run in methods[seed % 3:] + methods[:seed % 3]:
                start = perf_counter()
                hits, count, tested = run(*trace)
                ms = (perf_counter()-start)*1000
                found = {ids for ids, _ in hits}
                target = set(truth)
                degree = Counter(ids[2] for ids in found)
                unique = {ids for ids in found if degree[ids[2]] == 1}
                sizes = [len(w) for ids, w in hits if ids in target] if method == "info" else []
                row = dict(axis=axis, level=level, variant=variant, seed=seed, method=method,
                           ms=ms, candidates=count, tested=tested, targets=len(target),
                           exact=len(target & found), extra=len(found-target),
                           unique=len(unique & target), witnesses=sizes)
                print(json.dumps(row), file=log, flush=True)


if __name__ == "__main__":
    main()

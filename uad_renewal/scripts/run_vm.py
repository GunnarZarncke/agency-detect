"""Measure wall time, process peak RSS and localization across fresh VM runs."""
import argparse
import json
from multiprocessing import get_context
from pathlib import Path
import resource
from time import perf_counter

from uad_renewal.trace_vm import execute, MODES
from uad_renewal.trace_search import raw_views, scan


def measure(case):
    kind, modes, n, shared, seed = case
    start = perf_counter()
    (v, e), truth = execute(seed, n, modes, shared)
    ready = perf_counter()
    row = dict(kind=kind, jobs=len(modes), n=n, shared=shared, seed=seed,
               columns=len(e), vm_ms=1000*(ready-start))
    if kind.startswith("raw"):
        result = raw_views(v, list(e))
        end = perf_counter()
        targets = {ids[:3] for mode, ids in truth if mode in MODES[:3]}
        row.update(views={k: int(ids in targets) if ids else None for k, ids in result.items()},
                   correct=len(targets.intersection(result.values())),
                   wrong=len(set(result.values())-targets-{None}), positives=len(targets),
                   mode=modes[0])
    else:
        hits, count, tested = scan(v, e, indexed=kind == "indexed")
        end = perf_counter()
        targets = {ids for mode, ids in truth if mode in MODES[:3]}
        found = {ids for ids, _ in hits}
        row.update(candidates=count, tested=tested, correct=len(targets & found),
                   wrong=len(found-targets), positives=len(targets),
                   by_mode={m: sum(ids in found for mode, ids in truth if m == mode)
                            for m in set(modes)},
                   depths=[d for ids, d in hits if ids in targets])
    row.update(ms=1000*(end-ready), rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    return row


def cases(index_check):
    if index_check:
        for jobs in (8, 16, 32, 64, 128, 256):
            for seed in range(5501, 5506):
                for kind in ("width", "indexed"):
                    yield kind, MODES*(jobs//8), 1024, True, seed
        return
    for n in (64, 128, 256, 512, 1024, 4096, 16384):
        for seed in range(5101, 5121):
            yield "samples", MODES, n, False, seed
    for shared in (False, True):
        for jobs in (8, 16, 32, 64, 128, 256):
            for seed in range(5201, 5206):
                yield "width", MODES*(jobs//8), 1024, shared, seed
    for mode in MODES:
        for seed in range(5301, 5321):
            yield "raw_single", (mode,), 1024, False, seed
    for jobs in (1, 2, 4, 8):
        for seed in range(5401, 5404):
            for kind in ("raw_width", "matched"):
                yield kind, MODES[:jobs], 1024, False, seed


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/renewal/vm"))
    parser.add_argument("--index-check", action="store_true")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    with (out/"runs.jsonl").open("w") as log:
        with get_context("spawn").Pool(1, maxtasksperchild=1) as pool:
            for row in pool.imap(measure, cases(args.index_check)):
                print(json.dumps(row), file=log, flush=True)

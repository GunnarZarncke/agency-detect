"""Score a fixed population observer on fresh rule sequences."""
import argparse
import json
from pathlib import Path

import numpy as np

from uad_renewal.population import population
from uad_renewal.population_search import discover
from uad_renewal.trace_search import raw_views, scan


def evaluate(trace, truth, context, raw=False, flexible=False):
    x, e = trace
    groups, rows = discover(x, e, flexible=flexible)
    hits, _, _ = scan(x, e)
    proposals = raw_views(x, list(e)) if raw else {}
    for mode, t in truth.items():
        matches = [r for r in rows if r["a"] == t["a"]]
        r = matches[0] if len(matches) == 1 else {}
        exact = all(r.get(k) == t[k] for k in ("b", "q", "sent", "a", "c", "p", "y"))
        p, y = x[t["p"]], x[t["y"]]
        cut = len(p)//2
        agreement = (p[cut:] == y[cut:]) == ((p[:cut] == y[:cut]).mean() >= .5)
        ids = tuple(t[k] for k in ("b", "sent", "a", "c", "p", "y"))
        repeat = (context[cut:] == 0) & t["same"][cut:]
        novel = context[cut:] == 1
        yield dict(mode=mode, group=(t["group"] & e.keys()) in groups,
                   repeat_correct=int(t["correct"][cut:][repeat].sum()), repeat_n=int(repeat.sum()),
                   novel_correct=int(t["correct"][cut:][novel].sum()), novel_n=int(novel.sum()),
                   client=set(r.get("client", ())) == (t["client"] & e.keys()),
                   acquisition=all(r.get(k) == t[k] for k in ("q", "sent", "a")),
                   paired=r.get("y") == t["y"], exact=exact,
                   repeat=float(agreement[context[cut:] == 0].mean()),
                   novel=float(agreement[context[cut:] == 1].mean()),
                   baseline=any(h[0][2] == t["a"] for h in hits),
                   baseline_exact=any(h[0] == ids for h in hits),
                   raw=[k for k, v in proposals.items() if v == ids[:3]],
                   result=r)
    yield dict(mode="unassigned", flags=sum(r["flag"] for r in rows
               if r["a"] not in {t["a"] for t in truth.values()}),
               total=sum(r["flag"] for r in rows), baseline_total=len(hits),
               raw_results=proposals)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/renewal/population"))
    parser.add_argument("--followup", action="store_true")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    with (out/"runs.jsonl").open("w") as log:
        start = 7201 if args.followup else 7101
        views = ("standard", "coupled", "perfect", "twin", "pruned")
        if args.followup:
            views += ("routine", "late")
        for seed in range(start, start+20):
            base, truth, context = population(seed)
            for view in views:
                if view in ("standard", "pruned"):
                    trace, labels, c = base, truth, context
                else:
                    trace, labels, c = population(seed, **{view: True})
                if view in ("twin", "routine"):
                    np.testing.assert_array_equal(trace[0], base[0])
                    assert list(trace[1]) == list(base[1])
                    if view == "routine":
                        assert trace[1] == base[1]
                if view == "pruned":
                    x, edges = trace
                    used = {i for args in edges.values() for i in args}
                    trace = x, {j: args for j, args in edges.items() if j in used or len(args) != 1}
                for row in evaluate(trace, labels, c, flexible=args.followup,
                                    raw=view == "standard" and seed <= 7105):
                    print(json.dumps(dict(seed=seed, view=view, **row),
                                     default=lambda v: v.item()), file=log, flush=True)


if __name__ == "__main__":
    main()

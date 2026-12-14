"""Fresh worlds for signal discovery and isolated selection validation."""
import argparse
import json
from pathlib import Path

import numpy as np

from uad_renewal.chain_discovery import discover_chain
from uad_renewal.chain_world import simulate
from uad_renewal.free_discovery import discover, selection
from uad_renewal.free_world import generate


def evaluate(r, truth, period):
    def edge(a, b):
        return any(truth[a] in ids for ids in r["parents"][truth[b]])
    roles = ("branch", "selector", "query", "answer", "memory", "context",
             "prediction", "outcome")
    b, s, q, a, m, c, p, y = (truth[k] for k in roles)
    candidates = r["copies"][q]
    pattern = r.get("pattern", [])
    edges = [edge(*pair.split()) for pair in ("branch selector", "selector query",
             "answer memory", "memory prediction", "context prediction", "prediction outcome")]
    match = pattern[:3] == [b, q, a]
    return dict(period=r["period"] == period, source=candidates == [s],
                wrong=len(candidates) == 1 and s not in candidates,
                graph=all(edges), selected=r["selected"], uniform=r["uniform"],
                localized=r["selected"] and match,
                full=r["selected"] and match and all(edges) and candidates == [s],
                unresolved=not pattern, tied=len(r["alternatives"]) > 1)


def fixed(seed, mode):
    frequencies = {"skew": [.65, .25, .10], "split": [.55, .4, .05]}.get(mode)
    x, _ = simulate(seed, "biased" if frequencies else mode, frequencies=frequencies)
    r = discover_chain(x)
    if r["status"] != "scored":
        return dict(unresolved=True, uniform=False, selected=False, corrected=False), r
    test = x[len(x)//2:]
    gain = np.zeros((3, 3))
    for k, v in r["preference"].items():
        gain[k-1, v-1] = 1
    stats = selection(test[::8, r["branch"]]-1, test[2::8, r["query"]]-1, gain)
    passed = stats["excess"] > .05 and stats["p"] <= .01
    y = test[7::8, r["outcome"]]
    other = (min(r["gain"], r["retention"], r["reuse"]) > .04 and
             r["accuracy"] > np.bincount(y).max()/len(y)+.05 and r["copied"] == 1)
    return dict(unresolved=False, uniform=r["chain"], selected=passed,
                corrected=bool(passed and other)), dict(r, **stats)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/renewal/free"))
    parser.add_argument("--depth-check", action="store_true")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    totals = {}
    with (out/"runs.jsonl").open("w") as log:
        def save(view, mode, seed, metrics, result):
            group = totals.setdefault(view+" "+mode, {})
            for k, v in metrics.items():
                group[k] = group.get(k, 0) + int(v)
            print(json.dumps(dict(view=view, mode=mode, seed=seed, metrics=metrics,
                                  result=result), default=lambda v: v.item()), file=log)

        for mode in () if args.depth_check else ("learner", "biased", "skew", "split", "uniform", "recorder", "bypass"):
            for seed in range(2001, 2041):
                save("fixed", mode, seed, *fixed(seed, mode))
        for mode in ("learner", "biased", "uniform", "recorder", "bypass", "twin",
                     "forged", "map_learner", "map_random", "api_learner", "api_prior",
                     "api_replay", "api_random"):
            start = 4001 if args.depth_check else 3001
            for seed in range(start, start+40):
                x, truth, period = generate(seed, mode)
                views = (("free", False, 2), ("deep", False, 3)) if args.depth_check else (
                    ("free", False, 2), ("relay", True, 2))
                for view, relay, depth in views:
                    r = discover(x, relay, depth)
                    save(view, mode, seed, evaluate(r, truth, period), r)
    (out/"summary.json").write_text(json.dumps(totals, indent=2)+"\n")


if __name__ == "__main__":
    main()

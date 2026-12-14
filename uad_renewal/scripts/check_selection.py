"""Post-hoc comparison with the expected score under permuted test queries."""
import json
from pathlib import Path

import numpy as np

from uad_renewal.chain_world import simulate


def main():
    groups = {}
    for line in Path("results/renewal/chain/worlds.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["view"] != "blind" or r["status"] != "scored":
            continue
        x, _ = simulate(r["seed"], r["mode"])
        test = x[len(x)//2:]
        preferred = np.array([r["preference"][str(b)] for b in test[0::8, r["branch"]]])
        query = test[2::8, r["query"]]
        null = sum((preferred == q).mean() * (query == q).mean() for q in np.unique(query))
        groups.setdefault(r["mode"], []).append(r["selected"]-null)
    for mode, delta in groups.items():
        print(mode, round(np.mean(delta), 5), round(np.std(delta, ddof=1), 5),
              sum(d > .05 for d in delta), len(delta))


if __name__ == "__main__":
    main()

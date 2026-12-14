"""Reproduce the two signal sweeps and the outcome-ranking comparison."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

root = Path("results/renewal")
stress, ranks = ([json.loads(line) for line in (root/path/"runs.jsonl").read_text().splitlines()]
                 for path in ("stress", "rank"))
fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), layout="constrained")
for ax, name, title in zip(axes, ("select", "reuse", "overlap"),
                           ("Query matches target", "Reply used in prediction", "Shared service probability")):
    rows = ([r for r in ranks if r["jobs"] == 64] if name == "overlap"
            else [r for r in stress if r["axis"] == name])
    levels = sorted({r[name] for r in rows})
    for n, color in zip(sorted({r["n"] for r in rows}), ("#be5024", "#1a8173", "#293e97", "#944497")):
        rates = []
        for x in levels:
            group = [r for r in rows if r[name] == x and r["n"] == n]
            rates.append(sum(r["correct"] if name == "overlap" else r["matched"]
                             for r in group)/(len(group)*group[0].get("jobs", 1)))
        ax.plot(levels, rates, "o-", color=color, ms=4, label=f"{n:,}")
    ax.legend(title="Executions", frameon=False, fontsize=8, title_fontsize=8, loc="best")
    ax.set(title=title, ylim=(-.05, 1.05))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", alpha=.2)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Path accepted")
axes[2].set_ylabel("Correct unique pairing")
axes[2].set_xticks([.75, .85, .95, 1])
fig.savefig(root/"stress/scaling.png", dpi=150)

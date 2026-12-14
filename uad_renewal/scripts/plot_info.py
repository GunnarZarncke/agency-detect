"""Optional Matplotlib comparison of breadth, compatibility and collisions."""
import json
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt

from uad_renewal.trace_stress import FORMS

root = Path("results/renewal/info")
rows = [json.loads(line) for line in (root/"runs.jsonl").read_text().splitlines()]
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
for m, label, color in (("indexed", "Indexed", "#747899"), ("broad", "Broad", "#bb551e"),
                        ("info", "Transitive", "#08786c")):
    data = [r for r in rows if r["method"] == m]
    count = sum(r["exact"] for r in data if r["axis"] == "form" and r["level"] in FORMS)
    axes[0].bar(label, count, color=color, width=.62)
    axes[0].text(label, count+5, str(count), ha="center")
    sizes = [8, 16, 32, 64, 128, 256]
    times = [median(r["ms"] for r in data if r["axis"] == "width" and
                    r["level"] == j and r["variant"] == "shared") for j in sizes]
    axes[1].plot(sizes, times, "o-", color=color, label=label)
    levels = [0., .75, .99, 1.]
    extra = [sum(r["extra"] for r in data if r["axis"] == "overlap" and
                 r["level"] == 64 and r["variant"] == h)/320 for h in levels]
    axes[2].plot(["0%", "75%", "99%", "100%"], extra, "o-", color=color)
axes[0].set(title="11 program structures", ylabel="Exact matches out of 220", ylim=(0, 250))
axes[1].set(title="One shared input", xlabel="Jobs", ylabel="Median search time (ms)",
            xscale="log", yscale="log")
axes[1].set_xticks(sizes, sizes)
axes[1].legend(frameon=False)
axes[2].set(title="Both inputs shared, 64 jobs", xlabel="Shared service probability",
            ylabel="Extra links per target")
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.2)
fig.savefig(root/"comparison.png", dpi=160)

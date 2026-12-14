"""Optional Matplotlib summary of both default benchmark outputs."""
import json
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt


root = Path("results/renewal")
def load(name):
    return [json.loads(line) for line in (root/name/"runs.jsonl").read_text().splitlines()]


runs, paired = load("vm"), load("vm_index")
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
jobs = [8, 16, 32, 64, 128, 256]
for kind, color, label in (("width", "#af4826", "Shared input"),
                           ("indexed", "#126961", "Shared input, indexed")):
    groups = [[r["ms"] for r in paired if r["kind"] == kind and r["jobs"] == j] for j in jobs]
    a.fill_between(jobs, list(map(min, groups)), list(map(max, groups)), alpha=.18, color=color)
    a.plot(jobs, list(map(median, groups)), "o-", color=color, label=label)
a.set(xscale="log", yscale="log", xlabel="Jobs at 1,024 executions each",
      ylabel="Search time (ms, log scale)", title="Operand search with one shared input")
a.set_xticks(jobs, jobs)
a.legend(frameon=False)
sizes = [64, 128, 256, 512, 1024, 4096, 16384]
rates = [sum(r["correct"] for r in runs if r["kind"] == "samples" and r["n"] == n)/60
         for n in sizes]
b.plot(sizes, rates, "o-", color="#26589a")
b.set(xscale="log", xlabel="Executions per job", ylabel="Fraction of target paths recovered",
      title="Eight jobs with separate inputs", ylim=(0, 1.08))
b.set_xticks(sizes, sizes, rotation=30)
for ax in (a, b):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.2)
fig.savefig(root/"vm/scaling.png", dpi=160)

"""Selector recovery at fixed disagreement rates, observation lengths and budgets."""
import argparse
import json
from pathlib import Path

import numpy as np

from uad_renewal.selector import bayes_error, infer, relay_batch


def summarize(n, d, budget, strategy, seed, substitution=False):
    metrics = {}
    utility = []
    threshold = budget if substitution else 0
    exact = substitution and strategy == "random"
    for x, sender, source, truth in relay_batch(seed, n, d, budget, strategy,
                                               substitution=substitution):
        predictions = {
            "blind": infer(x, threshold=threshold, exact=exact),
            "message": infer(x, sender, threshold=threshold, exact=exact),
            "provenance": infer(x, sender, source),
            "known": infer(x, sender, threshold=threshold, exact=exact,
                           candidates=truth["proposals"]),
        }
        # A new sample of n proposals per world evaluates the downstream
        # consequence of attributing the choice to the wrong candidate.
        rng = np.random.default_rng(seed + 100000)
        disagreements = (rng.random((len(x), n)) < d).sum(1)
        for name, result in predictions.items():
            row = metrics.setdefault(name, dict(correct=0, wrong=0, abstain=0,
                                                held_disagreements=0, held_correct=0,
                                                held_scored=0))
            correct = result == source
            wrong = (result != source) & (result >= 0)
            row["correct"] += int(correct.sum())
            row["wrong"] += int(wrong.sum())
            row["abstain"] += int((result < 0).sum())
            row["held_disagreements"] += int(disagreements.sum())
            both = (truth["proposals"] == result[:, None]).any(axis=1)
            row["held_scored"] += int(disagreements[both].sum())
            row["held_correct"] += int(disagreements[correct].sum())
        utility.append([truth["useful"].mean(), truth["accuracy"].mean(), truth["altered"].mean()])
    for row in metrics.values():
        row["error_with_fair_guess"] = (row["wrong"] + .5*row["abstain"]) / (
            row["correct"] + row["wrong"] + row["abstain"])
    info, accuracy, altered = np.mean(utility, axis=0)
    return dict(n=n, disagreement=d, budget=budget, strategy=strategy, seed=seed,
                bayes_error=bayes_error(n, d, budget, strategy, substitution),
                altered=float(altered), bits=float(info), accuracy=float(accuracy), views=metrics)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/renewal/selector"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    for substitution, filename in ((False, "summary.json"), (True, "substitution.json")):
        run(args.out / filename, substitution)


def run(path, substitution):
    results = []
    for i, n in enumerate((8, 32, 128, 256, 512)):
        for j, d in enumerate((0., .01, .05, .2, .5)):
            for rate, strategy in ((0., "none"), (.05, "random"), (.05, "targeted"),
                                   (.20, "random"), (.20, "targeted")):
                budget = round(n * rate)
                if rate and not budget:
                    continue
                results.append(summarize(n, d, budget, strategy, 100*i+j, substitution))
    path.write_text(json.dumps(results, indent=2) + "\n")
    for r in results:
        if r["n"] == 256 and r["disagreement"] in (.01, .05, .2):
            print(r["disagreement"], r["strategy"], r["altered"], r["bayes_error"],
                  r["views"]["blind"], r["bits"], r["accuracy"])


if __name__ == "__main__":
    main()

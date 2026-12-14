"""Score transfer and software runs with the fixed chain and event observers."""
import argparse
import json
from pathlib import Path

import numpy as np

from uad_renewal.chain_discovery import discover_chain, SLOTS
from uad_renewal.event_discovery import discover_events
from uad_renewal.software import software_trace, transfer_trace


def telemetry(events, truth):
    scores = {}
    for view in ("messages", "storage", "flow"):
        answers, reads, paths = discover_events(events, view)
        if view == "messages":
            scores["issuer"] = sum(answers.get(a) == i for a, i, *_ in truth)
        elif view == "storage":
            scores["write_read"] = sum(reads.get(r) == w for _, _, w, r, _ in truth)
        else:
            scores["reply_to_output"] = sum(paths[p] == {a} for a, *_, p in truth)
            scores["wrong_links"] = sum(len(paths[p] - {a}) for a, *_, p in truth)
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/renewal/software"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    summary = {}
    with (args.out / "runs.jsonl").open("w") as log:
        for world, generate in (("transfer", transfer_trace), ("software", software_trace)):
            summary[world] = {}
            references = {}
            for policy in ("learner", "prior", "replay", "random"):
                rows = []
                for seed in range(1, 21):
                    x, labels, *extra = generate(seed, policy)
                    result = discover_chain(x)
                    if policy == "learner":
                        references[seed] = x
                    row = dict(scored=result["status"] == "scored", detected=result["chain"],
                               exact=all(result.get(k) == labels[k] for k in SLOTS),
                               twin=np.array_equal(x, references[seed]))
                    if extra:
                        events, truth = extra
                        row.update(telemetry(events, truth))
                        if policy == "prior":
                            _, _, baseline, _ = software_trace(seed, "learner")
                            assert row["twin"] and len(events) == len(baseline)
                            assert all((a.operation, a.actor, a.address, a.message) ==
                                       (b.operation, b.actor, b.address, b.message)
                                       for a, b in zip(events, baseline))
                    log.write(json.dumps(dict(world=world, policy=policy, seed=seed,
                                              result=result, **row)) + "\n")
                    if row["scored"]:
                        row.update({k: result[k] for k in
                                    ("selected", "gain", "retention", "reuse", "accuracy")})
                    rows.append(row)
                totals = {k: sum(int(r[k]) for r in rows) for k in
                          ("scored", "detected", "exact", "twin") + (
                              ("issuer", "write_read", "reply_to_output", "wrong_links")
                              if world == "software" else ())}
                for key in ("selected", "gain", "retention", "reuse", "accuracy"):
                    values = [r[key] for r in rows if key in r]
                    if values:
                        totals[key] = dict(mean=float(np.mean(values)), sd=float(np.std(values)))
                summary[world][policy] = totals
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()

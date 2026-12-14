"""Run 4f, 4g and 4h with fixed episode clocks."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from uad_renewal.event_discovery import discover_events
from uad_renewal.probe_events import shared_run, single_run
from uad_renewal.routing_probes import evaluate_routing, routing_trace


def means(rows):
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


def without_sources(events):
    return [(e.operation, e.actor, e.address, e.message) for e in events]


def attribution(events, truth):
    results = {}
    for view in ("messages", "storage", "flow"):
        answers, reads, paths = discover_events(events, view)
        counts = Counter(exchanges=len(truth))
        accessed = set(reads.values())
        for item in truth:
            answer, output = item["answer"], item["prediction"]
            counts["issuers_correct"] += answers.get(answer) == item["issuer"]
            if view != "messages":
                counts["writes_followed_by_read"] += item["write"] in accessed
            if view == "flow":
                roots = paths.get(output, set())
                expected = {answer} if item["carries"] else set()
                counts["output_paths_exact"] += roots == expected
                counts["output_paths_detected"] += bool(roots)
                counts["cross_actor_paths"] += bool(roots) and (
                    events[output].actor != answers.get(answer))
                for root in roots:
                    counts["wrong_answer_links"] += root not in expected
        results[view] = dict(counts)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/renewal/probe_attribution"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    summary = {"4f": {}, "4g": {}, "4h": {}}
    with (args.out / "runs.jsonl").open("w") as log:
        for process in ("learner", "recorder", "informed", "shadow_read", "scheduled"):
            totals = {view: Counter() for view in ("messages", "storage", "flow")}
            same = 0
            same_without_flow = 0
            for seed in range(1, 21):
                trace, events, truth = single_run(seed, process)
                learner, learner_events, _ = single_run(seed, "learner")
                same_without_flow += int(without_sources(events) == without_sources(learner_events))
                same += int(np.array_equal(trace, learner))
                result = attribution(events, truth)
                for view, scores in result.items():
                    totals[view].update(scores)
                log.write(json.dumps(dict(step="4f", seed=seed, process=process, result=result)) + "\n")
            summary["4f"][process] = dict(totals, signal_twins=same,
                                           event_twins_without_flow=same_without_flow)
        for family in ("binary", "routing"):
            for policy in ("informative", "independent", "effect"):
                rows = []
                scored = 0
                for seed in range(1, 21):
                    data, correct, decoy = routing_trace(family, policy, seed)
                    result = evaluate_routing(data)
                    held = slice(len(data)//2, None)
                    exact = (np.array_equal(np.asarray(result["preference"])[data[held, 0]],
                                            correct[held]) if result["status"] == "scored" else False)
                    if result["status"] == "scored":
                        scored += 1
                        rows.append(dict(exact=int(exact), **{key: result[key] for key in
                                    ("selection", "answer_gain", "accuracy", "effect")}))
                    log.write(json.dumps(dict(step="4g", seed=seed, family=family,
                                              policy=policy, decoy=decoy, exact=bool(exact),
                                              result=result)) + "\n")
                summary["4g"][f"{family}_{policy}"] = dict(scored=scored, **(means(rows) if rows else {}))
        totals = {view: Counter() for view in ("messages", "storage", "flow")}
        for seed in range(1, 21):
            events, truth = shared_run(seed)
            result = attribution(events, truth)
            for view, scores in result.items():
                totals[view].update(scores)
            log.write(json.dumps(dict(step="4h", seed=seed, result=result)) + "\n")
        summary["4h"] = totals
    text = json.dumps(summary, indent=2)
    (args.out / "summary.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()

"""Compare anonymous traces with evaluator-only membership and role labels."""
from collections import defaultdict
from itertools import combinations
import numpy as np
from scipy.optimize import linear_sum_assignment
from learn_agents.learn_agents import TraceSimulationConfig, simulate_known_agent_trace
from agent_spotlight.peel import _sim_config
from agent_spotlight.config import SpotlightConfig
from methods import discover


def worlds(seed):
    for mode in ("noise", "confound"):
        yield mode, _sim_config(SpotlightConfig(seed=seed, T=2000, world_vars=0,
                                                decoy_vars=12, decoy_mode=mode))
    for mode in ("redundant", "rich"):
        yield mode, _sim_config(SpotlightConfig(seed=seed, T=2000, agent_variant_mode=mode,
                                               copies_per_role=3 if mode == "rich" else 2))
    yield "complex", TraceSimulationConfig(seed=seed, T=2000, num_agents=8, copies_per_role=3,
                                           interaction_strength=.05, episodic=False,
                                           agent_variant_mode="complex", decoy_vars=8)


def evaluate(ids, roles, proposals, checks):
    truth = [set(np.flatnonzero(ids == i)) for i in sorted(set(ids)-{-1}) if i >= 0]
    groups = list(map(set, proposals))
    if not groups:
        return np.zeros(6)
    j = np.array([[len(a & b)/len(a | b) for b in groups] for a in truth])
    rows, cols = linear_sum_assignment(-j)
    matches = j[rows, cols]
    def pairs(sets):
        return {pair for s in sets for pair in combinations(sorted(s), 2)}
    p, t = pairs(groups), pairs(truth)
    correct = 0
    for i, h in zip(rows, cols):
        r = checks[proposals[h]][2]
        for role, indices in zip(("sensor", "internal", "action"), (r.sensors, r.internal, r.actions)):
            correct += sum(v in truth[i] and roles[v] == role for v in indices)
    return np.array([len(groups), (j.max(1)>=.3).mean(), matches.sum()/len(truth),
                     (matches>=.5).sum()/len(truth), 2*len(p&t)/(len(p)+len(t)),
                     correct/sum(map(len, truth))])


def main():
    results = defaultdict(list)
    for seed in range(400, 410):
        for name, cfg in worlds(seed):
            run = simulate_known_agent_trace(cfg)
            order = np.random.default_rng(seed).permutation(run.trace.shape[1])
            ids, roles = [np.asarray(run.metadata[k])[order] for k in ("var_agent", "var_role")]
            for length in (500, 2000):
                groups, checks = discover(run.trace[:length, order].astype(float))
                for method, candidates in groups.items():
                    results[name, length, method].append(evaluate(ids, roles, candidates, checks))
        print("completed", seed, flush=True)
    print("world T method count coverage J recall pairF1 roleRecall J_SE")
    for key, scores in results.items():
        print(*key, *np.round(np.mean(scores, axis=0), 3),
              round(float(np.std(np.array(scores)[:, 2], ddof=1)/np.sqrt(len(scores))), 3))


if __name__ == "__main__":
    main()

# Discovering selective modeling

Search binary software traces for selective acquisition of information and its
reuse in a later context. The observer receives values and operand provenance.
It receives no role labels, program boundaries or target paths. This test
does not identify interventions or establish causal effects.

## Run

From the repository root with Python 3.8+ and NumPy:

```sh
python -m pip install -e ./uad_renewal
uad-renewal service --form masked --seed 8000 --runs 3
uad-renewal mixture --modes compact cached replay recorder --shared
uad-renewal population --coupled
python -m unittest discover -s uad_renewal/tests
```

Each line of JSON describes one independently seeded trace. Use
`python -m uad_renewal service --help` for available transformations and controls.
The service workload varies implementation, job count, context sharing,
overlap, selectivity and reuse. Mixture combines programs and negative controls.
Population tests interacting processes and changes in visibility.

## Extend

```python
from uad_renewal import Criteria, discover
from uad_renewal.simulations import service
from uad_renewal.evaluation import evaluate

example = service(seed=8000, n=1024, form="fused")
criteria = Criteria(alpha=0.01)
result = discover(*example.trace, criteria=criteria)
for hit in result.hits:
    print(hit.path, hit.witness)
print(evaluate(example, criteria=criteria))
```

For external observations call `discover(values, edges)` directly. Supply
a binary matrix shaped (registers, independent executions) and a dictionary
mapping register row IDs to tuples of operand IDs in topological insertion
order. Include roots with empty tuples. Numeric order has no significance.
The first half of columns determines candidate fits and the second tests
selection, transfer and reuse. Fix thresholds before evaluating the second half.

For a new synthetic workload, return `Example(Trace(values, edges), targets)`
from a function of seed and sample count. Each target is a
`Path(state, dispatch, reply, context, prediction, outcome)` of row IDs.
Alternatively build a vector program with `Machine.step(op, *registers)`
and call `machine.example(rng, targets)` with original IDs. It permutes IDs,
randomizes bit polarity and remaps targets. See [mixture](src/uad_renewal/simulations/machine.py).
Keep ground truth in the evaluator. Unlabeled traces need only the search API.

## Interpret results

- `candidates` counts structural paths and `tested` counts fits reaching held-out tests.
- A hit reports a physical path and an optional reconstruction witness.
  An empty witness means the bounded reconstruction search found none.
- `matched` and `extra` count exact target paths recovered and other paths accepted.
  `unique` counts matches with only one accepted path for their reply.
- `ranked_correct` and `ranked_extra` report a separate full-sample diagnostic.
  It keeps a unique strongest absolute prediction agreement per five-register
  prefix and abstains on ties. It provides no independent confirmation.
- Service controls with selection at or below chance or zero reuse have no
  positive targets. To measure acceptance across a strength sweep use
  `matched + extra`. Perfect selection may leave insufficient comparison data.

The [paper](../docs/papers/selective-modeling/selective-modeling.tex) describes
the method. Use the [frozen implementation](https://github.com/GunnarZarncke/agency-detect/tree/f738f08010f44b74e814ea9539e49d5440f8cdc5/uad_renewal)
for historical imports, stage-specific scripts, baselines and reproduction.

## Dependency replacement

Run `python -m uad_renewal.benchmark_replacement` for the [passive switch benchmark](../docs/EXPERIMENTS.md#anonymous-dependency-replacement).

## Paired causal probes

See [benchmark and results](../docs/EXPERIMENTS.md#paired-causal-probes) for dependency shifts, predictive reuse, graph recovery and telemetry.

# Observational discovery of organizational renewal

Run from the repository root with NumPy installed.

```bash
PYTHONPATH=uad_renewal/src python uad_renewal/scripts/run_benchmark.py
OPENBLAS_NUM_THREADS=1 PYTHONPATH=uad_renewal/src python uad_renewal/scripts/sweep_noise.py
PYTHONPATH=uad_renewal/src python -m unittest discover -s uad_renewal/tests -v
```

The first command writes raw NPY matrices and a separate report.json under
results/renewal/observational/. Choose a fresh --out directory for a rerun.
Defaults are --seed 42, --steps 4096 and --noise 0.025. Each NPY file can be
analyzed alone with `discover(np.load(path))`. The report includes evaluation
labels and must stay outside inference. The old [matched trial reference](reference/)
is isolated from the package and uses different dynamics.

## Information boundary

Each run is one uninterrupted trajectory after burn-in. Four anonymous binary
processes switch on and off stochastically and load the system. They can look
like interventions. The detector sees their values only in the visible condition.
The hidden condition drops those columns from the same trajectory. All columns
are shuffled together. No names, site IDs, roles, trial boundaries, purpose,
matched pairs, or simulator parameters are supplied. The detector sees each
matrix separately. Only evaluation pairs results or consults the planted links.

The six worlds are a delay line, passive relaxation, common forcing, external
copy replenishment, saturating autocatalysis and a Pando-like donor ring.
Continuous channels represent deviations around equilibrium. The ring models
deficit signaling, donor output, rebuilding and diffusion of a persistent trait.
It has fixed sites and no explicit birth or death. The transfer task therefore
tests predictive propagation of a trait, with no evidence about descendants.

## Blind estimator and interpretations

Fit a one-step vector autoregression with unit ridge penalty after standardizing
on the first half. On the second half compute each predictor's contribution
to each response as the increase in mean squared prediction error when refitting
without that predictor. A rank-one matrix identity implements exact refits.
This changes a statistical model only. No simulated trajectory is modified.
Retain gains above 0.005 standardized variance units. Report the full gains,
weights, directed graph and strongly connected components.

| Target | Observational candidate |
|---|---|
| Continuity | Variable whose own lag adds predictive information |
| Integrated control | Negative feedback cycle of length two to four |
| Renewal | Positive link from one feedback circuit's state into another's rebuilding stage |
| Closure | Strongly connected group of inferred support relations between circuits |
| Transmission | Positive predictive edge between two self-predictive variables |
| Communication | Second edge of a four-stage circuit oriented at its inhibitory edge |

The graph inference is generic. The interpretation imposes a strong prior.
A circuit has the form state → signal → output → rebuilding → state with
only the first edge negative. This matches the positive simulator by design.
Changing signs, sampling rate or mechanism can break the mapping. External
replenishment also creates negative feedback. Delay and shared drivers mimic
transfer. No candidate establishes causal function, agency or a unique boundary.

The [experiment log](../docs/EXPERIMENTS.md#observational-renewal) reports
edge recovery for three proxies. The other three are exploratory diagnostics.

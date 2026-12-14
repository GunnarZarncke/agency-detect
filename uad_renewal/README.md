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

## Three layers and six baselines

The original runner is retained for reproducibility. The comparative experiment
also requires the local agency_detect package and scikit-learn >= 1.2. Run
from the repository root with those dependencies available.

```bash
export OPENBLAS_NUM_THREADS=1 PYTHONPATH=uad_renewal/src:agency_detect/src
python uad_renewal/scripts/compare.py
python uad_renewal/scripts/audit.py results/renewal/comparison
python -m unittest discover -s uad_renewal/tests -v
```

1. **Structure.** baselines.py ranks candidate inputs using anonymous columns.
   structure.py estimates signed predictive graphs, self-dependence and strongly
   connected components. No functional role is assigned here.
2. **Function.** functions.py interprets only the graph. The original signed
   circuit prior is deliberately confined to this layer. All six functional
   proxies are recorded. The three with edge labels are scored.
3. **Evaluation.** evaluate.py receives the planted links alongside the
   predictions. Each run stores the raw matrix separately from the graph,
   functions and evaluation records. audit.py consumes these records offline.
   No calibrated probabilities feed back into selection.

| Estimator | Ranking statistic |
|---|---|
| lagged_mi | Maximum quartile-binned mutual information over forward lags 1–3 |
| gaussian_cmi | Gaussian conditional information given all other present variables |
| ridge | Original one-step held-out ridge deletion gain |
| multiscale | Maximum ridge gain after block averaging at widths 1, 2 and 4 |
| learned | Ridge deletion gain in a learned next-step output subspace of rank floor(p/3), fixed during deletion |
| blanket | Co-membership in an accepted non-environment group from the repository's AgentDetector on quartile bins |

The blanket detector uses its default eight initial clusters and three lags.
It supplies binary group membership, so its score measures usefulness as a
direct-link selector. This benchmark does not assess correctness of blankets.
The learned model is a linear reduced-rank predictor. Neither it nor the
one-step conditional methods cover general nonlinear or long-memory processes.

**Protocol.** Each seed generates six paired visible/hidden trajectories.
Selection sees the first 3072 of 4096 rows. Ridge-based rankings split those
3072 rows in half internally. The common one-step ridge readout fits on all
3072 rows using self and up to three positive-ranked inputs plus cutoff ties.
Deleting one input and measuring held-out error change on the final 1024 rows
produces the graph at the original 0.005 threshold. The final block thus
determines graph selection. Forecast skill uses the fitted readout before
thresholding. A new block would be needed to test the thresholded graph's
forecast skill independently.

**Metrics.** The reference covers direct cross-variable terms in the update
equations with both endpoints observed. Indirect pathways and hidden common
causes can remain predictive. Ranking AP takes the larger directional score
per unordered pair and averages over runs with positives. All runs count for
pooled directed TP/FP/FN. Forecast skill is the mean fractional MSE reduction
relative to independent univariate AR(1) fits on standardized observations.
Empty graphs are reported separately and may reflect abstention or true absence.

The calibration audit bins directed gains at 0.005, 0.02 and 0.10, including
unselected pairs at zero. It predicts each bin's direct-edge frequency using
the other seeds and Laplace smoothing, then reports pooled Brier loss.
Each bin records [negative, positive] counts. Shared mechanisms across folds
limit this to calibration within the simulator family. See the
[comparison results](../docs/EXPERIMENTS.md#observational-structure-baselines).

## Step 3 — maintained predictive relationships

Use this estimator for observational recovery. The earlier signed circuit
model remains a reproducible baseline. Neither the edge screen nor the new
functional test requires that circuit. From the repository root run

```bash
export OPENBLAS_NUM_THREADS=1 PYTHONPATH=uad_renewal/src:agency_detect/src
python uad_renewal/scripts/run_recovery.py --out results/renewal/recovery_horizons
python -m unittest discover -s uad_renewal/tests -v
```

For any sufficiently long finite anonymous time-by-variable matrix X use

```python
from uad_renewal.recovery import recovery

result = recovery(X, width=32, horizon=64)
```

A selected triple [k, i, j] means that observing k helps forecast a rebound
of the lagged i → j relationship. The horizon is the distance between block
starts, in samples. No intervention times or site labels enter inference.

1. Screen directed pairs with first-half conditional ridge gain above 0.01.
   Within each block compute D as the squared partial correlation between
   i at t and j at t+1 conditional on all other columns at t.
2. Let H be the training 80th percentile of D. After D reaches 0.8 H, take
   the first drop below 0.45 H. Reset at the split. Require H >= 0.25 and
   at least 24 qualifying events in each half. Unresolved rows record the
   pair and event counts. Pairs failing the initial screen are omitted.
3. Forecast future D minus current D with ridge regression (penalty 5)
   using three current/past strength estimates and current block means.
   Fit only on training events whose outcomes are also in that half.
4. For each third variable k, refit without its mean. Test gain is the
   average increase in squared error. Require gain above 0.005 and three
   nominal standard errors, a positive average rebound and lower error
   than a history-only model. These are exploratory filters. Events may
   be dependent, and searching many triples and scales introduces selection
   bias. The standard errors do not establish significance.

The synthetic pair switches between independent unit Gaussian observations
and a lagged correlation of 0.9 with unchanged marginal variance. Each step
has a 0.008 breakdown hazard while intact. During failure a 40-sample pulse
starts with hazard 0.018. In repair the switch enables restoration at the
pulse end. In common an upstream timer drives both switch and restoration.
The two causal models generate identical arrays. In passive, restoration
has a separate 0.011 hazard. Stable has no breakdown. Hidden omits the switch.
The first three seeds were used for development. The report scores seeds
3–22, with paired controls, and rechecks the original six worlds separately.
See [results](../docs/EXPERIMENTS.md#maintained-predictive-relationships).

## Steps 4a and 4b — transfer to unseen inputs

Run from the repository root with NumPy. Use a fresh output directory.

```bash
OPENBLAS_NUM_THREADS=1 PYTHONPATH=uad_renewal/src python uad_renewal/scripts/run_modeling.py --out results/renewal/model_transfer
```

The runner writes summary.json, individual runs.jsonl with evaluation metadata,
and reference.json with exact ambiguity counts. For a single blind analysis use

```python
from uad_renewal.model_world import trace
from uad_renewal.model_discovery import discover_model

x, reference = trace("affine", "adaptive", seed=5)
result = discover_model(x)
```

Each 12-tick episode draws a rule from a shuffled enumeration. There are 12
passes through the rule set. Inputs and proposed outputs occur at t. The
environment's answer arrives at t+1. A process may use that answer before
emitting its next input. Each trace starts at a random offset and contains
shuffled individual bits for inputs, delayed answers, proposed outputs, table
contents before each update and independent background. Visible runs include
rule bits. The process code, query scheduler, validity flags, routing and
random generator are outside the observation. No cost or intervention labels
enter discovery. A new episode resets the table to random bits.

In 4a a single observation determines a three-bit XOR mask. In 4b each of
the 64 two-bit affine maps over GF(2) has four corners whose outputs XOR to
zero. Any three distinct answers suffice to reconstruct the missing one.
The fixed process preselects distinct probes. The adaptive process selects
the previous answer modulo the number of unqueried options as an index into
their sorted list. Only 4b offers a second probe. Later inputs are random.

Random and scanner processes guess throughout, with random and scheduled
initial inputs respectively. The recorder writes the same table as the fixed
learner and guesses throughout. Lookup guesses on unseen inputs. The passive
learner receives the fixed schedule externally. Informed processes access
the rule directly, either immediately or after matching the learner's initial
guesses and table writes. The latter is the delayed control.

### Observer access

- A supplies input bits and paired prediction and response bits with lag one.
- B supplies the external set, which includes inputs, responses, two distractors
  and any exposed rule bits. It restricts the search to outward predictions
  and external context keys.
- C receives the binary matrix alone. It searches both directions.

B and C select disjoint bit pairs at lags 1–3, permitting inversion. Absolute
lagged correlation must exceed simultaneous correlation by 0.20. Retain
pairs within 80% of the strongest correlation at its lag. On the first half
all observers infer a period (5–18 ticks) from variance in phase agreement,
align to its steepest drop and split the profile at maximum between-group
variance. Perfect agreement throughout training is reported separately.
B and C look for a short key of up to three bits whose repeated values within
episodes always yield the same answer, requiring over 5% pair coverage.

Freeze these choices for the second half. Count whole-word matches on first
occurrences of inputs after the inferred split. Transfer requires 24 such
observations, accuracy at least 65% and at least 30 percentage points above
early accuracy. Repeated inputs are reported separately. Query gain compares
held-out second-input accuracy of empirical mode predictors using the first
input with and without the first answer. These thresholds are exploratory.

The estimator assumes a short lag, recurring episodes, a deterministic key
and directly comparable bit encodings. It observes transfer in emitted
predictions. It does not infer a full boundary, recover the learned algorithm
or establish which registers caused a prediction. See the [experiment
log](../docs/EXPERIMENTS.md#transfer-to-unseen-inputs).

## Step 4c — selection of informative queries

Run the benchmark from the repository root with NumPy and a fresh output directory.

```bash
OPENBLAS_NUM_THREADS=1 PYTHONPATH=uad_renewal/src python uad_renewal/scripts/run_queries.py --out results/renewal/query_selection
```

The first query reveals a fair bit that determines which of two second
queries reveals a separate hidden bit. The other second query always returns
zero. Later inputs mask the hidden bit with a fresh visible bit. The process
predicts these later outcomes from what it learned in the first two ticks,
without updating from the later answers. The three policies favor the
informative query, choose either query independently, or favor the
uninformative query. Ten percent of each directed policy's choices go
against its preference, giving the observer examples from both query arms.
All three use two acquisition queries per episode.

The observer receives shuffled bits. The known-channel variant also receives
the three input columns and the prediction–answer pair. Both variants infer
period, offset and the transition from acquisition to prediction using the
first half. The blind variant also infers the columns and lag. The 4c
scorer expects a two-query phase and evaluates the first subsequent
prediction. It abstains if the inferred split is incompatible.

Within each first-answer branch, compare empirical forecasts of the later
answer with and without the second answer. Both forecasts condition on the
chosen query and the later input. The first half determines which query has
the greater log-loss improvement. The second half measures how often the
process selects that query, the realized log-loss improvement and the
process's own prediction accuracy. The rule table is absent from inference.
The [experiment log](../docs/EXPERIMENTS.md#selection-of-informative-queries)
reports abstentions separately.

## Steps 4d and 4e — discovering the exchange and testing retention

```bash
OPENBLAS_NUM_THREADS=1 PYTHONPATH=uad_renewal/src python uad_renewal/scripts/run_queries.py --out results/renewal/query_interface_final
OPENBLAS_NUM_THREADS=1 PYTHONPATH=uad_renewal/src python uad_renewal/scripts/run_retention.py --out results/renewal/retention
```

The 4d observer looks for a recurring pair of query bits with a constant,
variable, then constant phase pattern. It searches lags 1–3 for an answer
whose second-probe distribution varies with the first answer and the next
query. It takes the earliest lag with sufficient contrast. This stage uses
no prediction–answer match. It then finds the audit mask and emitted
prediction by checking for within-episode consistency after XOR decoding,
without comparing the prediction with the true answer. All choices use the
first half of the trace before scoring on the second.

The 4e trace lengthens the episode to 16 ticks. The first audit starts at
a random tick from 5 through 10, marked by the mask's first activation.
The delayed answer channel carries no new hidden-bit information from
the end of probing to the audit. The estimator looks for a state immediately
before the audit that improves a forecast of the earlier probe answer,
conditional on the probe history and the same column at the first response.
It then measures whether that state improves forecasts of the emitted
prediction on the second audit input, whose mask is independently sampled.
Both scores are held-out binary log-loss reductions in bits. The recorder
stores the same answer but uses an independent guess. The informed twin
stores the same answer and computes the same predictions from prior knowledge
and the choice of query, bypassing the observed memory.

These estimators assume a repeated probe schedule, binary channels and a
simple bit encoding for the later input. The first nonzero mask acts as an
observable audit cue. See the [experiment log](../docs/EXPERIMENTS.md#interface-discovery-and-retention-across-delays).

## Steps 4f–4h — attribution, held-out routing and shared service

```bash
OPENBLAS_NUM_THREADS=1 PYTHONPATH=uad_renewal/src python uad_renewal/scripts/run_probe_attribution.py --out results/renewal/probe_attribution_final
```

The runner writes per-seed scores and a summary. All conditions keep a fixed
episode clock. Steps 4f and 4h give the observer an ordered event stream, with
no episode markers or actor role labels.

- **4f** reuses 4e signal traces and adds synthetic event records compatible
  with the generating processes. Messages carry anonymous endpoints and a
  transaction ID. Storage adds addresses for reads and writes. The final
  view adds logged source event IDs for writes and sends. A shadow-read
  control consults the learner's register while taking its output from another
  source. The scheduled control changes the sending endpoint while preserving
  the signals. Issuance identifies the sending endpoint alone.
- **4g** evaluates a held-out three-route parity mechanism with the same
  scoring procedure used on the binary development family. Ordered acquisition
  and audit slots and logical channels are supplied in both families. The
  method estimates probabilities on the first half of each trace and freezes
  them for the second half. The decoy yields a random answer and reliably
  advances a separate state by two steps. The state shift is for evaluation.
- **4h** interleaves probes from two endpoints to the same service. Some
  answers travel through a recorder to the other endpoint. The observer
  reconstructs dependencies from matching transaction IDs, latest writes,
  and logged source IDs. Actor identities are opaque but stable and the
  simulator's group memberships and roles are absent. The flow view observes
  direct dependencies supplied by logging and computes transitive paths.

See the [experiment log](../docs/EXPERIMENTS.md#attribution-routing-and-a-shared-service)
for counts, comparisons and limitations.

### Selector, chain and software transfer

See the [relay bound](SELECTOR_BOUND.md) and [run log](../docs/EXPERIMENTS.md#relay-selection-and-model-use).
The three scripts run_selector.py, run_chain.py and run_software.py use
anonymous synchronized signals as the primary view. They assume a protocol
and compare against more informative views separately. check_selection.py
is a post-hoc diagnostic for the biased-query control. No observer intervenes.

### Discovery without assigned slots

[Free search and selection controls](../docs/EXPERIMENTS.md#discovery-without-assigned-slots)
compare the original observer with a new periodic signal search.
`free_discovery.discover(raw)` returns a predictive graph, compatible copies,
tied information patterns and a held-out selection test. It accepts pulse trains
with a stable period, aligned start, idle zero and categories 1–3. No telemetry
or channel labels are required. The optional relay and depth assumptions
restrict the candidate set. See [identifiability](IDENTIFIABILITY.md) for what
can be inferred from software traces.

### Software scaling

[VM experiments](../docs/EXPERIMENTS.md#software-execution-and-scaling)
compare signal search across six representations with a separate observer
using recorded operands. The interpreter executes batched binary programs.
The observers receive no job IDs, policy labels or experiment flags.

[Scaling stress tests](../docs/EXPERIMENTS.md#scaling-under-shared-data-weak-signals-and-alternative-programs)
use run_stress.py and run_rank.py to separate coverage, false links and
unresolved pairings on correlated jobs and equivalent programs.

[Joint population experiment](../docs/EXPERIMENTS.md#joint-discovery-in-a-population-of-processes)
uses run_population.py to compare eight interleaved workflows, shared
inputs, record pruning, perfect selection and observational twins.

[Provenance-constrained information search](../docs/EXPERIMENTS.md#provenance-constrained-information-dependency-search)
uses info_search.discover to return physical register paths and optional
one- or two-operand reconstruction witnesses. Run run_info.py and
run_info_rank.py for paired sweeps and the outcome-ranking diagnostic.

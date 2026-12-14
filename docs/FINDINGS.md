# Research findings (interpretation)

**Run log:** [`EXPERIMENTS.md`](EXPERIMENTS.md) (E0 onward)  
**Artifacts:** [`results/README.md`](../results/README.md)  
**Pre–E0 core detector:** `agency_detect/` (see EXPERIMENTS.md § work before this log)

This file is the **interpretation layer** for the **latent-UAD / telemetry-sim line (E0–E8)**—environment vs representation vs validation, decoys, failure modes. For E9+ (spotlight, hierarchy, amortized, externals), conclusions live in EXPERIMENTS sections and [`conversations/`](conversations/README.md). Renamed from `learn_agents_debug_findings.md` (2026-06-04) because it is repo-wide methodology, not a `learn_agents/` package doc.

---

## Goal

Determine whether failures in latent agent discovery come from (1) the simulated environment, (2) the learned representation, or (3) the candidate / validation pipeline.

The latent model is a **candidate proposer**, not a final agent identifier. Primary metrics: **Recall@K** (true agents in top candidates) and post-UAD precision/recall.

---

## Methodological constraints

1. **No variable names for S/A/I classification** — names/metadata only for scoring (`agency_detect/markov_blanket.py` uses MI-only roles).
2. **No fixed agent count for MI init** (from E7) — `mi_partition_search()` sweeps K via MDL (λ=0.02); legacy fixed K = `num_agents` available via `--mi-fixed-k-agents`.
3. **Strict UAD is falsification**, not sole success criterion — high `strict_count` with low precision observed at 8 agents.
4. **The random-partition contrast needs a densely-coupled background to be informative** (E20). Low blanket loss `I(I_{t+1};E_{t+1}|S,A)≈0` is achieved by *both* a true autonomous subsystem *and* a fully disconnected/isolated noise variable. The contrast (candidate vs random same-size cuts) only discriminates when most surrounding variables are mutually coupled, so random cuts leak (high loss) while the blanket stays low — the regime of a real brain. In a substrate with many independent variables, random cuts also score low and the contrast collapses (observed directly on synthetic toys: an isolated decoy scores as "blanket-like" as the agent). Practical consequence: a blanket score must be paired with a **predictive-coupling / internal-dynamics term** so disconnected sets cannot pass on low CMI alone. **Caveat on that companion term (E20):** a *naive* self-prediction R² (predict `C_{t+1}` from `C_t`) is the wrong term — it rewards **redundancy**, so a shared-latent block out-scores a genuine controller (verified on synthetic). Use **conditional internal autonomy `I(C_{t+1}; C_t | E_t)`** instead (self-prediction *beyond* the environment): synthetic controller ≈0.70 vs redundant block ≈0.01. The agent signature is then **low blanket loss AND high conditional autonomy**. Empirically (E20 worm cohort) the two are often *anti-located* — coupled subsystems leak — so the "agent corner" can be nearly empty even when each axis individually has occupants.

---

## Consolidated conclusions

### Environment vs algorithm

- Gaussian oracle ε-blankets are strong (sep. ratio ~0.04–0.11 at 3/8 agents).
- Raw lagged-MI clustering recovers **all 8 agents** (J=1.0) with 0% decoys before any neural model.
- Failures are **not** missing simulator structure.

### Representation (latent slots)

- Slots are **temporally stable** (cross-chunk cosine ~0.99) but **mix agents** (purity ~0.26–0.43 at 8 agents).
- Baseline slot R@30 drops below 0.5 at **≥7 agents** (clean regime).
- **MI refine** transfers MI partition into slots → R@30 **1.0 at 8 agents** when MI recall is 1.0.

### Validation & search

- Initial strict UAD failures were partly **role classifier** issues (later fixed without names).
- ε-only candidate adapt **shrinks** sets; **MDL penalty** helps size/recall, hurts precision.
- Post-UAD precision ~0.16 at 8 agents with many false strict survivors.

### Decoys (E5–E7)

| Regime | MI breaks | Refine helps? | Mechanism |
|--------|-----------|---------------|-----------|
| 0% decoys | never (1–12 agents) | yes → ~12 agents | slot learning without init |
| 20% decoys | ≥2 agents | only if MI OK | MI partition corruption |
| 70% decoys | ≥2 agents | no | SNR / decoy-dominated trace |

Decoys **steal MI clusters** and **pollute candidates** (~30% decoy vars at 20%); they do not usually **pass as agents** but break partition discovery. **Confound/AR(1) decoys** correlate and are “shouty” in MI; **i.i.d. noise** is milder. **Variable K** fixes many cases where fixed K = num_agents failed.

**Why 8 looked better than 3 early on:** incomparable runs (8 agents clean vs 3 agents + ~25% decoys).

---

## Failure-mode diagram

```
Environment OK (oracle separability)
        │
        ├─ 0% decoys: MI perfect → refine fixes slots up to ~12 agents
        │
        ├─ 20% decoys: MI breaks first → refine capped by MI
        │              latent baseline can still show high R@30 while MI broken
        │
        └─ 70% decoys: total collapse (multi-agent)
```

---

## Open work (see also EXPERIMENTS.md — open experiments, E14–E16)

1. ~~**Step-2 K selection**~~ — implemented (`mi_k_selection=downstream` default).
2. ~~**Background factorization**~~ — rank-1 PCA before MI (default on in refine).
3. ~~**Precursor gates**~~ — persistence + contingency; used in K scoring and candidate filter.
4. Decoy mechanism ablation completion (E7 full sweep with `refine_downstream_k` column).
5. Decoy-only cluster UAD audit (P4).

---

## Reproduce (common commands)

```bash
# Debug protocol
.venv/bin/python scripts/learn_agents/debug_learn_agents_protocol.py \
  --num-agents 8 --num-slots 24 --epochs 50 --T 4000 --seed 1 \
  --output-json results/learn_agents/debug_protocol/debug_protocol_8agents_v3.json

# Candidate eval + MI refine (variable K default)
.venv/bin/python scripts/learn_agents/evaluate_latent_candidates_with_uad.py \
  --num-agents 8 --mi-refine --no-adapt-blankets \
  --output-json results/learn_agents/candidate_uad/candidate_uad_eval_8agents_mi_refine.json

# Agent-count sweep
.venv/bin/python scripts/learn_agents/learn_agents_agent_count_sweep.py \
  --min-agents 1 --max-agents 12 --output-json results/learn_agents/agent_count/agent_count_sweep.json

# Decoy ablation
.venv/bin/python scripts/decoys/decoy_ablation_sweep.py \
  --output-json results/decoys/ablation/decoy_ablation_sweep.json
```

---

## Code map

| Component | Path |
|-----------|------|
| Simulator, MI search, refine | `learn_agents/learn_agents.py` |
| Debug protocol | `scripts/learn_agents/debug_learn_agents_protocol.py` |
| Candidate eval | `scripts/learn_agents/evaluate_latent_candidates_with_uad.py` |
| Agent-count sweep | `scripts/learn_agents/learn_agents_agent_count_sweep.py` |
| Decoy ablation | `scripts/decoys/decoy_ablation_sweep.py` |

## Observational recovery of predictive relationships

The step-3 experiment in [uad_renewal](../uad_renewal/README.md#step-3--maintained-predictive-relationships)
asks whether an anonymous process predicts the recovery of a predictive
relationship after it weakens. In the synthetic repair world, a link between
two observed variables temporarily disappears, then returns after an observed
binary process becomes active. Inference uses only the shuffled time series.
Simulator labels enter only in evaluation.

Across 20 fresh seeds, width 32 and forecast horizon 64 detected the planted
predictor in 15 runs (75%, Wilson 95% interval 53–89%). It selected no
predictors in 20 passive-recovery, 20 stable-link, or 20 hidden-switch runs.
The common-cause world produced exactly the same observations as the repair
world and therefore the same 15 detections. Predictive evidence alone cannot
attribute restoration to the observed process. For the 20 detected repair
traces, adding current variables to a model using only relationship-strength
history reduced mean held-out MSE from 0.1138 to 0.0826. Across widths 24,
32, 48 and 64, detection counts at fixed horizon 64 were 9, 15, 13 and 13
out of 20. The original six worlds yielded no positive recovery predictions,
including the Pando-like network with persistent but fixed feedback.

### Limitations

- This is a designed Gaussian toy with a single target relationship, an
  observed binary process and a fixed repair pulse. It tests a narrow
  hypothesis, not discovery of experimentation in arbitrary systems.
- The positive rule is known to the simulator. The estimated local squared
  partial correlation and event thresholds (0.8 and 0.45 of the training
  80th percentile) are choices that need robustness checks across encodings,
  nonlinear relations, sampling rates and noise.
- Screening uses first-half data, while event forecasting uses deterioration
  events from both halves. Event counts, dependence and selection across many
  triples make the reported standard errors optimistic. The 3-SE rule is a
  screening heuristic, not a calibrated significance test. The 20 seeds use
  the same mechanism, so they do not measure generalization to new mechanisms.
- A hidden common cause can generate precisely the same observations as
  genuine repair. No observational statistic can separate models with
  identical data distributions. Calling the detected predictor a cause or an
  experimenter would exceed the evidence.
- The switch is a visible variable in one condition and omitted in another.
  Its semantics are never provided to the detector, but the variable's
  association with recovery makes it a strong predictive feature. Results do
  not establish that the subsystem selected the activity for its information
  value or learned from its consequences.
- The estimator requires enough repeated drops and at least 24 qualifying
  events in each half. It abstains on shorter records and can miss real
  maintenance when transitions are rare, irregular or gradual.
- The original observational baseline's signed four-stage motif and the
  second-order recovery estimator are separate hypotheses. A null result on
  the original six worlds does not show that they lack agency or maintenance.
  It shows that this recovery criterion did not fire on those traces.
- No real-world data, uncertainty calibration, search-corrected error rates
  or independent replication have been established.

The next useful tests are to vary the repair mechanism while keeping the
functional question fixed, compare event definitions and thresholds on
development data, and evaluate once on held-out mechanisms. Causal attribution
should remain explicitly unresolved whenever observationally equivalent
common-cause models are available.

## Modeling and transfer in small computational processes

The 4a/4b experiments in the [transfer log](EXPERIMENTS.md#transfer-to-unseen-inputs)
test whether anonymous observations reveal a learned predictive correspondence.
They use eight XOR masks and 64 affine maps over two-bit vectors. The detector
recovers the paired bit relationships, timing and input context on transfer
traces. Across 20 seeds per condition, it detects transfer in 20/20 passive,
fixed, adaptive and delayed-informed traces for both tasks. It detects none in
random, scanning, recording, lookup or immediately informed controls. These
counts were unchanged when rule bits were exposed or omitted and across
observer access levels A, B and C.

The result demonstrates a narrow signature of **using information that
supports predictions on unseen inputs**. It does not show that the system
acquired the information through experimentation. Passive and active learners
can have exactly equal observations, as can a learner and a previously
informed system that delays use of its knowledge. In the affine task,
adaptive and fixed query sequences reduce the compatible rule set identically
from 64 to 16 to 4 to 1. Response dependent query choice is detectable, but
this environment gives it no information advantage.

### Limitations

- The environment is deterministic, tiny and deliberately structured. It
  uses bitwise functions with short periods and recurring episodes. The
  discovery procedure assumes binary variables, short lags, repeated contexts
  and near-exact bit correspondence.
- The positive process and transfer threshold are known by construction.
  The result does not establish robustness to noisy responses, changing rules,
  distributed encodings, nonlinear representations or long delays.
- Multiple bits are analyzed as candidate variables although they encode
  compact vector functions. Correctly recovering bit correspondences does not
  by itself establish the system's internal representation of a vector rule.
- Exact observational twins prove a specific attribution limit. They do not
  show that all realistic experimental learners are observationally
  indistinguishable. They do show that this dataset cannot identify who chose
  the query or whether knowledge was learned, supplied externally or present
  beforehand.
- Query adaptation is not evidence of information seeking. Since the affine
  queries provide equal expected information under the uniform rule prior,
  the adaptive schedule has no acquisition advantage in this benchmark.
- The control comparison and thresholds are part of the simulator design.
  Twenty seeds per cell measure variation within these rules, not generality
  across mechanisms. No real AI traces have been evaluated.

A useful next test should make query informativeness depend on previous
responses. It should retain paired processes with equal observable traces
where attribution is impossible, while introducing other processes whose
query choices predictably reduce the remaining set of possible rules.
The aim would be to detect this functional difference without supplying the
rule family, variable roles or information objective to inference.

## Selection of informative queries

Step 4c makes the value of the second query depend on the first answer.
The first answer identifies which of two queries reveals an independent
hidden bit. Every policy makes two acquisition queries per episode. The
observer estimates the second answer's contribution to forecasting a later
outcome conditional on the first answer, the chosen query and the later input.
It learns which query to favor on the first half of each trace and measures
how often the process selects it on the second half.

With the channels supplied, the informative, independent and uninformative
policies chose the more informative query in 89.9%, 49.6% and 10.2% of
episodes, respectively, averaged over scored runs. Their later prediction
accuracies were 94.9%, 74.4% and 55.0%. The informative and uninformative
policies changed their query frequencies by roughly 80 percentage points
between first-answer branches. The forecasting measure distinguishes them
because their choices expose different amounts of information.

With shuffled bits alone, the observer scored all 20 informative runs and
all 20 independent runs, recovering the correct channels and alignment.
It abstained on all 20 uninformative runs because it could not establish the
prediction–answer correspondence. With known channels it scored 18 of those
runs, so the uninformative scores summarize those 18. The distinction between
the two response-dependent policies still depends on supplied channels.
An abstention supplies no estimate of the query policy.

These results establish a behavioral signature of selecting informative
queries in this simulator. The traces leave open whether the process learned
the selection rule, followed a supplied rule, or represented the value of
information. The estimator relies on periodic episodes, directly comparable
bits, a two-query acquisition phase and repeated observations of both choices
within each branch. The bench provides that overlap by occasionally choosing
against the policy's preference. [Protocol and full results](EXPERIMENTS.md#selection-of-informative-queries)

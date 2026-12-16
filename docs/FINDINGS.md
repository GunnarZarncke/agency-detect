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

## Selective modeling

Binary execution traces with operand provenance can reveal selective acquisition
and later reuse. Shared information can admit several outcome assignments, and
deterministic choice can remove the comparison needed to estimate selectivity.
See the [paper](papers/selective-modeling/selective-modeling.tex) and
[frozen results](https://github.com/GunnarZarncke/agency-detect/blob/f738f08010f44b74e814ea9539e49d5440f8cdc5/docs/FINDINGS.md).

## Dependency replacement and causal interpretation

At 4,096 executions per seed, values alone recovered the live switch in
100/100 seeds. Operand provenance associated the reply. A passive table read
left X equal to D and produced no switch. Independent random queries replaced
D but received zero modeling endorsements. Flipping the reply on replacements
failed stability every time. Duplicating the gate as an unused operand produced
two candidate IDs even with provenance. The episode masks agreed.

With a 65% override rate the minority rule inverted every mask. Orienting
by selective modeling recovered all 100 frequent cases but only 89 ordinary
cases (52 at 1,024 executions). This assumes the modeling source is the
override. A routinely modeled input interrupted by an unrelated disturbance
could reverse that inference. A deterministic binary switch with both sources
visible is an especially favorable target.

In the endogenous case exploration uses a hidden fair bit U and response
probability is .1 + .3X + .5U. During replacement the expected contrast
is .3 + .5(.3) = .45 despite a causal effect of .30. Stability passed
66/100 times because the population shift per input is only .075.

In the shadow case the service accepts X but uses a hidden duplicate
computed from the same gate and sources. Every observed value and operand
edge matches the live program by construction. Forcing X alone changes
only the live response. Any passive statistic has the same distribution
under both programs. This ambiguity relies on telemetry recording supplied
operands without guaranteeing functional use or visibility of hidden inputs.

See [protocol and results](EXPERIMENTS.md#anonymous-dependency-replacement).

## Paired causal probes

[Design, commands and full results](EXPERIMENTS.md#paired-causal-probes)

- **A.** With control provenance all five active selective forms recovered
  all five registers and enabled episodes across 300 ports each. Passive
  yielded no detections. Values-only clamp F1 fell to .665 despite correct
  registers. A correlated split can look like a second enable.
- **C.** On causal ports selective hard probes raised masked prediction
  accuracy from .6601 to .7551 (paired difference .0950, SE .0007).
  Random requests gained .0002. Replay exactly matched selective performance.
  The state-only predictor reached .8002 either way. The selective program
  copies replies even when the requested input differs from the later target.
  It can improve on itself while losing to a simple prior. No intent or
  necessity of experimentation follows.
- **D.** With control provenance, shift-based graph recovery was 150/150
  on hard, 148/150 on partial, 144/150 on clamp and 150/150 on distributed,
  with remaining cases abstentions. Requiring modeling evidence reduced
  correct fractions to .993, .560, .400 and .740. Under one-sided hidden
  assignment bias both the shift rule and the label oracle got 50 right,
  50 wrong and abstained on 50. Joint got 50 right, 24 wrong and abstained
  on 76. Modeling filtered some errors without recovering further graphs.
  Under pervasive endogeneity the control-constrained shift rule abstained
  throughout because even inactive requests tracked natural inputs.
- **F.** Operand views accepted the exact replay path on 99/100 causal
  ports. Read telemetry removed every such hit while retaining 99/100
  live hits. Omitting control edges suppressed all branch switch detections,
  even though values alone sufficed. Incomplete provenance used as a hard
  constraint can reduce recovery.

The key open problem is recognizing when request variation is valid evidence.
These results rely on paired opposite probes, strong effects, a restricted
graph family and visible ordinary inputs. They do not establish causal
identification in arbitrary programs or agent-boundary improvement.

## Frozen probe audit and return to UAD

[Full tables and methods](EXPERIMENTS.md#frozen-probe-audit-and-return-to-uad)

The earlier comparison with intervention labels overstates the evidence
for intervention discovery. Even the anonymous duplicate check scored
90/90 on fresh hard selective pairs. It also scored 90/90 under hidden
assignment bias, because the evaluation procedure itself exposed a graph
signature. It failed on passive and unrelated duplicate controls. The
ordinary two-endpoint chance argument never applied to the full trace.
The frozen switch detector still scored 90/90 when evaluation responses
were freshly sampled or unrelated duplicates added. This separates its
performance from that particular shortcut.

Transfer was narrow. The control-based rule recovered 87/90 rare cases
and 69/90 small samples. It abstained throughout on majority replacement,
5% input noise, XOR switching and the joint challenge. In the weak condition
its 30 correct decisions cover only the common-cause graphs. The .95
inactive-copy criterion already excludes a channel with expected signed
agreement .90. A rule designed for a minority gate also loses orientation
under frequent activation. Additional observations alone cannot fix these
structural limits.

On the reference four-register target with two clusters, ordinary UAD
pair F1 was .212, direct links .300, modeling .279, replacement .081,
both paths .247 and links plus modeling .326. The incremental improvement
over links was .026 (SE .022), rising to .072 (SE .023) if the reply
counts as a sensor. Gains vanished for rare and fresh evaluation conditions.
Grouping all registers of a replacement mixes the program with its
environment. The poor result tests that grouping rule, not every possible
use of replacement evidence. The modeling path overlaps the chosen target
by construction. These tests give limited evidence for a boundary cue
within this family and no general agent-discovery claim.

## Common temporal UAD comparison

[Protocol and complete scores](EXPERIMENTS.md#common-temporal-uad-comparison)

The choice of starting granularity dominates some comparisons. On noise
decoys at 2,000 steps mean matched Jaccard moved from .073 to 1.000 by
changing the MI divisor from seven to three. On confounded decoys the
same change reduced J from .906 to .425. Background channels compete
for the cluster budget. Clean scores in a single configuration are weak
evidence of transfer.

Across five settings the single fine MI cut followed by E12 fusion
averaged .843/.854 J at 500/2,000 steps versus .839/.833 for serial
spotlight plus fusion. Serial search helped on confounded decoys at
2,000 steps (.767 vs .425), but added no consistent advantage.
Direction5 improved from .690 to .838 and led long-window pair F1 (.861).
The settings use the same generator and count. Variant selection after
this sweep needs independent evaluation.

On a common proposal pool the long-window J means were .714 for cohesion,
.677 for blanket, .495 for autonomy and .560 for equal ranks. Blanket
improved over cohesion on three of five settings, with a large loss
on noise. These results concern ranking imperfect candidates with
estimated roles and compressed external state. They do not establish
whether true partitions satisfy a blanket. Role recovery remained weak,
at most .251 macro recall at 2,000 steps. A useful next diagnostic would
fix true membership for scoring role inference separately and compare
against role permutations.

# Discovery of organizational renewal

This standalone handle-based UAD experiment follows sections 3 and 8 of
*Discovering unfamiliar agents and living organization*. It tests six operational
questions in the first six synthetic worlds. No package installation is needed
with NumPy available. From the repository root run

```bash
PYTHONPATH=uad_renewal/src python uad_renewal/scripts/run_benchmark.py
PYTHONPATH=uad_renewal/src python uad_renewal/scripts/sweep_noise.py
PYTHONPATH=uad_renewal/src python -m unittest discover -s uad_renewal/tests -v
```

The runner writes one NPZ per world and report.json in results/renewal/first_six/.
Choose a fresh directory with --out for another run. Defaults are --seed 42,
--repeats 64 and --noise 0.025 (Gaussian standard deviation in sensor units).
Replay discovery by passing the NPZ readings array to discover(). The case name
and planted edges are used only in simulation and evaluation.

## Worlds and observations

Four sites have a randomized latent ordering. A delay line passes a mark along
that order. Passive sites relax to equilibrium. Common forcing synchronizes
independent sites. An external constructor replenishes copies every four steps.
Autocatalysis grows each site independently at 4% per step. In the Pando-like
ring, each donor supplies one neighbor, replacing 18% of its deficit per step
at nominal supply. At step four a cohort turns over, losing 35% capacity and
inheriting a donor mark. This is a stylized positive control.

The axes are protocol, independent reset, time (1, 2, 4, 8, 16), site and
channel. Output and carrier are measured before each update. Capacity response,
cumulative material added, mark and replacement fraction are measured after.
All 41 protocols run on each reset with matched initial conditions and shocks.
Protocol columns give the site initially damaged (80% loss), site isolated from
supplying output, external unit supply bypass flag, site initially marked and
site muted. Site -1 means no operation. Isolation, bypass and muting last the
whole run. No missing observations or adaptive assignment are simulated.

## Interpretation

Each contrast must exceed 0.1 in the screening half and clear 0.1 after
subtracting two standard errors in the independent confirmation half. The
report stores both means and confirmation SEs. This heuristic has no
multiple-testing guarantee. Empty sets mean insufficient evidence.

| Output | Operational evidence |
|---|---|
| Continuity | Transferred mark retained at step 16 with a responsive recipient |
| Integrated control | Another site increases immediate output after local damage |
| Renewal | Recovery and excess construction after damage, both impaired by donor isolation, with response rescued by bypass |
| Closure | Nontrivial strongly connected components of inferred renewal links |
| Transmission | Donor mark observed elsewhere at step four during recipient turnover |
| Communication | Compensation decreases under muting beyond its undamaged effect |

Pairs point from donor to recipient for maintenance and marks, and from
disturbed site to responder for compensation and communication. Early mark
movement is recorded separately so the delay line can show causal effects.

The observer receives calibrated sites, channels and operations. It infers
links but does not learn those coordinates or identify organisms from raw
signals. Compensation alone cannot establish successful regulation. A mark
can persist without preserving organization. Closure is conditional on the
tested repair mechanisms. Only cross-site renewal edges have quantitative
ground-truth scoring. The six cases share one positive topology, so additional
seeds probe noise and permutation sensitivity within that design.

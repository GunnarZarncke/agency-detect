# Signal discovery and identifiability, 2026-12-14

## Initial problem

Could the selection test survive fixed query bias and removal of the
eight assigned slots? What can software telemetry add?

## Decisions

- Validate the permutation baseline separately before interpreting graph results.
- Retain a regular clock per trajectory. Vary period, coding and distractors.
- Preserve the failed two-edge search and test a three-edge assumption on new seeds.

## Findings and follow-up

Fixed bias was resolved with correct signal assignments. Free search instead
identified selection in answer–memory dependence. Longer paths helped but
introduced a representation assumption. Compare independently traced software
dependencies with predictive paths and include shorter implementations next.
See the [run log](../EXPERIMENTS.md#discovery-without-assigned-slots).

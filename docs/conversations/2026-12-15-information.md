# Representation invariance, 2026-12-15

## Initial problem

Could provenance constrain discovery without requiring direct operands,
unary memory paths or fixed context timing?

## Decisions

- Keep old detectors frozen and score physical register IDs.
- Compare related signals along ancestry and test reconstruction separately.
- Treat the equivalent format converter as a positive invariance control.

## Findings and follow-up

All original forms passed. Disconnected context roots and large sets of
competing predictions remain problematic. Preserve ambiguity alongside
ranking. See the [experiment log](../EXPERIMENTS.md#provenance-constrained-information-dependency-search).

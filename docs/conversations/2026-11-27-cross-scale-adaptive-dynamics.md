# Conversation Summary: Cross-Scale Adaptive Dynamics Paper

Date: 2026-11-27

## Initial Problem

The draft of *Cross-Scale Adaptive Dynamics: Why Not Absorb the Partner?* sat as a single working-paper `.tex` at `docs/papers/`, with a custom layout, a hand-written bibliography, and no entry in the paper index or dependency graph.

## Key Decisions

- Place it at `docs/papers/cross-scale-adaptive-dynamics/` with `build.sh`, a `refs.bib` symlink, and `plainnat`, matching the other `natbib` papers.
- Cut sentences that only warn the reader, announce the next move, or restate a limit the previous sentence already made. Keep limits that carry information.
- Do not cite UAD or any other paper in this collection. Those papers find, score, or hide an agent in a trace. This draft takes two systems as given and compares organizational choices under an assumed disturbance model. A citation would not supply a premise. Maintained boundaries is the nearest miss and still does not earn one: it refuses a latent viable set, while this paper uses Aubin's viable set on purpose. B-IQ would mislead, because the appendix says independent adaptive capacity has no context-free scalar.
- Register node **CSAD** with no edges. The graph only links a paper that cites another paper here.

## Current State

- Source, PDF, and build script: [`docs/papers/cross-scale-adaptive-dynamics/`](../papers/cross-scale-adaptive-dynamics/).
- Cited keys are in [`docs/papers/refs.bib`](../papers/refs.bib).
- Indexed in [`docs/papers/README.md`](../papers/README.md) and [`paper-dependencies.dot`](../papers/paper-dependencies.dot).

## Follow-Up Ideas

- Publisher-check bibliography entries that still use "and others," especially recent proceedings.
- Re-audit the E2 appendix against the original run logs before treating those numbers as more than a supplied toy-model report.

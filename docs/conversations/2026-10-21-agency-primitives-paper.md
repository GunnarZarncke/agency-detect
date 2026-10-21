# Conversation Summary: Agency Primitives Paper

Date: 2026-10-21

## Initial Problem

A draft LaTeX manuscript on port-guarded UAD micro-agents lived at
`docs/papers/agency_primitives_paper.tex` outside the repo’s usual paper layout
(manual bibliography, placeholder repo URL, no build script or index entry).

## Key Decisions

- Align with the **smooth-uad / maintained-blanket** paper template: 10pt article,
  shared `docs/papers/refs.bib`, IEEEtran bibliography, `build.sh`, subfolder layout.
- Place sources under **`docs/papers/agency-primitives/`** as `agency-primitives.tex`.
- Wire **in-text citations** to existing bib keys (UAD, B-IQ, smoothing, EIS, POMDP).
- Register the paper in **`docs/papers/README.md`** and **`paper-dependencies.dot`**
  as node **APR**, citing UAD, BIQ, SMU, and EIS.

## Actions

- Converted preamble, replaced manual `thebibliography` with `\bibliography{refs}`,
  fixed GitHub link to `GunnarZarncke/agency-detect`, built `agency-primitives.pdf`.
- Added symlink `agency-primitives/refs.bib -> ../refs.bib` and `build.sh`.
- Regenerated `paper-dependencies.png`.

## Current State

- Paper builds via `docs/papers/agency-primitives/build.sh`.
- Paper collection README and dependency graph include Agency Primitives (APR).
- Demonstration code is referenced at repo root; dedicated experiment package not yet linked from README (unlike access-uad handles benchmark).

## Follow-Up Ideas

- Add a reproducible experiment script under the repo and link it from the paper README row.
- Decide whether APR should cite or be cited by **maintained-blanket** once constructive substrates and repair axes are cross-linked in prose.

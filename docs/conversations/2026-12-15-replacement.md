# Dependency replacement, 2026-12-15

## Initial problem

Can selective modeling help locate interventions in anonymous traces?

## Key decisions

- Separate detecting a switch, orienting its branches and interpreting its effect.
- Keep counterfactual truth exclusively in evaluation.

## Experiment progression

A frequent override defeated minority orientation. Selective reuse resolved
this case. A hidden duplicate input defeated causal interpretation.

## Current state

[Results](../FINDINGS.md#dependency-replacement-and-causal-interpretation)
support episode discovery under explicit assumptions. The next comparison
should challenge the assumption that the selectively modeled input is the override.

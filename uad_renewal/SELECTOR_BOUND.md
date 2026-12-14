# How much evidence can a relay remove?

Let A and B be two observed proposal strings of length n. One fixed,
equally likely selector supplies the intended sends. Both worlds have the
same joint distribution of proposals. The observer knows their channels and
the outgoing channel. Conditional on these strings, all other observations
have the same distribution in both worlds. The relay can substitute at most
k symbols, with no edit flags. It sees both proposals and knows the selector.

Write D for the number of disagreements. The minimax probability of an
incorrect forced choice is

$$
R^*(n,k)=\tfrac12\Pr(D\le 2k).
$$

For independent disagreements with probability d this becomes

$$
R^*(n,k)=\frac12\sum_{j=0}^{\min(2k,n)}
{n\choose j}d^j(1-d)^{n-j}.
$$

**Observer.** Keep every proposal within Hamming distance k of the send
string. The true proposal always survives. If D exceeds 2k, the triangle
inequality excludes the other proposal. Guess uniformly whenever both
survive. This bounds the risk from above.

**Relay.** Forward agreements. On disagreements alternate between forwarding
A and forwarding B, falling back to the true selector when the next edit
would exceed the budget. For D at most 2k, either world can emit this same
string, since the larger of the two edit counts is ceil(D/2). No observation
then changes the equal prior. This attains the upper bound even with online
editing. A detector allowed to abstain can mark the overlap as unresolved.
To compare its score to forced choice, count each abstention as half an error.

With no edits, the expression reduces to half the probability of zero
disagreements. With k/n approaching a fixed fraction below d/2 the risk
tends to zero. Above d/2 it tends to one half. At the boundary the exact
finite-sample budget and distribution matter. For d = 1% and n = 1,000,
the risk is 0.00216% without edits, 29.15% with five edits and 49.92%
with ten edits.

This is a worst-case attribution result for substitution under a hard
budget. Random editing, visible erasures and edits constrained by task
performance define different experiments. Downstream effects can supply
extra evidence if they depend directly on the original selector. An
authenticated record of the source before substitution also breaks the
assumption about other observations. With dependent episodes, retain
the first formula and use the actual distribution of D.

## Visible erasures

A flagged erasure can hide exactly one disagreement. Erase disagreements
first, then fill any remaining budget with agreements without using the
selector's identity. Both worlds coincide iff D ≤ k. A surviving disagreement
identifies the selector, so targeted risk is half the probability of D ≤ k.
For exactly k positions sampled uniformly independently of the proposals,
risk is instead half of (1 − d) raised to the power n − k under iid sampling.

These formulas use a two-candidate prior. With anonymous columns the search
can also find spurious copies. Half an error per abstention is a comparison
score, achievable by guessing if the two candidate identities are available.
It need not be achievable when guessing among all anonymous columns.
